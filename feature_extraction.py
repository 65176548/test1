import cv2
import numpy as np
from skimage.feature import local_binary_pattern

def extract_shape_features(img):
    """
    提取形状特征 (14维)
    包含: Hu矩(7), 面积, 周长, 紧凑度, 长宽比, 实心度, 矩形度
    """
    # 转换到 HSV 空间进行掩膜处理，分离绿色植物
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    # 绿色的 HSV 范围 (根据 preprocessing.py 调整)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # 形态学操作：去噪，连接断开的部分
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # 寻找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 初始化特征向量 (如果找不到轮廓，返回全0)
    shape_feats = np.zeros(14)
    
    if len(contours) > 0:
        # 找到最大的轮廓 (假设是植物主体)
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        
        # 只有当面积足够大才计算特征，避免噪声
        if area > 10:
            # 1. Hu矩 (7维) - 对旋转、缩放、平移具有不变性
            moments = cv2.moments(c)
            hu_moments = cv2.HuMoments(moments).flatten()
            # Log变换使范围更好
            for i in range(0, 7):
                shape_feats[i] = -1 * np.copysign(1.0, hu_moments[i]) * np.log10(abs(hu_moments[i]) + 1e-10)
            
            # 2. 基础几何特征
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0: perimeter = 1.0
            
            # 紧凑度 (Compactness): 4*pi*Area / Perimeter^2 (圆=1)
            compactness = (4 * np.pi * area) / (perimeter ** 2)
            
            # 边界矩形特征
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = float(w) / h
            rect_area = w * h
            extent = float(area) / rect_area # 矩形度
            
            # 凸包特征
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0: hull_area = 1.0
            solidity = float(area) / hull_area # 实心度
            
            # 填充剩余特征
            shape_feats[7] = area
            shape_feats[8] = perimeter
            shape_feats[9] = compactness
            shape_feats[10] = aspect_ratio
            shape_feats[11] = extent
            shape_feats[12] = solidity
            shape_feats[13] = len(c) # 轮廓点数量，反映复杂度
            
    return shape_feats

def extract_plant_features(images):
    """提取颜色统计、直方图和纹理特征"""
    feature_list = []
    print(f"正在提取 {len(images)} 张图片的特征...")
    
    for img in images:
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)

        # 1. 颜色均值和标准差 (6维)
        means, stds = cv2.meanStdDev(img)
        stats = np.concatenate([means, stds]).flatten()
        
        # 2. 颜色直方图 (128维)
        #hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)  # 转到HSV空间
        hist = cv2.calcHist([img_hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        hist_flat = hist.flatten()
        # 3. 形状特征 (14维)
        shape_feats = extract_shape_features(img)
        # 4. 纹理特征 - LBP (256维)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        lbp_hist = lbp_hist.astype('float') / lbp_hist.sum() # 归一化
        
        # 合并所有特征 """, lbp_hist删了"""
        global_feature = np.concatenate([stats, hist_flat, shape_feats, lbp_hist])
        feature_list.append(global_feature)
        
    return np.array(feature_list)