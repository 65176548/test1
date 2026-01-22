import cv2
import numpy as np

def denoisebilateral(image,d=9, sigmaColor=75, sigmaSpace=75):
    """使用双边滤波去噪"""
    return cv2.bilateralFilter(image, d, sigmaColor, sigmaSpace)

def preprocess_plant_image(image, target_size=(256, 256)):
        """植物图像预处理"""
        """1. 调整大小（保持长宽比，避免变形）"""
        h, w = image.shape[:2]
        # 如果是正方形，直接resize
        if h == w:
            image_resized = cv2.resize(image, target_size)
        else:
            # 保持长宽比的resize（填充黑色）
            scale = min(target_size[0]/h, target_size[1]/w)
            new_h, new_w = int(h * scale), int(w * scale)
            image_resized = cv2.resize(image, (new_w, new_h))
            # 填充到目标尺寸
            delta_h = target_size[0] - new_h
            delta_w = target_size[1] - new_w
            top, bottom = delta_h // 2, delta_h - (delta_h // 2)
            left, right = delta_w // 2, delta_w - (delta_w // 2)
            image_resized = cv2.copyMakeBorder(
                image_resized, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
        """2. 绿色通道分离和增强（植物特异性）"""
        # 植物通常在HSV空间的H通道有特定范围
        hsv = cv2.cvtColor(image_resized, cv2.COLOR_RGB2HSV)
        # 增强绿色区域（H在35-85之间是绿色）
        green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
        # 对绿色区域进行CLAHE
        lab = cv2.cvtColor(image_resized, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        # 只增强绿色区域，保持其他区域不变
        l_final = np.where(green_mask > 0, l_enhanced, l)
        
        lab_enhanced = cv2.merge((l_final, a, b))
        image_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        """3. 去噪（使用双边滤波）"""
        image_denoised = denoisebilateral(image_enhanced)
        return image_denoised

def batch_preprocess(images):
    """批量预处理
    参数:
        images: 可迭代的图片数组，每项为 RGB 格式的 numpy 数组
    返回:
        numpy 数组
    """
    processed_images = []
    for img in images:
        processed_images.append(preprocess_plant_image(img))
    return np.array(processed_images)
