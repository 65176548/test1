import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


class PlantImageLoader:
    def __init__(self, data_dir, img_size=(224, 224)):
        """
        初始化图片加载器
        Args:
            data_dir: 数据目录（如 'plant_dataset/train/'）
            img_size: 统一调整的图像尺寸
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.images = []
        self.labels = []
        self.label_names = []
        self.label_encoder = LabelEncoder()
        
    def load_from_folder_structure(self):
        """从文件夹结构加载数据（每个类别一个文件夹）"""
        print(f"正在从 {self.data_dir} 加载图片...")
        
        # 获取所有类别文件夹
        categories = sorted([d for d in os.listdir(self.data_dir) 
                           if os.path.isdir(os.path.join(self.data_dir, d))])
        if not categories:
            print(f"警告：在 {self.data_dir} 中没有找到子文件夹")
            return None 
        self.label_names = categories
        print(f"找到 {len(categories)} 个类别: {categories}")
        
        # 遍历每个类别文件夹
        total_images = 0
        for category in tqdm(categories, desc="加载类别"):
            category_path = os.path.join(self.data_dir, category)
            # 支持多种图片格式
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_files = []
            for ext in image_extensions:
                image_files.extend([f for f in os.listdir(category_path) 
                                  if f.lower().endswith(ext)])
            # 加载每个图片
            for img_file in image_files:
                img_path = os.path.join(category_path, img_file)
                # 读取图片
                img = cv2.imread(img_path)
                if img is None:
                    print(f"警告：无法读取图片 {img_path}")
                    continue
                # 调整尺寸
                img_resized = cv2.resize(img, self.img_size)
                # 可选：转换为RGB（OpenCV默认BGR）
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                # 保存图片和标签
                self.images.append(img_rgb)
                self.labels.append(category)
                total_images += 1
        # 转换为numpy数组
        self.images = np.array(self.images)
        self.labels = np.array(self.labels)
        # 对标签进行编码（字符串转数字）
        if len(self.labels) > 0:
            self.labels_encoded = self.label_encoder.fit_transform(self.labels)
        print(f"成功加载 {total_images} 张图片")
        print(f"图片形状: {self.images.shape}")
        print(f"类别分布: {np.unique(self.labels, return_counts=True)}")
        return self.images, self.labels_encoded
    
    def load_test_images(self, test_dir=None):
        """加载测试集图片

        如果未提供 `test_dir`，则使用初始化时的 `self.data_dir`。
        返回 (images, filenames)，其中 images 为 numpy 数组。
        """
        if test_dir is None:
            test_dir = self.data_dir

        test_images = []    # 用于保存测试图片
        test_filenames = [] # 用于保存测试图片的文件名
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

        if not test_dir or not os.path.isdir(test_dir):
            print(f"警告：测试目录无效: {test_dir}")
            return np.array([]), []

        print(f"正在从 {test_dir} 加载测试图片...")
        for img_file in os.listdir(test_dir):
            if not img_file or not isinstance(img_file, str):
                continue
            lower = img_file.lower()
            if not lower.endswith(image_extensions):
                continue
            img_path = os.path.join(test_dir, img_file)
            if not os.path.isfile(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                print(f"警告：无法读取图片 {img_path}")
                continue
            try:
                img_resized = cv2.resize(img, self.img_size)
                img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print(f"警告：处理图片失败 {img_path}: {e}")
                continue
            test_images.append(img_rgb)
            test_filenames.append(img_file)

        test_images = np.array(test_images)
        print(f"加载 {len(test_images)} 张测试图片")
        return test_images, test_filenames
    
