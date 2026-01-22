import albumentations as A

def create_plant_augmentation(size=(256, 256)):
    """创建适用于植物幼苗的数据增强流程。
    参数:
        size: 输出 (height, width) 元组，会传给 RandomResizedCrop
    返回:
        albumentations.Compose 对象
    """
    height, width = size

    def _make_random_resized_crop(h, w):
        # 不同版本的 albumentations 对 RandomResizedCrop 的参数名不同。
        # 尝试多种调用方式，保证兼容性；都失败则回退为 Resize。
        try:
            return A.RandomResizedCrop(height=h, width=w, scale=(0.7, 1.0), p=0.5)
        except Exception:
            try:
                return A.RandomResizedCrop(size=(h, w), scale=(0.7, 1.0), p=0.5)
            except Exception:
                try:
                    return A.RandomResizedCrop((h, w), scale=(0.7, 1.0), p=0.5)
                except Exception:
                    # 最后回退到简单的 Resize（没有随机裁剪）
                    return A.Resize(height=h, width=w, p=1.0)

    return A.Compose([
        # 随机旋转
        A.Rotate(limit=15, p=0.5),
        # 水平翻转
        A.HorizontalFlip(p=0.3),
        # 随机缩放裁剪（使用 height/width 参数，避免不同 albumentations 版本的 size 参数问题）
        _make_random_resized_crop(height, width),
        # 亮度对比度调整
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
        # 方案1：画质压缩
        A.ImageCompression(quality_lower=85, quality_upper=100, p=0.3),
        # 方案2：高斯噪声
        #A.GaussNoise(var_limit=(5.0, 20.0), p=0.2)
    ])