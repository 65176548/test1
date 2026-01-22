#!/usr/bin/env python
"""植物分类项目主训练脚本"""
import numpy as np
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
import joblib

from data_loader import PlantImageLoader
from preprocessing import batch_preprocess
from augmentation import create_plant_augmentation
from feature_extraction import extract_plant_features
import models

def main(args):
    """
    主训练流程
    """
    print("=" * 50)
    print("植物分类项目 - 传统机器学习方法")
    print("=" * 50)
    
    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    train_loader = PlantImageLoader(args.train_dir, img_size=(224, 224))  # 统一使用224x224
    X_train_raw, y_train = train_loader.load_from_folder_structure()
    
    # 2. 数据增强（可选）
    if args.use_augmentation and args.aug_factor > 0:
        print(f"\n[2/7] 数据增强 (aug_factor={args.aug_factor})...")
        # 使用温和的增强
        augmentor = create_plant_augmentation(size=(224, 224))
        X_train_augmented = []
        y_train_augmented = []
        
        # 对每个图像进行增强，但减少增强次数
        for img, label in zip(X_train_raw, y_train):
            X_train_augmented.append(img)  # 保留原始图像
            y_train_augmented.append(label)
            
            for _ in range(args.aug_factor - 1):  # 生成增强样本
                augmented = augmentor(image=img)['image']
                X_train_augmented.append(augmented)
                y_train_augmented.append(label)
        
        X_train_for_process = np.array(X_train_augmented)
        y_train_for_model = np.array(y_train_augmented)
        print(f"增强后样本数: {len(X_train_augmented)} (原始: {len(X_train_raw)})")
    else:
        X_train_for_process = X_train_raw
        y_train_for_model = y_train
    
    # 3. 预处理
    print("\n[3/7] 图像预处理...")
    X_train_processed = batch_preprocess(X_train_for_process)
    
    # 4. 特征提取
    print("\n[4/7] 特征提取...")
    X_train_features = extract_plant_features(X_train_processed)
    print(f"特征维度: {X_train_features.shape}")

    # 5. 特征选择
    if args.feature_selection == 'kbest' and args.k_features > 0:
        print(f"\n[5/7] 特征选择 (KBest, k={args.k_features})...")
        selector = SelectKBest(f_classif, k=min(args.k_features, X_train_features.shape[1]))
        X_train_selected = selector.fit_transform(X_train_features, y_train_for_model)
        joblib.dump(selector, 'feature_selector.pkl')
        print(f"特征选择后维度: {X_train_selected.shape}")
    elif args.feature_selection == 'pca':
        print("\n[5/7] 特征选择 (PCA)...")
        pca = PCA(n_components=0.95)  # 保留95%的方差
        X_train_selected = pca.fit_transform(X_train_features)
        joblib.dump(pca, 'feature_pca.pkl')
        print(f"PCA后维度: {X_train_selected.shape} (保留方差: {pca.explained_variance_ratio_.sum():.3f})")
    else:
        X_train_selected = X_train_features
    
    # 6. 模型训练
    print("\n[6/7] 训练模型...")
    #, X_val, y_val, y_val_pred删除了
    if args.model == 'ensemble':
        # 使用集成学习
        model, scaler = models.train_ensemble(
            X_train_selected, y_train_for_model, args
        )
    else:
        # 使用单个模型
        model, scaler = models.train_and_evaluate(
            X_train_selected, y_train_for_model, args
        )
    
    """val_accuracy = accuracy_score(y_val, y_val_pred)
    print(f"\n验证集准确率: {val_accuracy:.4f}")"""
    
    # 7. 测试集预测
    if args.test_dir:
        print("\n[7/7] 测试集预测...")
        X_test_raw, test_filenames = train_loader.load_test_images(args.test_dir)
        
        if len(X_test_raw) > 0:
            # 预处理
            X_test_processed = batch_preprocess(X_test_raw)
            
            # 特征提取
            X_test_features = extract_plant_features(X_test_processed)
            
            # 特征选择
            if args.feature_selection == 'kbest' and args.k_features > 0:
                X_test_selected = selector.transform(X_test_features)
            elif args.feature_selection == 'pca':
                X_test_selected = pca.transform(X_test_features)
            else:
                X_test_selected = X_test_features
            
            # 标准化
            X_test_scaled = scaler.transform(X_test_selected)
            
            # 预测
            test_predictions = model.predict(X_test_scaled)
            
            # 转换为原始标签
            try:
                predicted_labels = train_loader.label_encoder.inverse_transform(test_predictions)
            except Exception:
                predicted_labels = test_predictions
            
            # 保存结果
            submission = pd.DataFrame({
                'ID': test_filenames,
                'Category': predicted_labels
            })
            
            submission.to_csv(args.output_csv, index=False)
            print(f"预测结果已保存到: {args.output_csv}")
        else:
            print("警告: 没有加载到测试图片!")
    
    print("\n训练完成!")
    print(f"模型已保存: plant_classifier.pkl")
    print(f"特征缩放器已保存: feature_scaler.pkl")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='植物分类训练脚本')
    parser.add_argument('--train_dir', type=str, required=True, 
                       help='训练数据目录')
    parser.add_argument('--test_dir', type=str, default=None,
                       help='测试数据目录')
    parser.add_argument('--model', type=str, default='rf',
                       choices=['logistic', 'mlp', 'rf', 'svm', 'ensemble'],
                       help='使用的模型')
    parser.add_argument('--use_augmentation', action='store_true',
                       help='是否使用数据增强')
    parser.add_argument('--aug_factor', type=int, default=2,
                       help='每个原始图像的增强倍数(包括原始图像)')
    parser.add_argument('--feature_selection', type=str, default='kbest',
                       choices=['none', 'kbest', 'pca'],
                       help='特征选择方法')
    parser.add_argument('--k_features', type=int, default=100,
                       help='选择的最重要特征数量')
    parser.add_argument('--output_csv', type=str, default='submission.csv',
                       help='输出CSV文件名')
    parser.add_argument('--C', type=float, default=1.0,
                       help='逻辑回归正则化参数')
    parser.add_argument('--hidden_sizes', type=int, nargs='+', default=[100, 50],
                       help='MLP隐藏层大小')
    
    args = parser.parse_args()
    main(args)