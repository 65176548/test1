import joblib
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def train_and_evaluate(X, y, args):
    """训练并评估模型，使用交叉验证优化"""
    # 分割训练集和验证集
    """X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )"""
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X)
    #X_val_scaled = scaler.transform(X_val)
    
    # 保存scaler
    joblib.dump(scaler, 'feature_scaler.pkl')
    
    # 根据模型类型选择最佳参数
    model = None
    
    if args.model == 'logistic':    #效果一般
        # 使用网格搜索优化逻辑回归
        param_grid = {
            'C': [0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'newton-cg'],
            'max_iter': [1000]
        }
        base_model = LogisticRegression(multi_class='multinomial')
        grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train_scaled, y)
        model = grid_search.best_estimator_
        print(f"最佳逻辑回归参数: {grid_search.best_params_}")
        
    elif args.model == 'mlp':       #效果不好，数据量太少，容易过拟合
        param_grid = {
            'hidden_layer_sizes': [(100,), (100, 50), (200, 100)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate_init': [0.001, 0.01]
        }
        base_model = MLPClassifier(max_iter=500, early_stopping=True)
        grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train_scaled, y)
        model = grid_search.best_estimator_
        print(f"最佳MLP参数: {grid_search.best_params_}")
        
    elif args.model == 'rf':    #效果较好
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4, 6],
            'max_features': ['sqrt', 'log2']
        }
        base_model = RandomForestClassifier(random_state=42, class_weight='balanced')
        grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train_scaled, y)
        model = grid_search.best_estimator_
        print(f"最佳随机森林参数: {grid_search.best_params_}")
        
    elif args.model == 'svm':
        param_grid = {
            'C': [0.1, 0.5, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.01, 0.1],
            'kernel': ['rbf', 'poly']
        }
        base_model = SVC(probability=True, random_state=42, class_weight='balanced')
        grid_search = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1)
        grid_search.fit(X_train_scaled, y)
        model = grid_search.best_estimator_
        print(f"最佳SVM参数: {grid_search.best_params_}")
    
    # 训练模型
    model.fit(X_train_scaled, y)
    
    # 交叉验证评估
    cv_scores = cross_val_score(model, X_train_scaled, y, cv=10, scoring='accuracy')
    print(f"10折交叉验证准确率: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    # 验证集评估
    """y_val_pred = model.predict(X_val_scaled)
    val_accuracy = accuracy_score(y_val, y_val_pred)"""
    
    # 输出详细分类报告
    """print("\n分类报告:")
    print(classification_report(y_val, y_val_pred))"""
    
    # 保存模型
    joblib.dump(model, 'plant_classifier.pkl')
    
    return model, scaler
    #, X_val, y_val, y_val_pred

# 添加新的集成学习函数
def train_ensemble(X, y, args):     #效果最好
    """训练集成模型"""
    """X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )"""
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X)
    #X_val_scaled = scaler.transform(X_val)
    
    # 创建多个基学习器
    from sklearn.ensemble import VotingClassifier
    
    estimators = [
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)),
        ('svm', SVC(C=10, gamma='scale', kernel='rbf', probability=True, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42))
    ]
    
    # 软投票集成
    ensemble = VotingClassifier(
        estimators=estimators,
        voting='soft',
        weights=[2, 1, 3]  # 给RF和XGBoost更高的权重
    )
    
    # 训练集成模型
    ensemble.fit(X_train_scaled, y)
    
    # 评估
    cv_scores = cross_val_score(ensemble, X_train_scaled, y, cv=10, scoring='accuracy')
    print(f"集成模型10折交叉验证准确率: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    """y_val_pred = ensemble.predict(X_val_scaled)
    val_accuracy = accuracy_score(y_val, y_val_pred)"""
    
    # 保存模型
    joblib.dump(ensemble, 'ensemble_classifier.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
    
    return ensemble, scaler
    #, X_val, y_val, y_val_pred