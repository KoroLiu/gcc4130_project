import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import pickle
from pathlib import Path

class ModelTrainer:
    """模型训练类"""
    
    def __init__(self, X, y, task_type='classification', test_size=0.3, random_state=42):
        """
        初始化模型训练器
        
        Args:
            X: 特征数据
            y: 目标变量
            task_type: 任务类型 ('classification' 或 'regression')
            test_size: 测试集比例
            random_state: 随机种子
        """
        self.X = X

        # ===== 添加这段代码：强制转换分类标签为整数 =====
        if task_type == 'classification':
            # 移除缺失值
            y_clean = y.dropna()
            
            # 检查是否可以转换为整数
            if y_clean.dtype in ['float64', 'float32']:
                # 检查是否所有值都是整数（如 1.0, 2.0, 3.0）
                if (y_clean == y_clean.astype(int)).all():
                    y = y.astype('Int64')  # 使用可空整数类型
                    print(f"✓ 已将目标变量转换为整数类型")
            
            # 确保是整数类型
            y = y.astype(int)
            print(f"✓ 目标变量唯一值: {sorted(y.dropna().unique())}")
        # ===== 添加代码结束 =====

        self.y = y
        self.task_type = task_type
        self.random_state = random_state
        
        # 划分训练集和测试集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"训练集大小: {self.X_train.shape}")
        print(f"测试集大小: {self.X_test.shape}")
        
        self.models = {}
        self.results = {}
    
    def train_random_forest(self, params=None):
        """
        训练随机森林模型
        
        Args:
            params: 模型参数字典
            
        Returns:
            model: 训练好的模型
        """
        if params is None:
            params = {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': self.random_state,
                'n_jobs': -1
            }
        
        if self.task_type == 'classification':
            model = RandomForestClassifier(**params)
        else:
            model = RandomForestRegressor(**params)
        
        print("训练随机森林模型...")
        model.fit(self.X_train, self.y_train)
        
        # 预测
        y_pred = model.predict(self.X_test)
        
        # 评估
        metrics = self._evaluate_model(self.y_test, y_pred)
        
        self.models['random_forest'] = model
        self.results['random_forest'] = {
            'model': model,
            'y_pred': y_pred,
            'metrics': metrics
        }
        
        print(f"随机森林模型训练完成")
        self._print_metrics(metrics)
        
        return model
    
    def train_xgboost(self, params=None):
        """
        训练XGBoost模型
        
        Args:
            params: 模型参数字典
            
        Returns:
            model: 训练好的模型
        """
        if params is None:
            params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': self.random_state,
                'n_jobs': -1
            }
        
        if self.task_type == 'classification':
            model = xgb.XGBClassifier(**params)
        else:
            model = xgb.XGBRegressor(**params)
        
        print("训练XGBoost模型...")
        model.fit(self.X_train, self.y_train)
        
        # 预测
        y_pred = model.predict(self.X_test)
        
        # 评估
        metrics = self._evaluate_model(self.y_test, y_pred)
        
        self.models['xgboost'] = model
        self.results['xgboost'] = {
            'model': model,
            'y_pred': y_pred,
            'metrics': metrics
        }
        
        print(f"XGBoost模型训练完成")
        self._print_metrics(metrics)
        
        return model
    
    def train_lightgbm(self, params=None):
        """
        训练LightGBM模型
        
        Args:
            params: 模型参数字典
            
        Returns:
            model: 训练好的模型
        """
        if params is None:
            params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': self.random_state,
                'n_jobs': -1,
                'verbose': -1
            }
        
        if self.task_type == 'classification':
            model = lgb.LGBMClassifier(**params)
        else:
            model = lgb.LGBMRegressor(**params)
        
        print("训练LightGBM模型...")
        model.fit(self.X_train, self.y_train)
        
        # 预测
        y_pred = model.predict(self.X_test)
        
        # 评估
        metrics = self._evaluate_model(self.y_test, y_pred)
        
        self.models['lightgbm'] = model
        self.results['lightgbm'] = {
            'model': model,
            'y_pred': y_pred,
            'metrics': metrics
        }
        
        print(f"LightGBM模型训练完成")
        self._print_metrics(metrics)
        
        return model
    
    def cross_validate(self, model_name='random_forest', cv=5):
        """
        交叉验证
        
        Args:
            model_name: 模型名称
            cv: 折数
            
        Returns:
            scores: 交叉验证分数
        """
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 未训练")
        
        model = self.models[model_name]
        
        scoring = 'accuracy' if self.task_type == 'classification' else 'neg_mean_squared_error'
        
        scores = cross_val_score(model, self.X, self.y, cv=cv, scoring=scoring)
        
        print(f"\n{model_name} 交叉验证结果 ({cv}折):")
        print(f"分数: {scores}")
        print(f"平均: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def tune_hyperparameters(self, model_type='random_forest', param_grid=None, cv=3):
        """
        超参数调优
        
        Args:
            model_type: 模型类型
            param_grid: 参数网格
            cv: 交叉验证折数
            
        Returns:
            best_model: 最佳模型
        """
        if param_grid is None:
            if model_type == 'random_forest':
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5, 10]
                }
            elif model_type == 'xgboost':
                param_grid = {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
        
        # 创建基础模型
        if model_type == 'random_forest':
            if self.task_type == 'classification':
                base_model = RandomForestClassifier(random_state=self.random_state)
            else:
                base_model = RandomForestRegressor(random_state=self.random_state)
        elif model_type == 'xgboost':
            if self.task_type == 'classification':
                base_model = xgb.XGBClassifier(random_state=self.random_state)
            else:
                base_model = xgb.XGBRegressor(random_state=self.random_state)
        
        print(f"\n开始超参数调优: {model_type}")
        print(f"参数网格: {param_grid}")
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv,
            scoring='accuracy' if self.task_type == 'classification' else 'neg_mean_squared_error',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        print(f"\n最佳参数: {grid_search.best_params_}")
        print(f"最佳分数: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _evaluate_model(self, y_true, y_pred):
        """评估模型性能"""
        metrics = {}
        
        if self.task_type == 'classification':
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['classification_report'] = classification_report(y_true, y_pred, zero_division=0)
            metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        else:
            metrics['mae'] = mean_absolute_error(y_true, y_pred)
            metrics['rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics['r2'] = r2_score(y_true, y_pred)
        
        return metrics
    
    def _print_metrics(self, metrics):
        """打印评估指标"""
        if self.task_type == 'classification':
            print(f"准确率: {metrics['accuracy']:.4f}")
            print("\n分类报告:")
            print(metrics['classification_report'])
        else:
            print(f"MAE: {metrics['mae']:.4f}")
            print(f"RMSE: {metrics['rmse']:.4f}")
            print(f"R²: {metrics['r2']:.4f}")
    
    def get_best_model(self):
        """获取最佳模型"""
        if not self.results:
            return None
        
        if self.task_type == 'classification':
            best_model_name = max(self.results, key=lambda x: self.results[x]['metrics']['accuracy'])
        else:
            best_model_name = max(self.results, key=lambda x: self.results[x]['metrics']['r2'])
        
        print(f"\n最佳模型: {best_model_name}")
        return self.models[best_model_name], best_model_name
    
    def save_model(self, model_name, filepath):
        """保存模型"""
        if model_name not in self.models:
            raise ValueError(f"模型 {model_name} 不存在")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.models[model_name], f)
        
        print(f"模型已保存: {filepath}")
    
    def get_results_summary(self):
        """获取所有模型结果摘要"""
        summary = pd.DataFrame()
        
        for model_name, result in self.results.items():
            metrics = result['metrics']
            if self.task_type == 'classification':
                summary.loc[model_name, 'Accuracy'] = metrics['accuracy']
            else:
                summary.loc[model_name, 'MAE'] = metrics['mae']
                summary.loc[model_name, 'RMSE'] = metrics['rmse']
                summary.loc[model_name, 'R²'] = metrics['r2']
        
        return summary


def train_all_models(X, y, task_type='classification'):
    """
    便捷函数：训练所有模型
    
    Args:
        X: 特征数据
        y: 目标变量
        task_type: 任务类型
        
    Returns:
        trainer: 模型训练器对象
    """
    trainer = ModelTrainer(X, y, task_type=task_type)
    
    trainer.train_random_forest()
    trainer.train_xgboost()
    trainer.train_lightgbm()
    
    print("\n" + "="*50)
    print("所有模型训练完成！")
    print("="*50)
    print("\n结果摘要:")
    print(trainer.get_results_summary())
    
    return trainer