"""
平台消费者行为分析系统

这个包提供了完整的数据分析流程，包括：
- 数据加载
- 数据预处理
- 特征工程
- 模型训练
- 特征分析
- 结果可视化
"""

__version__ = '1.0.0'
__author__ = 'Liu Zhixu'

# 导入主要类和函数，方便使用
from .data_loader import DataLoader, load_questionnaire_data
from .preprocessor import DataPreprocessor, preprocess_data
from .feature_engineer import FeatureEngineer, engineer_features
from .model_trainer import ModelTrainer, train_all_models
from .feature_analyzer import FeatureAnalyzer, analyze_features
from .visualizer import Visualizer, visualize_results

__all__ = [
    # 类
    'DataLoader',
    'DataPreprocessor',
    'FeatureEngineer',
    'ModelTrainer',
    'FeatureAnalyzer',
    'Visualizer',
    
    # 便捷函数
    'load_questionnaire_data',
    'preprocess_data',
    'engineer_features',
    'train_all_models',
    'analyze_features',
    'visualize_results',
]

# 打印包信息
def print_info():
    """打印包版本信息"""
    print(f"平台消费者行为分析系统 v{__version__}")
    print(f"作者: {__author__}")