import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from src.data_loader import DataLoader, load_questionnaire_data
from src.preprocessor import DataPreprocessor, preprocess_data
from src.feature_engineer import FeatureEngineer, engineer_features
from src.model_trainer import ModelTrainer, train_all_models
from src.feature_analyzer import FeatureAnalyzer, analyze_features
from src.visualizer import Visualizer, visualize_results

import pickle
from pathlib import Path

class PlatformConsumptionPipeline:
    """平台消费行为分析完整流程"""
    
    def __init__(self, label_path, value_path, output_dir='outputs'):
        """
        初始化分析流程
        
        Args:
            label_path: 标签数据路径
            value_path: 数值数据路径
            output_dir: 输出目录
        """
        self.label_path = label_path
        self.value_path = value_path
        self.output_dir = output_dir
        
        # 创建输出目录
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        self.df_raw = None
        self.df_processed = None
        self.X = None
        self.y_dict = None
        self.feature_names = None
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """步骤1: 加载数据"""
        print("\n" + "="*70)
        print("步骤 1/6: 数据加载")
        print("="*70)
        
        loader = DataLoader(self.label_path, self.value_path)
        self.df_raw = loader.load_data(use_labels=False)
        
        print(f"\n原始数据形状: {self.df_raw.shape}")
        print(f"列数: {len(self.df_raw.columns)}")
        print(f"行数: {len(self.df_raw)}")
        
        # 保存列名映射
        column_mapping = loader.get_column_mappings()
        pd.Series(column_mapping).to_csv(f"{self.output_dir}/column_mapping.csv")
        
        return self.df_raw
    
    def preprocess_data(self, remove_outliers=False):
        """步骤2: 数据预处理"""
        print("\n" + "="*70)
        print("步骤 2/6: 数据预处理")
        print("="*70)
        
        preprocessor = DataPreprocessor(self.df_raw)
        
        preprocessor.filter_completed() \
                    .remove_metadata_columns() \
                    .handle_text_columns() \
                    .handle_skip_logic() \
                    .handle_missing_values(strategy='median')
        
        if remove_outliers:
            preprocessor.remove_outliers(method='iqr', threshold=3)
        
        self.df_processed = preprocessor.get_processed_data()
        
        # 保存预处理后的数据
        self.df_processed.to_csv(f"{self.output_dir}/processed_data.csv", index=False)
        
        # 获取统计信息
        stats = preprocessor.get_basic_stats()
        print(f"\n预处理后数据形状: {stats['shape']}")
        print(f"数值列数量: {stats['numeric_cols']}")
        print(f"剩余缺失值: {stats['missing']}")
        
        return self.df_processed
    
    def engineer_features(self, create_derived=True):
        """步骤3: 特征工程"""
        print("\n" + "="*70)
        print("步骤 3/6: 特征工程")
        print("="*70)
        
        engineer = FeatureEngineer(self.df_processed)
        
        engineer.handle_multi_select_questions()
        
        if create_derived:
            engineer.create_derived_features()
        
        engineer.encode_categorical_features()
        
        # 分离特征和目标变量
        # 这里我们分析三个主要目标：Q94（品牌认知）、Q95（购买意愿）、Q96（推荐意愿）
        target_cols = ['Q94', 'Q95', 'Q96']
        existing_targets = [col for col in target_cols if col in engineer.df.columns]
        
        if not existing_targets:
            print("\n警告: 目标变量列不存在，使用所有列作为特征")
            self.X = engineer.df.select_dtypes(include=[np.number])
            self.y_dict = {}
            self.feature_names = list(self.X.columns)
        else:
            self.X, self.y_dict, self.feature_names = engineer.split_features_target(
                target_cols=existing_targets
            )
        
        # 保存特征数据
        self.X.to_csv(f"{self.output_dir}/features.csv", index=False)
        
        # 保存特征名称
        pd.Series(self.feature_names).to_csv(f"{self.output_dir}/feature_names.csv", 
                                             index=False, header=['feature'])
        
        return self.X, self.y_dict
    
    def train_models(self, target_name='Q94', task_type='classification'):
        """步骤4: 模型训练"""
        print("\n" + "="*70)
        print(f"步骤 4/6: 模型训练 (目标变量: {target_name})")
        print("="*70)
        
        if target_name not in self.y_dict:
            print(f"错误: 目标变量 {target_name} 不存在")
            print(f"可用的目标变量: {list(self.y_dict.keys())}")
            return None
        
        y = self.y_dict[target_name]
        
        # 删除目标变量中的缺失值
        valid_indices = ~y.isnull()
        X_clean = self.X[valid_indices]
        y_clean = y[valid_indices]
        
        print(f"\n清理后样本数: {len(y_clean)}")
        print(f"目标变量分布:\n{y_clean.value_counts().sort_index()}")
        
        # 创建训练器
        trainer = ModelTrainer(X_clean, y_clean, task_type=task_type)
        
        # 训练多个模型
        print("\n训练随机森林...")
        trainer.train_random_forest()
        
        print("\n训练XGBoost...")
        trainer.train_xgboost()
        
        print("\n训练LightGBM...")
        trainer.train_lightgbm()
        
        # 保存训练器和结果
        self.models[target_name] = trainer.models
        self.results[target_name] = trainer.results
        
        # 获取最佳模型
        best_model, best_model_name = trainer.get_best_model()
        
        # 保存最佳模型
        model_path = f"{self.output_dir}/best_model_{target_name}.pkl"
        trainer.save_model(best_model_name, model_path)
        
        # 保存结果摘要
        summary = trainer.get_results_summary()
        summary.to_csv(f"{self.output_dir}/model_results_{target_name}.csv")
        
        print("\n" + "="*50)
        print("模型性能摘要:")
        print("="*50)
        print(summary)
        
        return trainer
    
    def analyze_features(self, target_name='Q94'):
        """步骤5: 特征分析"""
        print("\n" + "="*70)
        print(f"步骤 5/6: 特征分析 (目标变量: {target_name})")
        print("="*70)
        
        if target_name not in self.y_dict:
            print(f"错误: 目标变量 {target_name} 不存在")
            return None
        
        y = self.y_dict[target_name]
        
        # 删除缺失值
        valid_indices = ~y.isnull()
        X_clean = self.X[valid_indices]
        y_clean = y[valid_indices]
        
        # 获取最佳模型
        if target_name in self.models and 'random_forest' in self.models[target_name]:
            best_model = self.models[target_name]['random_forest']
        else:
            best_model = None
        
        # 执行特征分析
        output_dir = f"{self.output_dir}/feature_analysis_{target_name}"
        analyzer = analyze_features(X_clean, y_clean, model=best_model, 
                                   output_dir=output_dir)
        
        return analyzer
    
    def visualize_results(self, target_name='Q94', task_type='classification'):
        """步骤6: 结果可视化"""
        print("\n" + "="*70)
        print(f"步骤 6/6: 结果可视化 (目标变量: {target_name})")
        print("="*70)
        
        if target_name not in self.results:
            print(f"错误: 没有找到 {target_name} 的训练结果")
            return None
        
        # 获取最佳模型的结果
        best_result = None
        best_metric = 0
        
        for model_name, result in self.results[target_name].items():
            if task_type == 'classification':
                metric = result['metrics']['accuracy']
            else:
                metric = result['metrics']['r2']
            
            if metric > best_metric:
                best_metric = metric
                best_result = result
        
        if best_result is None:
            print("没有可用的结果进行可视化")
            return None
        
        # 准备数据
        y_test = best_result['model'].y_test if hasattr(best_result['model'], 'y_test') else None
        y_pred = best_result['y_pred']
        
        # 获取预测概率（如果是分类任务）
        y_pred_proba = None
        if task_type == 'classification' and hasattr(best_result['model'], 'predict_proba'):
            # 需要重新预测概率
            pass
        
        # 可视化
        output_dir = f"{self.output_dir}/visualizations_{target_name}"
        
        # 这里需要实际的y_test，暂时跳过
        print("可视化部分需要访问测试集数据，已保存模型和结果")
        
        return None
    
    def run_full_pipeline(self, target_names=['Q94', 'Q95', 'Q96'], 
                         task_type='classification', remove_outliers=False):
        """运行完整流程"""
        print("\n" + "#"*70)
        print("#" + " "*68 + "#")
        print("#" + " "*20 + "平台消费行为分析系统" + " "*20 + "#")
        print("#" + " "*68 + "#")
        print("#"*70)
        
        try:
            # 1. 加载数据
            self.load_data()
            
            # 2. 预处理
            self.preprocess_data(remove_outliers=remove_outliers)
            
            # 3. 特征工程
            self.engineer_features(create_derived=True)
            
            # 4. 对每个目标变量训练模型
            for target_name in target_names:
                if target_name in self.y_dict:
                    print(f"\n处理目标变量: {target_name}")
                    
                    # 训练模型
                    trainer = self.train_models(target_name=target_name, 
                                               task_type=task_type)
                    
                    # 特征分析
                    if trainer:
                        self.analyze_features(target_name=target_name)
            
            print("\n" + "#"*70)
            print("#" + " "*68 + "#")
            print("#" + " "*25 + "分析完成！" + " "*25 + "#")
            print("#" + " "*68 + "#")
            print("#"*70)
            
            print(f"\n所有结果已保存到: {self.output_dir}")
            
            # 生成分析报告
            self.generate_report()
            
        except Exception as e:
            print(f"\n错误: {e}")
            import traceback
            traceback.print_exc()
    
    def generate_report(self):
        """生成分析报告"""
        report_path = f"{self.output_dir}/analysis_report.txt"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write(" "*20 + "平台消费行为分析报告\n")
            f.write("="*70 + "\n\n")
            
            f.write("1. 数据概况\n")
            f.write("-"*70 + "\n")
            if self.df_raw is not None:
                f.write(f"原始样本数: {len(self.df_raw)}\n")
            if self.df_processed is not None:
                f.write(f"处理后样本数: {len(self.df_processed)}\n")
            if self.X is not None:
                f.write(f"特征数量: {self.X.shape[1]}\n")
            f.write("\n")
            
            f.write("2. 模型性能\n")
            f.write("-"*70 + "\n")
            for target_name in self.results.keys():
                f.write(f"\n目标变量: {target_name}\n")
                
                for model_name, result in self.results[target_name].items():
                    metrics = result['metrics']
                    f.write(f"\n  模型: {model_name}\n")
                    
                    if 'accuracy' in metrics:
                        f.write(f"    准确率: {metrics['accuracy']:.4f}\n")
                    if 'mae' in metrics:
                        f.write(f"    MAE: {metrics['mae']:.4f}\n")
                        f.write(f"    RMSE: {metrics['rmse']:.4f}\n")
                        f.write(f"    R²: {metrics['r2']:.4f}\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("分析完成时间: " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
            f.write("="*70 + "\n")
        
        print(f"\n分析报告已生成: {report_path}")


def main():
    """主函数"""
    
    # 配置路径
    LABEL_PATH = "data/问卷数据_标签.xlsx"
    VALUE_PATH = "data/问卷数据_值.xlsx"
    OUTPUT_DIR = "outputs"
    
    # 创建流程实例
    pipeline = PlatformConsumptionPipeline(
        label_path=LABEL_PATH,
        value_path=VALUE_PATH,
        output_dir=OUTPUT_DIR
    )
    
    # 运行完整流程
    # 目标变量: Q94(品牌认知), Q95(购买意愿), Q96(推荐意愿)
    pipeline.run_full_pipeline(
        target_names=['Q94', 'Q95', 'Q96'],
        task_type='classification',
        remove_outliers=False
    )


if __name__ == "__main__":
    main()