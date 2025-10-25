import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import shap
from pathlib import Path

# 中文字体配置
import matplotlib
import platform

def setup_chinese_font():
    """配置matplotlib中文显示"""
    system = platform.system()
    
    if system == 'Linux':
        fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei', 'Noto Sans CJK SC', 'DejaVu Sans']
    elif system == 'Darwin':
        fonts = ['PingFang SC', 'Heiti SC', 'STHeiti']
    else:
        fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi']
    
    for font in fonts:
        try:
            matplotlib.rcParams['font.sans-serif'] = [font]
            matplotlib.rcParams['axes.unicode_minus'] = False
            print(f"✓ 中文字体设置为: {font}")
            return True
        except:
            continue
    
    print("⚠ 警告: 未找到中文字体，可能显示为方框")
    matplotlib.rcParams['axes.unicode_minus'] = False
    return False

# 设置字体
setup_chinese_font()



class FeatureAnalyzer:
    """特征分析类"""
    
    def __init__(self, X, y, feature_names=None, task_type='classification'):
        """
        初始化特征分析器
        
        Args:
            X: 特征数据
            y: 目标变量
            feature_names: 特征名称列表
            task_type: 任务类型
        """
        self.X = X
        self.y = y
        self.feature_names = feature_names if feature_names else list(X.columns)
        self.task_type = task_type
        
        # 确保X是DataFrame
        if not isinstance(X, pd.DataFrame):
            self.X = pd.DataFrame(X, columns=self.feature_names)
        
    def calculate_feature_importance(self, method='random_forest', model=None):
        """
        计算特征重要性
        
        Args:
            method: 方法 ('random_forest', 'permutation', 'model')
            model: 已训练的模型（当method='model'时使用）
            
        Returns:
            DataFrame: 特征重要性排序
        """
        if method == 'random_forest' or model is None:
            # 使用随机森林计算特征重要性
            if self.task_type == 'classification':
                rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            else:
                rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            
            rf.fit(self.X, self.y)
            importances = rf.feature_importances_
        
        elif method == 'model':
            # 使用提供的模型
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            else:
                raise ValueError("模型不支持feature_importances_属性")
        
        # 创建DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def plot_feature_importance(self, importance_df=None, top_n=20, figsize=(12, 8), save_path=None):
        """
        绘制特征重要性图
        
        Args:
            importance_df: 特征重要性DataFrame（如果为None则自动计算）
            top_n: 显示前N个特征
            figsize: 图形大小
            save_path: 保存路径
        """
        if importance_df is None:
            importance_df = self.calculate_feature_importance()
        
        # 取前N个
        plot_df = importance_df.head(top_n)
        
        # 绘图
        plt.figure(figsize=figsize)
        sns.barplot(data=plot_df, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} 特征重要性', fontsize=16, fontweight='bold')
        plt.xlabel('重要性分数', fontsize=12)
        plt.ylabel('特征', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征重要性图已保存: {save_path}")
        
        plt.show()
        
        return plot_df
    
    def calculate_correlation_matrix(self):
        """
        计算特征相关性矩阵
        
        Returns:
            DataFrame: 相关性矩阵
        """
        corr_matrix = self.X.corr()
        return corr_matrix
    
    def plot_correlation_matrix(self, figsize=(14, 12), save_path=None, annot=False):
        """
        绘制相关性矩阵热力图
        
        Args:
            figsize: 图形大小
            save_path: 保存路径
            annot: 是否显示数值
        """
        corr_matrix = self.calculate_correlation_matrix()
        
        plt.figure(figsize=figsize)
        
        # 使用mask隐藏上三角
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=annot,
            fmt='.2f' if annot else None,
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8}
        )
        
        plt.title('特征相关性矩阵', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"相关性矩阵图已保存: {save_path}")
        
        plt.show()
    
    def find_highly_correlated_features(self, threshold=0.8):
        """
        找出高度相关的特征对
        
        Args:
            threshold: 相关系数阈值
            
        Returns:
            DataFrame: 高度相关的特征对
        """
        corr_matrix = self.calculate_correlation_matrix()
        
        # 找出高度相关的特征对
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > threshold:
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j]
                    })
        
            # ===== 添加检查 =====
        if len(high_corr_pairs) == 0:
            print(f"  未发现相关性 > {threshold} 的特征对")
            # 返回空 DataFrame，但包含正确的列名
            high_corr_df = pd.DataFrame(columns=['feature_1', 'feature_2', 'correlation'])
        else:
            high_corr_df = pd.DataFrame(high_corr_pairs).sort_values('correlation', 
                                                                    ascending=False)
            print(f"  发现 {len(high_corr_df)} 对高相关特征")
        # ===== 修改结束 =====
        
        return high_corr_df
    
    def shap_analysis(self, model, sample_size=100, plot_type='summary', save_path=None):
        """
        SHAP值分析
        
        Args:
            model: 训练好的模型
            sample_size: 用于SHAP分析的样本数
            plot_type: 图形类型 ('summary', 'bar', 'waterfall')
            save_path: 保存路径
        """
        print(f"\n开始SHAP分析（样本数={sample_size}）...")
        
        # 采样数据（SHAP计算耗时）
        if len(self.X) > sample_size:
            indices = np.random.choice(len(self.X), sample_size, replace=False)
            X_sample = self.X.iloc[indices]
        else:
            X_sample = self.X
        
        # 创建SHAP解释器
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
            
            # 对于多分类问题，取第一个类别
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # 绘图
            plt.figure(figsize=(12, 8))
            
            if plot_type == 'summary':
                shap.summary_plot(shap_values, X_sample, show=False)
            elif plot_type == 'bar':
                shap.summary_plot(shap_values, X_sample, plot_type='bar', show=False)
            elif plot_type == 'waterfall':
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values[0],
                        base_values=explainer.expected_value,
                        data=X_sample.iloc[0],
                        feature_names=self.feature_names
                    ),
                    show=False
                )
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"SHAP图已保存: {save_path}")
            
            plt.show()
            
            return shap_values, explainer
            
        except Exception as e:
            print(f"SHAP分析失败: {e}")
            print("提示：某些模型可能不支持TreeExplainer，可以尝试使用shap.Explainer")
            return None, None
    
    def analyze_feature_distribution(self, features=None, target_comparison=True, 
                                     figsize=(15, 10), save_path=None):
        """
        分析特征分布
        
        Args:
            features: 要分析的特征列表（None表示所有特征）
            target_comparison: 是否按目标变量分组比较
            figsize: 图形大小
            save_path: 保存路径
        """
        if features is None:
            # 选择前12个特征
            features = self.feature_names[:12]
        
        n_features = len(features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()
        
        for idx, feature in enumerate(features):
            ax = axes[idx]
            
            if target_comparison and self.task_type == 'classification':
                # 按目标变量分组绘制
                for label in np.unique(self.y):
                    data = self.X.loc[self.y == label, feature]
                    ax.hist(data, alpha=0.5, label=f'y={label}', bins=20)
                ax.legend()
            else:
                # 单独绘制
                ax.hist(self.X[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            
            ax.set_title(feature, fontsize=10)
            ax.set_xlabel('值')
            ax.set_ylabel('频数')
        
        # 隐藏多余的子图
        for idx in range(n_features, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle('特征分布分析', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"特征分布图已保存: {save_path}")
        
        plt.show()
    
    def get_feature_statistics(self):
        """
        获取特征统计信息
        
        Returns:
            DataFrame: 特征统计表
        """
        stats = self.X.describe().T
        stats['missing'] = self.X.isnull().sum()
        stats['missing_pct'] = (self.X.isnull().sum() / len(self.X)) * 100
        stats['unique'] = self.X.nunique()
        
        return stats


def analyze_features(X, y, model=None, output_dir='outputs/feature_analysis'):
    """
    便捷函数：执行完整的特征分析
    
    Args:
        X: 特征数据
        y: 目标变量
        model: 训练好的模型
        output_dir: 输出目录
        
    Returns:
        analyzer: 特征分析器对象
    """
    analyzer = FeatureAnalyzer(X, y)
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 1. 特征重要性
    print("\n" + "="*50)
    print("1. 特征重要性分析")
    print("="*50)
    importance_df = analyzer.plot_feature_importance(
        save_path=f"{output_dir}/feature_importance.png"
    )
    importance_df.to_csv(f"{output_dir}/feature_importance.csv", index=False)
    
    # 2. 相关性分析
    print("\n" + "="*50)
    print("2. 特征相关性分析")
    print("="*50)
    analyzer.plot_correlation_matrix(
        save_path=f"{output_dir}/correlation_matrix.png"
    )
    high_corr = analyzer.find_highly_correlated_features(threshold=0.8)
    if len(high_corr) > 0:
        high_corr.to_csv(f"{output_dir}/high_correlation_pairs.csv", index=False)
    
    # 3. 特征分布
    print("\n" + "="*50)
    print("3. 特征分布分析")
    print("="*50)
    analyzer.analyze_feature_distribution(
        save_path=f"{output_dir}/feature_distributions.png"
    )
    
    # 4. 特征统计
    stats = analyzer.get_feature_statistics()
    stats.to_csv(f"{output_dir}/feature_statistics.csv")
    
    # 5. SHAP分析（如果提供了模型）
    if model is not None:
        print("\n" + "="*50)
        print("4. SHAP值分析")
        print("="*50)
        analyzer.shap_analysis(
            model, 
            sample_size=100,
            plot_type='summary',
            save_path=f"{output_dir}/shap_summary.png"
        )
    
    print(f"\n所有分析结果已保存到: {output_dir}")
    
    return analyzer