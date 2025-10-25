import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，不显示图片

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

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



class Visualizer:
    """可视化类"""
    
    def __init__(self, output_dir='outputs/visualizations'):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 设置样式
        sns.set_style('whitegrid')
        sns.set_palette('husl')
    
    def plot_confusion_matrix(self, y_true, y_pred, labels=None, 
                             normalize=False, figsize=(8, 6), save_name=None):
        """
        绘制混淆矩阵
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            labels: 标签名称
            normalize: 是否归一化
            figsize: 图形大小
            save_name: 保存文件名
        """
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': '比例' if normalize else '数量'})
        
        plt.title('混淆矩阵', fontsize=14, fontweight='bold')
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存: {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba, n_classes=None, 
                      figsize=(10, 8), save_name=None):
        """
        绘制ROC曲线
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            n_classes: 类别数（多分类时需要）
            figsize: 图形大小
            save_name: 保存文件名
        """
        plt.figure(figsize=figsize)
        
        # 二分类
        if n_classes is None or n_classes == 2:
            if len(y_pred_proba.shape) > 1:
                y_pred_proba = y_pred_proba[:, 1]
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2,
                    label=f'ROC曲线 (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                    label='随机猜测')
            
        # 多分类
        else:
            y_true_bin = label_binarize(y_true, classes=range(n_classes))
            
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, lw=2, 
                        label=f'类别 {i} (AUC = {roc_auc:.2f})')
            
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                    label='随机猜测')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('假阳性率 (FPR)', fontsize=12)
        plt.ylabel('真阳性率 (TPR)', fontsize=12)
        plt.title('ROC曲线', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC曲线已保存: {save_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, 
                                    figsize=(10, 8), save_name=None):
        """
        绘制精确率-召回率曲线
        
        Args:
            y_true: 真实标签
            y_pred_proba: 预测概率
            figsize: 图形大小
            save_name: 保存文件名
        """
        if len(y_pred_proba.shape) > 1:
            y_pred_proba = y_pred_proba[:, 1]
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        plt.figure(figsize=figsize)
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('精确率 (Precision)', fontsize=12)
        plt.title('精确率-召回率曲线', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR曲线已保存: {save_path}")
        
        plt.show()
    
    def plot_model_comparison(self, results_df, metric='accuracy', 
                             figsize=(10, 6), save_name=None):
        """
        绘制模型对比图
        
        Args:
            results_df: 结果DataFrame（index为模型名，columns为指标）
            metric: 要对比的指标
            figsize: 图形大小
            save_name: 保存文件名
        """
        plt.figure(figsize=figsize)
        
        if metric in results_df.columns:
            data = results_df[metric].sort_values(ascending=True)
            
            colors = sns.color_palette('viridis', len(data))
            bars = plt.barh(range(len(data)), data.values, color=colors)
            
            plt.yticks(range(len(data)), data.index)
            plt.xlabel(metric.capitalize(), fontsize=12)
            plt.title(f'模型性能对比 - {metric}', fontsize=14, fontweight='bold')
            
            # 在条形上添加数值
            for i, (bar, value) in enumerate(zip(bars, data.values)):
                plt.text(value, i, f' {value:.4f}', 
                        va='center', fontsize=10)
            
            plt.grid(axis='x', alpha=0.3)
            plt.tight_layout()
            
            if save_name:
                save_path = f"{self.output_dir}/{save_name}"
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"模型对比图已保存: {save_path}")
            
            plt.show()
    
    def plot_learning_curve(self, train_scores, val_scores, train_sizes=None,
                           figsize=(10, 6), save_name=None):
        """
        绘制学习曲线
        
        Args:
            train_scores: 训练集分数
            val_scores: 验证集分数
            train_sizes: 训练集大小
            figsize: 图形大小
            save_name: 保存文件名
        """
        if train_sizes is None:
            train_sizes = range(1, len(train_scores) + 1)
        
        plt.figure(figsize=figsize)
        plt.plot(train_sizes, train_scores, 'o-', color='blue', 
                label='训练集分数', linewidth=2)
        plt.plot(train_sizes, val_scores, 'o-', color='red', 
                label='验证集分数', linewidth=2)
        
        plt.xlabel('训练样本数', fontsize=12)
        plt.ylabel('分数', fontsize=12)
        plt.title('学习曲线', fontsize=14, fontweight='bold')
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"学习曲线已保存: {save_path}")
        
        plt.show()
    
    def plot_residuals(self, y_true, y_pred, figsize=(12, 5), save_name=None):
        """
        绘制残差图（用于回归任务）
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            figsize: 图形大小
            save_name: 保存文件名
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # 残差散点图
        axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='k')
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('预测值', fontsize=12)
        axes[0].set_ylabel('残差', fontsize=12)
        axes[0].set_title('残差图', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # 残差分布直方图
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('残差', fontsize=12)
        axes[1].set_ylabel('频数', fontsize=12)
        axes[1].set_title('残差分布', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"残差图已保存: {save_path}")
        
        plt.show()
    
    def plot_prediction_vs_actual(self, y_true, y_pred, 
                                  figsize=(8, 8), save_name=None):
        """
        绘制预测值vs实际值散点图（用于回归任务）
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            figsize: 图形大小
            save_name: 保存文件名
        """
        plt.figure(figsize=figsize)
        
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k')
        
        # 绘制理想线（y=x）
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='理想预测线')
        
        plt.xlabel('实际值', fontsize=12)
        plt.ylabel('预测值', fontsize=12)
        plt.title('预测值 vs 实际值', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"预测对比图已保存: {save_path}")
        
        plt.show()
    
    def create_interactive_scatter(self, df, x_col, y_col, color_col=None,
                                  title='交互式散点图', save_name=None):
        """
        创建交互式散点图（使用Plotly）
        
        Args:
            df: 数据DataFrame
            x_col: x轴列名
            y_col: y轴列名
            color_col: 颜色分组列名
            title: 图表标题
            save_name: 保存文件名（HTML格式）
        """
        fig = px.scatter(df, x=x_col, y=y_col, color=color_col,
                        title=title, 
                        labels={x_col: x_col, y_col: y_col},
                        hover_data=df.columns)
        
        fig.update_layout(
            font=dict(size=12),
            title_font=dict(size=16, family='Arial Black'),
            showlegend=True
        )
        
        if save_name:
            save_path = f"{self.output_dir}/{save_name}"
            fig.write_html(save_path)
            print(f"交互式图表已保存: {save_path}")
        
        fig.show()
        
        return fig


def visualize_results(y_true, y_pred, y_pred_proba=None, task_type='classification',
                     output_dir='outputs/visualizations'):
    """
    便捷函数：可视化模型结果
    
    Args:
        y_true: 真实标签/值
        y_pred: 预测标签/值
        y_pred_proba: 预测概率（分类任务）
        task_type: 任务类型
        output_dir: 输出目录
    """
    viz = Visualizer(output_dir)
    
    if task_type == 'classification':
        # 混淆矩阵
        viz.plot_confusion_matrix(y_true, y_pred, 
                                 save_name='confusion_matrix.png')
        
        # ROC曲线（如果有概率）
        if y_pred_proba is not None:
            viz.plot_roc_curve(y_true, y_pred_proba, 
                             save_name='roc_curve.png')
            viz.plot_precision_recall_curve(y_true, y_pred_proba,
                                           save_name='pr_curve.png')
    
    else:  # regression
        # 残差图
        viz.plot_residuals(y_true, y_pred, 
                         save_name='residuals.png')
        
        # 预测vs实际
        viz.plot_prediction_vs_actual(y_true, y_pred,
                                     save_name='prediction_vs_actual.png')
    
    print(f"\n可视化结果已保存到: {output_dir}")