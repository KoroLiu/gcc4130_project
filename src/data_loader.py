import pandas as pd
import numpy as np
from pathlib import Path

class DataLoader:
    """数据加载类"""
    
    def __init__(self, label_path, value_path):
        """
        初始化数据加载器
        
        Args:
            label_path: 标签数据文件路径
            value_path: 数值数据文件路径
        """
        self.label_path = label_path
        self.value_path = value_path
        
    def load_data(self, use_labels=False):
        """
        加载数据
        
        Args:
            use_labels: 是否使用标签数据（默认使用数值数据）
            
        Returns:
            DataFrame: 加载的数据
        """
        file_path = self.label_path if use_labels else self.value_path
        
        try:
            df = pd.read_excel(file_path, sheet_name='Sheet0')
            print(f"成功加载数据: {file_path}")
            print(f"数据形状: {df.shape}")
            return df
        except Exception as e:
            print(f"加载数据失败: {e}")
            return None
    
    def get_column_mappings(self):
        """
        获取列名和问题的映射关系
        
        Returns:
            dict: 列名到问题描述的映射
        """
        label_df = pd.read_excel(self.label_path, sheet_name='Sheet0', nrows=1)
        
        # 第一行是中文描述
        column_mapping = dict(zip(label_df.columns, label_df.iloc[0]))
        
        return column_mapping
    
    def merge_label_value(self):
        """
        合并标签和数值数据（用于参考）
        
        Returns:
            tuple: (value_df, label_df, column_mapping)
        """
        value_df = self.load_data(use_labels=False)
        label_df = self.load_data(use_labels=True)
        column_mapping = self.get_column_mappings()
        
        return value_df, label_df, column_mapping


def load_questionnaire_data(label_path, value_path):
    """
    便捷函数：加载问卷数据
    
    Args:
        label_path: 标签文件路径
        value_path: 数值文件路径
        
    Returns:
        DataFrame: 数值数据
    """
    loader = DataLoader(label_path, value_path)
    return loader.load_data(use_labels=False)