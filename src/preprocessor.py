import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

class DataPreprocessor:
    """数据预处理类"""
    
    def __init__(self, df):
        """
        初始化预处理器
        
        Args:
            df: 原始数据DataFrame
        """
        self.df = df.copy()
        self.original_shape = df.shape
        
    def filter_completed(self):
        """筛选已完成的问卷"""
        if 'Finished' in self.df.columns:
            self.df = self.df[self.df['Finished'] == 1].copy()
            print(f"筛选已完成问卷: {self.original_shape[0]} -> {self.df.shape[0]}")
        return self
    
    def remove_metadata_columns(self):
        """删除元数据列"""
        metadata_cols = [
            'Index', 'StartDate', 'EndDate', 'Progress', 
            'Duration (in seconds)', 'Finished', 'RecordedDate', 'ResponseId'
        ]
        
        cols_to_drop = [col for col in metadata_cols if col in self.df.columns]
        self.df = self.df.drop(columns=cols_to_drop)
        print(f"删除元数据列: {len(cols_to_drop)}个")
        return self
    
    def handle_skip_logic(self):
        """
        处理跳转逻辑导致的缺失值
        Q4=2(否)的用户，后续问题应该为空，这是合理的缺失
        """
        # 找出Q4=2的用户
        if 'Q4' in self.df.columns:
            skip_users = self.df['Q4'] == 2
            
            # Q5-Q125这些问题对于skip_users来说缺失是正常的
            # 我们可以用特殊值标记或者在建模时处理
            skip_questions = [f'Q{i}' for i in range(5, 126)]
            skip_questions = [q for q in skip_questions if q in self.df.columns]
            
            # 用0填充这些合理缺失（表示未使用平台）
            for col in skip_questions:
                self.df.loc[skip_users, col] = self.df.loc[skip_users, col].fillna(0)
            
            print(f"处理跳转逻辑: {skip_users.sum()}个用户跳过了{len(skip_questions)}个问题")
        
        return self
    
    def handle_text_columns(self):
        """
        处理包含文本的列（如"其他"选项的自填内容）
        暂时删除这些列
        """
        text_cols = [col for col in self.df.columns if '_TEXT' in col]
        if text_cols:
            self.df = self.df.drop(columns=text_cols)
            print(f"删除文本列: {len(text_cols)}个")
        return self
    
    def handle_missing_values(self, strategy='median'):
        """
        处理缺失值
        
        Args:
            strategy: 填充策略 ('median', 'mean', 'mode', 'drop')
        """
        missing_before = self.df.isnull().sum().sum()
        
        if strategy == 'drop':
            # 删除包含缺失值的行
            self.df = self.df.dropna()
        elif strategy == 'median':
            # 数值列用中位数填充
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                self.df[col].fillna(self.df[col].median(), inplace=True)
        elif strategy == 'mean':
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                self.df[col].fillna(self.df[col].mean(), inplace=True)
        elif strategy == 'mode':
            for col in self.df.columns:
                if self.df[col].isnull().any():
                    mode_val = self.df[col].mode()[0] if not self.df[col].mode().empty else 0
                    self.df[col].fillna(mode_val, inplace=True)
        
        missing_after = self.df.isnull().sum().sum()
        print(f"处理缺失值({strategy}): {missing_before} -> {missing_after}")
        return self
    
    def remove_outliers(self, columns=None, method='iqr', threshold=3):
        """
        移除异常值
        
        Args:
            columns: 要检查的列（None表示所有数值列）
            method: 方法 ('iqr' 或 'zscore')
            threshold: IQR倍数或Z-score阈值
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns
        
        original_len = len(self.df)
        
        if method == 'iqr':
            for col in columns:
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
        
        elif method == 'zscore':
            from scipy import stats
            for col in columns:
                z_scores = np.abs(stats.zscore(self.df[col].dropna()))
                self.df = self.df[(z_scores < threshold) | self.df[col].isnull()]
        
        print(f"移除异常值({method}): {original_len} -> {len(self.df)}")
        return self
    
    def get_processed_data(self):
        """获取处理后的数据"""
        return self.df
    
    def get_basic_stats(self):
        """获取基本统计信息"""
        stats = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.value_counts().to_dict(),
            'missing': self.df.isnull().sum().sum(),
            'numeric_cols': len(self.df.select_dtypes(include=[np.number]).columns)
        }
        return stats


def preprocess_data(df, remove_outliers=False):
    """
    便捷函数：执行完整的预处理流程
    
    Args:
        df: 原始数据
        remove_outliers: 是否移除异常值
        
    Returns:
        DataFrame: 处理后的数据
    """
    preprocessor = DataPreprocessor(df)
    
    preprocessor.filter_completed() \
                .remove_metadata_columns() \
                .handle_text_columns() \
                .handle_skip_logic() \
                .handle_missing_values(strategy='median')
    
    if remove_outliers:
        preprocessor.remove_outliers(method='iqr', threshold=3)
    
    return preprocessor.get_processed_data()