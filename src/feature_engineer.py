import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

class FeatureEngineer:
    """特征工程类"""
    
    def __init__(self, df):
        """
        初始化特征工程器
        
        Args:
            df: 预处理后的数据
        """
        self.df = df.copy()
        self.feature_names = []
        
    def handle_multi_select_questions(self):
        """
        处理多选题
        将逗号分隔的字符串转换为多个二元特征
        """
        multi_select_cols = []
        
        # 识别多选题（包含逗号的列）
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                # 检查是否包含逗号
                if self.df[col].astype(str).str.contains(',').any():
                    multi_select_cols.append(col)
        
        if not multi_select_cols:
            return self
        
        print(f"处理多选题: {len(multi_select_cols)}个")
        
        for col in multi_select_cols:
            # 获取所有可能的选项
            all_options = set()
            for val in self.df[col].dropna():
                if isinstance(val, str):
                    options = [opt.strip() for opt in str(val).split(',')]
                    all_options.update(options)
            
            # 为每个选项创建二元特征
            for option in all_options:
                new_col_name = f"{col}_{option}"
                self.df[new_col_name] = self.df[col].astype(str).str.contains(option, regex=False).astype(int)
                self.feature_names.append(new_col_name)
            
            # 删除原始列
            self.df = self.df.drop(columns=[col])
        
        return self
    
    def create_derived_features(self):
        """创建衍生特征"""
        
        # 1. 用户活跃度特征
        if 'Q5' in self.df.columns:  # 使用时长
            self.df['user_activity_level'] = self.df['Q5']
            self.feature_names.append('user_activity_level')
        
        # 2. 消费能力特征
        if 'Q3' in self.df.columns:  # 生活费
            self.df['consumption_capacity'] = self.df['Q3']
            self.feature_names.append('consumption_capacity')
        
        # 3. 平台消费强度
        if all(col in self.df.columns for col in ['Q7', 'Q9']):
            self.df['platform_consumption_intensity'] = self.df['Q7'] * self.df['Q9']
            self.feature_names.append('platform_consumption_intensity')
        
        # 4. 广告敏感度（Q52-Q125中广告判断问题的平均值）
        ad_perception_cols = [f'Q{i}' for i in range(52, 126, 2) if f'Q{i}' in self.df.columns]
        if ad_perception_cols:
            self.df['ad_sensitivity'] = self.df[ad_perception_cols].mean(axis=1)
            self.feature_names.append('ad_sensitivity')
        
        # 5. 内容影响力（Q52-Q125中内容影响问题的平均值）
        content_influence_cols = [f'Q{i}' for i in range(53, 126, 2) if f'Q{i}' in self.df.columns]
        if content_influence_cols:
            self.df['content_influence'] = self.df[content_influence_cols].mean(axis=1)
            self.feature_names.append('content_influence')
        
        # 6. 决策依赖度（基于Q10）
        if 'Q10' in self.df.columns:
            self.df['decision_dependency'] = self.df['Q10']
            self.feature_names.append('decision_dependency')
        
        print(f"创建衍生特征: {len(self.feature_names)}个")
        return self
    
    def encode_categorical_features(self):
        """编码分类特征"""
        
        # 识别分类特征（非数值型或取值较少的数值型）
        categorical_cols = []
        
        for col in self.df.columns:
            if col.startswith('Q'):
                unique_count = self.df[col].nunique()
                # 如果唯一值少于10个，视为分类变量
                if unique_count < 10 and unique_count > 0:
                    categorical_cols.append(col)
        
        # 对于Q1(年级), Q2(性别), Q11(平台选择)等，保持原样或进行序数编码
        # 这些已经是数值编码，保持不变
        
        print(f"识别分类特征: {len(categorical_cols)}个")
        return self
    
    def split_features_target(self, target_cols):
        """
        分离特征和目标变量
        
        Args:
            target_cols: 目标变量列名列表
        
        Returns:
            X: 特征矩阵
            y_dict: 目标变量字典
            feature_names: 特征名称列表
        """
        y_dict = {}
        
        for col in target_cols:
            if col in self.df.columns:
                y = self.df[col].copy()
                
                # 处理分类目标变量的类型
                # 如果是浮点数但实际值都是整数（如 1.0, 2.0, 3.0），转换为整数
                if y.dtype in ['float64', 'float32', 'object']:
                    non_null = y.dropna()
                    if len(non_null) > 0:
                        try:
                            # 尝试转换为数值
                            y_numeric = pd.to_numeric(y, errors='coerce')
                            # 检查是否都是整数值
                            if (y_numeric.dropna() == y_numeric.dropna().astype(int)).all():
                                y = y_numeric.astype('Int64')  # 使用支持 NA 的整数类型
                                print(f"✓ {col} 已转换为整数类型 (Int64)")
                        except:
                            pass
                
                y_dict[col] = y
        
        # 特征列是除了目标变量外的所有数值列
        feature_cols = [col for col in self.df.select_dtypes(include=[np.number]).columns 
                    if col not in target_cols]
        
        X = self.df[feature_cols].copy()
        feature_names = feature_cols
        
        print(f"\n特征和目标变量分离完成:")
        print(f"  特征数量: {len(feature_names)}")
        print(f"  目标变量数量: {len(y_dict)}")
        
        for name, y in y_dict.items():
            unique_vals = sorted(y.dropna().unique())
            print(f"\n  {name}:")
            print(f"    dtype: {y.dtype}")
            print(f"    唯一值数量: {len(unique_vals)}")
            print(f"    值范围: {unique_vals}")
            print(f"    缺失值: {y.isna().sum()}")
        
        return X, y_dict, feature_names
    
    def get_processed_data(self):
        """获取处理后的数据"""
        return self.df


def engineer_features(df, create_derived=True):
    """
    便捷函数：执行特征工程
    
    Args:
        df: 预处理后的数据
        create_derived: 是否创建衍生特征
        
    Returns:
        tuple: (X, y_dict, feature_names)
    """
    engineer = FeatureEngineer(df)
    
    engineer.handle_multi_select_questions()
    
    if create_derived:
        engineer.create_derived_features()
    
    engineer.encode_categorical_features()
    
    return engineer.split_features_target()