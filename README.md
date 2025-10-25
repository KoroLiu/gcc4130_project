好的，我重新发送README.md文件内容：

```markdown
# 平台消费者行为分析系统

基于机器学习的网络购物平台消费者行为分析项目，用于预测消费者的品牌认知、购买意愿和推荐意愿。

## 项目结构

```
platform_consumption_analysis/
├── data/                                    # 数据目录
│   ├── 平台消费者行为问卷调查_标签.xlsx
│   └── 平台消费者行为问卷调查_数值.xlsx
├── src/                                     # 源代码
│   ├── __init__.py
│   ├── data_loader.py                      # 数据加载
│   ├── preprocessor.py                     # 数据预处理
│   ├── feature_engineer.py                 # 特征工程
│   ├── model_trainer.py                    # 模型训练
│   ├── feature_analyzer.py                 # 特征分析
│   └── visualizer.py                       # 可视化
├── notebooks/                               # Jupyter notebooks
│   └── exploratory_analysis.ipynb          # 探索性分析
├── outputs/                                 # 输出结果
│   ├── processed_data.csv                  # 预处理数据
│   ├── features.csv                        # 特征数据
│   ├── model_results_*.csv                 # 模型结果
│   ├── best_model_*.pkl                    # 最佳模型
│   ├── feature_analysis_*/                 # 特征分析结果
│   ├── visualizations_*/                   # 可视化结果
│   └── analysis_report.txt                 # 分析报告
├── main.py                                  # 主程序
├── requirements.txt                         # 依赖包
├── environment.yml                          # Conda环境配置
└── README.md                                # 项目说明
```

## 安装

### 方式1: 使用Conda（推荐）

1. 克隆或创建项目目录
```bash
mkdir platform_consumption_analysis
cd platform_consumption_analysis
```

2. 创建Conda环境
```bash
conda env create -f environment.yml
```

3. 激活环境
```bash
conda activate gecc4130
```

### 方式2: 使用pip + venv

1. 创建虚拟环境
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 准备数据

将数据文件放入 `data/` 目录：
- `问卷数据_标签.xlsx`
- `问卷数据_数值.xlsx`

### 2. 运行完整分析流程

```bash
python main.py
```

这将自动执行：
- ✅ 数据加载与验证
- ✅ 数据清洗与预处理
- ✅ 特征工程
- ✅ 模型训练（Random Forest, XGBoost, LightGBM）
- ✅ 特征重要性分析
- ✅ 生成分析报告

### 3. 查看结果

所有结果将保存在 `outputs/` 目录：
- `analysis_report.txt` - 完整分析报告
- `model_results_*.csv` - 模型性能对比
- `best_model_*.pkl` - 最佳模型文件
- `feature_analysis_*/` - 特征分析图表

## 使用指南

### Jupyter Notebook 探索性分析

```bash
# 启动Jupyter
jupyter notebook

# 打开
notebooks/exploratory_analysis.ipynb
```

### 自定义分析

```python
from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer

# 1. 加载数据
loader = DataLoader('data/平台消费者行为问卷调查_标签.xlsx', 
                    'data/平台消费者行为问卷调查_数值.xlsx')
df = loader.load_data(use_labels=False)

# 2. 预处理
preprocessor = DataPreprocessor(df)
preprocessor.filter_completed() \
            .handle_missing_values(strategy='median')
df_clean = preprocessor.get_processed_data()

# 3. 特征工程
engineer = FeatureEngineer(df_clean)
engineer.handle_multi_select_questions() \
        .create_derived_features() \
        .encode_categorical_features()

X, y_dict, feature_names = engineer.split_features_target(
    target_cols=['Q94', 'Q95', 'Q96']
)

# 4. 训练模型
trainer = ModelTrainer(X, y_dict['Q94'], task_type='classification')
trainer.train_random_forest()
trainer.train_xgboost()
trainer.train_lightgbm()

# 5. 获取最佳模型
best_model, best_name = trainer.get_best_model()
print(trainer.get_results_summary())
```

## 主要功能

### 1. 数据预处理
- ✅ 自动过滤未完成问卷
- ✅ 智能处理缺失值（中位数/众数/KNN填充）
- ✅ 问卷跳转逻辑处理
- ✅ 异常值检测（IQR/Z-score）
- ✅ 文本列自动识别

### 2. 特征工程
- ✅ 多选题自动拆分（如Q6, Q8等）
- ✅ 衍生特征创建：
  - 用户活跃度 (Q5 + Q7)
  - 消费能力 (Q3 + Q9)
  - 平台消费强度 (Q7 × Q9)
  - 广告敏感度 (Q15-Q18)
  - 内容影响力 (Q40-Q49)
- ✅ 类别特征编码（Label Encoding）

### 3. 机器学习模型
- 🌲 **Random Forest** - 基准模型
- 🚀 **XGBoost** - 高性能梯度提升
- 💡 **LightGBM** - 轻量级快速训练
- ⚙️ 自动超参数调优
- 📊 5折交叉验证

### 4. 特征分析
- 📈 特征重要性排序
- 🔗 相关性分析
- 🎯 SHAP值解释（可选）
- 📉 特征分布可视化

### 5. 模型评估指标

**分类任务：**
- Accuracy (准确率)
- Precision (精确率)
- Recall (召回率)
- F1-Score
- ROC-AUC

**回归任务：**
- MAE (平均绝对误差)
- RMSE (均方根误差)
- R² (决定系数)

## 分析目标

项目预测三个核心消费行为指标：

| 变量 | 含义 | 类型 |
|------|------|------|
| Q94 | 品牌认知度 | 分类/回归 |
| Q95 | 购买意愿 | 分类/回归 |
| Q96 | 推荐意愿 | 分类/回归 |

## 输出文件说明

```
outputs/
├── processed_data.csv              # 预处理后的完整数据
├── features.csv                    # 特征矩阵
├── feature_names.csv               # 特征名称列表
├── column_mapping.csv              # 列名映射表
├── model_results_Q94.csv           # Q94模型结果
├── model_results_Q95.csv           # Q95模型结果
├── model_results_Q96.csv           # Q96模型结果
├── best_model_Q94.pkl              # Q94最佳模型
├── best_model_Q95.pkl              # Q95最佳模型
├── best_model_Q96.pkl              # Q96最佳模型
├── analysis_report.txt             # 完整分析报告
├── feature_analysis_Q94/           # Q94特征分析
│   ├── feature_importance.png
│   ├── correlation_matrix.png
│   └── shap_summary.png
└── visualizations_Q94/             # Q94可视化结果
    ├── confusion_matrix.png
    └── roc_curve.png
```

## 依赖项

### 核心依赖
```
pandas >= 2.0.3
numpy >= 1.24.3
scikit-learn >= 1.3.0
```

### 机器学习
```
xgboost >= 1.7.6
lightgbm >= 4.0.0
```

### 可视化与分析
```
matplotlib >= 3.7.2
seaborn >= 0.12.2
shap >= 0.42.1
```

### 数据处理
```
openpyxl >= 3.1.2
scipy >= 1.11.1
```

## 常见问题

### 1. 内存不足
```python
# 在main.py中减少SHAP采样
analyzer = analyze_features(X, y, model, 
                           output_dir=output_dir,
                           shap_sample_size=100)  # 默认500
```

### 2. 训练速度慢
```python
# 减少交叉验证折数
trainer = ModelTrainer(X, y, task_type='classification', cv=3)  # 默认5
```

### 3. GPU加速（可选）
```bash
# 安装GPU版本
pip install xgboost-gpu
pip install lightgbm --install-option=--gpu
```

## 性能优化建议

1. **大数据集** - 使用采样进行SHAP分析
2. **快速原型** - 只训练Random Forest
3. **生产环境** - 使用LightGBM（速度快）
4. **高精度需求** - 使用XGBoost + 网格搜索

## 项目扩展

### 添加新模型
```python
# 在src/model_trainer.py中添加
def train_catboost(self):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(verbose=False)
    # ... 训练代码
```

### 自定义特征
```python
# 在src/feature_engineer.py中添加
def create_custom_features(self):
    # 添加你的特征工程代码
    pass
```

## 贡献指南

欢迎提交Issue和Pull Request！

### 代码风格
- 遵循 PEP 8
- 添加docstring
- 类型提示（Type Hints）

### 提交信息格式
```
feat: 添加新功能
fix: 修复bug
docs: 更新文档
style: 代码格式调整
refactor: 重构代码
```

## 版本历史

- **v1.0.0** (2024-01) - 初始版本
  - 基础数据处理流程
  - 三种机器学习模型
  - 特征分析功能

## 许可证

MIT License

## 联系方式

如有问题或建议，请联系项目维护者。

## 致谢

感谢所有贡献者和开源社区的支持！

---

**开始你的分析之旅：**
```bash
conda activate gecc4130
python main.py
```
```

这个README包含了：
- 📁 清晰的项目结构
- 🚀 详细的安装步骤
- 📖 使用指南和示例
- 🔧 主要功能说明
- 📊 输出文件说明
- ❓ 常见问题解答
- ⚡ 性能优化建议

需要我调整或补充任何内容吗？