# Cancer Risk Predictor

面向医疗体检数据的不平衡分类预测系统，通过SMOTE采样提升高危人群召回率至82%，并提供Flask Web交互接口。

## 项目背景
在体检场景中，高危患者仅占样本约10%，直接建模会导致模型偏向健康人。本工具通过SMOTE过采样提升对少数类的识别能力，并封装为易用的Web接口。

## 项目架构
- **数据层**：原始CSV → Pandas清洗 → 训练集/测试集切分
- **建模层**：Scikit-learn（逻辑回归、随机森林），SMOTE平衡
- **服务层**：Flask API（/predict 接口）
- **前端层**：简易HTML页面（支持单条/批量上传）

## 核心结果
- 召回率（Recall）提升至 **82%**
- 单次预测响应时间 < 200ms

## 如何运行
```bash
git clone https://github.com/Book77953/cancer-risk-predictor.git
cd cancer-risk-predictor
pip install -r requirements.txt
python app.py
```

## 文件目录
```
├── data/               # 原始数据（样例）
├── notebooks/          # EDA分析
├── model/              # 训练脚本 + pkl模型
├── app/                # Flask主程序
├── static/             # 前端资源
├── templates/          # HTML模板
├── requirements.txt
└── README.md
