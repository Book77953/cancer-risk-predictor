from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os
import uuid
from datetime import datetime

app = Flask(__name__)


# 模拟一个机器学习模型
class CancerRiskModel:
    def __init__(self):
        # 在实际应用中，这里会加载训练好的模型
        # self.model = joblib.load('cancer_model.pkl')
        pass

    def predict(self, data):
        """模拟预测函数，实际应用中会使用真实模型"""
        # 基础风险值
        base_risk = 5.0

        # 年龄影响 (每10年增加8%风险)
        age_factor = (data['age'] // 10) * 8

        # BMI影响
        bmi = data['weight'] / ((data['height'] / 100) ** 2)
        if bmi < 18.5:
            bmi_factor = -2
        elif bmi < 25:
            bmi_factor = 0
        elif bmi < 30:
            bmi_factor = 8
        else:
            bmi_factor = 15

        # 吸烟影响
        if data['smoking'] == '是':
            smoking_factor = 25
        elif data['smoking'] == '戒烟':
            smoking_factor = 10
        else:
            smoking_factor = 0

        # 饮酒影响
        if data['alcohol'] == '是':
            alcohol_factor = 15
        elif data['alcohol'] == '戒酒':
            alcohol_factor = 7
        else:
            alcohol_factor = 0

        # 家族史影响
        if data['familyHistory'] == '是':
            family_factor = 20
        elif data['familyHistory'] == '不清楚':
            family_factor = 8
        else:
            family_factor = 0

        # 慢性病影响
        chronic_factor = 10 if data['chronicDisease'] else 0

        # 地区影响
        high_risk_regions = ['北京', '上海', '广州', '深圳']
        region_factor = 8 if data['region'] in high_risk_regions else 0

        # 性别影响
        gender_factor = 3 if data['gender'] == '男' else 0

        # 计算总风险
        total_risk = base_risk + age_factor + bmi_factor + smoking_factor + alcohol_factor + \
                     family_factor + chronic_factor + region_factor + gender_factor

        # 确保风险值在合理范围内
        total_risk = max(1, min(99, total_risk))

        # 生成无监督学习信息
        unsupervised_info = self.generate_unsupervised_info(data)

        return {
            'supervised_prediction': round(total_risk, 1),
            'unsupervised_info': unsupervised_info
        }

    def generate_unsupervised_info(self, data):
        """生成无监督学习信息"""
        age_group = "青年" if data['age'] < 40 else "中年" if data['age'] < 60 else "老年"
        bmi = data['weight'] / ((data['height'] / 100) ** 2)
        bmi_group = "偏瘦" if bmi < 18.5 else "正常" if bmi < 25 else "超重" if bmi < 30 else "肥胖"

        groups = []
        if data['smoking'] == '是':
            groups.append("吸烟群体")
        if data['familyHistory'] == '是':
            groups.append("家族病史群体")
        if bmi >= 25:
            groups.append("体重超标群体")

        group_info = "、".join(groups) if groups else "低风险群体"

        return f"根据您的信息，您属于{age_group}{data['gender']}性，{bmi_group}，{group_info}"


# 初始化模型
model = CancerRiskModel()

# 存储预测记录（实际应用中应使用数据库）
PREDICTION_RECORDS = []


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 获取表单数据
        data = request.json

        # 验证数据
        required_fields = ['age', 'gender', 'region', 'height', 'weight',
                           'smoking', 'alcohol', 'familyHistory']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400

        # 转换数据类型
        data['age'] = int(data['age'])
        data['height'] = float(data['height'])
        data['weight'] = float(data['weight'])

        # 获取慢性病史
        data['chronicDisease'] = data.get('chronicDisease', '')

        # 进行预测
        prediction = model.predict(data)

        # 创建记录
        record = {
            'id': str(uuid.uuid4()),
            'timestamp': datetime.now().isoformat(),
            'data': data,
            'prediction': prediction['supervised_prediction']
        }
        PREDICTION_RECORDS.append(record)

        # 返回预测结果
        return jsonify({
            'supervised_prediction': prediction['supervised_prediction'],
            'unsupervised_info': prediction['unsupervised_info']
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/records', methods=['GET'])
def get_records():
    # 格式化记录数据
    formatted_records = []
    for record in PREDICTION_RECORDS:
        # 确定风险等级
        risk = record['prediction']
        if risk < 20:
            risk_level = '低风险'
            badge_class = 'success'
        elif risk < 50:
            risk_level = '中等风险'
            badge_class = 'warning'
        else:
            risk_level = '高风险'
            badge_class = 'danger'

        # 格式化日期
        dt = datetime.fromisoformat(record['timestamp'])
        date_str = dt.strftime('%Y-%m-%d %H:%M')

        formatted_records.append({
            'id': record['id'],
            'date': date_str,
            'age': record['data']['age'],
            'gender': record['data']['gender'],
            'region': record['data']['region'],
            'risk': risk,
            'risk_level': risk_level,
            'badge_class': badge_class
        })

    return jsonify(formatted_records)


@app.route('/delete_record/<record_id>', methods=['DELETE'])
def delete_record(record_id):
    global PREDICTION_RECORDS
    initial_count = len(PREDICTION_RECORDS)
    PREDICTION_RECORDS = [r for r in PREDICTION_RECORDS if r['id'] != record_id]

    if len(PREDICTION_RECORDS) < initial_count:
        return jsonify({'success': True, 'message': '记录已删除'})
    else:
        return jsonify({'success': False, 'message': '未找到记录'}), 404


@app.route('/clear_records', methods=['DELETE'])
def clear_records():
    global PREDICTION_RECORDS
    PREDICTION_RECORDS = []
    return jsonify({'success': True, 'message': '所有记录已清除'})


if __name__ == '__main__':
    # 创建templates目录（如果不存在）
    os.makedirs('templates', exist_ok=True)

    # 保存HTML到模板文件
    with open('templates/index.html', 'w', encoding='utf-8') as f:
        f.write('''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>癌症风险预测系统</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    <style>
        .hero-section {
            background-color: #f8f9fa;
            padding: 4rem 0;
            margin-bottom: 3rem;
        }
        .feature-icon {
            font-size: 2rem;
            margin-bottom: 1rem;
            color: #0d6efd;
        }
        .data-card {
            transition: transform 0.3s;
        }
        .data-card:hover {
            transform: translateY(-5px);
        }
        .nav-pills .nav-link.active {
            background-color: #0d6efd;
        }
        .warning-box {
            border-left: 5px solid #dc3545;
            background-color: #fff3f3;
            padding: 15px;
            margin-bottom: 20px;
        }
        .health-tip {
            background-color: #f8f9fa;
            border-radius: 5px;
            padding: 10px;
            margin-bottom: 10px;
        }
        .loading-spinner {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.5);
            z-index: 9999;
            justify-content: center;
            align-items: center;
        }
        .spinner-border {
            width: 3rem;
            height: 3rem;
        }
        .badge-risk-low {
            background-color: #28a745;
        }
        .badge-risk-medium {
            background-color: #ffc107;
            color: #212529;
        }
        .badge-risk-high {
            background-color: #dc3545;
        }
        .risk-progress {
            height: 30px;
            border-radius: 15px;
            overflow: hidden;
        }
        .nav-link {
            cursor: pointer;
        }
    </style>
</head>
<body>
    <!-- 加载动画 -->
    <div class="loading-spinner" id="loadingSpinner">
        <div class="spinner-border text-primary" role="status">
            <span class="visually-hidden">Loading...</span>
        </div>
    </div>

    <!-- 导航栏 -->
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary sticky-top">
        <div class="container">
            <a class="navbar-brand" href="#"><i class="fas fa-lungs"></i> 癌症风险预测系统</a>
            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
                <span class="navbar-toggler-icon"></span>
            </button>
            <div class="collapse navbar-collapse" id="navbarNav">
                <ul class="navbar-nav">
                    <li class="nav-item">
                        <a class="nav-link active nav-home" href="#home">首页</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link nav-about" href="#about">癌症知识</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link nav-data" href="#data">数据可视化</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link nav-predict" href="#predict">风险预测</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link nav-records" href="#records">预测记录</a>
                    </li>
                </ul>
            </div>
        </div>
    </nav>

    <!-- 首页介绍 -->
    <section id="home" class="hero-section">
        <div class="container text-center">
            <h1 class="display-4">癌症风险预测系统</h1>
            <p class="lead">基于机器学习的癌症风险分析与预测平台</p>
            <div class="row mt-5">
                <div class="col-md-4">
                    <div class="feature-icon">
                        <i class="fas fa-chart-line"></i>
                    </div>
                    <h3>数据分析</h3>
                    <p>可视化展示癌症相关数据，帮助理解风险因素</p>
                </div>
                <div class="col-md-4">
                    <div class="feature-icon">
                        <i class="fas fa-brain"></i>
                    </div>
                    <h3>智能预测</h3>
                    <p>使用先进的机器学习算法预测癌症风险</p>
                </div>
                <div class="col-md-4">
                    <div class="feature-icon">
                        <i class="fas fa-shield-alt"></i>
                    </div>
                    <h3>预防建议</h3>
                    <p>根据预测结果提供个性化健康建议</p>
                </div>
            </div>
        </div>
    </section>

    <!-- 癌症知识 -->
    <section id="about" class="container my-5">
        <h2 class="text-center mb-4">癌症知识与危害</h2>
        <div class="row">
            <div class="col-md-6">
                <div class="card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-exclamation-triangle"></i> 癌症的危害</h4>
                    </div>
                    <div class="card-body">
                        <ul>
                            <li>癌症是全球第二大死因，每年导致近千万人死亡</li>
                            <li>癌症治疗费用高昂，给家庭带来沉重经济负担</li>
                            <li>癌症患者生活质量显著下降，伴随疼痛和功能障碍</li>
                            <li>癌症治疗副作用大，包括化疗、放疗的不良反应</li>
                            <li>癌症可能导致心理问题，如抑郁和焦虑</li>
                        </ul>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-search"></i> 癌症的主要病因</h4>
                    </div>
                    <div class="card-body">
                        <ul>
                            <li><strong>遗传因素：</strong>家族遗传史增加患病风险</li>
                            <li><strong>生活方式：</strong>吸烟、酗酒、不良饮食习惯</li>
                            <li><strong>环境因素：</strong>空气污染、辐射、化学物质暴露</li>
                            <li><strong>感染因素：</strong>HPV、乙肝病毒等感染</li>
                            <li><strong>年龄因素：</strong>年龄增长导致细胞修复能力下降</li>
                            <li><strong>慢性炎症：</strong>长期炎症可能诱发癌症</li>
                        </ul>
                    </div>
                </div>
            </div>
        </div>

        <div class="card mb-4">
            <div class="card-header bg-primary text-white">
                <h4><i class="fas fa-heartbeat"></i> 癌症预防建议</h4>
            </div>
            <div class="card-body">
                <div class="row">
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-apple-alt fa-2x text-success"></i>
                        </div>
                        <h5 class="text-center">健康饮食</h5>
                        <p class="text-center">多吃蔬菜水果，减少红肉和加工食品摄入</p>
                    </div>
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-running fa-2x text-primary"></i>
                        </div>
                        <h5 class="text-center">定期运动</h5>
                        <p class="text-center">每周至少150分钟中等强度运动</p>
                    </div>
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-microscope fa-2x text-info"></i>
                        </div>
                        <h5 class="text-center">定期筛查</h5>
                        <p class="text-center">根据年龄和风险因素进行癌症筛查</p>
                    </div>
                </div>
                <div class="row mt-4">
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-smoking-ban fa-2x text-danger"></i>
                        </div>
                        <h5 class="text-center">戒烟限酒</h5>
                        <p class="text-center">完全戒烟，限制酒精摄入</p>
                    </div>
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-sun fa-2x text-warning"></i>
                        </div>
                        <h5 class="text-center">防晒保护</h5>
                        <p class="text-center">避免过度日晒，使用防晒霜</p>
                    </div>
                    <div class="col-md-4">
                        <div class="text-center mb-3">
                            <i class="fas fa-syringe fa-2x text-success"></i>
                        </div>
                        <h5 class="text-center">疫苗接种</h5>
                        <p class="text-center">接种HPV、乙肝等疫苗</p>
                    </div>
                </div>
            </div>
        </div>
    </section>

    <!-- 数据可视化 -->
    <section id="data" class="container my-5">
        <h2 class="text-center mb-4">癌症数据可视化</h2>
        <div class="row">
            <div class="col-md-6">
                <div class="card data-card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-pie-chart"></i> 癌症类型分布</h4>
                    </div>
                    <div class="card-body">
                        <canvas id="cancerTypeChart" height="300"></canvas>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card data-card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-chart-line"></i> 年龄与癌症发病率</h4>
                    </div>
                    <div class="card-body">
                        <canvas id="ageCancerChart" height="300"></canvas>
                    </div>
                </div>
            </div>
        </div>
        <div class="row">
            <div class="col-md-6">
                <div class="card data-card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-venus-mars"></i> 性别与癌症发病率</h4>
                    </div>
                    <div class="card-body">
                        <canvas id="genderCancerChart" height="300"></canvas>
                    </div>
                </div>
            </div>
            <div class="col-md-6">
                <div class="card data-card mb-4">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-map-marker-alt"></i> 地区癌症发病率</h4>
                    </div>
                    <div class="card-body">
                        <canvas id="regionCancerChart" height="300"></canvas>
                    </div>
                </div>
            </div>
        </div>
    </section>

    <!-- 风险预测 -->
    <section id="predict" class="container my-5">
        <h2 class="text-center mb-4">癌症风险预测</h2>
        <div class="row">
            <div class="col-md-8 offset-md-2">
                <div class="card">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-calculator"></i> 输入您的信息进行风险评估</h4>
                    </div>
                    <div class="card-body">
                        <form id="predictionForm">
                            <div class="row mb-3">
                                <div class="col-md-6">
                                    <label for="age" class="form-label">年龄</label>
                                    <input type="number" class="form-control" id="age" required min="1" max="120">
                                </div>
                                <div class="col-md-6">
                                    <label class="form-label">性别</label>
                                    <div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="gender" id="male" value="男" checked>
                                            <label class="form-check-label" for="male">男</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="gender" id="female" value="女">
                                            <label class="form-check-label" for="female">女</label>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <div class="row mb-3">
                                <div class="col-md-6">
                                    <label for="region" class="form-label">地区</label>
                                    <select class="form-select" id="region" required>
                                        <option value="">请选择地区</option>
                                        <option value="北京">北京</option>
                                        <option value="上海">上海</option>
                                        <option value="广州">广州</option>
                                        <option value="深圳">深圳</option>
                                        <option value="重庆">重庆</option>
                                        <option value="成都">成都</option>
                                        <option value="武汉">武汉</option>
                                        <option value="杭州">杭州</option>
                                    </select>
                                </div>
                                <div class="col-md-6">
                                    <label for="height" class="form-label">身高(cm)</label>
                                    <input type="number" step="0.1" class="form-control" id="height" required min="50" max="250">
                                </div>
                            </div>

                            <div class="row mb-3">
                                <div class="col-md-6">
                                    <label for="weight" class="form-label">体重(kg)</label>
                                    <input type="number" step="0.1" class="form-control" id="weight" required min="10" max="300">
                                </div>
                                <div class="col-md-6">
                                    <label class="form-label">吸烟情况</label>
                                    <div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="smoking" id="smokingYes" value="是">
                                            <label class="form-check-label" for="smokingYes">是</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="smoking" id="smokingNo" value="否" checked>
                                            <label class="form-check-label" for="smokingNo">否</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="smoking" id="smokingQuit" value="戒烟">
                                            <label class="form-check-label" for="smokingQuit">已戒烟</label>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <div class="row mb-3">
                                <div class="col-md-6">
                                    <label class="form-label">饮酒情况</label>
                                    <div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="alcohol" id="alcoholYes" value="是">
                                            <label class="form-check-label" for="alcoholYes">是</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="alcohol" id="alcoholNo" value="否" checked>
                                            <label class="form-check-label" for="alcoholNo">否</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="alcohol" id="alcoholQuit" value="戒酒">
                                            <label class="form-check-label" for="alcoholQuit">已戒酒</label>
                                        </div>
                                    </div>
                                </div>
                                <div class="col-md-6">
                                    <label class="form-label">家族癌症史</label>
                                    <div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="familyHistory" id="familyYes" value="是">
                                            <label class="form-check-label" for="familyYes">是</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="familyHistory" id="familyNo" value="否" checked>
                                            <label class="form-check-label" for="familyNo">否</label>
                                        </div>
                                        <div class="form-check form-check-inline">
                                            <input class="form-check-input" type="radio" name="familyHistory" id="familyUnknown" value="不清楚">
                                            <label class="form-check-label" for="familyUnknown">不清楚</label>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <div class="row mb-3">
                                <div class="col-md-12">
                                    <label for="chronicDisease" class="form-label">慢性疾病史</label>
                                    <input type="text" class="form-control" id="chronicDisease" placeholder="如高血压、糖尿病等">
                                </div>
                            </div>

                            <div class="d-grid gap-2">
                                <button type="submit" class="btn btn-primary btn-lg">
                                    <i class="fas fa-calculator"></i> 预测癌症风险
                                </button>
                            </div>
                        </form>
                    </div>
                </div>

                <div id="predictionResult" class="card mt-4" style="display: none;">
                    <div class="card-header bg-primary text-white">
                        <h4><i class="fas fa-chart-pie"></i> 预测结果</h4>
                    </div>
                    <div class="card-body">
                        <div class="progress risk-progress mb-3">
                            <div id="riskProgress" class="progress-bar progress-bar-striped progress-bar-animated" 
                                 role="progressbar" style="width: 0%"></div>
                        </div>
                        <h5 id="riskLevel" class="text-center"></h5>
                        <p id="riskDescription" class="text-center"></p>
                        <div id="riskFactors" class="mt-3"></div>

                        <div id="warningMessage" class="warning-box" style="display: none;">
                            <h5><i class="fas fa-exclamation-triangle"></i> 重要健康警示</h5>
                            <p>您的癌症风险较高，请务必重视！建议您：</p>
                            <ul>
                                <li>尽快咨询专业医生进行全面体检</li>
                                <li>立即改善生活方式，戒烟限酒</li>
                                <li>定期进行癌症筛查</li>
                                <li>关注身体异常信号，及时就医</li>
                            </ul>
                        </div>

                        <div class="mt-4">
                            <h5><i class="fas fa-heartbeat"></i> 健康行动计划</h5>
                            <div id="preventionTips"></div>
                        </div>
                        <button id="saveRecord" class="btn btn-outline-primary mt-3 w-100">
                            <i class="fas fa-save"></i> 保存预测记录
                        </button>
                    </div>
                </div>
            </div>
        </div>
    </section>

    <!-- 预测记录 -->
    <section id="records" class="container my-5">
        <h2 class="text-center mb-4">预测记录</h2>
        <div class="card">
            <div class="card-header bg-primary text-white d-flex justify-content-between align-items-center">
                <h4><i class="fas fa-history"></i> 历史预测记录</h4>
                <button id="clearAllRecords" class="btn btn-sm btn-outline-light">
                    <i class="fas fa-trash-alt"></i> 清除所有记录
                </button>
            </div>
            <div class="card-body">
                <div class="table-responsive">
                    <table class="table table-striped table-hover">
                        <thead>
                            <tr>
                                <th>日期</th>
                                <th>年龄</th>
                                <th>性别</th>
                                <th>地区</th>
                                <th>风险等级</th>
                                <th>风险概率</th>
                                <th>操作</th>
                            </tr>
                        </thead>
                        <tbody id="recordsTable">
                            <!-- 记录将通过JavaScript动态加载 -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </section>

    <!-- 页脚 -->
    <footer class="bg-dark text-white py-4 mt-5">
        <div class="container text-center">
            <p><i class="far fa-copyright"></i> 2025 癌症风险预测系统. 保留所有权利.</p>
            <p><i class="fas fa-exclamation-circle"></i> 本系统仅供教育研究使用，不构成医疗建议</p>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    <script>
        // 图表数据
        document.addEventListener('DOMContentLoaded', function() {
            // 癌症类型分布图
            const typeCtx = document.getElementById('cancerTypeChart').getContext('2d');
            const typeChart = new Chart(typeCtx, {
                type: 'pie',
                data: {
                    labels: ['肺癌', '乳腺癌', '结直肠癌', '前列腺癌', '胃癌', '肝癌', '其他'],
                    datasets: [{
                        data: [22, 18, 15, 12, 10, 8, 15],
                        backgroundColor: [
                            '#FF6384',
                            '#36A2EB',
                            '#FFCE56',
                            '#4BC0C0',
                            '#9966FF',
                            '#FF9F40',
                            '#8AC24A'
                        ]
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: {
                            position: 'right',
                        },
                        title: {
                            display: true,
                            text: '常见癌症类型分布'
                        }
                    }
                }
            });

            // 年龄与癌症发病率图
            const ageCtx = document.getElementById('ageCancerChart').getContext('2d');
            const ageChart = new Chart(ageCtx, {
                type: 'line',
                data: {
                    labels: ['0-20', '21-40', '41-60', '61-80', '81+'],
                    datasets: [{
                        label: '癌症发病率(%)',
                        data: [2, 8, 35, 45, 10],
                        borderColor: '#36A2EB',
                        backgroundColor: 'rgba(54, 162, 235, 0.1)',
                        fill: true,
                        tension: 0.3
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: '发病率 (%)'
                            }
                        },
                        x: {
                            title: {
                                display: true,
                                text: '年龄组'
                            }
                        }
                    }
                }
            });

            // 性别与癌症发病率图
            const genderCtx = document.getElementById('genderCancerChart').getContext('2d');
            const genderChart = new Chart(genderCtx, {
                type: 'bar',
                data: {
                    labels: ['男性', '女性'],
                    datasets: [{
                        label: '癌症发病率(%)',
                        data: [55, 45],
                        backgroundColor: [
                            '#36A2EB',
                            '#FF6384'
                        ]
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: '发病率 (%)'
                            }
                        }
                    }
                }
            });

            // 地区癌症发病率图
            const regionCtx = document.getElementById('regionCancerChart').getContext('2d');
            const regionChart = new Chart(regionCtx, {
                type: 'bar',
                data: {
                    labels: ['北京', '上海', '广州', '深圳', '重庆', '成都', '武汉', '杭州'],
                    datasets: [{
                        label: '每10万人发病率',
                        data: [320, 310, 290, 280, 270, 260, 250, 240],
                        backgroundColor: '#4BC0C0'
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            title: {
                                display: true,
                                text: '发病率 (每10万人)'
                            }
                        }
                    }
                }
            });

            // 预测表单处理
            document.getElementById('predictionForm').addEventListener('submit', function(e) {
                e.preventDefault();

                // 显示加载动画
                document.getElementById('loadingSpinner').style.display = 'flex';

                // 收集表单数据
                const formData = {
                    age: parseInt(document.getElementById('age').value),
                    gender: document.querySelector('input[name="gender"]:checked').value,
                    region: document.getElementById('region').value,
                    height: parseFloat(document.getElementById('height').value),
                    weight: parseFloat(document.getElementById('weight').value),
                    smoking: document.querySelector('input[name="smoking"]:checked').value,
                    alcohol: document.querySelector('input[name="alcohol"]:checked').value,
                    familyHistory: document.querySelector('input[name="familyHistory"]:checked').value,
                    chronicDisease: document.getElementById('chronicDisease').value
                };

                // 调用后端API进行预测
                fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(formData)
                })
                .then(response => {
                    if (!response.ok) {
                        throw new Error('网络响应不正常');
                    }
                    return response.json();
                })
                .then(data => {
                    // 隐藏加载动画
                    document.getElementById('loadingSpinner').style.display = 'none';

                    // 显示预测结果
                    showPredictionResult(data, formData);
                })
                .catch(error => {
                    // 隐藏加载动画
                    document.getElementById('loadingSpinner').style.display = 'none';

                    console.error('预测错误:', error);
                    alert('预测过程中发生错误: ' + error.message);
                });
            });

            // 显示预测结果
            function showPredictionResult(apiResponse, formData) {
                const risk = apiResponse.supervised_prediction;
                const riskProgress = document.getElementById('riskProgress');
                const riskLevel = document.getElementById('riskLevel');
                const riskDescription = document.getElementById('riskDescription');
                const riskFactors = document.getElementById('riskFactors');
                const preventionTips = document.getElementById('preventionTips');
                const warningMessage = document.getElementById('warningMessage');

                // 更新进度条
                riskProgress.style.width = risk + '%';
                riskProgress.textContent = risk.toFixed(1) + '%';

                // 设置风险等级和描述
                let level, description, color, bgColor;
                if (risk < 20) {
                    level = '低风险';
                    description = '您的癌症风险低于平均水平，继续保持健康生活方式';
                    color = 'success';
                    bgColor = '#28a745';
                    warningMessage.style.display = 'none';
                } else if (risk < 50) {
                    level = '中等风险';
                    description = '您的癌症风险处于平均水平，建议改善生活方式';
                    color = 'warning';
                    bgColor = '#ffc107';
                    warningMessage.style.display = risk > 30 ? 'block' : 'none';
                } else {
                    level = '高风险';
                    description = '您的癌症风险高于平均水平，请立即采取行动';
                    color = 'danger';
                    bgColor = '#dc3545';
                    warningMessage.style.display = 'block';
                }

                riskLevel.textContent = level;
                riskLevel.className = `text-center text-${color}`;
                riskDescription.textContent = description;
                riskProgress.style.backgroundColor = bgColor;

                // 计算BMI
                const bmi = formData.weight / ((formData.height / 100) ** 2);

                // 风险因素分析
                riskFactors.innerHTML = `
                    <h5><i class="fas fa-search"></i> 主要风险因素分析</h5>
                    <ul class="list-group">
                        <li class="list-group-item">年龄: ${formData.age}岁 (${formData.age > 60 ? '高风险年龄' : formData.age > 40 ? '中等风险年龄' : '低风险年龄'})</li>
                        <li class="list-group-item">性别: ${formData.gender} (${formData.gender === '男' ? '男性癌症风险略高' : '女性癌症风险略低'})</li>
                        <li class="list-group-item">地区: ${formData.region} (${['北京','上海','广州','深圳'].includes(formData.region) ? '高发病率地区' : '中等发病率地区'})</li>
                        <li class="list-group-item">BMI指数: ${bmi.toFixed(1)} (${bmi > 30 ? '肥胖' : bmi > 25 ? '超重' : bmi < 18.5 ? '偏瘦' : '正常'})</li>
                        <li class="list-group-item">吸烟情况: ${formData.smoking} (${formData.smoking === '是' ? '高风险因素' : formData.smoking === '戒烟' ? '中等风险因素' : '低风险因素'})</li>
                        <li class="list-group-item">饮酒情况: ${formData.alcohol} (${formData.alcohol === '是' ? '高风险因素' : formData.alcohol === '戒酒' ? '中等风险因素' : '低风险因素'})</li>
                        <li class="list-group-item">家族癌症史: ${formData.familyHistory} (${formData.familyHistory === '是' ? '高风险因素' : formData.familyHistory === '不清楚' ? '中等风险因素' : '低风险因素'})</li>
                        ${formData.chronicDisease ? `<li class="list-group-item">慢性疾病史: ${formData.chronicDisease} (增加风险因素)</li>` : ''}
                        ${apiResponse.unsupervised_info ? `<li class="list-group-item">群体分析: ${apiResponse.unsupervised_info}</li>` : ''}
                    </ul>
                `;

                // 预防建议
                preventionTips.innerHTML = '';

                // 创建个性化的健康建议
                const tips = [];

                // 通用建议
                tips.push({
                    title: '健康饮食',
                    icon: 'apple-alt',
                    content: '每天摄入至少5份不同种类的蔬菜和水果，限制红肉和加工食品',
                    color: 'success'
                });

                tips.push({
                    title: '规律运动',
                    icon: 'running',
                    content: '每周至少150分钟中等强度运动，如快走、游泳或骑自行车',
                    color: 'primary'
                });

                // 针对吸烟者的建议
                if (formData.smoking === '是') {
                    tips.push({
                        title: '戒烟计划',
                        icon: 'smoking-ban',
                        content: '立即制定戒烟计划，可考虑使用尼古丁替代疗法或咨询医生',
                        important: true,
                        color: 'danger'
                    });
                } else if (formData.smoking === '戒烟') {
                    tips.push({
                        title: '保持不吸烟',
                        icon: 'check-circle',
                        content: '继续保持不吸烟，避免二手烟环境',
                        color: 'success'
                    });
                }

                // 针对饮酒者的建议
                if (formData.alcohol === '是') {
                    tips.push({
                        title: '限制饮酒',
                        icon: 'wine-glass-alt',
                        content: '男性每日不超过2标准杯，女性不超过1标准杯',
                        important: true,
                        color: 'warning'
                    });
                } else if (formData.alcohol === '戒酒') {
                    tips.push({
                        title: '保持不饮酒',
                        icon: 'check-circle',
                        content: '继续保持不饮酒或适度饮酒的习惯',
                        color: 'success'
                    });
                }

                // 针对BMI过高的建议
                if (bmi > 25) {
                    tips.push({
                        title: '体重管理',
                        icon: 'weight',
                        content: `通过健康饮食和运动将BMI控制在18.5-24.9之间，当前BMI: ${bmi.toFixed(1)}`,
                        important: bmi > 30,
                        color: 'warning'
                    });
                } else if (bmi < 18.5) {
                    tips.push({
                        title: '增加营养',
                        icon: 'utensils',
                        content: `您的BMI为${bmi.toFixed(1)}，建议增加营养摄入，达到健康体重`,
                        color: 'info'
                    });
                }

                // 针对家族史的建议
                if (formData.familyHistory === '是') {
                    tips.push({
                        title: '遗传咨询',
                        icon: 'dna',
                        content: '考虑咨询遗传咨询师，了解家族癌症风险',
                        important: true,
                        color: 'danger'
                    });
                }

                // 针对高风险人群的建议
                if (risk >= 50) {
                    tips.push({
                        title: '定期筛查',
                        icon: 'microscope',
                        content: '根据年龄和性别进行癌症筛查，如肠镜、乳腺X光等',
                        important: true,
                        color: 'danger'
                    });

                    tips.push({
                        title: '专业咨询',
                        icon: 'user-md',
                        content: '建议每年进行一次全面体检，咨询肿瘤专科医生',
                        important: true,
                        color: 'danger'
                    });
                }

                // 添加所有建议到页面
                tips.forEach(tip => {
                    const tipDiv = document.createElement('div');
                    tipDiv.className = `health-tip ${tip.important ? 'border border-danger' : ''}`;
                    tipDiv.innerHTML = `
                        <div class="d-flex">
                            <div class="me-3">
                                <i class="fas fa-${tip.icon} fa-2x text-${tip.color}"></i>
                            </div>
                            <div>
                                <h6><strong>${tip.title}</strong></h6>
                                <p>${tip.content}</p>
                                ${tip.important ? '<p class="text-danger"><i class="fas fa-exclamation-circle"></i> 重要建议</p>' : ''}
                            </div>
                        </div>
                    `;
                    preventionTips.appendChild(tipDiv);
                });

                // 显示结果区域
                document.getElementById('predictionResult').style.display = 'block';

                // 滚动到结果区域
                document.getElementById('predictionResult').scrollIntoView({ behavior: 'smooth' });

                // 保存记录按钮事件
                document.getElementById('saveRecord').onclick = function() {
                    // 保存记录到后端
                    savePredictionRecord();
                };
            }

            // 保存预测记录
            function savePredictionRecord() {
                // 这里实际上已经在前端预测时自动保存到后端了
                // 只需刷新记录列表
                loadPredictionRecords();
                alert('预测记录已保存');
            }

            // 加载预测记录
            function loadPredictionRecords() {
                fetch('/records')
                .then(response => response.json())
                .then(records => {
                    const tableBody = document.getElementById('recordsTable');
                    tableBody.innerHTML = '';

                    records.forEach(record => {
                        const row = document.createElement('tr');
                        row.innerHTML = `
                            <td>${record.date}</td>
                            <td>${record.age}</td>
                            <td>${record.gender}</td>
                            <td>${record.region}</td>
                            <td><span class="badge bg-${record.badge_class}">${record.risk_level}</span></td>
                            <td>${record.risk.toFixed(1)}%</td>
                            <td><button class="btn btn-sm btn-outline-danger delete-btn" data-id="${record.id}">删除</button></td>
                        `;
                        tableBody.appendChild(row);
                    });

                    // 添加删除事件监听
                    document.querySelectorAll('.delete-btn').forEach(btn => {
                        btn.addEventListener('click', function() {
                            const recordId = this.getAttribute('data-id');
                            deleteRecord(recordId);
                        });
                    });
                });
            }

            // 删除记录
            function deleteRecord(recordId) {
                if (confirm('确定要删除这条记录吗？')) {
                    fetch(`/delete_record/${recordId}`, {
                        method: 'DELETE'
                    })
                    .then(response => {
                        if (response.ok) {
                            loadPredictionRecords();
                        } else {
                            alert('删除记录失败');
                        }
                    });
                }
            }

            // 清除所有记录
            document.getElementById('clearAllRecords').addEventListener('click', function() {
                if (confirm('确定要清除所有记录吗？此操作不可撤销！')) {
                    fetch('/clear_records', {
                        method: 'DELETE'
                    })
                    .then(response => {
                        if (response.ok) {
                            loadPredictionRecords();
                        } else {
                            alert('清除记录失败');
                        }
                    });
                }
            });

            // 导航栏点击事件
            document.querySelectorAll('.nav-link').forEach(link => {
                link.addEventListener('click', function(e) {
                    e.preventDefault();
                    const targetId = this.getAttribute('href').substring(1);
                    document.getElementById(targetId).scrollIntoView({ behavior: 'smooth' });

                    // 更新活动状态
                    document.querySelectorAll('.nav-link').forEach(item => {
                        item.classList.remove('active');
                    });
                    this.classList.add('active');
                });
            });

            // 页面加载时加载记录
            loadPredictionRecords();
        });
    </script>
</body>
</html>''')

    # 启动Flask应用
    app.run(debug=True)