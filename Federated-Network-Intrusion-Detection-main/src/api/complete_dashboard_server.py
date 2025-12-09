#!/usr/bin/env python3
"""
完整的联邦学习仪表板服务器
包含所有必要功能的完整实现
"""

import os
import sys
import json
import threading
import time
import random
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

# 获取项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

# 构建正确的模板和静态文件路径
template_dir = os.path.join(project_root, 'web', 'templates')
static_dir = os.path.join(project_root, 'web', 'static')

print(f"项目根目录: {project_root}")
print(f"模板目录: {template_dir}")
print(f"静态文件目录: {static_dir}")
print(f"模板文件存在: {os.path.exists(os.path.join(template_dir, 'federated_dashboard.html'))}")

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
CORS(app)

# 联邦学习系统状态
federated_system_status = {
    'isRunning': False,
    'currentRound': 0,
    'totalRounds': 5,
    'activeClients': 0,
    'start_time': None,
    'end_time': None,
    'training_thread': None,
    'trainingHistory': [],
    'clients': [],
    'modelDistribution': {
        'modelSaved': False,
        'distributionReady': False,
        'validatedClients': 0,
        'avgValidationAccuracy': 0,
        'enabled': False
    },
    'experiment_name': 'Federated_Intrusion_Detection',
    'last_status_check': None
}

# 对比分析数据
comparison_data = {
    'federated_metrics': None,
    'local_metrics': None,
    'performance_improvement': {
        'accuracy_improvement': 0,
        'f1_improvement': 0
    },
    'privacy_analysis': {
        'data_isolation': True,
        'model_aggregation': True,
        'privacy_budget': 'reasonable',
        'security_level': 'high'
    },
    'recommendations': []
}

def generate_clients(num_clients, data_distribution):
    """生成客户端数据"""
    clients = []
    dataset_names = ['NSL-KDD', 'UNSW-NB15', 'CIC-IDS2017', 'TON_IoT', 'BoT-IoT']
    
    for i in range(num_clients):
        client = {
            'id': f'client_{i}',
            'name': f'{dataset_names[i % len(dataset_names)]}',
            'data_distribution': data_distribution,
            'status': '等待中',
            'accuracy': 0,
            'loss': 0,
            'local_accuracy': 0,
            'data_size': random.randint(1000, 5000),
            'validation_accuracy': 0
        }
        clients.append(client)
    return clients

def simulate_federated_learning():
    """模拟联邦学习过程"""
    global federated_system_status
    
    try:
        print("🚀 开始联邦学习模拟...")
        
        for round_num in range(federated_system_status['totalRounds']):
            if not federated_system_status['isRunning']:
                break
                
            print(f"📊 第 {round_num + 1} 轮训练开始...")
            
            # 更新当前轮次
            federated_system_status['currentRound'] = round_num + 1
            
            # 模拟每轮训练
            for client in federated_system_status['clients']:
                client['status'] = '训练中'
                client['accuracy'] = random.uniform(0.85, 0.98)
                client['loss'] = random.uniform(0.05, 0.25)
                client['validation_accuracy'] = random.uniform(0.90, 0.99)
                
            # 模拟聚合过程
            time.sleep(2)
            
            # 更新训练历史
            avg_accuracy = sum(client['accuracy'] for client in federated_system_status['clients']) / len(federated_system_status['clients'])
            avg_loss = sum(client['loss'] for client in federated_system_status['clients']) / len(federated_system_status['clients'])
            
            federated_system_status['trainingHistory'].append({
                'round': round_num + 1,
                'accuracy': avg_accuracy,
                'loss': avg_loss,
                'timestamp': datetime.now().isoformat()
            })
            
            print(f"✅ 第 {round_num + 1} 轮完成 - 平均准确率: {avg_accuracy:.4f}")
            
            # 更新客户端状态
            for client in federated_system_status['clients']:
                client['status'] = '等待下一轮'
                
        # 训练完成
        federated_system_status['isRunning'] = False
        federated_system_status['end_time'] = datetime.now().isoformat()
        
        # 生成对比分析数据
        generate_comparison_data()
        
        print("🎉 联邦学习模拟完成！")
        
    except Exception as e:
        print(f"❌ 联邦学习模拟失败: {e}")
        federated_system_status['isRunning'] = False

def generate_comparison_data():
    """生成对比分析数据"""
    global comparison_data
    
    # 模拟联邦学习指标
    comparison_data['federated_metrics'] = {
        'accuracy': 0.96,
        'f1_score': 0.9601,
        'precision': 0.961,
        'recall': 0.959,
        'training_time': 300
    }
    
    # 模拟本地模型指标
    comparison_data['local_metrics'] = {
        'accuracy': 0.9642,
        'f1_score': 0.9642,
        'precision': 0.965,
        'recall': 0.963,
        'training_time': 180
    }
    
    # 计算性能提升
    comparison_data['performance_improvement'] = {
        'accuracy_improvement': -0.42,  # 联邦学习略低于本地模型
        'f1_improvement': -0.41
    }
    
    # 隐私分析
    comparison_data['privacy_analysis'] = {
        'data_isolation': True,
        'model_aggregation': True,
        'privacy_budget': 'reasonable',
        'security_level': 'high'
    }
    
    # 推荐建议
    comparison_data['recommendations'] = [
        '⚠️ 联邦学习准确率略低于本地模型，建议检查数据质量或调整训练参数',
        '🔒 隐私保护：联邦学习确保数据不离开本地，满足隐私合规要求',
        '📈 扩展性：可以方便地添加新企业参与，无需重新训练所有模型'
    ]

@app.route('/')
def index():
    """返回仪表板页面"""
    try:
        return render_template('federated_dashboard.html')
    except Exception as e:
        return f"""
        <html><body>
        <h1>模板渲染错误</h1>
        <p>错误信息: {e}</p>
        <p>模板路径: {template_dir}</p>
        <p>文件存在: {os.path.exists(os.path.join(template_dir, 'federated_dashboard.html'))}</p>
        <p>可用文件: {os.listdir(template_dir) if os.path.exists(template_dir) else '目录不存在'}</p>
        </body></html>
        """

@app.route('/api/status')
def get_status():
    """获取系统状态"""
    status_copy = {}
    for key, value in federated_system_status.items():
        if key == 'training_thread':
            status_copy[key] = 'active' if value and value.is_alive() else 'inactive'
        else:
            status_copy[key] = value
    
    return jsonify({
        'status': 'success',
        'data': status_copy
    })

@app.route('/api/start', methods=['POST'])
def start_simulation():
    """启动联邦学习模拟"""
    try:
        data = request.get_json()
        
        num_rounds = data.get('numRounds', 5)
        num_clients = data.get('numClients', 3)
        data_distribution = data.get('dataDistribution', 'mixed')
        
        if federated_system_status['isRunning']:
            return jsonify({
                'status': 'error',
                'message': '联邦学习系统已在运行中'
            }), 400
        
        # 更新系统状态
        federated_system_status.update({
            'isRunning': True,
            'currentRound': 0,
            'totalRounds': num_rounds,
            'activeClients': num_clients,
            'start_time': datetime.now().isoformat(),
            'end_time': None,
            'trainingHistory': [],
            'clients': generate_clients(num_clients, data_distribution),
            'modelDistribution': {
                'modelSaved': False,
                'distributionReady': False,
                'validatedClients': 0,
                'avgValidationAccuracy': 0,
                'enabled': False
            }
        })
        
        # 启动训练线程
        training_thread = threading.Thread(target=simulate_federated_learning)
        training_thread.daemon = True
        training_thread.start()
        federated_system_status['training_thread'] = training_thread
        
        return jsonify({
            'status': 'success',
            'message': f'联邦学习模拟已启动，{num_rounds}轮，{num_clients}个客户端'
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'启动失败: {str(e)}'
        }), 500

@app.route('/api/stop', methods=['POST'])
def stop_simulation():
    """停止联邦学习模拟"""
    if not federated_system_status['isRunning']:
        return jsonify({
            'status': 'error',
            'message': '联邦学习系统未运行'
        }), 400
    
    federated_system_status['isRunning'] = False
    federated_system_status['end_time'] = datetime.now().isoformat()
    
    return jsonify({
        'status': 'success',
        'message': '联邦学习模拟已停止'
    })

@app.route('/api/compare-models')
def compare_models():
    """获取模型对比分析数据"""
    return jsonify({
        'status': 'success',
        'data': comparison_data
    })

@app.route('/api/test')
def test():
    """测试接口"""
    return jsonify({
        'status': 'success',
        'message': '仪表板服务器运行正常',
        'template_path': template_dir,
        'template_exists': os.path.exists(os.path.join(template_dir, 'federated_dashboard.html'))
    })

if __name__ == '__main__':
    print("=" * 50)
    print("联邦学习网络入侵检测系统 - 完整仪表板")
    print("=" * 50)
    print(f"服务器启动中...")
    print(f"访问地址: http://localhost:5000")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=True)