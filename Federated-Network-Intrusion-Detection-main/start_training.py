import requests
import json
import time

def start_federated_training():
    """启动联邦学习训练"""
    url = "http://localhost:5000/api/start"
    
    # 训练参数
    data = {
        "numRounds": 3,
        "numClients": 3,
        "dataDistribution": "mixed"
    }
    
    try:
        print("🚀 正在启动联邦学习训练...")
        print(f"参数: {json.dumps(data, indent=2, ensure_ascii=False)}")
        
        response = requests.post(url, json=data, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ 训练启动成功！")
            print(f"消息: {result.get('message', '')}")
            print(f"实验名称: {result.get('experiment_name', '')}")
            print(f"开始时间: {result.get('start_time', '')}")
        else:
            print(f"❌ 启动失败 - 状态码: {response.status_code}")
            print(f"错误信息: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ 网络错误: {e}")
    except json.JSONDecodeError as e:
        print(f"❌ JSON解析错误: {e}")
    except Exception as e:
        print(f"❌ 未知错误: {e}")

def check_status():
    """检查系统状态"""
    try:
        response = requests.get("http://localhost:5000/api/status", timeout=10)
        if response.status_code == 200:
            data = response.json()
            status = data.get('data', {})
            
            print("\n📊 当前系统状态:")
            print(f"运行状态: {'🟢 运行中' if status.get('isRunning') else '🔴 已停止'}")
            print(f"当前轮次: {status.get('currentRound', 0)}/{status.get('totalRounds', 0)}")
            print(f"活跃客户端: {status.get('activeClients', 0)}")
            print(f"训练历史记录: {len(status.get('trainingHistory', []))} 条")
            
            if status.get('clients'):
                print("\n👥 客户端状态:")
                for client in status.get('clients', []):
                    print(f"  - {client.get('name', 'Unknown')}: {client.get('status', 'Unknown')}")
                    
        else:
            print(f"无法获取状态 - 状态码: {response.status_code}")
            
    except Exception as e:
        print(f"检查状态时出错: {e}")

if __name__ == "__main__":
    print("🎯 联邦学习网络入侵检测系统 - 测试启动器")
    print("=" * 50)
    
    # 先检查当前状态
    check_status()
    
    # 启动训练
    print("\n" + "=" * 50)
    start_federated_training()
    
    # 等待几秒后再次检查状态
    print("\n⏳ 等待3秒后检查训练状态...")
    time.sleep(3)
    check_status()
    
    print("\n✨ 测试完成！请访问 http://localhost:5000 查看仪表板")