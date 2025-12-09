#!/usr/bin/env python3
"""
联邦学习入侵检测系统启动脚本
"""

import os
import sys
import subprocess

def main():
    # 切换到项目目录
    project_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_dir)
    
    print("=" * 50)
    print("联邦学习入侵检测系统")
    print("=" * 50)
    print("正在启动仪表板服务器...")
    print("服务器启动后，请访问: http://localhost:5000")
    print("=" * 50)
    
    # 启动仪表板服务器
    try:
        subprocess.run([sys.executable, "src/api/dashboard_server.py"])
    except KeyboardInterrupt:
        print("\n服务器已停止")
    except Exception as e:
        print(f"启动失败: {e}")
        
    print("\n按任意键退出...")
    input()

if __name__ == "__main__":
    main()