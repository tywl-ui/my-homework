# 联邦学习网络入侵检测系统 - Web仪表板

## 概述

本项目提供了一个Web仪表板界面，用于可视化联邦学习网络入侵检测系统的训练过程和模型分发状态。

## 功能特性

- 实时监控联邦学习训练过程
- 可视化训练指标（准确率和损失）
- 监控模型分发和验证状态
- 查看客户端详细信息
- 实时日志显示
- 可配置的训练参数

## 使用方法

### 1. 启动Web仪表板

```bash
cd "d:/桌面/ai_study/Federated-Network-Intrusion-Detection-main"
python src/api/dashboard_server.py
```

### 2. 启动联邦学习模拟

在浏览器中打开 http://localhost:5000，然后点击"启动模拟"按钮。

或者，使用命令行启动：

```bash
cd "d:/桌面/ai_study/Federated-Network-Intrusion-Detection-main"
python scripts/start_federated_with_model_distribution.py
```

### 3. 集成启动（推荐）

使用集成脚本同时启动Web仪表板和联邦学习模拟：

```bash
cd "d:/桌面/ai_study/Federated-Network-Intrusion-Detection-main"
python scripts/start_federated_with_web.py
```

## 配置选项

在Web仪表板中，您可以配置以下参数：

- **训练轮次**: 1-20轮（默认：5轮）
- **客户端数量**: 2-10个客户端（默认：3个）
- **启用模型分发**: 是/否（默认：是）
- **数据分布策略**: 混合分布/平衡分布/不平衡分布（默认：混合分布）

## 界面说明

### 1. 导航栏
- 显示系统名称和状态
- 提供启动/停止模拟的按钮

### 2. 配置面板
- 设置训练参数
- 选择数据分布策略
- 配置模型分发选项

### 3. 状态面板
- 显示当前运行状态
- 显示训练进度
- 显示参与客户端数量

### 4. 训练指标图表
- 准确率随训练轮次的变化
- 损失随训练轮次的变化

### 5. 模型分发状态
- 模型保存状态
- 分发就绪状态
- 完成验证的客户端数量
- 平均验证准确率

### 6. 客户端详情
- 每个客户端的详细信息
- 数据分布类型
- 本地训练指标
- 模型验证状态

### 7. 运行日志
- 实时显示系统日志
- 提供清空日志功能

## 技术架构

- **后端**: Flask REST API
- **前端**: HTML5 + CSS3 + JavaScript
- **图表库**: Chart.js
- **联邦学习框架**: Flower (模拟模式)
- **机器学习**: PyTorch + XGBoost

## API 接口

### 获取系统状态
```
GET /api/status
```

### 启动模拟
```
POST /api/start
Content-Type: application/json

{
    "numRounds": 5,
    "numClients": 3,
    "modelDistribution": true,
    "dataDistribution": "mixed"
}
```

### 停止模拟
```
POST /api/stop
```

### 获取训练结果
```
GET /api/results
```

## 故障排除

### 1. Web服务器无法启动
- 检查端口5000是否被占用
- 确保已安装Flask和Flask-CORS

### 2. 模拟无法启动
- 检查Flower框架是否正确安装
- 确保项目路径正确

### 3. 图表不显示
- 检查浏览器控制台是否有错误
- 确保Chart.js库正确加载

## 文件结构

```
web/
├── templates/
│   └── federated_dashboard.html  # 仪表板HTML模板
└── static/
    ├── css/
    │   └── federated_dashboard.css  # 仪表板样式
    └── js/
        └── federated_dashboard.js   # 仪表板JavaScript逻辑

src/
└── api/
    └── dashboard_server.py  # Web服务器和API接口

scripts/
├── start_federated_with_model_distribution.py  # 联邦学习模拟脚本
└── start_federated_with_web.py  # 集成启动脚本
```

## 贡献

欢迎提交Issue和Pull Request来改进这个Web仪表板。