# 🛡️ 联邦学习网络入侵检测系统

一个基于联邦学习的企业级网络入侵检测系统，支持多企业协作训练，保护数据隐私的同时提升检测性能。

## 🌟 核心特性

- **🔒 隐私保护**：数据不出本地，保护企业敏感信息
- **🤝 协作训练**：多企业联合训练，共享模型知识
- **📊 实时监控**：Web仪表板实时展示训练状态
- **🎯 多模型支持**：支持神经网络和XGBoost模型
- **📈 性能优化**：模型分发和验证机制

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Windows/Linux/macOS

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动系统

#### 方法1：一键启动
```bash
python start.py
```

#### 方法2：分别启动
```bash
# 启动Web仪表板
python src/api/dashboard_server.py

# 启动联邦学习训练
python scripts/start_federated_with_model_distribution.py
```

#### 方法3：Windows批处理
```bash
start_dashboard.bat
```

### 访问系统

启动后访问：http://localhost:5000

## 📁 项目结构

```
Federated-Network-Intrusion-Detection-main/
├── 📂 config/                    # 配置文件
│   ├── federated_config.py       # 联邦学习配置
│   └── logging_config.py         # 日志配置
├── 📂 src/                       # 源代码
│   ├── api/                      # API接口
│   │   ├── dashboard_server.py  # Web仪表板服务器
│   │   └── complete_dashboard_server.py  # 完整仪表板
│   ├── dataset/                  # 数据集
│   │   ├── initial_dataset/      # 原始数据
│   │   └── processed_dataset/    # 处理后数据
│   ├── federated/                # 联邦学习核心
│   │   ├── client.py             # 联邦客户端
│   │   ├── server.py             # 联邦服务器
│   │   ├── model_manager.py     # 模型管理器
│   │   └── validator.py          # 模型验证器
│   ├── models/                   # 模型定义
│   │   └── simple_net.py         # 神经网络模型
│   ├── pipelines/                # 数据处理管道
│   │   ├── centralized_inference_pipeline.py  # 集中式推理
│   │   └── data_pipeline.py      # 数据预处理
│   └── utils/                    # 工具函数
│       ├── centralized_inferences.py  # 集中式推理
│       ├── data_preparation.py    # 数据准备
│       └── validation.py          # 验证工具
├── 📂 models/                    # 模型文件
│   ├── checkpoints/              # 检查点
│   └── saved_models/             # 保存的模型
├── 📂 results/                   # 实验结果
│   ├── experiments/              # 实验数据
│   ├── reports/                  # 报告文件
│   └── visualizations/           # 可视化结果
├── 📂 scripts/                   # 启动脚本
│   └── start_federated_with_model_distribution.py  # 联邦学习启动
├── 📂 web/                       # Web界面
│   ├── static/                   # 静态资源
│   │   ├── css/                  # 样式文件
│   │   ├── images/               # 图片资源
│   │   └── js/                   # JavaScript文件
│   └── templates/                # HTML模板
│       └── federated_dashboard.html  # 仪表板模板
├── 📂 logs/                      # 日志文件
└── 📝 项目文件
    ├── requirements.txt          # Python依赖
    ├── validate_project_structure.py  # 结构验证
    ├── start.py                  # 主启动脚本
    ├── start_dashboard.bat       # Windows启动脚本
    └── start_training.py         # 训练启动脚本
```

## 🎛️ 配置选项

在Web仪表板中可以配置：

- **训练轮次**：1-20轮（默认：5轮）
- **客户端数量**：2-10个（默认：3个）
- **模型分发**：启用/禁用（默认：启用）
- **数据分布策略**：混合/平衡/不平衡（默认：混合）

## 📊 系统功能

### 1. 实时监控
- 训练进度跟踪
- 客户端状态监控
- 性能指标实时显示

### 2. 模型管理
- 模型保存和加载
- 模型分发机制
- 客户端验证

### 3. 数据分析
- 训练历史记录
- 性能对比分析
- 隐私保护评估

### 4. 结果可视化
- 准确率趋势图
- 损失函数曲线
- 客户端性能对比

## 🔧 技术架构

- **联邦学习框架**：Flower
- **机器学习**：PyTorch + XGBoost
- **Web框架**：Flask
- **前端技术**：HTML5 + CSS3 + JavaScript
- **图表库**：Chart.js
- **数据处理**：Pandas + NumPy

## 📈 性能指标

系统支持以下评估指标：

- **准确率 (Accuracy)**
- **精确率 (Precision)**
- **召回率 (Recall)**
- **F1分数 (F1-Score)**
- **混淆矩阵 (Confusion Matrix)**

## 🔒 隐私保护

- **数据隔离**：各企业数据无需共享
- **模型聚合**：只共享模型参数，不共享原始数据
- **隐私预算**：通过模型聚合保护隐私
- **安全级别**：数据不出本地，保护企业隐私

## 🛠️ 开发指南

### 项目结构验证
```bash
python validate_project_structure.py
```

### 测试启动
```bash
python start_training.py
```

### 查看日志
日志文件保存在 `logs/` 目录下

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进系统。

## 📄 许可证

本项目采用MIT许可证 - 详见LICENSE文件

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 📧 邮箱：[your-email@example.com]
- 💬 Issues：GitHub Issues页面

---

**⭐ 如果这个项目对您有帮助，请给我们一个Star！**