#!/usr/bin/env python3
"""
联邦学习模型定义
定义用于网络入侵检测的神经网络模型

该模块包含两个主要的神经网络模型：
1. SimpleNet: 基础网络，适用于联邦学习场景
2. EnhancedNet: 增强网络，更深的网络结构用于复杂场景
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNet(nn.Module):
    """简单的神经网络用于网络入侵检测
    
    这是一个专为网络入侵检测任务设计的轻量级神经网络。
    网络结构包含4个全连接层，使用批归一化和dropout来防止过拟合。
    适用于联邦学习场景，参数量适中，训练效率高。
    """
    
    def __init__(self, input_dim: int = 41, num_classes: int = 2, dropout_rate: float = 0.3):
        """初始化SimpleNet模型
        
        Args:
            input_dim: 输入特征维度，默认41对应NSL-KDD数据集的特征数量
            num_classes: 分类数量，默认2表示正常(0)和攻击(1)两类
            dropout_rate: dropout率，默认0.3用于防止过拟合
        """
        super(SimpleNet, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # 定义网络层 - 逐步减少神经元数量以提取关键特征
        self.fc1 = nn.Linear(input_dim, 128)  # 输入层到隐藏层1
        self.fc2 = nn.Linear(128, 64)         # 隐藏层1到隐藏层2
        self.fc3 = nn.Linear(64, 32)          # 隐藏层2到隐藏层3
        self.fc4 = nn.Linear(32, num_classes)  # 隐藏层3到输出层
        
        # Dropout层 - 用于防止过拟合
        self.dropout = nn.Dropout(dropout_rate)
        
        # 批归一化层 - 加速训练收敛，提高模型稳定性
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)
        
    def forward(self, x):
        """前向传播过程
        
        Args:
            x: 输入张量，形状为(batch_size, input_dim)
            
        Returns:
            输出张量，形状为(batch_size, num_classes)
        """
        # 第一层：全连接 + 批归一化 + ReLU激活 + Dropout
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # 第二层：全连接 + 批归一化 + ReLU激活 + Dropout
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # 第三层：全连接 + 批归一化 + ReLU激活 + Dropout
        x = self.fc3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # 输出层：全连接（无激活函数，用于二分类）
        x = self.fc4(x)
        
        return x
    
    def get_model_info(self):
        """获取模型详细信息
        
        Returns:
            dict: 包含模型名称、输入维度、类别数、参数数量等信息
        """
        return {
            "model_name": "SimpleNet",
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)
        }

class EnhancedNet(nn.Module):
    """增强版神经网络，更深的网络结构用于复杂场景
    
    相比SimpleNet，EnhancedNet具有更深的网络结构（6层），
    适用于更复杂的网络入侵检测场景，能够学习更复杂的特征模式。
    但参数量更大，训练时间更长。
    """
    
    def __init__(self, input_dim: int = 41, num_classes: int = 2, dropout_rate: float = 0.4):
        """初始化EnhancedNet模型
        
        Args:
            input_dim: 输入特征维度，默认41
            num_classes: 分类数量，默认2
            dropout_rate: dropout率，默认0.4（比SimpleNet更高）
        """
        super(EnhancedNet, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # 定义更深的网络层 - 更复杂的特征提取
        self.fc1 = nn.Linear(input_dim, 256)   # 更大的第一层
        self.fc2 = nn.Linear(256, 128)         # 逐步减少
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, 16)           # 额外的隐藏层
        self.fc6 = nn.Linear(16, num_classes)  # 输出层
        
        # Dropout层
        self.dropout = nn.Dropout(dropout_rate)
        
        # 批归一化层
        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(32)
        self.bn5 = nn.BatchNorm1d(16)
        
    def forward(self, x):
        """前向传播过程
        
        Args:
            x: 输入张量，形状为(batch_size, input_dim)
            
        Returns:
            输出张量，形状为(batch_size, num_classes)
        """
        # 第1层
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        
        # 第2层
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        
        # 第3层
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        
        # 第4层
        x = F.relu(self.bn4(self.fc4(x)))
        x = self.dropout(x)
        
        # 第5层
        x = F.relu(self.bn5(self.fc5(x)))
        x = self.dropout(x)
        
        # 输出层
        x = self.fc6(x)
        return x

if __name__ == "__main__":
    # 测试模型
    print("=== SimpleNet 模型测试 ===")
    model = SimpleNet(input_dim=41, num_classes=2)
    print("模型结构:")
    print(model)
    print(f"\n模型信息: {model.get_model_info()}")
    
    # 测试前向传播
    test_input = torch.randn(32, 41)  # batch_size=32, input_dim=41
    output = model(test_input)
    print(f"\n输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    
    print("\n=== EnhancedNet 模型测试 ===")
    enhanced_model = EnhancedNet(input_dim=41, num_classes=2)
    print(f"EnhancedNet参数量: {sum(p.numel() for p in enhanced_model.parameters())}")
    enhanced_output = enhanced_model(test_input)
    print(f"EnhancedNet输出形状: {enhanced_output.shape}")