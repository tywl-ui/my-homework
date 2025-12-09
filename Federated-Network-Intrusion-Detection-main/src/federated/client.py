#!/usr/bin/env python3
"""
联邦学习客户端 - 模拟模式版本
支持模型接收和验证功能
"""

import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import time
import os
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# 导入模型定义
from src.models.simple_net import SimpleNet

def create_flower_client(cid: str, data_distribution: str, expected_rounds: int = 5):
    """创建Flower客户端实例（用于模拟模式）"""
    return FederatedLearningClient(
        client_id=f"client_{cid}",
        data_distribution=data_distribution,
        expected_rounds=expected_rounds,
        enable_model_reception=True
    )

class FederatedLearningClient(fl.client.NumPyClient):
    """联邦学习客户端"""
    
    def __init__(self, client_id: str, data_distribution: str = "balanced", 
                 expected_rounds: int = 5, enable_model_reception: bool = False):
        """
        初始化客户端
        
        Args:
            client_id: 客户端ID
            data_distribution: 数据分布类型 (balanced, dos_heavy, probe_heavy)
            expected_rounds: 期望的训练轮次
            enable_model_reception: 是否启用模型接收功能
        """
        self.client_id = client_id
        self.data_distribution = data_distribution
        self.expected_rounds = expected_rounds
        self.enable_model_reception = enable_model_reception
        self.current_round = 0
        self.training_history = []
        self.received_model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 使用真实数据集
        self.train_data, self.train_labels = self._load_real_data()
        self.test_data, self.test_labels = self._split_test_data()
        
        # 初始化模型
        self.model = SimpleNet(input_dim=self.train_data.shape[1], num_classes=2)  # 二分类：正常(0) vs 攻击(1)
        self.model.to(self.device)
        
        # 模型接收相关属性
        self.final_model_received = False
        
        print(f"✅ 客户端 {client_id} 初始化完成")
        print(f"📊 数据分布: {data_distribution}")
        print(f"🔄 期望训练轮次: {expected_rounds}")
        if enable_model_reception:
            print("📥 模型接收功能: 启用")
        print(f"💾 训练数据: {len(self.train_data)} 样本")
        print(f"🧪 测试数据: {len(self.test_data)} 样本")
    
    def _generate_synthetic_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """生成模拟的网络入侵检测数据"""
        np.random.seed(42 + hash(self.client_id) % 1000)
        
        # 生成100个样本，41个特征（模拟KDD Cup 99数据集）
        n_samples = 100
        n_features = 41
        
        # 根据客户端ID和数据分布生成不同的数据
        if self.data_distribution == "dos_heavy":
            # 客户端1: DoS攻击数据较多
            data = np.random.normal(0.7, 0.2, (n_samples, n_features))
            labels = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.1, 0.6, 0.1, 0.1, 0.1])
        elif self.data_distribution == "probe_heavy":
            # 客户端2: 探测攻击数据较多
            data = np.random.normal(0.5, 0.3, (n_samples, n_features))
            labels = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.1, 0.1, 0.6, 0.1, 0.1])
        else:
            # 客户端3: 平衡数据分布
            data = np.random.normal(0.6, 0.25, (n_samples, n_features))
            labels = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.2, 0.2, 0.2, 0.2, 0.2])
        
        return data.astype(np.float32), labels.astype(np.int64)
    
    def _generate_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """生成测试数据"""
        np.random.seed(999)
        n_samples = 50
        n_features = 41
        
        data = np.random.normal(0.6, 0.25, (n_samples, n_features))
        labels = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.2, 0.2, 0.2, 0.2, 0.2])
        
        return data.astype(np.float32), labels.astype(np.int64)
    
    def _load_real_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """加载真实网络入侵检测数据
        
        根据客户端ID和数据分布类型，从处理过的数据集中选择合适的数据子集
        支持三种数据分布策略：DoS重、探测重、平衡分布
        
        Returns:
            Tuple[np.ndarray, np.ndarray]: 特征数据X和标签数据y
        """
        try:
            # 根据客户端ID分配不同的数据文件，确保数据多样性
            client_num = int(self.client_id.split('_')[-1])
            data_files = [
                "src/dataset/processed_dataset/all.csv",
                "src/dataset/processed_dataset/of_0000000000000001.csv",
                "src/dataset/processed_dataset/of_0000000000000002.csv",
                "src/dataset/processed_dataset/of_0000000000000003.csv"
            ]
            
            # 为不同客户端选择不同的数据文件，实现数据分布
            file_index = (client_num - 1) % len(data_files)
            data_path = data_files[min(file_index, len(data_files)-1)]
            
            print(f"📁 客户端 {self.client_id} 正在加载真实数据: {data_path}")
            
            # 加载CSV数据文件
            df = pd.read_csv(data_path)
            
            # 根据数据分布类型选择不同的数据子集，模拟真实场景
            if self.data_distribution == "dos_heavy":
                # DoS攻击数据较多 - 主要选择攻击类型的数据
                target_label = 1  # Attack
                df_filtered = df[df['Binary Label'] == target_label].head(1000)
                if len(df_filtered) < 500:
                    # 如果攻击数据不够，补充正常数据保持平衡
                    normal_data = df[df['Binary Label'] == 0].head(500 - len(df_filtered))
                    df_filtered = pd.concat([df_filtered, normal_data])
            elif self.data_distribution == "probe_heavy":
                # 探测攻击数据较多 - 选择网络流量特征异常的数据
                # 计算流量比率作为探测攻击的指标
                df['traffic_ratio'] = df['Received Bytes'] / (df['Sent Bytes'] + 1)
                high_ratio_data = df[df['traffic_ratio'] > 2].head(600)
                normal_data = df[df['Binary Label'] == 0].head(400)
                df_filtered = pd.concat([high_ratio_data, normal_data])
            else:
                # 平衡数据分布 - 随机采样保持正常/攻击比例
                df_filtered = df.sample(n=min(1000, len(df)), random_state=42)
            
            # 定义网络流量相关的特征列，用于入侵检测
            feature_columns = [
                'Port Number', 'Received Packets', 'Received Bytes', 'Sent Bytes', 'Sent Packets',
                'Port alive Duration (S)', 'Packets Rx Dropped', 'Packets Tx Dropped',
                'Packets Rx Errors', 'Packets Tx Errors', 'Delta Received Packets',
                'Delta Received Bytes', 'Delta Sent Bytes', 'Delta Sent Packets',
                'Delta Port alive Duration (S)', 'Delta Packets Rx Dropped',
                'Delta Packets Tx Dropped', 'Delta Packets Rx Errors', 'Delta Packets Tx Errors',
                'Connection Point', 'Total Load/Rate', 'Total Load/Latest', 'Unknown Load/Rate',
                'Unknown Load/Latest', 'Latest bytes counter', 'Table ID', 'Active Flow Entries',
                'Packets Looked Up', 'Packets Matched', 'Max Size'
            ]
            
            # 确保所有特征列都存在，处理数据格式变化
            available_features = [col for col in feature_columns if col in df_filtered.columns]
            
            if len(available_features) == 0:
                # 如果没有找到预期特征列，使用基础统计特征作为备选
                print(f"⚠️  未找到预期特征列，使用基础统计特征")
                df_filtered['port_num'] = df_filtered['Port Number']
                df_filtered['total_bytes'] = df_filtered['Received Bytes'] + df_filtered['Sent Bytes']
                df_filtered['total_packets'] = df_filtered['Received Packets'] + df_filtered['Sent Packets']
                df_filtered['duration'] = df_filtered['Port alive Duration (S)']
                
                available_features = ['port_num', 'total_bytes', 'total_packets', 'duration']
            
            # 提取特征和标签数据
            X = df_filtered[available_features].values
            y = df_filtered['Binary Label'].values
            
            # 标准化特征数据，确保不同量级的特征能够公平比较
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            print(f"✅ 客户端 {self.client_id} 成功加载真实数据: {X_scaled.shape[0]} 样本, {X_scaled.shape[1]} 特征")
            print(f"📊 数据分布: {np.bincount(y)}")
            
            return X_scaled.astype(np.float32), y.astype(np.int64)
            
        except Exception as e:
            # 真实数据加载失败时的降级处理
            print(f"❌ 客户端 {self.client_id} 加载真实数据失败: {e}")
            print("🔄 回退到模拟数据生成")
            return self._generate_synthetic_data()
    
    def _split_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """从训练数据中分割测试集"""
        try:
            # 使用真实数据的20%作为测试集
            from sklearn.model_selection import train_test_split
            
            X_train, X_test, y_train, y_test = train_test_split(
                self.train_data, self.train_labels, 
                test_size=0.2, random_state=42, stratify=self.train_labels
            )
            
            # 更新训练数据
            self.train_data = X_train
            self.train_labels = y_train
            
            print(f"✅ 测试数据分割完成: 训练集 {len(X_train)} 样本, 测试集 {len(X_test)} 样本")
            return X_test.astype(np.float32), y_test.astype(np.int64)
            
        except Exception as e:
            print(f"❌ 测试数据分割失败: {e}")
            print("🔄 回退到模拟测试数据生成")
            return self._generate_test_data()
    
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """获取模型参数"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters: List[np.ndarray]):
        """设置模型参数"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """训练模型"""
        # 设置全局模型参数
        self.set_parameters(parameters)
        
        # 获取训练配置
        learning_rate = config.get("learning_rate", 0.01)
        batch_size = config.get("batch_size", 32)
        epochs = config.get("epochs", 1)
        server_round = config.get("server_round", 1)
        
        # 更新当前轮次
        self.current_round = server_round
        
        # 转换为PyTorch张量
        train_data = torch.tensor(self.train_data)
        train_labels = torch.tensor(self.train_labels)
        
        # 训练模型
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(train_data)
            loss = criterion(outputs, train_labels)
            loss.backward()
            optimizer.step()
        
        # 记录训练历史
        self.training_history.append({
            "round": server_round,
            "loss": loss.item(),
            "samples": len(self.train_data),
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
        print(f"🔄 客户端 {self.client_id} 完成第 {server_round} 轮训练，损失: {loss.item():.4f}")
        
        # 返回更新后的参数
        return self.get_parameters({}), len(self.train_data), {
            "client_id": self.client_id,
            "loss": loss.item(),
            "samples_trained": len(self.train_data),
            "data_distribution": self.data_distribution
        }
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        """评估模型"""
        self.set_parameters(parameters)
        
        # 转换为PyTorch张量
        test_data = torch.tensor(self.test_data)
        test_labels = torch.tensor(self.test_labels)
        
        # 评估模型
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(test_data)
            predictions = torch.argmax(outputs, dim=1)
            
            # 计算损失
            criterion = nn.CrossEntropyLoss()
            loss = criterion(outputs, test_labels)
            
            # 计算准确率
            accuracy = accuracy_score(test_labels.numpy(), predictions.numpy())
            
            # 计算其他指标
            if len(np.unique(test_labels.numpy())) > 1:
                f1 = f1_score(test_labels.numpy(), predictions.numpy(), average='weighted')
                precision = precision_score(test_labels.numpy(), predictions.numpy(), average='weighted')
                recall = recall_score(test_labels.numpy(), predictions.numpy(), average='weighted')
            else:
                f1 = precision = recall = 0.0
        
        print(f"📊 客户端 {self.client_id} 评估结果 - 准确率: {accuracy:.4f}, 损失: {loss.item():.4f}")
        
        return float(loss.item()), len(self.test_data), {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "client_id": self.client_id,
            "data_distribution": self.data_distribution
        }
    
    def save_received_model(self, parameters: List[np.ndarray]):
        """保存接收到的最终模型"""
        try:
            # 创建模型实例
            model = SimpleNet(input_dim=self.train_data.shape[1], num_classes=2)
            
            # 设置模型参数
            params_dict = zip(model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            model.load_state_dict(state_dict, strict=True)
            
            # 保存模型
            model_path = f"client_{self.client_id}_final_model.pth"
            torch.save({
                'model_state_dict': model.state_dict(),
                'client_id': self.client_id,
                'data_distribution': self.data_distribution,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'model_source': 'federated_server'
            }, model_path)
            
            self.final_model_received = True
            print(f"✅ 客户端 {self.client_id} 已保存最终模型到: {model_path}")
            
            # 验证模型
            self.validate_received_model(model)
            
        except Exception as e:
            print(f"❌ 客户端 {self.client_id} 保存模型失败: {e}")
    
    def validate_received_model(self, model: SimpleNet):
        """验证接收到的模型性能"""
        try:
            model.eval()
            test_data = torch.tensor(self.test_data)
            test_labels = torch.tensor(self.test_labels)
            
            with torch.no_grad():
                outputs = model(test_data)
                predictions = torch.argmax(outputs, dim=1)
                
                # 计算指标
                accuracy = accuracy_score(test_labels.numpy(), predictions.numpy())
                f1 = f1_score(test_labels.numpy(), predictions.numpy(), average='weighted')
                precision = precision_score(test_labels.numpy(), predictions.numpy(), average='weighted')
                recall = recall_score(test_labels.numpy(), predictions.numpy(), average='weighted')
            
            print(f"📊 客户端 {self.client_id} 模型验证结果:")
            print(f"  - 准确率: {accuracy:.4f}")
            print(f"  - F1分数: {f1:.4f}")
            print(f"  - 精确率: {precision:.4f}")
            print(f"  - 召回率: {recall:.4f}")
            
            # 保存验证结果
            validation_result = {
                "client_id": self.client_id,
                "accuracy": accuracy,
                "f1_score": f1,
                "precision": precision,
                "recall": recall,
                "test_samples": len(self.test_data),
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
                "data_distribution": self.data_distribution
            }
            
            validation_file = f"client_{self.client_id}_validation.json"
            with open(validation_file, 'w') as f:
                json.dump(validation_result, f, indent=2)
            
            print(f"💾 验证结果已保存到: {validation_file}")
            
        except Exception as e:
            print(f"❌ 客户端 {self.client_id} 模型验证失败: {e}")

if __name__ == "__main__":
    # 测试客户端
    client = FederatedLearningClient("test_client", "balanced")
    print(f"客户端测试完成: {client.client_id}")
    
    # 测试参数获取
    params = client.get_parameters({})
    print(f"模型参数数量: {len(params)}")
    print(f"第一个参数形状: {params[0].shape if params else '无参数'}")