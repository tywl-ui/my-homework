#!/usr/bin/env python3
"""
联邦学习服务端 - 模拟模式版本
支持模型分发功能
"""

import flwr as fl
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from collections import OrderedDict
import json
import time
import os
from pathlib import Path
import threading
import queue

# 导入模型定义
from src.models.simple_net import SimpleNet

class FederatedLearningServer(fl.server.strategy.FedAvg):
    """联邦学习服务端 - 基于FedAvg策略"""
    
    def __init__(self, 
                 num_clients: int = 3,
                 num_rounds: int = 5,
                 fraction_fit: float = 1.0,
                 fraction_evaluate: float = 1.0,
                 min_fit_clients: int = 2,
                 min_evaluate_clients: int = 2,
                 min_available_clients: int = 2,
                 enable_model_distribution: bool = False,
                 model_distribution_queue: Optional[queue.Queue] = None):
        """
        初始化联邦学习服务端
        
        Args:
            num_clients: 客户端数量
            num_rounds: 训练轮次
            fraction_fit: 参与训练的客户端比例
            fraction_evaluate: 参与评估的客户端比例
            min_fit_clients: 最小训练客户端数
            min_evaluate_clients: 最小评估客户端数
            min_available_clients: 最小可用客户端数
            enable_model_distribution: 是否启用模型分发功能
            model_distribution_queue: 模型分发队列，用于异步通知
        """
        self.num_clients = num_clients
        self.num_rounds = num_rounds
        self.enable_model_distribution = enable_model_distribution
        self.model_distribution_queue = model_distribution_queue
        self.current_round = 0
        self.training_history = []
        self.client_metrics = {}
        self.final_model_parameters = None
        self.model_distribution_completed = False
        
        # 初始化全局模型
        # 假设输入维度为30（基于实际数据集的特征数量）
        self.global_model = SimpleNet(input_dim=30, num_classes=2)
        
        # 初始化模型参数
        self.initial_parameters = self._get_initial_parameters()
        
        # 调用父类构造函数
        super().__init__(
            fraction_fit=fraction_fit,
            fraction_evaluate=fraction_evaluate,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            initial_parameters=self.initial_parameters,
            evaluate_fn=self._evaluate_fn,
            on_fit_config_fn=self._on_fit_config_fn,
            on_evaluate_config_fn=self._on_evaluate_config_fn
        )
        
        print(f"✅ 联邦学习服务端初始化完成")
        print(f"📊 客户端数量: {num_clients}")
        print(f"🔄 训练轮次: {num_rounds}")
        print(f"📤 模型分发功能: {'启用' if enable_model_distribution else '禁用'}")
        print(f"🧠 全局模型结构: {self.global_model}")
    
    def _get_initial_parameters(self) -> List[np.ndarray]:
        """获取初始模型参数"""
        # 返回全局模型的初始参数
        return [val.cpu().numpy() for _, val in self.global_model.state_dict().items()]
    
    def _evaluate_fn(self, server_round: int, parameters: List[np.ndarray], client_configs: Dict) -> Optional[Tuple[float, Dict]]:
        """
        全局模型评估函数
        
        Args:
            server_round: 当前训练轮次
            parameters: 模型参数
            client_configs: 客户端配置
            
        Returns:
            Optional[Tuple[float, Dict]]: 评估损失和指标字典
        """
        try:
            # 更新全局模型参数
            self._update_global_model(parameters)
            
            # 创建测试数据集（这里使用模拟数据）
            # 在实际应用中，应该使用真实的测试数据
            test_data, test_labels = self._create_test_data()
            
            # 评估模型
            self.global_model.eval()
            with torch.no_grad():
                # 前向传播
                outputs = self.global_model(torch.tensor(test_data, dtype=torch.float32))
                predictions = torch.argmax(outputs, dim=1)
                
                # 计算损失
                criterion = nn.CrossEntropyLoss()
                test_labels_tensor = torch.tensor(test_labels, dtype=torch.long)
                loss = criterion(outputs, test_labels_tensor)
                
                # 计算准确率
                accuracy = (predictions == test_labels_tensor).float().mean().item()
            
            # 记录评估结果
            eval_result = {
                "loss": loss.item(),
                "accuracy": accuracy,
                "server_round": server_round,
                "test_samples": len(test_data),
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            self.training_history.append(eval_result)
            
            print(f"📊 服务端第 {server_round} 轮评估结果:")
            print(f"  - 损失: {loss.item():.4f}")
            print(f"  - 准确率: {accuracy:.4f}")
            
            return loss.item(), {"accuracy": accuracy}
            
        except Exception as e:
            print(f"❌ 服务端评估失败: {e}")
            return None
    
    def _update_global_model(self, parameters: List[np.ndarray]):
        """更新全局模型参数"""
        try:
            # 将参数列表转换为状态字典
            state_dict = self._parameters_to_state_dict(parameters)
            # 加载到全局模型
            self.global_model.load_state_dict(state_dict, strict=True)
            print(f"� 全局模型参数已更新")
        except Exception as e:
            print(f"❌ 更新全局模型失败: {e}")
    
    def _parameters_to_state_dict(self, parameters: List[np.ndarray]) -> OrderedDict:
        """将参数列表转换为PyTorch状态字典"""
        state_dict = OrderedDict()
        param_keys = list(self.global_model.state_dict().keys())
        
        for i, (key, param) in enumerate(zip(param_keys, parameters)):
            state_dict[key] = torch.tensor(param)
        
        return state_dict
    
    def _create_test_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """创建测试数据集（模拟数据）"""
        np.random.seed(42)  # 确保结果可重现
        
        # 生成100个测试样本
        n_samples = 100
        n_features = 30  # 与模型输入维度匹配
        
        # 生成正常流量数据（类别0）
        normal_data = np.random.normal(0.3, 0.1, (n_samples // 2, n_features))
        normal_labels = np.zeros(n_samples // 2)
        
        # 生成攻击流量数据（类别1）
        attack_data = np.random.normal(0.7, 0.2, (n_samples // 2, n_features))
        attack_labels = np.ones(n_samples // 2)
        
        # 合并数据
        test_data = np.vstack([normal_data, attack_data])
        test_labels = np.hstack([normal_labels, attack_labels])
        
        return test_data.astype(np.float32), test_labels.astype(np.int64)
    
    def _on_fit_config_fn(self, server_round: int) -> Dict:
        """配置训练参数"""
        self.current_round = server_round
        
        config = {
            "learning_rate": 0.01,  # 学习率
            "batch_size": 32,        # 批次大小
            "epochs": 1,             # 本地训练轮次
            "server_round": server_round,  # 服务端轮次
            "current_round": server_round,  # 当前轮次
            "total_rounds": self.num_rounds  # 总轮次
        }
        
        print(f"⚙️  第 {server_round} 轮训练配置: lr={config['learning_rate']}, batch_size={config['batch_size']}")
        
        return config
    
    def _on_evaluate_config_fn(self, server_round: int) -> Dict:
        """配置评估参数"""
        config = {
            "server_round": server_round,
            "current_round": server_round,
            "total_rounds": self.num_rounds
        }
        
        return config
    
    def aggregate_fit(self, server_round: int, results: List, failures: List) -> Tuple[Optional[List[np.ndarray]], Dict]:
        """
        聚合客户端训练结果
        
        Args:
            server_round: 当前训练轮次
            results: 客户端训练结果列表
            failures: 失败的客户端列表
            
        Returns:
            Tuple[Optional[List[np.ndarray]], Dict]: 聚合后的参数和指标
        """
        print(f"📊 开始聚合第 {server_round} 轮训练结果...")
        
        # 调用父类的聚合方法
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            # 记录聚合结果
            num_successful_clients = len(results) - len(failures)
            
            aggregation_result = {
                "server_round": server_round,
                "successful_clients": num_successful_clients,
                "failed_clients": len(failures),
                "total_clients": len(results),
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            self.training_history.append({
                "type": "aggregation",
                "round": server_round,
                **aggregation_result
            })
            
            print(f"✅ 第 {server_round} 轮聚合完成:")
            print(f"  - 成功客户端: {num_successful_clients}/{len(results)}")
            print(f"  - 失败客户端: {len(failures)}")
            
            # 如果是最后一轮，保存最终模型参数
            if server_round == self.num_rounds:
                self.final_model_parameters = aggregated_parameters
                print(f"💾 最终模型参数已保存")
                
                # 如果启用了模型分发，将最终模型加入分发队列
                if self.enable_model_distribution and self.model_distribution_queue:
                    self.model_distribution_queue.put({
                        "type": "final_model",
                        "parameters": aggregated_parameters,
                        "round": server_round,
                        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
                    })
                    print(f"📤 最终模型已加入分发队列")
        
        return aggregated_parameters, aggregated_metrics
    
    def aggregate_evaluate(self, server_round: int, results: List, failures: List) -> Tuple[Optional[float], Dict]:
        """
        聚合客户端评估结果
        
        Args:
            server_round: 当前训练轮次
            results: 客户端评估结果列表
            failures: 失败的客户端列表
            
        Returns:
            Tuple[Optional[float], Dict]: 聚合损失和指标
        """
        print(f"📊 开始聚合第 {server_round} 轮评估结果...")
        
        # 调用父类的聚合方法
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(server_round, results, failures)
        
        if aggregated_metrics:
            # 计算平均指标
            accuracies = []
            f1_scores = []
            precisions = []
            recalls = []
            
            for _, evaluate_metrics in results:
                if evaluate_metrics and isinstance(evaluate_metrics, dict):
                    accuracies.append(evaluate_metrics.get("accuracy", 0.0))
                    f1_scores.append(evaluate_metrics.get("f1_score", 0.0))
                    precisions.append(evaluate_metrics.get("precision", 0.0))
                    recalls.append(evaluate_metrics.get("recall", 0.0))
            
            # 计算平均值
            avg_accuracy = np.mean(accuracies) if accuracies else 0.0
            avg_f1 = np.mean(f1_scores) if f1_scores else 0.0
            avg_precision = np.mean(precisions) if precisions else 0.0
            avg_recall = np.mean(recalls) if recalls else 0.0
            
            # 记录评估指标
            self.client_metrics[server_round] = {
                "average_accuracy": avg_accuracy,
                "average_f1_score": avg_f1,
                "average_precision": avg_precision,
                "average_recall": avg_recall,
                "client_count": len(results),
                "successful_clients": len(results) - len(failures),
                "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
            }
            
            print(f"✅ 第 {server_round} 轮评估聚合完成:")
            print(f"  - 平均准确率: {avg_accuracy:.4f}")
            print(f"  - 平均F1分数: {avg_f1:.4f}")
            print(f"  - 平均精确率: {avg_precision:.4f}")
            print(f"  - 平均召回率: {avg_recall:.4f}")
        
        return aggregated_loss, aggregated_metrics
    
    def get_training_history(self) -> List[Dict]:
        """获取训练历史"""
        return self.training_history
    
    def get_client_metrics(self) -> Dict:
        """获取客户端评估指标"""
        return self.client_metrics
    
    def get_final_model_parameters(self) -> Optional[List[np.ndarray]]:
        """获取最终模型参数"""
        return self.final_model_parameters
    
    def is_model_distribution_completed(self) -> bool:
        """检查模型分发是否完成"""
        return self.model_distribution_completed
    
    def mark_model_distribution_completed(self):
        """标记模型分发完成"""
        self.model_distribution_completed = True
        print(f"✅ 模型分发已完成")

def create_federated_server(num_clients: int = 3, 
                          num_rounds: int = 5,
                          enable_model_distribution: bool = False,
                          model_distribution_queue: Optional[queue.Queue] = None) -> fl.server.Server:
    """
    创建联邦学习服务端
    
    Args:
        num_clients: 客户端数量
        num_rounds: 训练轮次
        enable_model_distribution: 是否启用模型分发功能
        model_distribution_queue: 模型分发队列
        
    Returns:
        fl.server.Server: Flower服务端实例
    """
    # 创建自定义策略
    strategy = FederatedLearningServer(
        num_clients=num_clients,
        num_rounds=num_rounds,
        enable_model_distribution=enable_model_distribution,
        model_distribution_queue=model_distribution_queue
    )
    
    print(f"🚀 正在创建联邦学习服务端...")
    
    # 创建服务端
    server = fl.server.Server(
        client_manager=fl.server.SimpleClientManager(),
        strategy=strategy
    )
    
    print(f"✅ 联邦学习服务端创建完成")
    
    return server

def start_federated_server(server: fl.server.Server, num_rounds: int = 5):
    """
    启动联邦学习服务端
    
    Args:
        server: Flower服务端实例
        num_rounds: 训练轮次
    """
    print(f"� 启动联邦学习服务端，训练 {num_rounds} 轮...")
    
    try:
        # 启动服务端
        fl.server.start_server(
            server=server,
            config=fl.server.ServerConfig(num_rounds=num_rounds)
        )
        
        print(f"✅ 联邦学习训练完成")
        
    except KeyboardInterrupt:
        print(f"⏹️  训练被用户中断")
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        raise

if __name__ == "__main__":
    # 测试服务端
    print(f"🧪 测试联邦学习服务端...")
    
    # 创建服务端
    server = create_federated_server(num_clients=3, num_rounds=5)
    
    # 获取训练历史
    strategy = server.strategy
    history = strategy.get_training_history()
    print(f"训练历史记录数: {len(history)}")
    
    print(f"✅ 服务端测试完成")