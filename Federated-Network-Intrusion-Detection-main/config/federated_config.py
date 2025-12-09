#!/usr/bin/env python3
"""
联邦学习系统配置文件
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class FederatedConfig:
    """联邦学习配置类"""
    
    # 基础配置
    num_rounds: int = 5
    num_clients: int = 3
    min_available_clients: int = 2
    
    # 模型配置
    model_type: str = "simple_net"  # simple_net, xgboost, tabnet
    input_dim: int = 41  # NSL-KDD数据集特征维度
    hidden_dim: int = 128
    output_dim: int = 5  # 5类攻击类型
    
    # 训练配置
    batch_size: int = 32
    learning_rate: float = 0.001
    local_epochs: int = 1
    
    # 数据分布配置
    data_distribution: str = "mixed"  # balanced, mixed, imbalanced
    data_path: str = "data/nsl-kdd/"
    
    # 服务器配置
    server_address: str = "localhost:8080"
    server_host: str = "localhost"
    server_port: int = 8080
    
    # 模型保存配置
    model_save_path: str = "models/saved_models/"
    checkpoint_path: str = "models/checkpoints/"
    final_model_name: str = "final_model.pth"
    
    # 日志配置
    log_level: str = "INFO"
    log_file: str = "logs/federated_learning.log"
    
    # 验证配置
    validation_enabled: bool = True
    validation_threshold: float = 0.7
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "num_rounds": self.num_rounds,
            "num_clients": self.num_clients,
            "min_available_clients": self.min_available_clients,
            "model_type": self.model_type,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "local_epochs": self.local_epochs,
            "data_distribution": self.data_distribution,
            "data_path": self.data_path,
            "server_address": self.server_address,
            "server_host": self.server_host,
            "server_port": self.server_port,
            "model_save_path": self.model_save_path,
            "checkpoint_path": self.checkpoint_path,
            "final_model_name": self.final_model_name,
            "log_level": self.log_level,
            "log_file": self.log_file,
            "validation_enabled": self.validation_enabled,
            "validation_threshold": self.validation_threshold
        }

# 默认配置实例
DEFAULT_CONFIG = FederatedConfig()

def load_config(config_path: Optional[str] = None) -> FederatedConfig:
    """加载配置文件"""
    if config_path and os.path.exists(config_path):
        try:
            import json
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            return FederatedConfig(**config_data)
        except Exception as e:
            print(f"加载配置文件失败: {e}，使用默认配置")
    
    return DEFAULT_CONFIG

def save_config(config: FederatedConfig, config_path: str):
    """保存配置文件"""
    try:
        import json
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(config.to_dict(), f, indent=2)
        print(f"配置已保存到: {config_path}")
    except Exception as e:
        print(f"保存配置文件失败: {e}")

# 数据分布类型
DATA_DISTRIBUTIONS = {
    "balanced": "均衡分布",
    "mixed": "混合分布",
    "imbalanced": "非均衡分布",
    "dos_heavy": "DoS攻击偏重",
    "probe_heavy": "探测攻击偏重",
    "r2l_heavy": "远程到本地攻击偏重",
    "u2r_heavy": "用户到根攻击偏重"
}

# 模型类型
MODEL_TYPES = {
    "simple_net": "简单神经网络",
    "xgboost": "XGBoost模型",
    "tabnet": "TabNet模型"
}