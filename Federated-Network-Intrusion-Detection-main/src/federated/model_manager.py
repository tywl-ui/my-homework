"""
联邦学习模型分发管理器

该模块负责联邦学习训练完成后模型的保存、分发和验证管理。
主要功能包括：
1. 保存训练完成的最终模型
2. 创建模型分发包供客户端下载
3. 管理客户端模型验证流程
4. 收集和汇总客户端验证结果
5. 清理分发过程中产生的临时文件

核心类ModelDistributionManager提供了完整的模型生命周期管理功能，
确保模型能够安全、高效地分发给各个客户端节点。
"""

import os
import json
import time
import torch
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass
from pathlib import Path

@dataclass
class ModelDistributionConfig:
    """模型分发配置类
    
    使用dataclass装饰器自动生成初始化方法，
    包含模型分发过程中的所有配置参数。
    
    Attributes:
        model_path: 模型保存路径
        distribution_path: 分发信息文件路径
        validation_required: 是否需要客户端验证
        max_clients: 最大客户端数量
        distribution_timeout: 分发超时时间（秒）
    """
    model_path: str
    distribution_path: str = "final_model_distribution.json"
    validation_required: bool = True
    max_clients: int = 3
    distribution_timeout: int = 300  # 5分钟

class ModelDistributionManager:
    """模型分发管理器
    
    负责管理联邦学习模型的整个分发生命周期，包括：
    - 模型保存和版本管理
    - 分发包创建和状态跟踪
    - 客户端验证结果收集
    - 分发过程监控和超时处理
    - 临时文件清理
    
    该管理器确保模型能够安全、可靠地分发给所有参与联邦学习的客户端节点。
    """
    
    def __init__(self, config: ModelDistributionConfig):
        """初始化模型分发管理器
        
        Args:
            config: 模型分发配置对象
        """
        self.config = config
        # 初始化分发状态字典，跟踪整个分发过程
        self.distribution_status = {
            'model_saved': False,      # 模型是否已保存
            'distribution_ready': False,  # 分发包是否准备就绪
            'clients_notified': [],    # 已通知的客户端列表
            'validation_results': {},  # 客户端验证结果
            'distribution_timestamp': None  # 分发时间戳
        }
    
    def save_final_model(self, model: torch.nn.Module, training_history: Dict, 
                        experiment_info: Dict) -> bool:
        """保存训练完成的最终模型
        
        将训练完成的模型保存到指定路径，同时保存训练历史、实验信息等元数据。
        保存的模型文件包含完整的模型状态字典，可以用于后续的推理和继续训练。
        
        Args:
            model: 训练完成的PyTorch模型
            training_history: 训练历史记录，包含损失、准确率等指标
            experiment_info: 实验信息，如数据集、超参数等
            
        Returns:
            bool: 模型保存成功返回True，失败返回False
        """
        try:
            # 创建模型保存目录（如果不存在）
            model_dir = Path(self.config.model_path).parent
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存模型及相关信息
            torch.save({
                'model_state_dict': model.state_dict(),  # 模型参数
                'model_architecture': model.__class__.__name__,  # 模型架构名称
                'training_history': training_history,    # 训练历史
                'experiment_info': experiment_info,      # 实验信息
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),  # 保存时间
                'total_parameters': sum(p.numel() for p in model.parameters())  # 参数总量
            }, self.config.model_path)
            
            self.distribution_status['model_saved'] = True
            print(f"✅ 最终模型已保存到: {self.config.model_path}")
            return True
            
        except Exception as e:
            print(f"❌ 保存最终模型失败: {e}")
            return False
    
    def create_distribution_package(self, model_parameters: List[np.ndarray]) -> bool:
        """创建模型分发包
        
        创建包含模型信息和参数的分发包，供客户端下载和使用。
        分发包包含模型路径、参数形状、分发时间等关键信息。
        
        Args:
            model_parameters: 模型参数列表，每个参数是一个numpy数组
            
        Returns:
            bool: 分发包创建成功返回True，失败返回False
        """
        try:
            # 检查模型是否已保存
            if not self.distribution_status['model_saved']:
                print("⚠️  模型尚未保存，无法创建分发包")
                return False
            
            # 创建分发信息字典
            distribution_info = {
                'model_available': True,  # 模型可用标志
                'model_path': self.config.model_path,  # 模型文件路径
                'model_parameters_shape': [param.shape for param in model_parameters],  # 参数形状
                'distribution_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),  # 分发时间
                'expected_clients': self.config.max_clients,  # 期望的客户端数量
                'validation_required': self.config.validation_required,  # 是否需要验证
                'distribution_timeout': self.config.distribution_timeout  # 超时时间
            }
            
            # 保存分发信息到JSON文件
            with open(self.config.distribution_path, 'w', encoding='utf-8') as f:
                json.dump(distribution_info, f, indent=2, ensure_ascii=False)
            
            # 更新分发状态
            self.distribution_status['distribution_ready'] = True
            self.distribution_status['distribution_timestamp'] = time.time()
            
            print(f"✅ 模型分发包已创建: {self.config.distribution_path}")
            return True
            
        except Exception as e:
            print(f"❌ 创建模型分发包失败: {e}")
            return False
    
    def wait_for_client_validation(self, timeout: Optional[int] = None) -> Dict:
        """等待客户端验证完成
        
        阻塞等待客户端完成模型验证，收集验证结果。
        会定期检查客户端验证文件，直到所有客户端完成验证或超时。
        
        Args:
            timeout: 超时时间（秒），如果为None则使用配置中的默认超时时间
            
        Returns:
            Dict: 客户端验证结果字典，键为客户端ID，值为验证结果
        """
        if timeout is None:
            timeout = self.config.distribution_timeout
        
        start_time = time.time()
        validation_results = {}
        
        print(f"⏳ 等待客户端验证完成 (超时: {timeout}秒)...")
        
        while time.time() - start_time < timeout:
            # 查找客户端验证文件（格式：client_*_validation.json）
            validation_files = list(Path('.').glob('client_*_validation.json'))
            
            # 处理每个验证文件
            for validation_file in validation_files:
                # 从文件名提取客户端ID
                client_id = validation_file.stem.replace('_validation', '')
                if client_id not in validation_results:
                    try:
                        # 读取验证结果
                        with open(validation_file, 'r') as f:
                            result = json.load(f)
                        validation_results[client_id] = result
                        print(f"✅ 收到客户端 {client_id} 的验证结果")
                    except Exception as e:
                        print(f"❌ 读取客户端 {client_id} 验证结果失败: {e}")
            
            # 检查是否所有客户端都已完成验证
            if len(validation_results) >= self.config.max_clients:
                break
            
            time.sleep(2)  # 每2秒检查一次
        
        # 保存验证结果到状态字典
        self.distribution_status['validation_results'] = validation_results
        
        # 输出验证结果摘要
        if validation_results:
            print(f"📊 模型分发验证完成:")
            for client_id, result in validation_results.items():
                print(f"  - {client_id}: 准确率={result.get('accuracy', 'N/A'):.4f}, "
                      f"F1={result.get('f1_score', 'N/A'):.4f}")
        else:
            print("⚠️  未收到客户端验证结果")
        
        return validation_results
    
    def get_distribution_summary(self) -> Dict:
        """获取分发摘要信息
        
        返回模型分发的完整摘要信息，包括配置、状态和汇总数据。
        
        Returns:
            Dict: 包含分发配置、状态和汇总信息的字典
        """
        return {
            'distribution_config': {
                'model_path': self.config.model_path,
                'max_clients': self.config.max_clients,
                'validation_required': self.config.validation_required
            },
            'distribution_status': self.distribution_status,
            'summary': {
                'model_saved': self.distribution_status['model_saved'],
                'distribution_ready': self.distribution_status['distribution_ready'],
                'clients_completed_validation': len(self.distribution_status['validation_results']),
                'total_validation_accuracy': np.mean([
                    result.get('accuracy', 0) 
                    for result in self.distribution_status['validation_results'].values()
                ]) if self.distribution_status['validation_results'] else 0
            }
        }
    
    def cleanup_distribution_files(self):
        """清理分发过程中产生的临时文件
        
        删除模型分发过程中创建的所有临时文件，包括：
        - 分发信息文件
        - 客户端验证文件
        - 临时模型文件
        
        清理操作在分发完成后执行，释放磁盘空间并保持环境整洁。
        """
        try:
            # 定义需要清理的文件列表
            files_to_remove = [
                self.config.distribution_path,  # 分发信息文件
                'final_model.pth'               # 临时模型文件
            ]
            
            # 删除指定的文件
            for file_path in files_to_remove:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"🧹 已清理文件: {file_path}")
            
            # 清理客户端验证文件
            validation_files = list(Path('.').glob('client_*_validation.json'))
            for validation_file in validation_files:
                os.remove(validation_file)
                print(f"🧹 已清理验证文件: {validation_file}")
            
            print("✅ 分发文件清理完成")
            
        except Exception as e:
            print(f"⚠️  清理分发文件时出错: {e}")

def create_model_distribution_manager(model_path: str = "final_model.pth", 
                                    max_clients: int = 3) -> ModelDistributionManager:
    """创建模型分发管理器实例的便捷函数
    
    Args:
        model_path: 模型保存路径，默认为"final_model.pth"
        max_clients: 最大客户端数量，默认为3
        
    Returns:
        ModelDistributionManager: 配置好的模型分发管理器实例
    """
    config = ModelDistributionConfig(
        model_path=model_path,
        max_clients=max_clients
    )
    return ModelDistributionManager(config)

if __name__ == "__main__":
    # 测试模型分发管理器
    manager = create_model_distribution_manager()
    print("模型分发管理器已创建")
    print(f"配置信息: {manager.config}")
    print(f"当前状态: {manager.get_distribution_summary()}")