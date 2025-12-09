import json
import time
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from pathlib import Path

class ModelValidator:
    """模型验证器 - 用于验证接收到的模型性能"""
    
    def __init__(self, client_id: str):
        self.client_id = client_id
        self.validation_history = []
        self.validation_threshold = {
            'accuracy': 0.7,      # 最低准确率要求
            'f1_score': 0.6,      # 最低F1分数要求
            'precision': 0.65,     # 最低精确率要求
            'recall': 0.65         # 最低召回率要求
        }
    
    def validate_model(self, model: torch.nn.Module, test_data: np.ndarray, 
                      test_labels: np.ndarray, save_results: bool = True) -> Dict:
        """验证模型性能"""
        try:
            # 确保数据格式正确
            if isinstance(test_data, np.ndarray):
                test_data = torch.tensor(test_data, dtype=torch.float32)
            if isinstance(test_labels, np.ndarray):
                test_labels = torch.tensor(test_labels, dtype=torch.long)
            
            # 设置模型为评估模式
            model.eval()
            
            with torch.no_grad():
                # 前向传播
                outputs = model(test_data)
                
                # 获取预测结果
                if len(outputs.shape) > 1:
                    predictions = torch.argmax(outputs, dim=1)
                else:
                    predictions = (outputs > 0.5).long()
                
                # 转换为numpy数组
                y_true = test_labels.numpy()
                y_pred = predictions.numpy()
            
            # 计算各项指标
            metrics = self._calculate_metrics(y_true, y_pred)
            
            # 验证结果
            validation_result = {
                'client_id': self.client_id,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'metrics': metrics,
                'validation_passed': self._check_validation_criteria(metrics),
                'test_samples': len(test_data),
                'model_architecture': model.__class__.__name__
            }
            
            # 保存验证结果
            if save_results:
                self._save_validation_result(validation_result)
                self.validation_history.append(validation_result)
            
            # 打印验证结果
            self._print_validation_results(validation_result)
            
            return validation_result
            
        except Exception as e:
            error_result = {
                'client_id': self.client_id,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'error': str(e),
                'validation_passed': False,
                'test_samples': len(test_data) if 'test_data' in locals() else 0
            }
            
            if save_results:
                self._save_validation_result(error_result)
            
            print(f"❌ 模型验证失败: {e}")
            return error_result
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """计算评估指标"""
        try:
            # 计算各项指标
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # 计算类别分布
            unique, counts = np.unique(y_pred, return_counts=True)
            class_distribution = dict(zip(unique.tolist(), counts.tolist()))
            
            return {
                'accuracy': float(accuracy),
                'f1_score': float(f1),
                'precision': float(precision),
                'recall': float(recall),
                'class_distribution': class_distribution,
                'total_predictions': len(y_pred)
            }
            
        except Exception as e:
            print(f"⚠️  计算指标时出错: {e}")
            return {
                'accuracy': 0.0,
                'f1_score': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'class_distribution': {},
                'total_predictions': len(y_true),
                'calculation_error': str(e)
            }
    
    def _check_validation_criteria(self, metrics: Dict) -> bool:
        """检查验证标准"""
        try:
            return (
                metrics['accuracy'] >= self.validation_threshold['accuracy'] and
                metrics['f1_score'] >= self.validation_threshold['f1_score'] and
                metrics['precision'] >= self.validation_threshold['precision'] and
                metrics['recall'] >= self.validation_threshold['recall']
            )
        except Exception as e:
            print(f"⚠️  检查验证标准时出错: {e}")
            return False
    
    def _save_validation_result(self, result: Dict):
        """保存验证结果"""
        try:
            # 创建文件名
            filename = f"{self.client_id}_validation.json"
            
            # 保存到文件
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            print(f"✅ 验证结果已保存到: {filename}")
            
        except Exception as e:
            print(f"⚠️  保存验证结果失败: {e}")
    
    def _print_validation_results(self, result: Dict):
        """打印验证结果"""
        print(f"\n📊 {self.client_id} 模型验证结果:")
        
        if 'error' in result:
            print(f"❌ 验证失败: {result['error']}")
            return
        
        metrics = result['metrics']
        print(f"  - 准确率: {metrics['accuracy']:.4f}")
        print(f"  - F1分数: {metrics['f1_score']:.4f}")
        print(f"  - 精确率: {metrics['precision']:.4f}")
        print(f"  - 召回率: {metrics['recall']:.4f}")
        print(f"  - 测试样本数: {metrics['total_predictions']}")
        
        if 'class_distribution' in metrics:
            print(f"  - 预测类别分布: {metrics['class_distribution']}")
        
        validation_status = "✅ 通过" if result['validation_passed'] else "❌ 未通过"
        print(f"  - 验证状态: {validation_status}")
        
        # 显示未通过的指标
        if not result['validation_passed']:
            failed_criteria = []
            for metric, threshold in self.validation_threshold.items():
                if metrics[metric] < threshold:
                    failed_criteria.append(f"{metric} ({metrics[metric]:.4f} < {threshold})")
            if failed_criteria:
                print(f"  - 未达标指标: {', '.join(failed_criteria)}")
    
    def get_validation_history(self) -> List[Dict]:
        """获取验证历史"""
        return self.validation_history
    
    def update_validation_thresholds(self, thresholds: Dict):
        """更新验证阈值"""
        self.validation_threshold.update(thresholds)
        print(f"✅ 验证阈值已更新: {self.validation_threshold}")
    
    def validate_model_from_file(self, model_path: str, test_data: np.ndarray, 
                                 test_labels: np.ndarray) -> Dict:
        """从文件加载模型并验证"""
        try:
            # 加载模型
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 创建模型实例
            from federated_client import SimpleNet
            model = SimpleNet()
            
            # 加载模型参数
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print(f"✅ 模型已从文件加载: {model_path}")
            
            # 验证模型
            return self.validate_model(model, test_data, test_labels)
            
        except Exception as e:
            error_result = {
                'client_id': self.client_id,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'error': f"模型加载失败: {str(e)}",
                'validation_passed': False,
                'model_path': model_path
            }
            
            self._save_validation_result(error_result)
            print(f"❌ 模型文件验证失败: {e}")
            return error_result

def create_model_validator(client_id: str) -> ModelValidator:
    """创建模型验证器实例"""
    return ModelValidator(client_id)

def batch_validate_models(client_ids: List[str], model_paths: List[str], 
                         test_data: np.ndarray, test_labels: np.ndarray) -> Dict:
    """批量验证多个模型"""
    results = {}
    
    for client_id, model_path in zip(client_ids, model_paths):
        print(f"\n🔍 开始验证客户端 {client_id} 的模型...")
        
        validator = create_model_validator(client_id)
        result = validator.validate_model_from_file(model_path, test_data, test_labels)
        
        results[client_id] = result
    
    # 汇总结果
    summary = {
        'total_models': len(results),
        'passed_models': sum(1 for r in results.values() if r.get('validation_passed', False)),
        'failed_models': sum(1 for r in results.values() if not r.get('validation_passed', False)),
        'average_accuracy': np.mean([r['metrics']['accuracy'] for r in results.values() 
                                   if 'metrics' in r]),
        'average_f1_score': np.mean([r['metrics']['f1_score'] for r in results.values() 
                                    if 'metrics' in r])
    }
    
    print(f"\n📈 批量验证完成:")
    print(f"  - 总模型数: {summary['total_models']}")
    print(f"  - 通过验证: {summary['passed_models']}")
    print(f"  - 未通过验证: {summary['failed_models']}")
    print(f"  - 平均准确率: {summary['average_accuracy']:.4f}")
    print(f"  - 平均F1分数: {summary['average_f1_score']:.4f}")
    
    return {'individual_results': results, 'summary': summary}

if __name__ == "__main__":
    # 测试模型验证器
    print("模型验证器测试")
    validator = create_model_validator("test_client")
    print(f"验证器已创建: {validator.client_id}")
    print(f"验证阈值: {validator.validation_threshold}")