# -*- coding: utf-8 -*-
"""
联邦网络入侵检测系统 - 数据预处理管道

负责执行完整的数据预处理流程：数据读取、清洗、格式修复、特征工程和数据分割。
"""

import os
import logging
import pandas as pd

from src.utils.data_preparation import (
    cleanse_data,
    drop_unused_columns,
    fix_bad_column,
    map_labels,
    map_ports,
    split_data,
)

# 端口映射配置
port_mapping = {
    "Port#:1": 1, "Port#:2": 2, "Port#:3": 3, "Port#:4": 4,
    "Port#:5": 5, "Port#:6": 6, "Port#:7": 7, "Port#:8": 8,
    "Port#:9": 9, "Port#:10": 10, "Port#:11": 11, "Port#:12": 12,
    "Port#:13": 13, "Port#:14": 14, "Port#:15": 15, "Port#:16": 16,
    "Port#:17": 17, "Port#:18": 18, "Port#:19": 19, "Port#:20": 20,
}

# 二分类标签映射
binary_labels_mapping = {"Normal": 0, "Attack": 1}

# 多分类标签映射
multi_class_labels_mapping = {
    "Normal": 0,
    "TCP-SYN": 1,
    "Blackhole": 2,
    "Diversion": 3,
    "Overflow": 4,
    "PortScan": 5,
    "UDP Flood": 6,
    "ICMP Flood": 7,
    "HTTP Flood": 8,
    "Slowloris": 9,
}

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def process_data(raw_data_path: str, process_data_path: str, mode: str = "binary", test_size: float = 0.2, random_state: int = 42, save_intermediate: bool = False) -> dict:
    """
    执行完整的数据预处理流程
    
    包括数据加载、清洗、格式修复、特征工程和数据分割步骤。
    
    参数:
        raw_data_path: 原始数据文件路径
        process_data_path: 预处理结果输出目录
        mode: 处理模式，"binary" 或 "multi"
        test_size: 测试集比例
        random_state: 随机种子
        save_intermediate: 是否保存中间结果
        
    返回:
        dict - 包含训练数据、测试数据和元信息的字典
    """
    # 初始化预处理流程
    logger.info("开始数据预处理流程...")
    logger.info(f"原始数据路径: {raw_data_path}")
    logger.info(f"输出目录: {process_data_path}")
    logger.info(f"处理模式: {mode}")
    
    # 数据加载和初步检查
    if not os.path.exists(raw_data_path):
        logger.error(f"数据文件不存在: {raw_data_path}")
        raise FileNotFoundError(f"数据文件不存在: {raw_data_path}")
    
    try:
        data = pd.read_csv(raw_data_path)
        logger.info(f"成功加载数据: {data.shape[0]} 行, {data.shape[1]} 列")
    except Exception as e:
        logger.error(f"数据加载失败: {str(e)}")
        raise RuntimeError(f"数据加载失败: {str(e)}")
    
    if save_intermediate:
        raw_data_path_file = os.path.join(process_data_path, "raw_data.csv")
        data.to_csv(raw_data_path_file, index=False)
        logger.info(f"原始数据已保存: {raw_data_path_file}")
    
    # 数据清洗
    try:
        data = cleanse_data(data)
        logger.info(f"清洗后数据: {data.shape[0]} 行, {data.shape[1]} 列")
    except Exception as e:
        logger.error(f"数据清洗失败: {str(e)}")
        raise RuntimeError(f"数据清洗失败: {str(e)}")
    
    if save_intermediate:
        cleaned_data_path = os.path.join(process_data_path, "cleaned_data.csv")
        data.to_csv(cleaned_data_path, index=False)
        logger.info(f"清洗数据已保存: {cleaned_data_path}")
    
    # 数据格式修复
    try:
        data = fix_bad_column(data)
        data = drop_unused_columns(data)
        logger.info(f"格式修复后: {data.shape[0]} 行, {data.shape[1]} 列")
    except Exception as e:
        logger.error(f"数据格式修复失败: {str(e)}")
        raise RuntimeError(f"数据格式修复失败: {str(e)}")
    
    if save_intermediate:
        fixed_data_path = os.path.join(process_data_path, "fixed_data.csv")
        data.to_csv(fixed_data_path, index=False)
        logger.info(f"修复数据已保存: {fixed_data_path}")
    
    # 特征工程
    try:
        data = map_ports(data, port_mapping)
        
        if mode == "binary":
            data = map_labels(data, binary_labels_mapping)
        elif mode == "multi":
            data = map_labels(data, multi_class_labels_mapping)
        else:
            raise ValueError(f"无效的处理模式: {mode}")
            
        logger.info(f"特征工程后: {data.shape[0]} 行, {data.shape[1]} 列")
    except Exception as e:
        logger.error(f"特征工程失败: {str(e)}")
        raise RuntimeError(f"特征工程失败: {str(e)}")
    
    if save_intermediate:
        engineered_data_path = os.path.join(process_data_path, "engineered_data.csv")
        data.to_csv(engineered_data_path, index=False)
        logger.info(f"特征工程数据已保存: {engineered_data_path}")
    
    # 数据分割
    try:
        train_data, test_data = split_data(data, test_size=test_size, random_state=random_state)
        
        logger.info("数据分割完成")
        logger.info(f"训练集: {sum(len(train_data[key]) for key in train_data)} 样本")
        logger.info(f"测试集: {sum(len(test_data[key]) for key in test_data)} 样本")
        logger.info(f"交换机数量: {len(train_data)}")
        
    except Exception as e:
        logger.error(f"数据分割失败: {str(e)}")
        raise RuntimeError(f"数据分割失败: {str(e)}")
    
    # 结果保存
    try:
        os.makedirs(process_data_path, exist_ok=True)
        
        # 保存训练数据
        train_dir = os.path.join(process_data_path, "train")
        os.makedirs(train_dir, exist_ok=True)
        for switch_id, switch_data in train_data.items():
            train_file = os.path.join(train_dir, f"switch_{switch_id}.csv")
            switch_data.to_csv(train_file, index=False)
        
        # 保存测试数据
        test_dir = os.path.join(process_data_path, "test")
        os.makedirs(test_dir, exist_ok=True)
        for switch_id, switch_data in test_data.items():
            test_file = os.path.join(test_dir, f"switch_{switch_id}.csv")
            switch_data.to_csv(test_file, index=False)
        
        # 生成元数据
        metadata = {
            "original_shape": data.shape,
            "num_switches": len(train_data),
            "train_samples": sum(len(train_data[key]) for key in train_data),
            "test_samples": sum(len(test_data[key]) for key in test_data),
            "features": data.shape[1] - 1,
            "mode": mode,
            "test_size": test_size,
            "random_state": random_state
        }
        
        logger.info("数据预处理流程完成!")
        logger.info(f"总样本数: {metadata['train_samples'] + metadata['test_samples']}")
        logger.info(f"特征数: {metadata['features']}")
        logger.info(f"交换机数: {metadata['num_switches']}")
        
        return {"train_data": train_data, "test_data": test_data, "metadata": metadata}
        
    except Exception as e:
        logger.error(f"结果保存失败: {str(e)}")
        raise RuntimeError(f"结果保存失败: {str(e)}")


if __name__ == "__main__":
    # 示例用法：请根据实际数据路径修改以下路径
    data_path = "path/to/your/raw/data.csv"
    processed_data_path = "path/to/processed/data"
    
    # 确保输出目录存在
    os.makedirs(processed_data_path, exist_ok=True)
    
    logger.info("开始数据处理")
    process_data(data_path, processed_data_path)
    logger.info("数据处理完成")