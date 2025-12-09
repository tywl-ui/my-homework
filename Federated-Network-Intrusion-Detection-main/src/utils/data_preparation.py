# -*- coding: utf-8 -*-
"""
联邦网络入侵检测系统 - 数据预处理工具模块

该模块提供数据预处理相关功能：
1. 数据清洗和去重 - 移除缺失值和重复数据
2. 标签映射和编码 - 将文本标签转换为数值标签
3. 端口信息处理 - 将端口名称转换为数值编码
4. 数据分割和保存 - 根据交换机ID分割数据并保存

这些预处理步骤是联邦学习系统的重要基础，确保数据质量和一致性，
为后续的模型训练提供干净、标准化的数据。

作者: 项目团队
版本: 1.0
日期: 2023
"""

import logging
import os

import pandas as pd

# 错误列名映射配置 - 用于修正数据集中格式不正确的列名
bad_column_mapping = {" Delta Packets Tx Dropped": "Delta Packets Tx Dropped"}

# 配置日志记录器
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def cleanse_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗：删除缺失值和重复行
    
    这是数据预处理的第一步，确保数据质量：
    - 删除包含缺失值（NaN）的行
    - 删除完全重复的数据行
    
    参数:
        dataframe: 待清洗的数据框，包含网络流量数据
        
    返回:
        pd.DataFrame: 清洗后的数据框，已移除缺失值和重复行
        
    示例:
        >>> import pandas as pd
        >>> data = pd.DataFrame({
        ...     'feature1': [1, 2, None, 1],
        ...     'feature2': ['A', 'B', 'C', 'A']
        ... })
        >>> cleaned = cleanse_data(data)
        >>> print(f"原始数据行数: {len(data)}, 清洗后行数: {len(cleaned)}")
    """
    logger.info("开始数据清洗")
    
    # 删除包含缺失值的行
    dataframe = dataframe.dropna()
    
    # 删除重复行
    dataframe = dataframe.drop_duplicates()
    
    logger.info("数据清洗完成")
    return dataframe


def map_labels(
    dataframe: pd.DataFrame,
    binary_label_mapping: dict,
    multi_class_label_mapping: dict,
) -> pd.DataFrame:
    """
    标签映射：将文本标签转换为数值标签
    
    网络入侵检测通常需要两种标签格式：
    - 二分类标签：正常 vs 攻击（0/1）
    - 多分类标签：具体的攻击类型（如DDoS、端口扫描等）
    
    参数:
        dataframe: 待处理的数据框，必须包含"Binary Label"和"Label"列
        binary_label_mapping: 二分类标签映射字典，如{"正常": 0, "攻击": 1}
        multi_class_label_mapping: 多分类标签映射字典，如{"正常": 0, "DDoS": 1, "端口扫描": 2}
        
    返回:
        pd.DataFrame: 标签映射后的数据框，标签列已转换为数值
        
    示例:
        >>> data = pd.DataFrame({
        ...     'Binary Label': ['正常', '攻击', '正常'],
        ...     'Label': ['正常', 'DDoS', '端口扫描']
        ... })
        >>> binary_map = {'正常': 0, '攻击': 1}
        >>> multi_map = {'正常': 0, 'DDoS': 1, '端口扫描': 2}
        >>> result = map_labels(data, binary_map, multi_map)
        >>> print(result[['Binary Label', 'Label']])
    """
    logger.info("开始标签映射")
    
    # 映射二分类标签
    dataframe["Binary Label"] = dataframe["Binary Label"].map(binary_label_mapping)
    
    # 映射多分类标签
    dataframe["Label"] = dataframe["Label"].map(multi_class_label_mapping)
    
    logger.info("标签映射完成")
    return dataframe


def map_ports(dataframe: pd.DataFrame, port_mapping: dict) -> pd.DataFrame:
    """
    端口映射：将端口名称转换为数值编码
    
    网络流量数据中的端口信息通常是文本格式（如"HTTP"），
    需要转换为数值编码以便机器学习模型处理。
    
    参数:
        dataframe: 待处理的数据框，必须包含"Port Number"列
        port_mapping: 端口映射字典，如{"HTTP": 80, "HTTPS": 443, "SSH": 22}
        
    返回:
        pd.DataFrame: 端口映射后的数据框，端口列已转换为数值
        
    示例:
        >>> data = pd.DataFrame({'Port Number': ['HTTP', 'HTTPS', 'SSH']})
        >>> port_map = {'HTTP': 80, 'HTTPS': 443, 'SSH': 22}
        >>> result = map_ports(data, port_map)
        >>> print(result['Port Number'])
    """
    logger.info("开始端口映射")
    
    # 将端口名称映射为数值
    dataframe["Port Number"] = dataframe["Port Number"].map(port_mapping)
    
    logger.info("端口映射完成")
    return dataframe


def drop_unused_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    删除无用列：移除不需要的特征列
    
    数据集中可能包含一些对模型训练无用的列，
    如数据有效性标记列，需要删除以避免干扰模型训练。
    
    参数:
        dataframe: 待处理的数据框
        
    返回:
        pd.DataFrame: 删除无用列后的数据框
        
    示例:
        >>> data = pd.DataFrame({
        ...     'feature1': [1, 2, 3],
        ...     'is_valid': [True, True, False],
        ...     'feature2': ['A', 'B', 'C']
        ... })
        >>> result = drop_unused_columns(data)
        >>> print(result.columns.tolist())  # 应该不包含'is_valid'列
    """
    logger.info("开始删除无用列")
    
    # 删除数据有效性标记列
    dataframe = dataframe.drop(columns=["is_valid"])
    
    logger.info("无用列删除完成")
    return dataframe


def fix_bad_column(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    修复错误列名：修正格式不正确的列名
    
    某些数据文件可能包含格式不正确的列名（如多余空格），
    需要修正以确保后续处理的一致性。
    
    参数:
        dataframe: 待处理的数据框
        
    返回:
        pd.DataFrame: 列名修复后的数据框
        
    示例:
        >>> data = pd.DataFrame({
        ...     ' Delta Packets Tx Dropped': [1, 2, 3],  # 列名包含前导空格
        ...     'Normal Column': ['A', 'B', 'C']
        ... })
        >>> result = fix_bad_column(data)
        >>> print(result.columns.tolist())  # 应该修复列名格式
    """
    logger.info("开始修复错误列名")
    
    # 使用预定义的映射修复列名
    dataframe = dataframe.rename(columns=bad_column_mapping)
    
    logger.info("错误列名修复完成")
    return dataframe


def split_data(dataframe: pd.DataFrame, process_data_path: str) -> None:
    """
    根据交换机ID分割数据并保存到不同文件
    
    在联邦学习环境中，每个交换机代表一个客户端，
    需要将数据按交换机ID分割，为每个客户端准备本地数据集。
    
    参数:
        dataframe: 待分割的数据框，必须包含"Switch ID"列
        process_data_path: 处理数据保存路径，所有分割后的文件将保存在此目录
        
    返回:
        None
        
    示例:
        >>> import tempfile
        >>> import os
        >>> data = pd.DataFrame({
        ...     'Switch ID': ['switch:1', 'switch:2', 'switch:1'],
        ...     'feature': [1, 2, 3]
        ... })
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     split_data(data, tmpdir)
        ...     print(os.listdir(tmpdir))  # 应该包含switch_1.csv, switch_2.csv, all.csv
    """
    logger.info("开始根据交换机ID分割数据")
    
    # 将交换机ID中的冒号替换为下划线，避免文件名问题
    dataframe["Switch ID"] = dataframe["Switch ID"].str.replace(":", "_")
    
    # 获取所有唯一的交换机ID
    switch_ids = dataframe["Switch ID"].unique().tolist()
    
    # 为每个交换机ID创建单独的数据文件
    for switch_id in switch_ids:
        logger.info(f"保存交换机ID数据: {switch_id}")
        
        # 筛选当前交换机的数据
        switch_dataframe = dataframe[dataframe["Switch ID"] == switch_id]
        
        # 删除交换机ID列（不再需要）
        switch_dataframe = switch_dataframe.drop(columns=["Switch ID"])
        
        # 保存到CSV文件
        switch_dataframe.to_csv(
            os.path.join(process_data_path, f"{switch_id}.csv"), index=False
        )
        
        logger.info(f"交换机ID数据保存完成: {switch_id}")
    
    # 同时保存所有数据的汇总文件
    logger.info("保存所有数据到单个文件")
    dataframe.to_csv(os.path.join(process_data_path, "all.csv"), index=False)
    logger.info("所有数据保存完成")