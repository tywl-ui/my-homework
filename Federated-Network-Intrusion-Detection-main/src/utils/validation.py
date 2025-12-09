# -*- coding: utf-8 -*-
"""
联邦网络入侵检测系统 - 验证工具函数

该模块包含模型评估和可视化的工具函数：
1. 计算模型性能指标（准确率、F1分数）
2. 生成混淆矩阵热图
3. 绘制训练指标变化曲线

这些函数为联邦学习系统提供了标准化的模型评估能力，
支持多种评估指标的计算和可视化展示。

作者: 项目团队
版本: 1.0
日期: 2023
"""

from typing import Union

# 第三方库导入
import matplotlib.pyplot as plt  # 绘图库
import numpy as np
import pandas as pd
import seaborn as sns  # 统计可视化库
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # 评估指标


def get_scores(
    y_test: Union[np.ndarray, list], y_pred: Union[np.ndarray, list]
) -> tuple[float, float]:
    """
    计算模型的准确率和F1分数
    
    这是评估分类模型性能的核心函数，计算两个最重要的分类指标：
    - 准确率（Accuracy）：正确预测的比例
    - F1分数（F1 Score）：精确率和召回率的调和平均数
    
    参数:
        y_test: 测试集真实标签，可以是numpy数组或Python列表
        y_pred: 模型预测标签，形状应与y_test一致
        
    返回:
        tuple[float, float]: 返回一个元组，第一个元素是准确率，第二个元素是F1分数
        
    示例:
        >>> y_true = [0, 1, 0, 1, 1]
        >>> y_pred = [0, 1, 0, 0, 1]
        >>> acc, f1 = get_scores(y_true, y_pred)
        >>> print(f"准确率: {acc:.4f}, F1分数: {f1:.4f}")
    """
    # 计算准确率：正确预测的比例
    accuracy = accuracy_score(y_test, y_pred)
    
    # 计算F1分数：使用macro平均，适用于多分类不平衡数据
    # macro平均会计算每个类别的F1分数然后取平均
    f1 = f1_score(y_test, y_pred, average="macro")
    
    return accuracy, f1


def get_average_scores(
    f1_scores: list[float], accuracies: list[float]
) -> tuple[float, float]:
    """
    计算多个模型或多次实验的平均准确率和F1分数
    
    在联邦学习中，通常会有多个客户端各自训练模型，
    这个函数用于计算所有客户端模型的平均性能指标。
    
    参数:
        f1_scores: F1分数列表，包含多个模型的F1分数
        accuracies: 准确率列表，包含多个模型的准确率
        
    返回:
        tuple[float, float]: 返回平均准确率和平均F1分数
        
    示例:
        >>> f1_list = [0.85, 0.82, 0.88]
        >>> acc_list = [0.90, 0.87, 0.92]
        >>> avg_acc, avg_f1 = get_average_scores(f1_list, acc_list)
        >>> print(f"平均准确率: {avg_acc:.4f}, 平均F1分数: {avg_f1:.4f}")
    """
    # 计算平均F1分数
    avr_f1_macro = sum(f1_scores) / len(f1_scores)
    
    # 计算平均准确率
    avr_accuracy = sum(accuracies) / len(accuracies)
    
    return avr_accuracy, avr_f1_macro


def confusion_matrix_heatmap(
    y_test: Union[np.ndarray, list],
    y_pred: Union[np.ndarray, list],
    labels_map: dict,
    title: str,
) -> plt.figure:
    """
    绘制混淆矩阵热图
    
    混淆矩阵是评估分类模型性能的重要工具，
    它显示了模型预测结果与真实标签的对比情况。
    
    参数:
        y_test: 测试集真实标签
        y_pred: 模型预测标签
        labels_map: 标签映射字典，将数值标签映射为有意义的名称
                   例如：{0: "正常", 1: "攻击"}
        title: 图表标题
        
    返回:
        plt.figure: 返回混淆矩阵热图的matplotlib对象
        
    示例:
        >>> y_true = [0, 1, 0, 1]
        >>> y_pred = [0, 1, 1, 1]
        >>> label_map = {0: "正常", 1: "攻击"}
        >>> heatmap = confusion_matrix_heatmap(y_true, y_pred, label_map, "模型混淆矩阵")
        >>> plt.show()
    """
    # 将数值标签转换为有意义的名称
    reverse_labels_map = {v: k for k, v in labels_map.items()}
    y_test = [reverse_labels_map[x] for x in y_test]
    y_pred = [reverse_labels_map[x] for x in y_pred]
    
    # 获取所有唯一的标签值
    labels_values = list(set(y_pred) | set(y_test))
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    
    # 将混淆矩阵转换为DataFrame，便于绘制热图
    cm_df = pd.DataFrame(cm, index=labels_values, columns=labels_values)
    
    # 创建图形
    plt.figure(figsize=(10, 10))
    
    # 绘制热图
    matrix = sns.heatmap(cm_df, annot=True, cmap="Blues", fmt="g")
    
    # 设置图表标题和标签
    plt.title(title)
    plt.ylabel("实际标签")
    plt.xlabel("预测标签")
    
    return matrix


def plot_metrics(metrics: list[float], metric_name: str, title: str) -> plt.figure:
    """
    绘制训练指标随训练轮次的变化曲线
    
    用于可视化展示模型在训练过程中的性能变化，
    支持绘制损失、准确率、F1分数等指标的变化趋势。
    
    参数:
        metrics: 指标值列表，每个元素代表一个训练轮次的指标值
        metric_name: 指标名称，用于Y轴标签
        title: 图表标题
        
    返回:
        plt.figure: 返回指标变化曲线的matplotlib对象
        
    示例:
        >>> # 假设有5个轮次的准确率
        >>> accuracies = [0.70, 0.75, 0.80, 0.85, 0.88]
        >>> plot = plot_metrics(accuracies, "准确率", "联邦学习训练过程")
        >>> plt.show()
    """
    # 创建图形
    plt.figure(figsize=(10, 10))
    
    # 生成轮次编号（从1开始）
    rounds = range(1, len(metrics) + 1)
    
    # 绘制指标变化曲线
    plt.plot(rounds, metrics, marker='o', linewidth=2, markersize=8)
    
    # 设置图表标题和标签
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel(metric_name, fontsize=12)
    plt.xlabel("训练轮次", fontsize=12)
    plt.xticks(rounds)  # 设置X轴刻度为整数轮次
    
    # 添加网格线
    plt.grid(True, alpha=0.3)
    
    # 返回图形对象
    return plt