"""
集中式推理模块

该模块提供了集中式机器学习模型的实现，包括XGBoost和TabNet两种模型。
支持留一交叉验证(LOOCV)的数据分割方式，用于网络入侵检测任务。

主要功能：
- 提供集中式模型的抽象基类
- 实现XGBoost和TabNet两种具体模型
- 支持LOOCV数据分割策略
- 提供模型训练、预测和评估功能
"""

import logging
import warnings
from abc import ABC, abstractmethod

import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from src.utils.validation import confusion_matrix_heatmap, get_scores
from xgboost import XGBClassifier

# 忽略警告信息，避免输出过多干扰信息
warnings.filterwarnings("ignore")

# 配置日志记录器
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class CentralizedModel(ABC):
    """
    集中式模型的抽象基类
    
    定义了所有集中式模型需要实现的通用接口，包括数据分割、训练、预测和评估方法。
    采用模板方法模式，确保所有子类具有一致的接口和行为。
    """

    @abstractmethod
    def train_test_split_LOOCV(
        self,
        dataframe: pd.DataFrame,
        exclude_columns: list[str],
        label_column: str,
        subject_column: str,
        subject_id: str,
    ):
        """
        使用留一交叉验证(LOOCV)分割训练和测试数据
        
        Args:
            dataframe: 包含所有数据的DataFrame
            exclude_columns: 需要排除的特征列名列表
            label_column: 标签列名
            subject_column: 受试者标识列名
            subject_id: 当前作为测试集的受试者ID
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test) 训练和测试数据
        """
        pass

    def get_params(self):
        """
        获取模型参数
        
        Returns:
            dict: 模型参数字典
        """
        return self.params

    @abstractmethod
    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        """
        使用训练数据拟合模型
        
        Args:
            X_train: 训练特征数据
            y_train: 训练标签数据
        """
        pass

    @abstractmethod
    def predict(self, X_test: pd.DataFrame):
        """
        对测试数据进行预测
        
        Args:
            X_test: 测试特征数据
            
        Returns:
            pd.Series: 预测结果
        """
        pass

    @abstractmethod
    def evaluate(
        self,
        y_test: pd.Series,
        y_pred: pd.Series,
        title: str,
        class_labels_mapping: dict,
    ):
        """
        评估模型的预测结果
        
        Args:
            y_test: 真实标签
            y_pred: 预测标签
            title: 评估结果标题
            class_labels_mapping: 类别标签映射字典
            
        Returns:
            dict: 包含评估指标的结果字典
        """
        pass


class XGBoostModel(CentralizedModel):
    """
    XGBoost模型实现类
    
    基于梯度提升决策树的XGBoost算法实现，适用于表格数据的分类任务。
    具有训练速度快、性能优越的特点，常用于网络入侵检测等分类问题。
    """

    # 默认模型参数配置
    default_params = {
        "eta": 0.1,                    # 学习率
        "max_depth": 8,                # 树的最大深度
        "nthread": 16,                 # 并行线程数
        "num_parallel_tree": 1,        # 并行树的数量
        "subsample": 1,                # 样本采样比例
        "tree_method": "hist",         # 树构建方法（直方图方法）
    }

    def __init__(self, params: dict = None) -> None:
        """
        初始化XGBoost模型
        
        Args:
            params: 模型参数字典，如果为None则使用默认参数
        """
        if params is None:
            params = self.default_params
        self.params = params
        self.model = XGBClassifier(**params)

    def train_test_split_LOOCV(
        self,
        dataframe: pd.DataFrame,
        exclude_columns: list[str],
        label_column: str,
        subject_column: str,
        subject_id: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        使用留一交叉验证(LOOCV)分割训练和测试数据
        
        将指定受试者的数据作为测试集，其余所有受试者的数据作为训练集。
        这种分割方式特别适用于个性化模型评估，确保测试数据来自未见过的受试者。
        
        Args:
            dataframe: 包含所有数据的DataFrame
            exclude_columns: 需要排除的特征列名列表
            label_column: 标签列名
            subject_column: 受试者标识列名
            subject_id: 当前作为测试集的受试者ID
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test) 训练和测试数据
        """
        logger.info(f"正在为受试者分割数据: {subject_id}")
        # 将指定受试者的数据作为测试集
        train_df = dataframe[dataframe[subject_column] != subject_id]
        test_df = dataframe[dataframe[subject_column] == subject_id]

        # 分离特征和标签
        X_train = train_df.drop(columns=[label_column] + exclude_columns)
        y_train = train_df[label_column]

        X_test = test_df.drop(columns=[label_column] + exclude_columns)
        y_test = test_df[label_column]
        logger.info(f"数据分割完成，受试者: {subject_id}")

        return X_train, X_test, y_train, y_test

    def get_params(self):
        """获取模型参数。"""
        return self.params

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        使用训练数据拟合XGBoost模型
        
        使用XGBoost算法对训练数据进行拟合，构建分类模型。
        
        Args:
            X_train: 训练特征数据
            y_train: 训练标签数据
        """
        try:
            logger.info("正在拟合XGBoost模型")
            self.model.fit(X_train, y_train)
            logger.info("模型拟合成功")
        except Exception as error:
            logger.error(f"模型拟合失败: {error}")

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """
        对测试数据进行预测
        
        使用已训练的XGBoost模型对测试数据进行分类预测。
        
        Args:
            X_test: 测试特征数据
            
        Returns:
            pd.Series: 预测结果标签序列
        """
        try:
            logger.info("使用XGBoost模型进行预测")
            predictions = self.model.predict(X_test)
            logger.info("预测完成")
            return predictions
        except Exception as error:
            logger.error(f"预测失败: {error}")

    def evaluate(
        self,
        y_test: pd.Series,
        y_pred: pd.Series,
        title: str = "",
        class_labels_mapping: dict = None,
    ) -> dict:
        """
        评估XGBoost模型的预测结果
        
        计算模型的准确率、宏平均F1分数，并生成混淆矩阵热图。
        
        Args:
            y_test: 真实标签数据
            y_pred: 预测标签数据
            title: 评估结果标题，用于可视化
            class_labels_mapping: 类别标签映射字典
            
        Returns:
            dict: 包含评估指标的结果字典
        """
        try:
            logger.info("正在评估XGBoost模型")
            # 计算准确率和F1分数
            accuracy, f1_macro = get_scores(y_test, y_pred)
            # 生成混淆矩阵热图
            matrix = confusion_matrix_heatmap(
                y_test, y_pred, class_labels_mapping, title
            )
            results = {
                "f1_macro": f1_macro,
                "accuracy": accuracy,
                "confusion_matrix": matrix,
            }
            logger.info("模型评估完成")
            return results
        except Exception as error:
            logger.error(f"模型评估失败: {error}")


class TabNetModel(CentralizedModel):
    """
    TabNet模型实现类
    
    基于注意力机制的表格数据神经网络模型，能够自动学习特征重要性。
    结合了神经网络的表现力和决策树的可解释性，适用于表格数据的分类任务。
    """

    # 默认网络参数配置
    default_network_params = {
        "n_d": 64,                                      # 决策层维度
        "n_a": 64,                                      # 注意力层维度
        "n_steps": 5,                                   # 决策步骤数
        "gamma": 1.5,                                   # 松弛参数
        "n_independent": 2,                             # 独立层数
        "n_shared": 2,                                  # 共享层数
        "momentum": 0.02,                               # 批量归一化动量
        "clip_value": 2,                                # 梯度裁剪值
        "lambda_sparse": 1e-3,                          # 稀疏性正则化系数
        "optimizer_fn": torch.optim.Adam,               # 优化器函数
        "optimizer_params": dict(lr=2e-2, weight_decay=1e-5),  # 优化器参数
        "scheduler_fn": torch.optim.lr_scheduler.ReduceLROnPlateau,  # 学习率调度器
        "scheduler_params": dict(mode="min", patience=5, factor=0.5, min_lr=1e-5),  # 调度器参数
        "mask_type": "entmax",                          # 掩码类型
    }

    def __init__(
        self,
        network_params: dict = None,
    ) -> None:
        """
        初始化TabNet模型
        
        Args:
            network_params: 网络参数字典，如果为None则使用默认参数
        """
        if network_params is None:
            network_params = self.default_network_params
        self.network_params = network_params
        self.model = TabNetClassifier(
            **network_params,
        )

    def train_test_split_LOOCV(
        self,
        dataframe: pd.DataFrame,
        exclude_columns: list[str],
        label_column: str,
        subject_column: str,
        subject_id: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        使用留一交叉验证(LOOCV)分割训练和测试数据。
        """
        logger.info(f"正在为受试者分割数据: {subject_id}")
        train_df = dataframe[dataframe[subject_column] != subject_id]
        test_df = dataframe[dataframe[subject_column] == subject_id]

        X_train = train_df.drop(columns=[label_column] + exclude_columns)
        y_train = train_df[label_column]

        X_test = test_df.drop(columns=[label_column] + exclude_columns)
        y_test = test_df[label_column]
        logger.info(f"数据分割完成，受试者: {subject_id}")

        return X_train, X_test, y_train, y_test

    def get_params(self):
        """获取模型参数。"""
        return self.network_params

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        使用训练数据拟合TabNet模型
        
        使用TabNet算法对训练数据进行拟合，构建神经网络分类模型。
        采用早停策略防止过拟合，最大训练轮数为30轮。
        
        Args:
            X_train: 训练特征数据
            y_train: 训练标签数据
        """
        try:
            logger.info("正在拟合TabNet模型")
            self.model.fit(
                X_train.values,  # 转换为numpy数组
                y_train.values,  # 转换为numpy数组
                eval_set=[(X_train.values, y_train.values)],  # 验证集
                patience=5,      # 早停耐心值
                max_epochs=30,   # 最大训练轮数
            )
            logger.info("模型拟合成功")
        except Exception as error:
            logger.error(f"模型拟合失败: {error}")

    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        """
        对测试数据进行预测
        
        使用已训练的TabNet模型对测试数据进行分类预测。
        
        Args:
            X_test: 测试特征数据
            
        Returns:
            pd.Series: 预测结果标签序列
        """
        try:
            logger.info("使用TabNet模型进行预测")
            predictions = self.model.predict(X_test.values)  # 转换为numpy数组进行预测
            logger.info("预测完成")
            return predictions
        except Exception as error:
            logger.error(f"预测失败: {error}")

    def evaluate(
        self,
        y_test: pd.Series,
        y_pred: pd.Series,
        title: str = "",
        class_labels_mapping: dict = None,
    ) -> dict:
        """
        评估TabNet模型的预测结果
        
        计算模型的准确率、宏平均F1分数，并生成混淆矩阵热图。
        
        Args:
            y_test: 真实标签数据
            y_pred: 预测标签数据
            title: 评估结果标题，用于可视化
            class_labels_mapping: 类别标签映射字典
            
        Returns:
            dict: 包含评估指标的结果字典
        """
        try:
            logger.info("正在评估TabNet模型")
            # 计算准确率和F1分数
            accuracy, f1_macro = get_scores(y_test, y_pred)
            # 生成混淆矩阵热图
            matrix = confusion_matrix_heatmap(
                y_test, y_pred, class_labels_mapping, title
            )
            results = {
                "f1_macro": f1_macro,
                "accuracy": accuracy,
                "confusion_matrix": matrix,
            }
            logger.info("模型评估完成")
            return results
        except Exception as error:
            logger.error(f"模型评估失败: {error}")