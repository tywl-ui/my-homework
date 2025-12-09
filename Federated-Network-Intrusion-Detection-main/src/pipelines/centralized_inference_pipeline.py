# -*- coding: utf-8 -*-
"""
联邦网络入侵检测系统 - 集中式推理管道

负责集中式XGBoost模型的训练和评估，仅支持二分类。
"""

import logging
import os
import sys

import mlflow as ml
import pandas as pd

sys.path.append(os.path.abspath(os.path.join("..")))

from src.utils.centralized_inferences import XGBoostModel
from src.utils.validation import get_average_scores

# 数据列配置常量
subject_column = "Switch ID"
label_column = "Binary Label"  # 仅使用二分类标签
exclude_columns = ["Switch ID", "Binary Label", "Label"]

# 包含所有标签的交换机ID列表
ALL_LABELS_SUBJECTS = [
    "of_000000000000000c",
    "of_000000000000000a",
    "of_000000000000000b",
    "of_0000000000000003",
    "of_0000000000000004",
]

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def XGBoost_LOOCV(dataframe: pd.DataFrame, include_subjects=None):
    """使用留一交叉验证(LOOCV)训练和评估XGBoost模型（仅二分类）"""
    f1_scores = []
    accuracy_scores = []
    
    list_of_subject = [
        subject for subject in dataframe[subject_column].unique().tolist()
    ]
    
    if include_subjects:
        list_of_subject = [
            subject for subject in list_of_subject if subject in include_subjects
        ]
    
    for subject in list_of_subject:
        with ml.start_run(run_name=f"XGBoost_LOOCV_{subject}"):
            logger.info(f"训练和评估模型: {subject}")
            
            model = XGBoostModel()
            params = model.get_params()
            
            X_train, X_test, y_train, y_test = model.train_test_split_LOOCV(
                dataframe, exclude_columns, label_column, subject_column, subject
            )
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results = model.evaluate(
                y_test, y_pred, subject, class_labels_mapping=None
            )
            
            ml.log_params(params)
            ml.log_metrics(
                {"f1": results["f1_macro"], "accuracy": results["accuracy"]}
            )
            
            logger.info(f"模型训练和评估完成: {subject}")
            
            f1_scores.append(round(results["f1_macro"], 2))
            accuracy_scores.append(round(results["accuracy"], 2))
    
    avr_accuracy, avr_f1 = get_average_scores(f1_scores, accuracy_scores)
    logger.info("平均分数计算完成")
    
    with ml.start_run(run_name="XGBoost_LOOCV_Average"):
        logger.info("记录平均分数")
        ml.log_metrics(
            {
                "f1_avg": round(avr_f1, 2),
                "accuracy_avg": round(avr_accuracy, 2),
            }
        )
        logger.info("平均分数记录完成")





if __name__ == "__main__":
    """主程序入口 - 集中式XGBoost推理管道（仅二分类）"""
    
    dataframe = pd.read_csv("path/to/your/processed_dataset/all.csv")
    
    logger.info("开始集中式XGBoost推理管道")
    
    ml.set_experiment("XGBoost_LOOCV_Binary")
    logger.info("开始XGBoost LOOCV（二分类）")
    XGBoost_LOOCV(dataframe)
    logger.info("XGBoost LOOCV（二分类）结束")
    
    ml.set_experiment("XGBoost_LOOCV_Binary_Excluded")
    logger.info("开始XGBoost LOOCV（二分类，排除部分交换机）")
    XGBoost_LOOCV(dataframe, ALL_LABELS_SUBJECTS)
    logger.info("XGBoost LOOCV（二分类，排除部分交换机）结束")
    
    logger.info("集中式XGBoost推理管道完成")