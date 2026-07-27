"""
评估指标

包含 AUC、gAUC (分组 AUC) 等。
"""

import logging
from typing import Dict, Any, Union, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)


def auc(
    test_labels: Union[np.ndarray, list],
    predictions: np.ndarray,
) -> float:
    """计算全局 AUC (ROC-AUC)。

    Args:
        test_labels: 真实标签，shape (n_samples,)。
        predictions: 模型预测值，shape (n_samples,)。

    Returns:
        float: AUC 值。
    """
    return float(roc_auc_score(test_labels, predictions.flatten()))


def group_auc(
    test_features: Dict[str, Any],
    test_labels: Union[np.ndarray, Dict[str, np.ndarray]],
    predictions: np.ndarray,
    user_id_key: str = "user_id",
) -> Tuple[float, int]:
    """
    计算 gAUC (Group AUC)。

    对每个用户单独计算 AUC，然后取平均。
    相比全局 AUC，gAUC 更能反映模型对单个用户的排序质量。

    Args:
        test_features: 测试特征字典，需包含用户 ID。
        test_labels: 测试标签。
        predictions: 模型预测值。
        user_id_key: 用户 ID 的键名。

    Returns:
        (gauc_score, valid_users): gAUC 值和有效用户数。
    """
    # 获取用户 ID
    if user_id_key in test_features:
        user_ids = test_features[user_id_key]
    else:
        user_id_candidates = [k for k in test_features if "user" in k.lower()]
        if user_id_candidates:
            user_ids = test_features[user_id_candidates[0]]
            print(
                f"Warning: '{user_id_key}' 未找到，"
                f"使用 '{user_id_candidates[0]}' 计算 gAUC"
            )
        else:
            print("Warning: 未找到用户 ID，使用全局 AUC 作为 gAUC")
            global_auc = roc_auc_score(test_labels, predictions.flatten())
            return global_auc, len(test_labels)

    # 处理标签格式
    if isinstance(test_labels, dict):
        task_name = list(test_labels.keys())[0]
        labels_array = test_labels[task_name]
    else:
        labels_array = test_labels

    # 按用户分组计算 AUC
    df = pd.DataFrame(
        {
            "user_id": user_ids,
            "label": labels_array,
            "prediction": predictions.flatten(),
        }
    )

    user_aucs = []
    valid_users = 0

    for user_id, group in df.groupby("user_id"):
        if len(group["label"].unique()) < 2:
            continue
        try:
            user_auc = roc_auc_score(group["label"], group["prediction"])
            user_aucs.append(user_auc)
            valid_users += 1
        except ValueError:
            continue

    if len(user_aucs) == 0:
        print("Warning: 没有可计算 AUC 的用户")
        return 0.0, 0

    gauc_score = np.mean(user_aucs)
    return gauc_score, valid_users
