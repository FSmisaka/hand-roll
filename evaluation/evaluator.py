"""
模型评估模块

根据模型类型（排序/召回/重排）分派到对应的评估函数。
"""

import logging
from typing import Dict, Any, List, Tuple, Union

import numpy as np
from torch import nn

from core.feature_column import FeatureColumn
from .metrics import group_auc, auc
from .retrieval import evaluate_retrieval_model

logger = logging.getLogger(__name__)


def evaluate_model(
    models: Union[Tuple[nn.Module, nn.Module, nn.Module], Any],
    processed_data: Dict[str, Any],
    evaluation_config: Dict[str, Any],
    feature_columns: List[FeatureColumn],
) -> Dict[str, float]:
    """
    评估训练好的模型。

    根据 evaluation_config.model_type 分派:
    - 'ranking': 排序模型评估 (AUC, gAUC)
    - 'retrieval': 召回模型评估 (Recall, NDCG)

    Args:
        models: (main_model, user_model, item_model) 元组。
        processed_data: 处理后的数据字典。
        evaluation_config: 评估配置。
        feature_columns: FeatureColumn 列表。

    Returns:
        评估指标字典。
    """
    model_type = evaluation_config.get("model_type", "ranking")

    if model_type == "ranking":
        return evaluate_ranking_model(
            models, processed_data, evaluation_config, feature_columns
        )
    if model_type == "retrieval":
        return evaluate_retrieval_model(models, processed_data, evaluation_config)
    raise ValueError(f"不支持的模型类型: {model_type}")


def evaluate_ranking_model(
    models: Tuple[nn.Module, None, None],
    processed_data: Dict[str, Any],
    evaluation_config: Dict[str, Any],
    feature_columns: List[FeatureColumn],
) -> Dict[str, float]:
    """
    评估排序模型 (CTR 预估)，使用 AUC 和 gAUC。

    Args:
        models: (main_model, None, None)。
        processed_data: 包含测试特征和标签。
        evaluation_config: 评估配置。
        feature_columns: 特征列列表。

    Returns:
        dict: 包含 auc, gauc, val_user 等指标。
    """
    main_model, _, _ = models

    test_features = processed_data["test"]["features"]
    test_labels = processed_data["test"]["labels"]

    logger.debug("排序模型预测中...")
    predictions = main_model.predict(test_features, batch_size=128, verbose=0)

    metrics: Dict[str, float] = {}

    # 多任务输出
    if isinstance(predictions, (list, tuple)):
        eval_task_names = evaluation_config.get("task_names")

        explicit_order = (
            isinstance(eval_task_names, list)
            and len(eval_task_names) == len(predictions)
            and len(predictions) > 0
        )
        eval_task_name_set = set(eval_task_names) if eval_task_names else None

        evaluated = 0
        for idx, preds in enumerate(predictions):
            if isinstance(test_labels, dict):
                label_task_names = list(test_labels.keys())
                task_name = (
                    eval_task_names[idx]
                    if explicit_order
                    else (
                        label_task_names[idx]
                        if idx < len(label_task_names)
                        else f"task{idx}"
                    )
                )

                if (
                    eval_task_name_set is not None
                    and not explicit_order
                    and task_name not in eval_task_name_set
                ):
                    continue

                if task_name not in test_labels:
                    logger.warning(
                        "任务 '%s' 不在测试标签中，跳过。", task_name
                    )
                    continue

                labels_array = test_labels[task_name]
                suffix = f"_{task_name}"
            elif isinstance(test_labels, list):
                labels_array = test_labels[idx]
                suffix = (
                    f"_{eval_task_names[idx]}"
                    if explicit_order
                    else f"_task{idx}"
                )
            else:
                labels_array = test_labels
                suffix = f"_task{idx}"

            auc_val = auc(labels_array, preds)
            gauc_val, valid_users = group_auc(test_features, labels_array, preds)
            metrics[f"auc{suffix}"] = auc_val
            metrics[f"gauc{suffix}"] = gauc_val
            metrics[f"val_user{suffix}"] = valid_users
            evaluated += 1

        if evaluated == 0:
            raise ValueError("未评估任何任务。")

        # 多任务宏平均
        auc_values = [v for k, v in metrics.items() if k.startswith("auc")]
        gauc_values = [v for k, v in metrics.items() if k.startswith("gauc")]
        if auc_values:
            metrics["auc_macro"] = float(np.mean(auc_values))
        if gauc_values:
            metrics["gauc_macro"] = float(np.mean(gauc_values))

        return metrics
    else:
        # 单任务
        if isinstance(test_labels, dict):
            task_name = list(test_labels.keys())[0]
            test_labels_array = test_labels[task_name]
        elif isinstance(test_labels, list):
            test_labels_array = test_labels[0]
        else:
            test_labels_array = test_labels

        auc_val = auc(test_labels_array, predictions)
        gauc_val, valid_users = group_auc(
            test_features, test_labels_array, predictions
        )
        return {"auc": auc_val, "gauc": gauc_val, "val_user": valid_users}
