"""
通用工具函数：环境变量加载、表格渲染、随机种子。
"""

import os
import random
import warnings
import logging
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from dotenv import find_dotenv, load_dotenv
from tabulate import tabulate

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """
    设置 Python、NumPy 和 TensorFlow 的全局随机种子，确保实验可复现。

    应在模型构建和训练之前调用。

    Args:
        seed: 随机种子值，默认 42。
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.random.set_seed(seed)

        # 可选：启用 TF 确定性操作（可能影响性能）
        # 取消注释下面这行以追求最强的确定性:
        # tf.config.experimental.enable_op_determinism()
    except ImportError:
        pass

    logger.info("随机种子已设置为 %d (Python + NumPy + TensorFlow)", seed)


def load_env_with_fallback() -> None:
    """
    自动定位并加载 .env 文件。

    查找顺序：
    1. 使用 find_dotenv() 自动查找 .env 文件
    2. 如果未找到，使用当前目录下的 data/ 和 processed_data/ 作为默认路径
    """
    dotenv_path = find_dotenv(usecwd=True)

    if dotenv_path:
        load_dotenv(dotenv_path)
        logger.debug(f"已加载环境变量文件: {dotenv_path}")
    else:
        warnings.warn(
            "未找到 .env 文件，使用默认路径。"
            "建议: cp .env.example .env 并编辑数据路径",
            UserWarning,
        )

        cwd = Path.cwd()
        if not os.getenv("RAW_DATA_PATH"):
            default_raw = str(cwd / "data" / "raw_data")
            os.environ["RAW_DATA_PATH"] = default_raw
            warnings.warn(f"使用默认 RAW_DATA_PATH: {default_raw}")

        if not os.getenv("PROCESSED_DATA_PATH"):
            default_processed = str(cwd / "data" / "processed_data")
            os.environ["PROCESSED_DATA_PATH"] = default_processed
            warnings.warn(f"使用默认 PROCESSED_DATA_PATH: {default_processed}")


def build_metrics_table(metrics: Dict[str, Any]) -> str:
    """
    构建单行指标表格。

    Args:
        metrics: 指标名 -> 数值的映射

    Returns:
        grid 格式的表格字符串
    """
    if not metrics:
        return "没有结果可显示。"

    headers = sorted(metrics.keys())
    row = []
    for key in headers:
        value = metrics[key]
        if isinstance(value, (int, float)):
            row.append(f"{value:.4f}")
        else:
            row.append(str(value))

    return tabulate([row], headers=headers, tablefmt="grid")


def build_model_comparison_table(
    model_to_metrics: Dict[str, Dict[str, Any]],
) -> str:
    """
    构建多模型比较表格。

    Args:
        model_to_metrics: 模型名 -> 指标字典

    Returns:
        grid 格式的表格字符串
    """
    if not model_to_metrics:
        return "没有结果可显示。"

    all_metric_keys = set()
    for metrics in model_to_metrics.values():
        if metrics:
            all_metric_keys.update(metrics.keys())
    metric_names = sorted(all_metric_keys)

    headers = ["模型"] + metric_names
    table_data: List[List[str]] = []
    for model_name, metrics in model_to_metrics.items():
        row: List[str] = [model_name]
        for key in metric_names:
            value = metrics.get(key, "N/A") if metrics else "N/A"
            if isinstance(value, (int, float)):
                row.append(f"{value:.4f}")
            else:
                row.append("N/A" if value == "N/A" else str(value))
        table_data.append(row)

    return tabulate(table_data, headers=headers, tablefmt="grid")
