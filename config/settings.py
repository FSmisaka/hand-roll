"""
数据集路径配置

集中管理所有数据集的原始数据路径和处理后数据路径。
通过 build_dataset_config(variant) 支持运行时切换 1K/27K，
不同变体的处理后数据存放在独立子目录中，可共存。
"""

import os
from pathlib import Path
from utils.helpers import load_env_with_fallback

# 自动加载环境变量
load_env_with_fallback()

PROCESSED_DATA_PATH = os.getenv("PROCESSED_DATA_PATH", "./data/processed_data")

# 默认变体（可被 CLI --variant 覆盖）
DEFAULT_VARIANT = os.getenv("KUAIRAND_VARIANT", "1K")


def build_dataset_config(variant: str = "1K") -> dict:
    """
    为指定变体构建数据集配置（路径包含变体，可共存）。

    每个变体的处理后数据存放在独立子目录（目录名与原始数据一致）::

        processed_data/
        ├── KuaiRand-1K/
        │   ├── feature_dict/
        │   └── train_eval_sample_final/
        └── KuaiRand-27K/
            ├── feature_dict/
            └── train_eval_sample_final/

    Args:
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        数据集配置字典，key 为数据集名称（如 ``"kuairand_data"``），
        value 为包含所有处理后数据路径的字典。

    Raises:
        ValueError: variant 不在允许值中。
    """
    if variant not in ("1K", "27K"):
        raise ValueError(f"数据集变体必须是 '1K' 或 '27K'，当前值: {variant}")

    base = os.path.join(PROCESSED_DATA_PATH, f"KuaiRand-{variant}")

    return {
        "kuairand_data": {
            "dataset_name": "kuairand_data",
            "variant": variant,
            # 新版 FeatureVocabulary 对象路径（完整信息）
            "vocabulary_path": os.path.join(
                base, "feature_dict", "kuairand_vocabulary.pkl"
            ),
            # 兼容旧版 feature_dict 路径（{feature_name: vocab_size}）
            "dict_path": os.path.join(
                base, "feature_dict", "kuairand_feature_dict.pkl"
            ),
            "train_eval_sample_final": os.path.join(
                base,
                "train_eval_sample_final",
                "kuairand_train_eval.pkl",
            ),
        },
    }


# 默认配置（向后兼容：不传 variant 时使用环境变量或默认 1K）
DATASET_CONFIG = build_dataset_config(DEFAULT_VARIANT)
