"""
数据加载模块

基于配置加载训练和测试数据，必要时自动触发数据预处理。

支持两种数据格式:
- 新版 FeatureVocabulary (kuairand_vocabulary.pkl)
- 旧版 feature_dict ({feature_name: vocab_size})

通过 data_config["variant"] 控制使用哪个数据集变体（1K/27K），
不同变体的处理后数据存放在独立子目录中，无需手动清理。
"""

import os
from pathlib import Path
from typing import Dict, Any, Tuple

from utils.helpers import load_env_with_fallback

load_env_with_fallback()

RAW_DATA_PATH = os.getenv("RAW_DATA_PATH", "./data/raw_data")
if not RAW_DATA_PATH:
    raise ValueError("RAW_DATA_PATH 未设置，请在 .env 中配置")

from config.settings import build_dataset_config
from .data_utils import read_pkl_data
from .preprocess.kuairand import preprocess as kuairand_preprocess
from .preprocess.kuairand.sequential import load_sequential_data


def load_data(data_config: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    基于配置加载训练和测试数据。

    如果处理后的数据不存在，会自动触发预处理流程。

    Args:
        data_config: 数据配置字典，需包含:
            - dataset_name: 数据集名称
            - variant: 数据集变体（"1K" 或 "27K"），默认 "1K"

    Returns:
        (train_data, test_data) 元组
    """
    dataset_name = data_config.get("dataset_name")
    if not dataset_name:
        raise ValueError("dataset_name 须在数据配置中指定")

    variant = data_config.get("variant", "1K")
    if data_config.get("view") == "sequential":
        return load_sequential_data(
            RAW_DATA_PATH, variant, data_config["history_length"],
            clicked_only=data_config["clicked_only"], include_time=data_config["include_time"],
        )

    # 使用 variant-scoped 配置（不同变体的数据路径独立）
    ds_config_all = build_dataset_config(variant)
    if dataset_name not in ds_config_all:
        raise ValueError(
            f"Dataset '{dataset_name}' 在配置中未找到。"
            f"可用: {list(ds_config_all.keys())}"
        )

    dataset_config = ds_config_all[dataset_name]
    output_data_key = "train_eval_sample_final"
    dict_path = Path(dataset_config[output_data_key])

    # 如果处理后的数据不存在，先预处理
    if not dict_path.exists():
        print(f"处理后的数据不存在（variant={variant}），开始预处理...")
        raw_data_path = Path(RAW_DATA_PATH)

        if dataset_name == "kuairand_data":
            from .preprocess.kuairand.schema import get_variant_dir
            subdir = get_variant_dir(variant)
            input_path = raw_data_path / subdir
            # dict_path.parent.parent = processed_data/KuaiRand-{variant}/
            kuairand_preprocess(input_path, dict_path.parent.parent, variant=variant)
        else:
            raise ValueError(f"未知数据集: {dataset_name}")

    # 加载处理后的数据
    if output_data_key not in dataset_config:
        raise KeyError(f"{output_data_key} 在数据集配置中未找到")

    total_sample_dict = read_pkl_data(dataset_config[output_data_key])

    if "train" in total_sample_dict and "test" in total_sample_dict:
        train_data = total_sample_dict["train"]
        test_data = total_sample_dict["test"]
    else:
        raise KeyError("train 和 test 在数据字典中未找到")

    return train_data, test_data
