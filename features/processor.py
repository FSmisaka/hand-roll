"""
特征处理模块

将原始数据字典转换为模型可用的 FeatureColumn 列表和标准化的 processed_data 字典。
"""

import logging
from typing import Dict, Any, List, Tuple, Optional
from functools import reduce

import numpy as np
from tqdm import tqdm

from core.feature_column import FeatureColumn
from config.settings import DATASET_CONFIG, build_dataset_config
from data.data_utils import read_pkl_data
from data.preprocess.kuairand.sequential import HistoryWindow

logger = logging.getLogger(__name__)


def apply_feature_transformations(
    features_config: Dict[str, Any], data_dict: Dict[str, Any]
) -> Dict[str, Any]:
    """应用特征变换规则（序列切片、拷贝等）。"""
    transformations = features_config.get("feature_transformations", [])
    if not transformations:
        return data_dict

    transformed_data = data_dict.copy()

    for transform in transformations:
        transform_type = transform.get("type")
        source_features = transform.get("source_features", [])
        target_suffix = transform.get("target_suffix", "")

        if transform_type == "sequence_slice":
            slice_start = transform.get("slice_start")
            slice_end = transform.get("slice_end")
            for source_feat in source_features:
                if source_feat in transformed_data:
                    target_feat = source_feat + target_suffix
                    if slice_end is not None:
                        transformed_data[target_feat] = transformed_data[source_feat][
                            :, slice_start:slice_end
                        ]
                    else:
                        transformed_data[target_feat] = transformed_data[source_feat][
                            :, slice_start:
                        ]

        elif transform_type == "sequence_copy":
            for source_feat in source_features:
                if source_feat in transformed_data:
                    target_feat = source_feat + target_suffix
                    transformed_data[target_feat] = transformed_data[
                        source_feat
                    ].copy()

    return transformed_data


def apply_training_preprocessing(
    training_config: Dict[str, Any],
    train_features: Dict[str, Any],
    train_labels: Any,
) -> Tuple[Dict[str, Any], Any]:
    """训练数据预处理（子采样等）。"""
    processed_features = train_features.copy()
    processed_labels = train_labels

    # 子采样
    subsample_size = training_config.get("subsample_size")
    if subsample_size is not None and subsample_size > 0:
        current_size = len(next(iter(processed_features.values())))
        if current_size > subsample_size:
            logger.debug(
                f"Subsampling training data from {current_size} to {subsample_size}"
            )
            for key, values in processed_features.items():
                processed_features[key] = (
                    values.subset(subsample_size) if isinstance(values, HistoryWindow)
                    else values[:subsample_size]
                )
            if isinstance(processed_labels, list):
                processed_labels = [
                    labels[:subsample_size] for labels in processed_labels
                ]
            else:
                processed_labels = processed_labels[:subsample_size]

    return processed_features, processed_labels


def prepare_features(
    features_config: Dict[str, Any],
    train_data: Dict[str, Any],
    test_data: Dict[str, Any],
    dataset_config: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> Tuple[List[FeatureColumn], Dict[str, Dict[str, Any]]]:
    """
    准备特征列和处理后的数据。

    这是连接原始数据和模型的核心函数，完成:
    1. 加载特征词典（vocab size）
    2. 创建 FeatureColumn 列表
    3. 应用特征变换
    4. 分离特征/标签/评估辅助数据

    Args:
        features_config: 特征配置字典。
        train_data: 训练数据字典。
        test_data: 测试数据字典。
        dataset_config: 数据集配置（可选，默认从 settings 获取）。
        verbose: 是否显示进度条。

    Returns:
        (feature_columns, processed_data) 元组。
        processed_data = {
            "train": {"features": ..., "labels": ...},
            "test": {"features": ..., "labels": ..., "eval_data": ...},
            "all_items": ...,
            "feature_dict": ...,
        }
    """
    # 如果未定义特征，直接返回原始数据
    if not features_config or not features_config.get("features"):
        dataset_name = features_config.get("dataset_name") if features_config else None
        variant = features_config.get("variant", "1K") if features_config else "1K"
        ds_config = dataset_config or (
            build_dataset_config(variant).get(dataset_name, None) if dataset_name else None
        )
        feature_dict = None
        if ds_config is not None:
            try:
                feature_dict = read_pkl_data(ds_config["dict_path"])
            except Exception:
                feature_dict = None
        processed = {"train": train_data, "test": test_data}
        if feature_dict is not None:
            processed["feature_dict"] = feature_dict
        return [], processed

    # 获取数据集名称
    dataset_name = features_config.get("dataset_name")
    if not dataset_name:
        raise ValueError("dataset_name must be specified in features config")

    if dataset_config is None:
        variant = features_config.get("variant", "1K")
        ds_config_all = build_dataset_config(variant)
        if dataset_name not in ds_config_all:
            raise ValueError(f"Dataset '{dataset_name}' not found in config for variant '{variant}'")
        dataset_config = ds_config_all[dataset_name]

    ds_config = dataset_config

    # 加载特征词典
    feature_dict = train_data.get("feature_vocab")
    if feature_dict is None:
        feature_dict = read_pkl_data(ds_config["dict_path"])

    # 获取 embedding 维度
    emb_dim = features_config.get("emb_dim", 8)
    emb_dim_formula = features_config.get("emb_dim_formula", None)
    emb_dim_cap = features_config.get("emb_dim_cap", 64)

    def _compute_emb_dim(vocab_size: int) -> int:
        """按论文公式计算 embedding 维度: 6 × cardinality^(1/4)，最小 4。

        对超大词表特征做维度封顶，避免百万级词表导致 embedding 表过大。
        DCN 论文公式基于 Criteo（最大词表约数千），未考虑百万级场景。
        """
        if emb_dim_formula == "paper":
            dim = int(6.0 * (vocab_size ** 0.25))
            return max(4, min(dim, emb_dim_cap))
        return emb_dim

    # 创建 FeatureColumn 列表
    feature_columns = []
    feature_definitions = features_config.get("features", [])
    max_seq_len = features_config.get("max_seq_len", 50)

    for feat_def in tqdm(feature_definitions, disable=not verbose, desc="构建特征列"):
        feature_name = feat_def["name"]
        explicit_type = feat_def.get("type")

        if feature_name == "hist_len":
            fc = FeatureColumn(name=feature_name, emb_name=None, type="sparse")

        elif explicit_type == "dense":
            fc = FeatureColumn(
                name=feature_name,
                emb_name=None,
                group=feat_def.get("group", []),
                type="dense",
                dimension=feat_def.get("dimension", 1),
                max_len=feat_def.get("max_len", 1),
                dtype=feat_def.get("dtype", "float32"),
            )

        elif explicit_type == "varlen_sparse" or (
            feature_name.startswith("hist_") and explicit_type is None
        ):
            if feature_name == "timestamps":
                fc = FeatureColumn(
                    name=feature_name,
                    emb_name=None,
                    emb_dim=1,
                    vocab_size=1,
                    type="varlen_sparse",
                    max_len=feat_def.get("max_len", max_seq_len),
                )
            else:
                varlen_emb_name = feat_def.get("emb_name", feature_name)
                varlen_vocab = feature_dict[varlen_emb_name]
                varlen_emb_dim = feat_def.get("emb_dim")
                if varlen_emb_dim is None:
                    varlen_emb_dim = _compute_emb_dim(varlen_vocab)
                fc = FeatureColumn(
                    name=feature_name,
                    emb_name=varlen_emb_name,
                    emb_dim=varlen_emb_dim,
                    vocab_size=varlen_vocab,
                    group=feat_def.get("group", []),
                    type="varlen_sparse",
                    max_len=feat_def.get("max_len", max_seq_len),
                    combiner=feat_def.get("combiner", "mean"),
                    att_key_name=feat_def.get("att_key_name"),
                )

        else:
            emb_name = feat_def.get("emb_name", feature_name)
            if emb_name not in feature_dict:
                available = sorted(feature_dict.keys())
                raise KeyError(
                    f"特征 '{feature_name}' (emb_name='{emb_name}') "
                    f"在特征词典中未找到。\n"
                    f"可用特征 ({len(available)}): {available[:20]}..."
                )
            vocab_size = feature_dict[emb_name]
            fc_emb_dim = feat_def.get("emb_dim")
            if fc_emb_dim is None:
                fc_emb_dim = _compute_emb_dim(vocab_size)
            fc = FeatureColumn(
                name=feature_name,
                emb_name=emb_name,
                emb_dim=fc_emb_dim,
                vocab_size=vocab_size,
                group=feat_def.get("group", []),
            )

        feature_columns.append(fc)

    # 特征名称和任务名称
    feature_name_list = [fc.name for fc in feature_columns]
    task_name_list = features_config.get("task_names", ["label"])

    # 特征变换
    train_data_transformed = apply_feature_transformations(
        features_config, train_data
    )
    test_data_transformed = apply_feature_transformations(
        features_config, test_data
    )

    # 分离特征和标签
    train_sample_dict = {
        k: v for k, v in train_data_transformed.items() if k in feature_name_list
    }
    label_products = features_config.get("label_products", {})

    def labels_for(samples):
        labels = {name: samples[name] for name in task_name_list if name not in label_products}
        for name, columns in label_products.items():
            labels[name] = reduce(np.multiply, (samples[column] for column in columns))
        return {name: labels[name] for name in task_name_list}

    train_label_list = list(labels_for(train_data_transformed).values())

    test_sample_dict = {
        k: v for k, v in test_data_transformed.items() if k in feature_name_list
    }
    test_labels = labels_for(test_data_transformed)
    test_eval_data = {
        k: v
        for k, v in test_data_transformed.items()
        if k not in feature_name_list and k not in task_name_list
    }

    processed_data = {
        "train": {"features": train_sample_dict, "labels": train_label_list},
        "test": {
            "features": test_sample_dict,
            "labels": test_labels,
            "eval_data": test_eval_data,
        },
        "all_items": None,
        "feature_dict": feature_dict,
    }

    return feature_columns, processed_data
