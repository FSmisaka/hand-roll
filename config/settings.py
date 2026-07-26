"""
数据集路径配置

集中管理所有数据集的原始数据路径和处理后数据路径。
"""

import os
from pathlib import Path
from utils.helpers import load_env_with_fallback

# 自动加载环境变量
load_env_with_fallback()

PROCESSED_DATA_PATH = os.getenv("PROCESSED_DATA_PATH", "./data/processed_data")

DATASET_CONFIG = {
    "kuairand_data": {
        "dataset_name": "kuairand_data",
        # 新版 FeatureVocabulary 对象路径（完整信息）
        "vocabulary_path": os.path.join(
            PROCESSED_DATA_PATH, "feature_dict", "kuairand_vocabulary.pkl"
        ),
        # 兼容旧版 feature_dict 路径（{feature_name: vocab_size}）
        "dict_path": os.path.join(
            PROCESSED_DATA_PATH, "feature_dict", "kuairand_feature_dict.pkl"
        ),
        "train_sample_raw": os.path.join(
            PROCESSED_DATA_PATH, "train_eval_sample_raw", "kuairand_1k_train.csv"
        ),
        "test_sample_raw": os.path.join(
            PROCESSED_DATA_PATH, "train_eval_sample_raw", "kuairand_1k_test.csv"
        ),
        "train_eval_sample_final": os.path.join(
            PROCESSED_DATA_PATH,
            "train_eval_sample_final",
            "kuairand_train_eval.pkl",
        ),
    },
}
