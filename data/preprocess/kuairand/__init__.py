"""
KuaiRand 预处理子包

暴露分阶段预处理 API。
"""

from .raw_loader import load_logs, load_user_features, load_video_features
from .feature_engineer import (
    FeatureVocabulary,
    build_feature_vocabulary,
    encode_features,
    save_vocabulary,
    load_vocabulary,
    _safe_label_encode,
)
from .assembler import assemble, build_feature_dict_pkl
from .sequence_builder import build_click_history
from . import schema

# 延迟导入以避免循环依赖
def preprocess(input_path, output_path):
    """预处理 KuaiRand-1K 数据（分阶段架构）。"""
    from pathlib import Path
    import numpy as np
    import pandas as pd

    print("=" * 60)
    print("KuaiRand 数据预处理 (新架构)")
    print("=" * 60)

    # Stage 1: 加载原始数据
    print("\n[Stage 1/4] 加载原始数据...")
    log_df = load_logs(input_path)
    user_df = load_user_features(input_path)
    video_basic_df, video_stats_df = load_video_features(input_path)

    # Stage 2: 构建特征词典
    print("\n[Stage 2/4] 构建特征词典（仅使用 trainval 数据）...")
    trainval_log = log_df[log_df["split_tag"] == "trainval"]
    vocab = build_feature_vocabulary(
        user_df, video_basic_df, video_stats_df, trainval_log
    )

    vocab_path = output_path / "feature_dict" / "kuairand_vocabulary.pkl"
    save_vocabulary(vocab, vocab_path)

    feature_dict_path = output_path / "feature_dict" / "kuairand_feature_dict.pkl"
    build_feature_dict_pkl(vocab, feature_dict_path)

    # Stage 3: 编码特征（仅对 trainval 做全特征编码）
    print("\n[Stage 3/4] 编码特征...")
    encoded_trainval = encode_features(
        user_df, video_basic_df, video_stats_df, trainval_log, vocab
    )

    # Stage 4: 构建序列 + 组装导出
    print("\n[Stage 4/4] 构建序列特征并导出...")

    history_log = log_df[log_df["split_tag"] == "history"]
    sequence_log = pd.concat(
        [history_log[["user_id", "video_id", "date", "time_ms", "is_click"]],
         trainval_log[["user_id", "video_id", "date", "time_ms", "is_click"]]],
        ignore_index=True,
    )
    le_video = vocab.label_encoders.get("video_id")
    if le_video is not None:
        sequence_log["video_id"] = _safe_label_encode(
            sequence_log["video_id"], le_video
        ).astype(int)

    click_history = build_click_history(
        sequence_log[["user_id", "video_id", "date", "time_ms", "is_click"]],
        k=schema.DEFAULT_HISTORY_K,
        pad_value=schema.PAD_INDEX,
    )

    hist_keys = (
        sequence_log["user_id"].astype(str) + "_"
        + sequence_log["date"].astype(str) + "_"
        + sequence_log["time_ms"].astype(str)
    )
    hist_map = dict(zip(hist_keys.values, click_history))

    tgt_keys = (
        encoded_trainval["user_id"].astype(str) + "_"
        + encoded_trainval["date"].astype(str) + "_"
        + encoded_trainval["time_ms"].astype(str)
    )
    encoded_trainval["last_k_clicked_items"] = [
        hist_map.get(k, np.full(schema.DEFAULT_HISTORY_K,
                                schema.PAD_INDEX, dtype=np.int64))
        for k in tgt_keys.values
    ]

    data_dict = assemble(
        encoded_trainval,
        vocab,
        output_dir=output_path / "train_eval_sample_final",
    )

    print("\n" + "=" * 60)
    print("预处理完成！")
    train_n = len(data_dict.get("train", {}).get("is_click", []))
    test_n = len(data_dict.get("test", {}).get("is_click", []))
    print(f"  Train 样本: {train_n:,}")
    print(f"  Test 样本:  {test_n:,}")
    print("=" * 60)

    return data_dict


__all__ = [
    "load_logs",
    "load_user_features",
    "load_video_features",
    "FeatureVocabulary",
    "build_feature_vocabulary",
    "encode_features",
    "save_vocabulary",
    "load_vocabulary",
    "assemble",
    "build_feature_dict_pkl",
    "build_click_history",
    "preprocess",
    "schema",
]
