"""
KuaiRand 数据组装与导出模块

职责:
1. 按时间划分 train / val / test
2. 对稠密特征进行分桶（生成对应的 sparse 特征）
3. 计算会话 ID
4. 导出为模型可用的 numpy dict 格式 (pickle)

注: 用户行为序列特征（如 last_k_clicked_items）由上游 preprocess 入口构建，
    本模块仅负责将其连同其他特征一并导出。
"""

import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from .schema import (
    DEFAULT_TEST_DATE,
    DEFAULT_VAL_DAYS,
    ITEM_DENSE_FEATURES,
    PAD_INDEX,
    FEEDBACK_LABELS,
)
from .feature_engineer import FeatureVocabulary
from .sequence_builder import build_session_ids


def assemble(
    df: pd.DataFrame,
    vocab: FeatureVocabulary,
    output_dir: Path,
    test_date: int = DEFAULT_TEST_DATE,
    val_days: int = DEFAULT_VAL_DAYS,
    dense_bins: int = 10,
) -> dict:
    """组装流程: 分片 → 分桶 → 会话 → 导出。

    Args:
        df: 已编码的 trainval 交互 DataFrame。
            可包含预计算的 ``last_k_clicked_items`` 列。
        vocab: 特征词典。
        output_dir: 输出目录。
        test_date: 测试集分界日期（YYYYMMDD）。
        val_days: 验证集天数（从训练集末尾取，当前未强制拆分 val）。
        dense_bins: 稠密特征分桶数（0 表示不分桶）。

    Returns:
        dict: {"train": ..., "test": ...} 数据字典。
    """
    # ─── 分桶稠密特征 ─────────────────────────────────────────
    if dense_bins > 0:
        df = _bin_dense_features(df, dense_bins)

    # ─── 分片 ─────────────────────────────────────────────────
    test_mask = df["date"] == test_date
    test_df = df[test_mask].copy()
    train_df = df[~test_mask].copy()

    if len(test_df) == 0:
        raise ValueError(
            f"测试集为空！test_date={test_date} 在数据中没有匹配记录。"
        )

    print(f"  Train: {len(train_df):,} | Test: {len(test_df):,} "
          f"(test_date={test_date})")

    # ─── 会话 ID ──────────────────────────────────────────────
    print("  计算会话 ID...")
    train_df["session_id"] = build_session_ids(train_df[["user_id", "time_ms"]])
    test_df["session_id"] = build_session_ids(test_df[["user_id", "time_ms"]])

    # ─── 确定导出列 ──────────────────────────────────────────
    # 排除元数据列和内部列
    meta_exclude = {
        "date", "time_ms", "split_tag", "session_id",
        "date_parsed", "is_click_bool",
        "hourmin", "play_time_ms", "duration_ms",
        "profile_stay_time", "comment_stay_time", "is_rand",
    }
    # 排除 merge 产生的后缀列
    suffix_patterns = ("_user", "_video", "_stats")

    output_cols = [
        c for c in df.columns
        if c not in meta_exclude
        and not any(c.endswith(s) for s in suffix_patterns)
    ]

    print(f"  导出 {len(output_cols)} 列: "
          f"特征列 + {len(FEEDBACK_LABELS)} 个反馈标签")

    # ─── 转为 numpy dict ──────────────────────────────────────
    train_dict = {}
    test_dict = {}

    for col in tqdm(output_cols, desc="导出列", unit="col"):
        if col not in train_df.columns:
            continue

        train_vals = train_df[col].values
        test_vals = test_df[col].values

        if col == "last_k_clicked_items":
            # 序列特征: 列表的列表 → object array of arrays
            train_dict[col] = np.array(
                [np.array(x) if not isinstance(x, np.ndarray) else x
                 for x in train_vals],
                dtype=object,
            )
            test_dict[col] = np.array(
                [np.array(x) if not isinstance(x, np.ndarray) else x
                 for x in test_vals],
                dtype=object,
            )
        else:
            try:
                train_dict[col] = train_vals.astype(np.int64)
                test_dict[col] = test_vals.astype(np.int64)
            except (ValueError, TypeError):
                # fallback: keep original dtype
                train_dict[col] = train_vals
                test_dict[col] = test_vals

    # ─── 保存 ─────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "kuairand_train_eval.pkl"
    data_dict = {"train": train_dict, "test": test_dict}
    with open(output_path, "wb") as f:
        pickle.dump(data_dict, f)
    print(f"  数据已保存: {output_path} ({output_path.stat().st_size / 1e6:.0f} MB)")

    return data_dict


def _bin_dense_features(
    df: pd.DataFrame,
    n_bins: int = 10,
) -> pd.DataFrame:
    """对稠密特征进行等频分桶，替换原列为稀疏整数。

    分桶值从 1 开始（0 保留给 padding/缺失）。
    分桶后的列名保持不变。

    Args:
        df: 包含稠密特征的 DataFrame。
        n_bins: 分桶数。

    Returns:
        稠密列已被替换为分桶整数的 DataFrame。
    """
    result = df.copy()
    for feat in tqdm(ITEM_DENSE_FEATURES, desc="稠密特征分桶", unit="feat"):
        if feat not in result.columns:
            continue
        col_data = result[feat]
        try:
            binned = pd.qcut(
                col_data, q=n_bins, labels=False, duplicates="drop"
            )
            # 分桶值从 1 开始（0 留给缺失/padding）
            result[feat] = binned.fillna(-1).astype(int) + 1
            # 将 -1 fillna 对应的 0 替换为 PAD_INDEX
            result[feat] = result[feat].clip(PAD_INDEX, None)
        except Exception:
            # 分桶失败（如方差为 0），全部填充为 PAD_INDEX
            result[feat] = PAD_INDEX
    return result


def build_feature_dict_pkl(vocab: FeatureVocabulary, output_path: Path) -> None:
    """将 FeatureVocabulary 导出为与旧格式兼容的 feature_dict.pkl。

    格式: {feature_name: vocab_size}

    Args:
        vocab: FeatureVocabulary 对象。
        output_path: 输出路径。
    """
    feature_dict = dict(vocab.sparse_vocabs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(feature_dict, f)
    print(f"  feature_dict 已保存: {output_path}")
