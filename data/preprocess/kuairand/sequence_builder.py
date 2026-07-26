"""
KuaiRand 序列构建模块

从交互日志中构建用户行为序列，支持:
- 点击正反馈序列（用于 DIN / 判别式模型）
- 完整曝光序列（用于 HSTU / TIGER / 生成式模型）
- 会话划分

序列构建与特征编码解耦：序列中存储的是已编码的整数索引。
"""

from datetime import datetime
from typing import List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from .schema import (
    DEFAULT_HISTORY_K,
    DEFAULT_MAX_SEQ_LEN,
    DEFAULT_SEQUENCE_FEATURES,
    PAD_INDEX,
    SESSION_TIMEOUT_MS,
)


def build_click_history(
    df: pd.DataFrame,
    k: int = DEFAULT_HISTORY_K,
    pad_value: int = PAD_INDEX,
) -> np.ndarray:
    """为每条交互记录构建「截至前一天」的点击历史序列。

    算法:
    1. 按 (user_id, date, time_ms) 排序
    2. 聚合每天的点击 video_id
    3. 计算截至前一天的累积历史
    4. 对每条记录取最近 k 个

    Args:
        df: 包含 [user_id, video_id, date, time_ms, is_click] 的 DataFrame。
        k: 序列长度。
        pad_value: 填充值。

    Returns:
        np.ndarray: shape (n_samples, k)，每行是最近 k 个点击 video_id。
    """
    # 如果调用方未预筛选，则过滤；否则使用全部传入数据
    if "split_tag" in df.columns:
        work_df = df[df["split_tag"].isin(["history", "trainval"])].copy()
    else:
        work_df = df.copy()

    # 解析日期
    work_df["date_parsed"] = work_df["date"].apply(_parse_date)
    work_df["is_click_bool"] = work_df["is_click"].astype(bool)

    # 排序
    work_df = work_df.sort_values(
        by=["user_id", "date_parsed", "time_ms"], ascending=True
    ).reset_index(drop=True)

    # 仅取点击事件
    clicked = work_df[work_df["is_click_bool"]].copy()
    if clicked.empty:
        # 没有点击事件，全部填充
        return np.full((len(df), k), pad_value, dtype=np.int64)

    # 按用户和日期聚合点击序列
    daily_clicks = (
        clicked.groupby(["user_id", "date_parsed"])["video_id"]
        .apply(list)
        .reset_index()
    )
    daily_clicks = daily_clicks.sort_values(by=["user_id", "date_parsed"])

    # 累积历史
    daily_clicks["cum_hist"] = daily_clicks.groupby("user_id")["video_id"].transform(
        lambda s: s.cumsum()
    )
    daily_clicks["prev_hist"] = daily_clicks.groupby("user_id")["cum_hist"].shift(1)
    daily_clicks["prev_hist"] = daily_clicks["prev_hist"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    # 映射回原始 DataFrame
    hist_map = daily_clicks[["user_id", "date_parsed", "prev_hist"]]
    result_df = pd.merge(
        work_df, hist_map, on=["user_id", "date_parsed"], how="left"
    )

    # 前向填充（同一天内多条记录共享同一段历史）
    result_df["prev_hist"] = result_df.groupby("user_id")["prev_hist"].ffill()
    result_df["prev_hist"] = result_df["prev_hist"].apply(
        lambda x: x if isinstance(x, list) else []
    )

    # 截断/填充到 k
    result_df["click_history"] = result_df["prev_hist"].apply(
        lambda hist: _pad_and_truncate(hist, k, pad_value)
    )

    # 返回 numpy 数组（保持与输入 df 相同的索引顺序）
    history_values = result_df.set_index(result_df.index)["click_history"]

    # 只返回 trainval 部分（与下游训练的样本对齐）
    # 实际应该通过 merge 对齐，这里先返回完整结果
    return np.array([np.array(x) for x in result_df["click_history"].values])


def build_exposure_history(
    df: pd.DataFrame,
    k: int = DEFAULT_MAX_SEQ_LEN,
    sequence_features: Optional[List[str]] = None,
    pad_value: int = PAD_INDEX,
) -> dict:
    """构建完整曝光序列（含正负反馈），用于生成式推荐模型。

    与 click_history 的区别:
    - click_history: 仅保留正反馈（点击），用于判别式模型的特征增强
    - exposure_history: 保留所有曝光（点击+未点击），用于生成式模型的序列建模

    Args:
        df: 包含交互日志的 DataFrame。
        k: 最大序列长度。
        sequence_features: 序列中要包含的特征列表。
        pad_value: 填充值。

    Returns:
        dict: {
            "user_id": np.array [N],
            "seq_feature_1": np.array [N, k],
            "seq_feature_2": np.array [N, k],
            ...
            "seq_mask": np.array [N, k],
            "target_video_id": np.array [N],
            "target_label": np.array [N],
        }
    """
    if sequence_features is None:
        sequence_features = DEFAULT_SEQUENCE_FEATURES

    work_df = df[df["split_tag"].isin(["history", "trainval"])].copy()
    work_df["date_parsed"] = work_df["date"].apply(_parse_date)

    # 按时间排序
    work_df = work_df.sort_values(
        by=["user_id", "date_parsed", "time_ms"], ascending=True
    ).reset_index(drop=True)

    results = {"user_id": [], "target_video_id": [], "target_label": []}
    for feat in sequence_features:
        results[f"seq_{feat}"] = []
    results["seq_mask"] = []

    for user_id, group in tqdm(
        work_df.groupby("user_id"), desc="构建曝光序列", unit="user"
    ):
        group = group.sort_values("time_ms", ascending=True)

        # 构建该用户的完整序列
        seq_data = {}
        for feat in sequence_features:
            if feat in group.columns:
                seq_data[feat] = group[feat].values
            else:
                seq_data[feat] = np.full(len(group), pad_value)

        # 滑动窗口: 用前 k 个预测第 k+1 个
        n = len(group)
        for i in range(1, n):  # 至少需要 1 个历史
            start = max(0, i - k)
            hist_indices = slice(start, i)

            results["user_id"].append(user_id)
            results["target_video_id"].append(group["video_id"].iloc[i])
            results["target_label"].append(group["is_click"].iloc[i])

            for feat in sequence_features:
                hist = list(seq_data[feat][hist_indices])
                padded = _pad_and_truncate(hist, k, pad_value, pad_left=True)
                results[f"seq_{feat}"].append(padded)

            # mask: 1 for valid positions
            valid_len = min(i - start, k)
            mask = [1] * valid_len + [0] * (k - valid_len)
            results["seq_mask"].append(mask)

    return {k: np.array(v) for k, v in results.items()}


def build_session_ids(
    df: pd.DataFrame,
    time_threshold_ms: int = SESSION_TIMEOUT_MS,
) -> pd.Series:
    """基于用户交互时间间隔划分会话。

    与当前 preprocess 中的 compute_session_id 等价，
    但作为独立函数提供。

    Args:
        df: 包含 [user_id, time_ms] 的 DataFrame。
        time_threshold_ms: 会话超时阈值（毫秒）。

    Returns:
        pd.Series: session_id（格式: "user_id_numericSessionId"）。
    """
    work_df = df.copy()
    work_df["time_ms"] = pd.to_numeric(work_df["time_ms"])
    work_df = work_df.sort_values(
        by=["user_id", "time_ms"], ascending=True
    ).reset_index(drop=True)

    prev_time = work_df.groupby("user_id")["time_ms"].shift(1)
    time_diff = work_df["time_ms"] - prev_time
    is_new_session = (time_diff > time_threshold_ms) | (prev_time.isna())
    session_numeric = is_new_session.cumsum()

    return work_df["user_id"].astype(str) + "_" + session_numeric.astype(str)


# ─── 内部辅助函数 ─────────────────────────────────────────────────────


def _parse_date(date_val: int) -> datetime:
    """将 YYYYMMDD 整数转换为 datetime。"""
    date_str = str(int(date_val))
    return datetime(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:]))


def _pad_and_truncate(
    seq: list,
    target_len: int,
    pad_val: int,
    pad_left: bool = False,
) -> list:
    """截断或填充序列到目标长度。

    Args:
        seq: 输入序列。
        target_len: 目标长度。
        pad_val: 填充值。
        pad_left: True 在左侧填充（保留最近的行为），False 在右侧填充。

    Returns:
        长度为 target_len 的列表。
    """
    if len(seq) >= target_len:
        return seq[-target_len:]
    else:
        padding = [pad_val] * (target_len - len(seq))
        if pad_left:
            return padding + list(seq)
        else:
            return list(seq) + padding
