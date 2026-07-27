"""
KuaiRand 原始数据加载器

读取所有原始 CSV 文件，仅做最小化清洗，不做特征工程。
输出: 原始 DataFrames，供后续阶段使用。

支持 KuaiRand-1K 和 KuaiRand-27K（通过 ``variant`` 参数切换）。
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd

from .schema import (
    get_log_files,
    get_feature_files,
    LOG_COMMON_COLUMNS,
    USER_SPARSE_FEATURES,
    USER_DENSE_FEATURES,
    ITEM_SPARSE_FEATURES,
    ITEM_BASIC_DENSE_FEATURES,
    ITEM_STATISTIC_FEATURES,
)


def _read_multi_part(data_dir: Path, filenames: List[str], tag: str = "") -> pd.DataFrame:
    """读取一个或多个 CSV 文件并拼接。

    支持单文件和多 part 文件。每个文件会被读入并拼接。

    Args:
        data_dir: ``data/`` 子目录。
        filenames: 文件名列表（1 个或 N 个）。
        tag: 可选标签（用于打印进度）。

    Returns:
        拼接后的 DataFrame。如果没有任何文件存在，返回空 DataFrame。
    """
    dfs = []
    for fname in filenames:
        path = data_dir / fname
        if not path.exists():
            print(f"  Warning: 文件不存在，跳过: {fname}")
            continue
        size_mb = path.stat().st_size / 1e6
        print(f"  读取 {fname} ({size_mb:.0f} MB){f' [{tag}]' if tag else ''}", flush=True)
        dfs.append(pd.read_csv(path))
    if not dfs:
        return pd.DataFrame()
    if len(dfs) == 1:
        return dfs[0]
    return pd.concat(dfs, ignore_index=True)


def load_logs(data_dir: Path, variant: str = "1K") -> pd.DataFrame:
    """读取全部日志文件并拼接。

    Args:
        data_dir: 原始数据目录（包含 data/ 子目录）。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        pd.DataFrame: 拼接后的日志数据，包含额外的 ``split_tag`` 列：
            - ``'history'``: 早期标准日志（仅作用户历史）
            - ``'trainval'``: 后期标准日志（训练/验证/测试）
            - ``'random'``: 随机曝光日志
    """
    data_subdir = data_dir / "data"
    log_files = get_log_files(variant)
    logs = []

    # 早期标准日志 — 用作用户行为历史
    df_early = _read_multi_part(data_subdir, log_files["standard_early"], tag="history")
    if len(df_early) > 0:
        df_early["split_tag"] = "history"
        logs.append(df_early)

    # 后期标准日志 — 训练/验证/测试
    df_late = _read_multi_part(data_subdir, log_files["standard_late"], tag="trainval")
    if len(df_late) == 0:
        raise FileNotFoundError(
            f"未找到 standard_late 日志文件: {log_files['standard_late']}"
        )
    df_late["split_tag"] = "trainval"
    logs.append(df_late)

    # 随机曝光日志
    df_rand = _read_multi_part(data_subdir, log_files["random"], tag="random")
    if len(df_rand) > 0:
        df_rand["split_tag"] = "random"
        logs.append(df_rand)

    df_all = pd.concat(logs, ignore_index=True)

    # 确保所有 LOG_COMMON_COLUMNS 存在（不同日志文件的列可能略有差异）
    for col in LOG_COMMON_COLUMNS:
        if col not in df_all.columns:
            df_all[col] = 0

    print(f"  日志总计: {len(df_all):,} 行, "
          f"history={len(df_all[df_all.split_tag == 'history']):,}, "
          f"trainval={len(df_all[df_all.split_tag == 'trainval']):,}, "
          f"random={len(df_all[df_all.split_tag == 'random']):,}")

    return df_all


def load_trainval_logs(data_dir: Path, variant: str = "1K") -> pd.DataFrame:
    """仅加载后期标准日志（trainval 部分）—— 内存友好。

    与 :func:`load_logs` 不同，此函数不加载 history 和 random 日志。
    27K 时约 106M 行、19 列，约 16GB。

    Args:
        data_dir: 原始数据目录。
        variant: 数据集变体。

    Returns:
        pd.DataFrame: trainval 日志数据（完整列），与 load_logs 中
        ``split_tag == 'trainval'`` 的子集完全等价。
    """
    data_subdir = data_dir / "data"
    log_files = get_log_files(variant)

    df_late = _read_multi_part(data_subdir, log_files["standard_late"], tag="trainval")
    if len(df_late) == 0:
        raise FileNotFoundError(
            f"未找到 standard_late 日志文件: {log_files['standard_late']}"
        )

    # 确保所有 LOG_COMMON_COLUMNS 存在
    for col in LOG_COMMON_COLUMNS:
        if col not in df_late.columns:
            df_late[col] = 0

    print(f"  trainval 日志: {len(df_late):,} 行, {len(df_late.columns)} 列")
    return df_late


def load_history_logs(
    data_dir: Path,
    variant: str = "1K",
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """仅加载早期标准日志（history 部分）—— 内存友好。

    默认仅读取序列构建必需的 5 列，大幅降低内存：
    27K 时 ~80M 行 × 5 列 ≈ 3GB（全 19 列则为 12GB）。

    Args:
        data_dir: 原始数据目录。
        variant: 数据集变体。
        columns: 需要加载的列名列表。默认仅序列构建所需列。

    Returns:
        pd.DataFrame: history 日志数据，仅含指定列。
    """
    data_subdir = data_dir / "data"
    log_files = get_log_files(variant)

    if columns is None:
        columns = ["user_id", "video_id", "date", "time_ms", "is_click"]

    dfs = []
    for fname in log_files["standard_early"]:
        path = data_subdir / fname
        if not path.exists():
            print(f"  Warning: 文件不存在，跳过: {fname}")
            continue
        size_mb = path.stat().st_size / 1e6
        print(f"  读取 {fname} ({size_mb:.0f} MB) [history, {len(columns)} cols]",
              flush=True)
        dfs.append(pd.read_csv(path, usecols=columns))

    if not dfs:
        print("  Warning: 未找到 history 日志文件，序列特征将为空")
        return pd.DataFrame(columns=columns)

    df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]

    for col in columns:
        if col not in df.columns:
            df[col] = 0

    print(f"  history 日志: {len(df):,} 行, {len(df.columns)} 列")
    return df


def load_user_features(data_dir: Path, variant: str = "1K") -> pd.DataFrame:
    """读取用户特征文件并做最小化清洗。

    清洗内容:
    - ``is_live_streamer``: -124 → 0
    - onehot 特征的 float → int 转换

    Args:
        data_dir: 原始数据目录。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        pd.DataFrame: 用户特征，列名按 schema 定义。
    """
    feature_files = get_feature_files(variant)
    path = data_dir / "data" / feature_files["user_features"]

    # 构建需要的列名集合
    needed_cols = set(USER_SPARSE_FEATURES + USER_DENSE_FEATURES)
    # 实际读取时，onehot_feat 列可能存在 float 值
    df = pd.read_csv(path)

    # 只保留需要的列 + 可能需要的原始列
    available = [c for c in needed_cols if c in df.columns]
    missing = needed_cols - set(df.columns)
    if missing:
        print(f"  Warning: 用户特征中缺少列: {missing}")
    df = df[available]

    # -124 → 0 for is_live_streamer
    if "is_live_streamer" in df.columns:
        df["is_live_streamer"] = df["is_live_streamer"].apply(
            lambda x: 0 if x == -124 else x
        )

    # onehot 特征可能存储为 float，转 int
    onehot_cols = [c for c in df.columns if c.startswith("onehot_feat")]
    for col in onehot_cols:
        df[col] = df[col].fillna(0).astype(int)

    print(f"  用户特征: {len(df):,} 行, {len(df.columns)} 列")
    return df


def load_video_features(data_dir: Path, variant: str = "1K") -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取视频基础特征和统计特征。

    Args:
        data_dir: 原始数据目录。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        (video_basic_df, video_stats_df) 元组。
    """
    data_subdir = data_dir / "data"
    feature_files = get_feature_files(variant)

    # 基础特征
    basic_path = data_subdir / feature_files["video_features_basic"]
    print(f"  读取 video_features_basic ({basic_path.stat().st_size / 1e6:.0f} MB)")
    basic_cols_needed = set(ITEM_SPARSE_FEATURES + ITEM_BASIC_DENSE_FEATURES)
    video_basic = pd.read_csv(basic_path)
    available = [c for c in basic_cols_needed if c in video_basic.columns]
    video_basic = video_basic[available]

    # 基本清洗
    # visible_status 可能有缺失，填充 max+1
    if "visible_status" in video_basic.columns:
        max_val = video_basic["visible_status"].max()
        if pd.isna(max_val):
            max_val = 1
        video_basic["visible_status"] = (
            video_basic["visible_status"].fillna(int(max_val) + 1).astype(int)
        )

    # music_type 可能有缺失
    if "music_type" in video_basic.columns:
        max_val = video_basic["music_type"].max()
        if pd.isna(max_val):
            max_val = 1
        video_basic["music_type"] = (
            video_basic["music_type"].fillna(int(max_val) + 1).astype(int)
        )

    # tag: fill NaN with placeholder
    if "tag" in video_basic.columns:
        video_basic["tag"] = video_basic["tag"].fillna("-1")

    print(f"  视频基础特征: {len(video_basic):,} 行, {len(video_basic.columns)} 列")

    # 统计特征（支持多 part）
    stats_filenames = feature_files["video_features_statistic"]
    if isinstance(stats_filenames, str):
        stats_filenames = [stats_filenames]
    video_stats = _read_multi_part(data_subdir, stats_filenames, tag="stats")
    stats_cols_needed = {"video_id"} | set(ITEM_STATISTIC_FEATURES)
    available = [c for c in stats_cols_needed if c in video_stats.columns]
    video_stats = video_stats[available]

    # 统计特征 NaN → 0
    for col in ITEM_STATISTIC_FEATURES:
        if col in video_stats.columns:
            video_stats[col] = video_stats[col].fillna(0.0)

    print(f"  视频统计特征: {len(video_stats):,} 行, {len(video_stats.columns)} 列")

    return video_basic, video_stats
