"""
KuaiRand 原始数据加载器

读取所有原始 CSV 文件，仅做最小化清洗，不做特征工程。
输出: 原始 DataFrames，供后续阶段使用。
"""

from pathlib import Path

import pandas as pd

from .schema import (
    LOG_FILES,
    LOG_COMMON_COLUMNS,
    USER_SPARSE_FEATURES,
    USER_DENSE_FEATURES,
    ITEM_SPARSE_FEATURES,
    ITEM_BASIC_DENSE_FEATURES,
    ITEM_STATISTIC_FEATURES,
)


def load_logs(data_dir: Path) -> pd.DataFrame:
    """读取全部三个日志文件并拼接。

    Args:
        data_dir: 原始数据目录（包含 data/ 子目录）。

    Returns:
        pd.DataFrame: 拼接后的日志数据，包含额外的 ``split_tag`` 列：
            - ``'history'``: log_standard_4_08_to_4_21（仅作用户历史）
            - ``'trainval'``: log_standard_4_22_to_5_08（训练/验证/测试）
            - ``'random'``: log_random_4_22_to_5_08（随机曝光）
    """
    data_subdir = data_dir / "data"
    logs = []

    # 早期标准日志 — 用作用户行为历史
    early_path = data_subdir / LOG_FILES["standard_early"]
    if early_path.exists():
        print(f"  读取 {LOG_FILES['standard_early']} ({early_path.stat().st_size / 1e6:.0f} MB)", flush=True)
        df_early = pd.read_csv(early_path)
        df_early["split_tag"] = "history"
        logs.append(df_early)

    # 后期标准日志 — 训练/验证/测试
    late_path = data_subdir / LOG_FILES["standard_late"]
    print(f"  读取 {LOG_FILES['standard_late']} ({late_path.stat().st_size / 1e6:.0f} MB)")
    df_late = pd.read_csv(late_path)
    df_late["split_tag"] = "trainval"
    logs.append(df_late)

    # 随机曝光日志
    rand_path = data_subdir / LOG_FILES["random"]
    if rand_path.exists():
        print(f"  读取 {LOG_FILES['random']} ({rand_path.stat().st_size / 1e6:.0f} MB)")
        df_rand = pd.read_csv(rand_path)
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


def load_user_features(data_dir: Path) -> pd.DataFrame:
    """读取用户特征文件并做最小化清洗。

    清洗内容:
    - ``is_live_streamer``: -124 → 0
    - onehot 特征的 float → int 转换

    Args:
        data_dir: 原始数据目录。

    Returns:
        pd.DataFrame: 用户特征，列名按 schema 定义。
    """
    path = data_dir / "data" / "user_features_1k.csv"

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


def load_video_features(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读取视频基础特征和统计特征。

    Args:
        data_dir: 原始数据目录。

    Returns:
        (video_basic_df, video_stats_df) 元组。
    """
    data_subdir = data_dir / "data"

    # 基础特征
    basic_path = data_subdir / "video_features_basic_1k.csv"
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

    # 统计特征
    stats_path = data_subdir / "video_features_statistic_1k.csv"
    print(f"  读取 video_features_statistic ({stats_path.stat().st_size / 1e6:.0f} MB)")
    stats_cols_needed = {"video_id"} | set(ITEM_STATISTIC_FEATURES)
    video_stats = pd.read_csv(stats_path)
    available = [c for c in stats_cols_needed if c in video_stats.columns]
    video_stats = video_stats[available]

    # 统计特征 NaN → 0
    for col in ITEM_STATISTIC_FEATURES:
        if col in video_stats.columns:
            video_stats[col] = video_stats[col].fillna(0.0)

    print(f"  视频统计特征: {len(video_stats):,} 行, {len(video_stats.columns)} 列")

    return video_basic, video_stats
