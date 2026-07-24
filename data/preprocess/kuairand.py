"""
KuaiRand 数据集预处理

将 KuaiRand-1K 原始数据处理为模型可用的训练/测试格式。
原始数据来源: KuaiRand-Pure (https://kuairand.com)
"""

import pickle
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder


def preprocess(input_path: Path, output_path: Path) -> dict:
    """预处理 KuaiRand-1K 数据。

    Args:
        input_path: 原始数据目录（包含 data/ 子目录）。
        output_path: 输出目录。

    Returns:
        dict: 处理后的训练/测试数据字典。
    """
    print("加载 KuaiRand 数据...")

    # 日志数据（用户交互记录）
    log_df = pd.read_csv(input_path / "data" / "log_standard_4_22_to_5_08_1k.csv")

    # 用户基础特征
    user_features = pd.read_csv(input_path / "data" / "user_features_1k.csv")

    # 视频基础特征
    video_features_basic = pd.read_csv(
        input_path / "data" / "video_features_basic_1k.csv"
    )

    # 视频统计特征
    video_features_statistics = pd.read_csv(
        input_path / "data" / "video_features_statistic_1k.csv"
    )

    # 选择日志列
    select_log_columns = [
        "user_id", "video_id", "date", "time_ms",
        "is_click", "is_like", "is_follow", "is_comment",
        "is_forward", "is_hate", "long_view", "is_profile_enter", "tab",
    ]
    new_log_df = log_df[select_log_columns]

    # ─── 用户特征处理 ─────────────────────────────────────────
    print("处理用户特征...")
    user_sparse_feature_columns = [
        "user_id", "user_active_degree", "is_live_streamer",
        "is_video_author", "follow_user_num_range", "fans_user_num_range",
        "friend_user_num_range", "register_days_range",
    ] + [f"onehot_feat{i}" for i in range(18)]

    new_user_feature_df = user_features[user_sparse_feature_columns]

    # is_live_streamer: -124 → 0
    new_user_feature_df["is_live_streamer"] = new_user_feature_df[
        "is_live_streamer"
    ].apply(lambda x: 0 if x == -124 else x)

    # LabelEncode 字符串特征
    user_label_encode_columns = [
        "user_id", "user_active_degree", "follow_user_num_range",
        "fans_user_num_range", "friend_user_num_range", "register_days_range",
    ]
    for feat_name in user_label_encode_columns:
        le = LabelEncoder()
        new_user_feature_df[feat_name + "_encode"] = (
            le.fit_transform(new_user_feature_df[feat_name]) + 1
        )
        if feat_name != "user_id":
            new_user_feature_df[feat_name] = new_user_feature_df[
                feat_name + "_encode"
            ]
            del new_user_feature_df[feat_name + "_encode"]

    # onehot 特征: NaN → max+1
    onehot_feat_columns = [c for c in user_sparse_feature_columns if "onehot_" in c]
    for feat_name in onehot_feat_columns:
        max_val = new_user_feature_df[feat_name].max()
        new_user_feature_df[feat_name].fillna(value=max_val + 1, inplace=True)
        new_user_feature_df[feat_name] = new_user_feature_df[feat_name].astype(int)

    # ─── 视频特征处理 ─────────────────────────────────────────
    print("处理视频基础特征...")
    select_video_basic_columns = [
        "video_id", "author_id", "video_type", "upload_type",
        "visible_status", "music_id", "music_type", "tag",
    ]
    new_video_basic_df = video_features_basic[select_video_basic_columns]

    # 填充缺失并转 int
    for feat_name in ["visible_status", "music_type"]:
        max_val = new_video_basic_df[feat_name].max()
        new_video_basic_df[feat_name].fillna(value=max_val + 1, inplace=True)
        new_video_basic_df[feat_name] = new_video_basic_df[feat_name].astype(int)

    # LabelEncode 视频特征
    video_sparse_columns = [
        c for c in select_video_basic_columns if c not in ("tag",)
    ]
    for feat_name in video_sparse_columns:
        le = LabelEncoder()
        new_video_basic_df[feat_name + "_encode"] = (
            le.fit_transform(new_video_basic_df[feat_name]) + 1
        )
        if feat_name != "video_id":
            new_video_basic_df[feat_name] = new_video_basic_df[
                feat_name + "_encode"
            ]
            del new_video_basic_df[feat_name + "_encode"]

    # tag: 逗号分隔 → 取第一个
    new_video_basic_df["tag"].fillna(value="-1", inplace=True)
    tag_set = set()
    for x in new_video_basic_df["tag"].values:
        for tag in x.split(","):
            tag_set.add(tag)
    tag_map_dict = {tag: i + 1 for i, tag in enumerate(tag_set)}
    new_video_basic_df["tag"] = new_video_basic_df["tag"].apply(
        lambda x: [tag_map_dict[tag] for tag in x.split(",")]
    )

    # ─── 视频统计特征处理 ─────────────────────────────────────
    print("处理视频统计特征...")
    video_dense_feature_columns = [
        "show_cnt", "show_user_num", "play_cnt", "play_user_num",
        "play_duration", "complete_play_cnt", "complete_play_user_num",
        "valid_play_cnt", "valid_play_user_num", "long_time_play_cnt",
        "long_time_play_user_num", "short_time_play_cnt",
        "short_time_play_user_num", "play_progress", "comment_stay_duration",
        "like_cnt", "like_user_num", "click_like_cnt", "double_click_cnt",
        "cancel_like_cnt", "cancel_like_user_num", "comment_cnt",
        "comment_user_num", "direct_comment_cnt", "reply_comment_cnt",
        "delete_comment_cnt", "delete_comment_user_num", "comment_like_cnt",
        "comment_like_user_num", "follow_cnt", "follow_user_num",
        "cancel_follow_cnt", "cancel_follow_user_num", "share_cnt",
        "share_user_num", "download_cnt", "download_user_num", "report_cnt",
        "report_user_num", "reduce_similar_cnt", "reduce_similar_user_num",
        "collect_cnt", "collect_user_num", "cancel_collect_cnt",
        "cancel_collect_user_num", "direct_comment_user_num",
        "reply_comment_user_num", "share_all_cnt", "share_all_user_num",
        "outsite_share_all_cnt",
    ]
    new_video_stats_df = video_features_statistics[
        ["video_id"] + video_dense_feature_columns
    ]

    for feat_name in video_dense_feature_columns:
        new_video_stats_df[feat_name].fillna(value=0.0, inplace=True)

    # ─── 合并特征 ─────────────────────────────────────────────
    print("合并特征...")
    df_merged = new_log_df.merge(new_user_feature_df, on="user_id", how="left")
    df_merged = df_merged.merge(new_video_basic_df, on="video_id", how="left")
    df_merged = df_merged.merge(new_video_stats_df, on="video_id", how="left")

    # 替换为编码后的 ID
    df_merged["user_id"] = df_merged["user_id_encode"]
    df_merged["video_id"] = df_merged["video_id_encode"]
    del df_merged["user_id_encode"]
    del df_merged["video_id_encode"]

    # tag: 取第一个
    df_merged["tag"] = df_merged["tag"].apply(
        lambda x: [0] if isinstance(x, float) and np.isnan(x) else x
    )
    df_merged["tag"] = df_merged["tag"].apply(lambda x: x[0])
    df_merged.fillna(value=0, inplace=True)

    # 数值特征分桶
    for feat_name in tqdm(video_dense_feature_columns, desc="数值特征分桶"):
        df_merged[feat_name + "_binned"] = pd.qcut(
            df_merged[feat_name], q=10, labels=False, duplicates="drop"
        )
        df_merged[feat_name] = df_merged[feat_name + "_binned"]
        del df_merged[feat_name + "_binned"]

    # 类型转换
    for feat_name in [c for c in df_merged.columns if c != "tag"]:
        df_merged[feat_name] = df_merged[feat_name].astype(int)

    # 保留主场景
    main_tab_set = {1, 0, 4, 2, 6}
    df_merged = df_merged[df_merged["tab"].isin(main_tab_set)]

    # tab 编码
    le = LabelEncoder()
    df_merged["tab_encode"] = le.fit_transform(df_merged["tab"])
    df_merged["tab"] = df_merged["tab_encode"]
    del df_merged["tab_encode"]

    # ─── 历史序列 ─────────────────────────────────────────────
    print("计算用户历史点击序列...")

    def convert_date(date: int):
        date_str = str(date)
        return datetime(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:]))

    def compute_last_k_clicked_history(df, k=20, pad_value=0):
        df_processed = df.copy()
        df_processed["date"] = df_processed["date"].apply(convert_date)
        df_processed["is_click"] = df_processed["is_click"].astype(bool)
        df_processed = df_processed.sort_values(
            by=["user_id", "date", "time_ms"], ascending=True
        )
        df_processed.reset_index(drop=True, inplace=True)

        clicked_df = df_processed[df_processed["is_click"]].copy()
        if clicked_df.empty:
            df_processed["last_k_clicked_items"] = [[pad_value] * k] * len(df_processed)
            return df_processed

        daily_clicks = (
            clicked_df.groupby(["user_id", "date"])["video_id"]
            .apply(list)
            .reset_index()
        )
        daily_clicks = daily_clicks.sort_values(by=["user_id", "date"])
        daily_clicks["cumulative_history"] = daily_clicks.groupby("user_id")[
            "video_id"
        ].transform(lambda s: s.cumsum())
        daily_clicks["prev_days_history"] = daily_clicks.groupby("user_id")[
            "cumulative_history"
        ].shift(1)
        daily_clicks["prev_days_history"] = daily_clicks["prev_days_history"].apply(
            lambda x: x if isinstance(x, list) else []
        )

        history_map = daily_clicks[["user_id", "date", "prev_days_history"]]
        df_processed = pd.merge(
            df_processed, history_map, on=["user_id", "date"], how="left"
        )
        df_processed = df_processed.sort_values(
            by=["user_id", "date", "time_ms"], ascending=True
        )
        df_processed["propagated_history"] = df_processed.groupby("user_id")[
            "prev_days_history"
        ].ffill()
        df_processed["propagated_history"] = df_processed["propagated_history"].apply(
            lambda x: x if isinstance(x, list) else []
        )

        def pad_and_truncate(history_list, target_k, pad_val):
            last_k = history_list[-target_k:]
            pad_len = target_k - len(last_k)
            return [pad_val] * pad_len + last_k

        df_processed["last_k_clicked_items"] = df_processed["propagated_history"].apply(
            lambda hist: pad_and_truncate(hist, k, pad_value)
        )
        return df_processed.drop(columns=["prev_days_history", "propagated_history"])

    df_merged_with_history = compute_last_k_clicked_history(
        df_merged[["user_id", "video_id", "date", "time_ms", "is_click"]],
        pad_value=0,
    )
    df_merged["last_k_clicked_items"] = list(
        df_merged_with_history["last_k_clicked_items"].values
    )

    # ─── 会话 ID ──────────────────────────────────────────────
    print("计算会话 ID...")

    def compute_session_id(df, time_threshold_minutes=30):
        df_processed = df.copy()
        df_processed["time_ms"] = pd.to_numeric(df_processed["time_ms"])
        df_processed = df_processed.sort_values(
            by=["user_id", "time_ms"], ascending=True
        )
        df_processed.reset_index(drop=True, inplace=True)

        time_threshold_ms = time_threshold_minutes * 60 * 1000
        prev_time_ms = df_processed.groupby("user_id")["time_ms"].shift(1)
        time_diff_ms = df_processed["time_ms"] - prev_time_ms
        is_new_session = (time_diff_ms > time_threshold_ms) | (prev_time_ms.isna())
        session_numeric_id = is_new_session.cumsum()
        return (
            df_processed["user_id"].astype(str)
            + "_"
            + session_numeric_id.astype(str)
        )

    df_merged = df_merged.reset_index(drop=True)
    df_merged["session_id"] = compute_session_id(df_merged[["user_id", "time_ms"]])

    # ─── 特征词典 ─────────────────────────────────────────────
    print("生成特征词典...")
    not_feat_dict_columns = [
        "date", "time_ms", "is_click", "is_like", "is_follow",
        "is_comment", "is_forward", "is_hate", "long_view",
        "is_profile_enter", "session_id", "last_k_clicked_items",
    ]
    total_columns = [
        c for c in df_merged.columns if c not in not_feat_dict_columns
    ]

    final_feature_dict = {}
    for feat_name in total_columns:
        final_feature_dict[feat_name] = df_merged[feat_name].max() + 1

    # 保存特征词典
    save_path = output_path / "feature_dict" / "kuairand_feature_dict.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(final_feature_dict, f)

    # ─── 划分训练/测试集 ──────────────────────────────────────
    print("划分训练和测试集...")
    test_df = df_merged[df_merged["date"] == 20220508]
    train_df = df_merged[df_merged["date"] != 20220508]
    del train_df["date"]
    del test_df["date"]
    del train_df["time_ms"]
    del test_df["time_ms"]

    # 转换为字典格式
    train_eval_dict = {}
    for data_type, data_df in zip(["train", "test"], [train_df, test_df]):
        train_eval_dict[data_type] = {}
        for feat_name in data_df.columns:
            if feat_name != "last_k_clicked_items":
                train_eval_dict[data_type][feat_name] = np.array(
                    data_df[feat_name].values
                )
            else:
                train_eval_dict[data_type][feat_name] = np.array(
                    [np.array(x) for x in data_df[feat_name].values]
                )

    # 保存
    save_path = (
        output_path / "train_eval_sample_final" / "kuairand_train_eval.pkl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(train_eval_dict, f)

    print("KuaiRand 预处理完成。")
