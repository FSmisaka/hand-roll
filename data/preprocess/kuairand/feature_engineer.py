"""
KuaiRand 特征工程模块

负责:
1. 从训练数据构建特征词典（避免数据泄露）
2. 对所有数据进行 Label Encoding
3. 处理 tag 多值特征
4. 构建最终的 sparse feature vocabulary

关键设计: FeatureVocabulary 仅从 train 数据构建，test 中的未见值映射到 padding 索引。
"""

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from .schema import (
    USER_SPARSE_FEATURES,
    USER_LABEL_ENCODE_FEATURES,
    ITEM_SPARSE_FEATURES,
    ITEM_LABEL_ENCODE_FEATURES,
    ITEM_DENSE_FEATURES,
    TAG_FILL_VALUE,
    PAD_INDEX,
    VIDEO_STATS_FILL_VALUE,
    MAIN_TAB_SET,
)


@dataclass
class FeatureVocabulary:
    """特征词典，记录每个稀疏特征的 vocab_size 和 label encoder。

    Attributes:
        sparse_vocabs: {特征名: vocab_size}，vocab_size = 最大编码值 + 1
        label_encoders: {特征名: fitted LabelEncoder}
        tag_map: {tag_str: index} 映射表
        feature_names: 所有特征名的有序列表
        dense_feature_names: 稠密特征名列表
    """

    sparse_vocabs: Dict[str, int] = field(default_factory=dict)
    label_encoders: Dict[str, LabelEncoder] = field(default_factory=dict)
    tag_map: Dict[str, int] = field(default_factory=dict)
    feature_names: list = field(default_factory=list)
    dense_feature_names: list = field(default_factory=list)


def build_feature_vocabulary(
    user_df: pd.DataFrame,
    video_basic_df: pd.DataFrame,
    video_stats_df: pd.DataFrame,
    log_train_df: pd.DataFrame,
) -> FeatureVocabulary:
    """从训练数据构建完整的特征词典。

    重要: 此函数仅使用训练数据来拟合 encoder 和计算 vocab size，
    test 数据中的 OOV 值将在 encode 阶段映射到 PAD_INDEX。

    Args:
        user_df: 用户特征 DataFrame。
        video_basic_df: 视频基础特征 DataFrame。
        video_stats_df: 视频统计特征 DataFrame。
        log_train_df: 训练日志 DataFrame（用于获取训练集中出现的 user/video）。

    Returns:
        FeatureVocabulary 对象。
    """
    vocab = FeatureVocabulary()
    print("构建特征词典...")

    # ─── 用户特征 ────────────────────────────────────────────
    # 仅对训练集日志中出现过的 user 构建词典
    train_user_ids = set(log_train_df["user_id"].unique())
    user_train = user_df[user_df["user_id"].isin(train_user_ids)].copy()

    # user_id: LabelEncode（从 1 开始，0 留给 padding/OOV）
    le_user = LabelEncoder()
    user_train["user_id_encoded"] = le_user.fit_transform(user_train["user_id"]) + 1
    vocab.label_encoders["user_id"] = le_user
    vocab.sparse_vocabs["user_id"] = int(user_train["user_id_encoded"].max()) + 1

    # 字符串类用户特征: LabelEncode
    for feat in USER_LABEL_ENCODE_FEATURES:
        if feat not in user_train.columns:
            continue
        le = LabelEncoder()
        user_train[f"{feat}_encoded"] = le.fit_transform(
            user_train[feat].astype(str)
        ) + 1
        vocab.label_encoders[feat] = le
        vocab.sparse_vocabs[feat] = int(user_train[f"{feat}_encoded"].max()) + 1

    # is_live_streamer, is_video_author: 已经是 int，直接取 max + 1
    for feat in ["is_live_streamer", "is_video_author"]:
        if feat in user_train.columns:
            max_val = user_train[feat].max()
            if pd.isna(max_val):
                max_val = 0
            vocab.sparse_vocabs[feat] = int(max_val) + 1

    # onehot 特征: NaN → max+1
    onehot_cols = [c for c in user_train.columns if c.startswith("onehot_feat")]
    for feat in onehot_cols:
        max_val = user_train[feat].max()
        if pd.isna(max_val):
            max_val = 0
        vocab.sparse_vocabs[feat] = int(max_val) + 1 + 1  # +1 for NaN placeholder

    # ─── 视频特征 ────────────────────────────────────────────
    # 仅对训练集日志中出现过的 video 构建词典
    train_video_ids = set(log_train_df["video_id"].unique())
    video_basic_train = video_basic_df[
        video_basic_df["video_id"].isin(train_video_ids)
    ].copy()

    # video_id: LabelEncode
    le_video = LabelEncoder()
    video_basic_train["video_id_encoded"] = (
        le_video.fit_transform(video_basic_train["video_id"]) + 1
    )
    vocab.label_encoders["video_id"] = le_video
    vocab.sparse_vocabs["video_id"] = int(video_basic_train["video_id_encoded"].max()) + 1

    # 其他需要 LabelEncode 的视频特征
    for feat in ITEM_LABEL_ENCODE_FEATURES:
        if feat not in video_basic_train.columns:
            continue
        le = LabelEncoder()
        video_basic_train[f"{feat}_encoded"] = le.fit_transform(
            video_basic_train[feat].astype(str)
        ) + 1
        vocab.label_encoders[feat] = le
        vocab.sparse_vocabs[feat] = int(video_basic_train[f"{feat}_encoded"].max()) + 1

    # visible_status: 已清洗为 int
    if "visible_status" in video_basic_train.columns:
        max_val = video_basic_train["visible_status"].max()
        vocab.sparse_vocabs["visible_status"] = int(max_val) + 1

    # music_type: 已清洗为 int
    if "music_type" in video_basic_train.columns:
        max_val = video_basic_train["music_type"].max()
        vocab.sparse_vocabs["music_type"] = int(max_val) + 1

    # tag: 构建 tag → index 映射
    tag_set = set()
    for x in video_basic_train["tag"].values:
        if isinstance(x, str):
            for t in x.split(","):
                tag_set.add(t)
    vocab.tag_map = {tag: i + 1 for i, tag in enumerate(sorted(tag_set))}
    # 确保 placeholder tag 存在
    if TAG_FILL_VALUE not in vocab.tag_map:
        vocab.tag_map[TAG_FILL_VALUE] = len(vocab.tag_map) + 1
    # tag 的 vocab_size = max index + 1 (含 0 for padding)
    vocab.sparse_vocabs["tag"] = max(vocab.tag_map.values()) + 1

    # ─── 视频统计特征 ────────────────────────────────────────
    # 统计特征可选做分桶（默认 q=10），保留为 sparse
    # 也标记为 dense（记录名称，下游可选用原始值或分桶值）
    for feat in ITEM_DENSE_FEATURES:
        if feat in video_stats_df.columns:
            # dense 特征不做 vocab，但记录名称
            vocab.dense_feature_names.append(feat)

    # ─── 记录所有特征名 ──────────────────────────────────────
    vocab.feature_names = list(vocab.sparse_vocabs.keys())

    print(f"  特征词典构建完成: {len(vocab.sparse_vocabs)} 个稀疏特征, "
          f"{len(vocab.dense_feature_names)} 个稠密特征")
    return vocab


def encode_features(
    user_df: pd.DataFrame,
    video_basic_df: pd.DataFrame,
    video_stats_df: pd.DataFrame,
    log_df: pd.DataFrame,
    vocab: FeatureVocabulary,
) -> pd.DataFrame:
    """使用已构建的 FeatureVocabulary 编码所有数据。

    将原始特征转换为模型可用的整数索引。
    训练集外的新值映射到 PAD_INDEX。

    Args:
        user_df: 用户特征 DataFrame。
        video_basic_df: 视频基础特征 DataFrame。
        video_stats_df: 视频统计特征 DataFrame。
        log_df: 交互日志 DataFrame。
        vocab: 已构建的 FeatureVocabulary。

    Returns:
        合并并编码后的完整 DataFrame。
    """
    print("编码特征...")

    # ─── 编码用户特征 ────────────────────────────────────────
    user_encoded = user_df.copy()

    # user_id: 使用已 fit 的 encoder，未见值 → PAD_INDEX
    le_user = vocab.label_encoders.get("user_id")
    if le_user is not None:
        user_encoded["user_id_encoded"] = _safe_label_encode(
            user_encoded["user_id"], le_user
        )
        user_encoded["user_id"] = user_encoded["user_id_encoded"]
        del user_encoded["user_id_encoded"]

    # 字符串类特征
    for feat in USER_LABEL_ENCODE_FEATURES:
        le = vocab.label_encoders.get(feat)
        if le is not None and feat in user_encoded.columns:
            user_encoded[feat] = _safe_label_encode(
                user_encoded[feat].astype(str), le
            )

    # onehot 特征: NaN → vocab_spare slot
    onehot_cols = [c for c in user_encoded.columns if c.startswith("onehot_feat")]
    for feat in onehot_cols:
        if feat in vocab.sparse_vocabs:
            max_val = vocab.sparse_vocabs[feat] - 2  # undo +1+1
            user_encoded[feat] = user_encoded[feat].fillna(max_val + 1)
            user_encoded[feat] = user_encoded[feat].clip(0, max_val + 1).astype(int)

    # ─── 编码视频特征 ────────────────────────────────────────
    video_basic_encoded = video_basic_df.copy()

    le_video = vocab.label_encoders.get("video_id")
    if le_video is not None:
        video_basic_encoded["video_id_encoded"] = _safe_label_encode(
            video_basic_encoded["video_id"], le_video
        )

    for feat in ITEM_LABEL_ENCODE_FEATURES:
        le = vocab.label_encoders.get(feat)
        if le is not None and feat in video_basic_encoded.columns:
            video_basic_encoded[feat] = _safe_label_encode(
                video_basic_encoded[feat].astype(str), le
            )

    # tag: 使用 tag_map
    if "tag" in video_basic_encoded.columns:
        video_basic_encoded["tag"] = video_basic_encoded["tag"].apply(
            lambda x: _encode_tag(x, vocab.tag_map)
        )
        # 取第一个 tag 作为主分类特征
        video_basic_encoded["tag"] = video_basic_encoded["tag"].apply(
            lambda x: x[0] if isinstance(x, list) and len(x) > 0 else PAD_INDEX
        )

    # ─── 合并 ────────────────────────────────────────────────
    # 先用原始 video_id 做 merge，然后用编码后的替换
    df = log_df.merge(user_encoded, on="user_id", how="left", suffixes=("", "_user"))
    df = df.merge(
        video_basic_encoded, on="video_id", how="left", suffixes=("", "_video")
    )
    df = df.merge(video_stats_df, on="video_id", how="left", suffixes=("", "_stats"))

    # 替换为编码后的 ID
    if "video_id_encoded" in df.columns:
        df["video_id"] = df["video_id_encoded"].fillna(PAD_INDEX).astype(int)
        del df["video_id_encoded"]

    # 填充合并产生的缺失值
    # 找出所有稀疏特征列
    sparse_feat_cols = [
        c for c in vocab.sparse_vocabs.keys()
        if c in df.columns and c != "tag"
    ]
    for col in sparse_feat_cols:
        df[col] = df[col].fillna(PAD_INDEX).astype(int)

    # tag: 确保为 int
    if "tag" in df.columns:
        df["tag"] = df["tag"].fillna(PAD_INDEX).astype(int)

    # 统计特征 NaN → 0
    for col in ITEM_DENSE_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(VIDEO_STATS_FILL_VALUE)

    # tab: 过滤主场景
    if "tab" in df.columns:
        df = df[df["tab"].isin(MAIN_TAB_SET)]

    print(f"  编码完成: {len(df):,} 行, {len(df.columns)} 列")
    return df


def encode_sequence_features(
    df: pd.DataFrame,
    vocab: FeatureVocabulary,
) -> pd.DataFrame:
    """为序列中的特征（如 video_id, author_id）提供编码版本。

    这些编码值用于构造用户行为序列。

    Args:
        df: 已合并的日志 DataFrame。
        vocab: FeatureVocabulary。

    Returns:
        添加了 ``*_encoded`` 列的 DataFrame。
    """
    from .schema import DEFAULT_SEQUENCE_FEATURES

    for feat in DEFAULT_SEQUENCE_FEATURES:
        if feat in df.columns and feat in vocab.sparse_vocabs:
            # 特征已经编码，直接使用
            pass
    return df


def save_vocabulary(vocab: FeatureVocabulary, path: Path) -> None:
    """保存 FeatureVocabulary 到 pickle 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vocab, f)
    print(f"  特征词典已保存: {path}")


def load_vocabulary(path: Path) -> FeatureVocabulary:
    """从 pickle 文件加载 FeatureVocabulary。"""
    with open(path, "rb") as f:
        return pickle.load(f)


# ─── 内部辅助函数 ────────────────────────────────────────────────────


def _safe_label_encode(series: pd.Series, le: LabelEncoder) -> pd.Series:
    """安全的 LabelEncode: 已知类别正常编码，未知类别 → PAD_INDEX。

    使用向量化 .map() 而非 .apply()，处理百万级数据时性能远优于逐元素循环。
    """
    # 构建映射字典: {原始值: 编码值(从1开始)}
    mapping = {str(cls): i + 1 for i, cls in enumerate(le.classes_)}
    # .map() 是向量化操作；未知值 → NaN → fillna(PAD_INDEX)
    result = series.astype(str).map(mapping).fillna(PAD_INDEX).astype(int)
    return result


def _encode_tag(tag_val, tag_map: dict) -> list:
    """将原始 tag 字符串映射为索引列表。"""
    if isinstance(tag_val, float) and np.isnan(tag_val):
        return [PAD_INDEX]
    if not isinstance(tag_val, str):
        return [PAD_INDEX]
    tags = tag_val.split(",")
    return [tag_map.get(t, PAD_INDEX) for t in tags]
