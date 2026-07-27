"""
KuaiRand 数据集 Schema 定义

集中管理 KuaiRand 数据集（1K / 27K）的所有字段名、特征分组和数据类型。
这是整个数据处理流程的「单一真相源」——所有下游模块引用此处定义，
而非硬编码列名。

数据来源: https://kuairand.com
"""

from typing import Dict, List

# ═══════════════════════════════════════════════════════════════════════
# 日志文件列表（按数据变体）
# ═══════════════════════════════════════════════════════════════════════

# KuaiRand-1K: 所有日志文件为单文件
_LOG_FILES_1K: Dict[str, List[str]] = {
    "standard_early": ["log_standard_4_08_to_4_21_1k.csv"],   # 4/08 - 4/21 标准推荐日志
    "standard_late":  ["log_standard_4_22_to_5_08_1k.csv"],    # 4/22 - 5/08 标准推荐日志
    "random":         ["log_random_4_22_to_5_08_1k.csv"],       # 4/22 - 5/08 随机曝光日志
}

# KuaiRand-27K: standard 日志拆为两个 part，random 为单文件
_LOG_FILES_27K: Dict[str, List[str]] = {
    "standard_early": [
        "log_standard_4_08_to_4_21_27k_part1.csv",
        "log_standard_4_08_to_4_21_27k_part2.csv",
    ],
    "standard_late": [
        "log_standard_4_22_to_5_08_27k_part1.csv",
        "log_standard_4_22_to_5_08_27k_part2.csv",
    ],
    "random": ["log_random_4_22_to_5_08_27k.csv"],
}

# 特征文件定义（按数据变体）
_FEATURE_FILES: Dict[str, dict] = {
    "1K": {
        "user_features": "user_features_1k.csv",
        "video_features_basic": "video_features_basic_1k.csv",
        "video_features_statistic": ["video_features_statistic_1k.csv"],
    },
    "27K": {
        "user_features": "user_features_27k.csv",
        "video_features_basic": "video_features_basic_27k.csv",
        "video_features_statistic": [
            "video_features_statistic_27k_part1.csv",
            "video_features_statistic_27k_part2.csv",
            "video_features_statistic_27k_part3.csv",
        ],
    },
}

# 数据子目录名
VARIANT_DIR: Dict[str, str] = {
    "1K": "KuaiRand-1K",
    "27K": "KuaiRand-27K",
}


def get_log_files(variant: str = "1K") -> Dict[str, List[str]]:
    """返回指定变体的日志文件列表。

    Args:
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        {log_key: [file_names]} 映射，每个值为文件名列表（支持多 part）。
    """
    mapping = {"1K": _LOG_FILES_1K, "27K": _LOG_FILES_27K}
    if variant not in mapping:
        raise ValueError(f"未知数据集变体: {variant}，可选: {list(mapping.keys())}")
    return mapping[variant]


def get_feature_files(variant: str = "1K") -> dict:
    """返回指定变体的特征文件名。

    Args:
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。

    Returns:
        包含 ``user_features``, ``video_features_basic``, ``video_features_statistic`` 的字典。
        statistic 值为列表（支持多 part）。
    """
    if variant not in _FEATURE_FILES:
        raise ValueError(f"未知数据集变体: {variant}，可选: {list(_FEATURE_FILES.keys())}")
    return _FEATURE_FILES[variant]


def get_variant_dir(variant: str = "1K") -> str:
    """返回指定变体的数据子目录名。"""
    if variant not in VARIANT_DIR:
        raise ValueError(f"未知数据集变体: {variant}，可选: {list(VARIANT_DIR.keys())}")
    return VARIANT_DIR[variant]


# 向后兼容: LOG_FILES 默认指向 1K（单文件 → 字符串形式）
LOG_FILES = {k: v[0] for k, v in _LOG_FILES_1K.items()}

# ═══════════════════════════════════════════════════════════════════════
# 日志字段定义
# ═══════════════════════════════════════════════════════════════════════

LOG_COMMON_COLUMNS = [
    "user_id",          # int64   - 用户 ID
    "video_id",         # int64   - 视频 ID
    "date",             # int64   - 日期 (YYYYMMDD)
    "hourmin",          # int64   - 时间 (HHMM)
    "time_ms",          # int64   - 毫秒时间戳
    "is_click",         # int64   - 是否点击 (0/1)
    "is_like",          # int64   - 是否点赞
    "is_follow",        # int64   - 是否关注作者
    "is_comment",       # int64   - 是否评论
    "is_forward",       # int64   - 是否转发
    "is_hate",          # int64   - 是否不感兴趣
    "long_view",        # int64   - 是否长时观看
    "play_time_ms",     # int64   - 播放时长 (毫秒)
    "duration_ms",      # int64   - 视频时长 (毫秒)
    "profile_stay_time",   # int64 - 作者主页停留时间
    "comment_stay_time",   # int64 - 评论区停留时间
    "is_profile_enter", # int64   - 是否进入作者主页
    "is_rand",          # int64   - 是否随机曝光视频
    "tab",              # int64   - 推荐场景 (0-14)
]

# 用户反馈标签（可用于多任务学习）
FEEDBACK_LABELS = [
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "is_profile_enter",
]

# 额外可用于建模的日志字段（不作为特征列也不作为标签）
LOG_AUX_COLUMNS = [
    "date",
    "hourmin",
    "time_ms",
    "play_time_ms",
    "duration_ms",
    "profile_stay_time",
    "comment_stay_time",
    "is_rand",
]

# ═══════════════════════════════════════════════════════════════════════
# 用户特征定义
# ═══════════════════════════════════════════════════════════════════════

USER_SPARSE_FEATURES = [
    "user_id",                  # 用户 ID（主键）
    "user_active_degree",       # 活跃度: high_active/full_active/middle_active/UNKNOWN
    "is_live_streamer",         # 是否主播 (0/1, 缺失 -124)
    "is_video_author",          # 是否视频作者 (0/1)
    "follow_user_num_range",    # 关注数区间: 0/(0,10]/(10,50]/.../500+
    "fans_user_num_range",      # 粉丝数区间: 0/[1,10)/[10,100)/.../[1w,10w)
    "friend_user_num_range",    # 好友数区间: 0/[1,5)/[5,30)/.../250+
    "register_days_range",      # 注册天数区间: 15-30/31-60/.../730+
    # 18 个加密 one-hot 特征
    "onehot_feat0",
    "onehot_feat1",
    "onehot_feat2",
    "onehot_feat3",
    "onehot_feat4",
    "onehot_feat5",
    "onehot_feat6",
    "onehot_feat7",
    "onehot_feat8",
    "onehot_feat9",
    "onehot_feat10",
    "onehot_feat11",
    "onehot_feat12",
    "onehot_feat13",
    "onehot_feat14",
    "onehot_feat15",
    "onehot_feat16",
    "onehot_feat17",
]

# 用户数值特征（原始连续值，用于 dense 特征）
USER_DENSE_FEATURES = [
    "follow_user_num",          # 关注数
    "fans_user_num",            # 粉丝数
    "friend_user_num",          # 好友数
    "register_days",            # 注册天数
]

# 需要 LabelEncoder 的用户特征（原始值的基数可枚举但非数值）
USER_LABEL_ENCODE_FEATURES = [
    "user_active_degree",
    "follow_user_num_range",
    "fans_user_num_range",
    "friend_user_num_range",
    "register_days_range",
]

# ═══════════════════════════════════════════════════════════════════════
# 视频特征定义
# ═══════════════════════════════════════════════════════════════════════

ITEM_SPARSE_FEATURES = [
    "video_id",         # 视频 ID（主键）
    "author_id",        # 作者 ID
    "video_type",       # 视频类型: NORMAL / AD
    "upload_type",      # 上传类型: LongImport / Kmovie / ShortImport / ...
    "visible_status",   # 视频可见状态
    "music_id",         # 背景音乐 ID
    "music_type",       # 背景音乐类型
    "tag",              # 视频标签（逗号分隔的多值 → 取第一个作为单值稀疏特征）
]

# 视频基础数值特征
ITEM_BASIC_DENSE_FEATURES = [
    "video_duration",   # 视频时长 (毫秒)
    "server_width",     # 服务器宽度
    "server_height",    # 服务器高度
]

# 视频统计特征（每日平均统计值，见 README）
ITEM_STATISTIC_FEATURES = [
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

# 所有视频稠密特征
ITEM_DENSE_FEATURES = ITEM_BASIC_DENSE_FEATURES + ITEM_STATISTIC_FEATURES

# 需要 LabelEncoder 的视频特征（排除 tag，tag 有特殊处理）
ITEM_LABEL_ENCODE_FEATURES = [
    "author_id",
    "video_type",
    "upload_type",
    "music_id",
    "music_type",
]

# ═══════════════════════════════════════════════════════════════════════
# 序列特征定义（用于 HSTU / TIGER / DIN / SASRec 等序列模型）
# ═══════════════════════════════════════════════════════════════════════

# 默认的用户历史序列包含的特征
DEFAULT_SEQUENCE_FEATURES = [
    "video_id",
    "author_id",
    "video_type",
    "music_id",
    "tag",
]

# ═══════════════════════════════════════════════════════════════════════
# 特殊值定义
# ═══════════════════════════════════════════════════════════════════════

# 用户特征特殊值
USER_SPECIAL_VALUES = {
    "is_live_streamer": {-124: 0},  # -124 表示非主播，映射为 0
}

# 视频特征需要填充缺失的列
VIDEO_FILLNA_COLUMNS = [
    "visible_status",
    "music_type",
]

# 视频统计特征填充值
VIDEO_STATS_FILL_VALUE = 0.0

# 标签填充值
TAG_FILL_VALUE = "-1"

# Padding / OOV 索引
PAD_INDEX = 0
# OOV_INDEX = 1  # 当前设计将 OOV 与 padding 共享 0 索引
# 如果需要区分 padding 和 OOV，使用 max(vocab) + 1 作为 OOV 索引

# ═══════════════════════════════════════════════════════════════════════
# 数据分片配置
# ═══════════════════════════════════════════════════════════════════════

# 默认时间分割点（最后一天作为测试集）
DEFAULT_TEST_DATE = 20220508
# 验证集天数（从训练集中取最后 N 天）
DEFAULT_VAL_DAYS = 2

# 主场景 tab 集合
MAIN_TAB_SET = {0, 1, 2, 4, 6}

# 会话超时阈值（毫秒）
SESSION_TIMEOUT_MS = 30 * 60 * 1000  # 30 分钟

# 历史序列默认配置
DEFAULT_HISTORY_K = 20      # 默认保留最近 K 个点击
DEFAULT_MAX_SEQ_LEN = 200   # 长序列模型的默认最大长度
