"""
Wide & Deep 模型配置

Wide & Deep Learning for Recommender Systems
论文: https://arxiv.org/abs/1606.07792

Wide 部分: 线性模型（记忆能力），通过交叉特征捕获特征间的共现关系
Deep 部分: DNN（泛化能力），通过 embedding + 全连接层学习高阶特征交互

数据视图: flat（扁平特征）
"""

from typing import Dict, Any

CONFIG: Dict[str, Any] = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 8,
        "task_names": ["is_click"],
        "features": [
            # ─── 用户稀疏特征 ────────────────────────────
            {"name": "user_id", "group": ["wide_deep", "linear", "cross"]},
            {"name": "user_active_degree", "group": ["wide_deep", "linear", "cross"]},
            {"name": "is_live_streamer", "group": ["wide_deep", "linear"]},
            {"name": "is_video_author", "group": ["wide_deep", "linear"]},
            {"name": "follow_user_num_range", "group": ["wide_deep", "linear"]},
            {"name": "fans_user_num_range", "group": ["wide_deep", "linear"]},
            {"name": "friend_user_num_range", "group": ["wide_deep", "linear"]},
            {"name": "register_days_range", "group": ["wide_deep", "linear"]},
            # 用户 onehot 特征（加密特征）
            {"name": "onehot_feat0", "group": ["wide_deep"]},
            {"name": "onehot_feat1", "group": ["wide_deep"]},
            {"name": "onehot_feat2", "group": ["wide_deep"]},
            {"name": "onehot_feat3", "group": ["wide_deep"]},
            {"name": "onehot_feat4", "group": ["wide_deep"]},
            {"name": "onehot_feat5", "group": ["wide_deep"]},
            {"name": "onehot_feat6", "group": ["wide_deep"]},
            {"name": "onehot_feat7", "group": ["wide_deep"]},
            {"name": "onehot_feat8", "group": ["wide_deep"]},
            {"name": "onehot_feat9", "group": ["wide_deep"]},
            {"name": "onehot_feat10", "group": ["wide_deep"]},
            {"name": "onehot_feat11", "group": ["wide_deep"]},
            {"name": "onehot_feat12", "group": ["wide_deep"]},
            {"name": "onehot_feat13", "group": ["wide_deep"]},
            {"name": "onehot_feat14", "group": ["wide_deep"]},
            {"name": "onehot_feat15", "group": ["wide_deep"]},
            {"name": "onehot_feat16", "group": ["wide_deep"]},
            {"name": "onehot_feat17", "group": ["wide_deep"]},

            # ─── 物品稀疏特征 ────────────────────────────
            {"name": "video_id", "group": ["wide_deep", "linear"]},
            {"name": "author_id", "group": ["wide_deep", "linear"]},
            {"name": "video_type", "group": ["wide_deep", "linear", "cross"]},
            {"name": "upload_type", "group": ["wide_deep", "linear", "cross"]},
            {"name": "visible_status", "group": ["wide_deep", "linear"]},
            {"name": "music_id", "group": ["wide_deep", "linear"]},
            {"name": "music_type", "group": ["wide_deep", "linear", "cross"]},
            {"name": "tag", "group": ["wide_deep", "linear"]},
        ],
    },
    "training": {
        "model_name": "wide_deep",
        "model_params": {
            "dnn_units": [64, 32],
            "dnn_dropout_rate": 0.1,
        },
        "optimizer": "adam",
        "loss": ["binary_crossentropy"],
        "metrics": ["binary_accuracy"],
        "batch_size": 1024,
        "epochs": 1,
        "validation_split": 0.2,
        "verbose": 0,
        "subsample_size": None,
    },
    "evaluation": {
        "model_type": "ranking",
        "model_config": {
            "user_id_col": "user_id",
            "item_id_col": "video_id",
        },
    },
}
