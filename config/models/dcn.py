"""
DCN 模型配置

Deep & Cross Network for Recommender Systems
论文: https://arxiv.org/abs/1708.05123

Cross 部分: 通过交叉层捕获特征间的高阶交互
Deep 部分: 通过 DNN 层学习低阶特征交互

参数选择依据（论文原文）:
- Embedding: 6 × cardinality^(1/4)，拼接后总维度 ≈ 1026
- DNN 隐层: 2-5 层，每层 32-1024 维
- Cross 层: 1-6 层
- 优化器: Adam，lr 0.0001-0.001
- Batch size: 512
- 正则化: 早停（不用 Dropout / L2）
- Deep 网络使用 Batch Normalization
- 梯度裁剪: clipnorm=100

数据视图: flat（扁平特征）
"""

from typing import Dict, Any

CONFIG: Dict[str, Any] = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim_formula": "paper",  # 6 × cardinality^(1/4)，每特征独立维度
        "emb_dim_cap": 48,           # 维度上限：百万级词表封顶，避免 embedding 表内存爆炸
                                      # paper 公式基于 Criteo（词表最大千级），KuaiRand 有百万级词表
        "task_names": ["is_click"],
        "features": [
            # ─── 用户稀疏特征 ────────────────────────────
            {"name": "user_id", "group": ["cross", "deep"]},
            {"name": "user_active_degree", "group": ["cross", "deep"]},
            {"name": "is_live_streamer", "group": ["cross", "deep"]},
            {"name": "is_video_author", "group": ["cross", "deep"]},
            {"name": "follow_user_num_range", "group": ["cross", "deep"]},
            {"name": "fans_user_num_range", "group": ["cross", "deep"]},
            {"name": "friend_user_num_range", "group": ["cross", "deep"]},
            {"name": "register_days_range", "group": ["cross", "deep"]},
            # 用户 onehot 特征（加密特征）
            {"name": "onehot_feat0", "group": ["cross", "deep"]},
            {"name": "onehot_feat1", "group": ["cross", "deep"]},
            {"name": "onehot_feat2", "group": ["cross", "deep"]},
            {"name": "onehot_feat3", "group": ["cross", "deep"]},
            {"name": "onehot_feat4", "group": ["cross", "deep"]},
            {"name": "onehot_feat5", "group": ["cross", "deep"]},
            {"name": "onehot_feat6", "group": ["cross", "deep"]},
            {"name": "onehot_feat7", "group": ["cross", "deep"]},
            {"name": "onehot_feat8", "group": ["cross", "deep"]},
            {"name": "onehot_feat9", "group": ["cross", "deep"]},
            {"name": "onehot_feat10", "group": ["cross", "deep"]},
            {"name": "onehot_feat11", "group": ["cross", "deep"]},
            {"name": "onehot_feat12", "group": ["cross", "deep"]},
            {"name": "onehot_feat13", "group": ["cross", "deep"]},
            {"name": "onehot_feat14", "group": ["cross", "deep"]},
            {"name": "onehot_feat15", "group": ["cross", "deep"]},
            {"name": "onehot_feat16", "group": ["cross", "deep"]},
            {"name": "onehot_feat17", "group": ["cross", "deep"]},

            # ─── 物品稀疏特征 ────────────────────────────
            {"name": "video_id", "group": ["cross", "deep"]},
            {"name": "author_id", "group": ["cross", "deep"]},
            {"name": "video_type", "group": ["cross", "deep"]},
            {"name": "upload_type", "group": ["cross", "deep"]},
            {"name": "visible_status", "group": ["cross", "deep"]},
            {"name": "music_id", "group": ["cross", "deep"]},
            {"name": "music_type", "group": ["cross", "deep"]},
            {"name": "tag", "group": ["cross", "deep"]},
        ],
    },
    "training": {
        "model_name": "dcn",
        "model_params": {
            "dnn_units": [512, 256, 128],   # 3 层，论文搜索范围 2-5 层 / 32-1024 维
            "dnn_dropout_rate": 0.0,         # 论文：Dropout 对 DCN 无效，用早停替代
            "cross_layer": 3,                # Cross 层数，论文搜索 1-6
            "use_bn": True,                  # Deep 网络使用 Batch Normalization
        },
        "optimizer": "adam",
        "optimizer_params": {
            "learning_rate": 0.0005,         # 论文搜索 0.0001-0.001，取中间值
            "clipnorm": 100.0,               # 论文梯度裁剪阈值
        },
        "loss": ["binary_crossentropy"],
        "metrics": ["binary_accuracy"],
        "batch_size": 512,                   # 论文使用 512
        "epochs": 1,                        # ~12K 步/epoch，20 epoch ≈ 240K 步，靠早停终止（但是我算力不够，就先还是1吧）
        "validation_split": 0.2,
        "verbose": 0,
        "subsample_size": None,
        "early_stopping": {                  # 论文：早停替代 Dropout/L2
            "monitor": "val_gauc",
            "patience": 3,
            "min_delta": 0.001,
            "restore_best_weights": True,
        },
    },
    "evaluation": {
        "model_type": "ranking",
        "model_config": {
            "user_id_col": "user_id",
            "item_id_col": "video_id",
        },
    },
}
