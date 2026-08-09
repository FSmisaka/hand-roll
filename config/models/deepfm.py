"""
DeepFM 模型配置

DeepFM: A Factorization-Machine based Neural Network for CTR Prediction
论文: https://arxiv.org/abs/1703.04247

架构:
- FM 一阶 (linear): 每特征 dim-1 embedding 求和 → 捕获单特征主效应
- FM 二阶 (pairwise): 隐向量内积 → 捕获成对特征交互
- Deep: DNN → 高阶特征交互
- 共享 embedding: FM 和 Deep 使用同一套 embedding 表

参数选择依据（论文原文）:
- Embedding / latent factor: k=10
- DNN: 3 层 constant 形状（论文 Section 3.3 结论）
- 激活函数: ReLU（论文结论：relu induces sparsity）
- Dropout: 0.2（论文测试 keep=[0.6, 1.0] 即 dropout=[0, 0.4]）
- 优化器: Adam, lr=0.001

数据视图: flat（扁平特征）
"""

from typing import Dict, Any

CONFIG: Dict[str, Any] = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 10,                  # 论文 latent factor k=10
        "emb_dim_cap": 16,              # 百万级词表封顶（仅 video_id/music_id/author_id）
        "task_names": ["is_click"],
        "features": [
            # ─── 用户稀疏特征 ────────────────────────────
            {"name": "user_id", "group": ["deepfm", "linear"]},
            {"name": "user_active_degree", "group": ["deepfm", "linear"]},
            {"name": "is_live_streamer", "group": ["deepfm", "linear"]},
            {"name": "is_video_author", "group": ["deepfm", "linear"]},
            {"name": "follow_user_num_range", "group": ["deepfm", "linear"]},
            {"name": "fans_user_num_range", "group": ["deepfm", "linear"]},
            {"name": "friend_user_num_range", "group": ["deepfm", "linear"]},
            {"name": "register_days_range", "group": ["deepfm", "linear"]},
            # 用户 onehot 特征（加密特征）
            {"name": "onehot_feat0", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat1", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat2", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat3", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat4", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat5", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat6", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat7", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat8", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat9", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat10", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat11", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat12", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat13", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat14", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat15", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat16", "group": ["deepfm", "linear"]},
            {"name": "onehot_feat17", "group": ["deepfm", "linear"]},

            # ─── 物品稀疏特征 ────────────────────────────
            {"name": "video_id", "group": ["deepfm", "linear"]},
            {"name": "author_id", "group": ["deepfm", "linear"]},
            {"name": "video_type", "group": ["deepfm", "linear"]},
            {"name": "upload_type", "group": ["deepfm", "linear"]},
            {"name": "visible_status", "group": ["deepfm", "linear"]},
            {"name": "music_id", "group": ["deepfm", "linear"]},
            {"name": "music_type", "group": ["deepfm", "linear"]},
            {"name": "tag", "group": ["deepfm", "linear"]},
        ],
    },
    "training": {
        "model_name": "deepfm",
        "model_params": {
            "dnn_units": [256, 256, 256],     # 3 层 constant，论文 Section 3.3 最优
            "dnn_dropout_rate": 0.2,           # 论文测试 dropout ∈ [0, 0.4]
        },
        "optimizer": "adam",
        "optimizer_params": {
            "learning_rate": 0.001,            # Adam 默认，论文标准
        },
        "loss": ["binary_crossentropy"],
        "metrics": ["binary_accuracy"],
        "batch_size": 512,
        "epochs": 1,
        "validation_split": 0.2,
        "verbose": 0,
        "subsample_size": None,
        "early_stopping": {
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
