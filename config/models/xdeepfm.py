"""
xDeepFM 模型配置

xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems
论文: https://dl.acm.org/doi/abs/10.1145/3219819.3220023
"""

from typing import Dict, Any

CONFIG: Dict[str, Any] = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 10, 
        "emb_dim_cap": 16,  
        "task_names": ["is_click"],
        "features": [
            # ─── 用户稀疏特征 ────────────────────────────
            {"name": "user_id", "group": ["xdeepfm", "linear"]},
            {"name": "user_active_degree", "group": ["xdeepfm", "linear"]},
            {"name": "is_live_streamer", "group": ["xdeepfm", "linear"]},
            {"name": "is_video_author", "group": ["xdeepfm", "linear"]},
            {"name": "follow_user_num_range", "group": ["xdeepfm", "linear"]},
            {"name": "fans_user_num_range", "group": ["xdeepfm", "linear"]},
            {"name": "friend_user_num_range", "group": ["xdeepfm", "linear"]},
            {"name": "register_days_range", "group": ["xdeepfm", "linear"]},
            # 用户 onehot 特征（加密特征）
            {"name": "onehot_feat0", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat1", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat2", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat3", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat4", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat5", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat6", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat7", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat8", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat9", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat10", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat11", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat12", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat13", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat14", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat15", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat16", "group": ["xdeepfm", "linear"]},
            {"name": "onehot_feat17", "group": ["xdeepfm", "linear"]},

            # ─── 物品稀疏特征 ────────────────────────────
            {"name": "video_id", "group": ["xdeepfm", "linear"]},
            {"name": "author_id", "group": ["xdeepfm", "linear"]},
            {"name": "video_type", "group": ["xdeepfm", "linear"]},
            {"name": "upload_type", "group": ["xdeepfm", "linear"]},
            {"name": "visible_status", "group": ["xdeepfm", "linear"]},
            {"name": "music_id", "group": ["xdeepfm", "linear"]},
            {"name": "music_type", "group": ["xdeepfm", "linear"]},
            {"name": "tag", "group": ["xdeepfm", "linear"]},
        ],
    },
    "training": {
        "model_name": "xdeepfm",
        "model_params": {
            "dnn_units": [256, 256, 256], 
            "dnn_dropout_rate": 0.2, 
            "cin_layer_list": [128, 128],
            "l2_reg": 1e-5,
        },
        "optimizer": "adam",
        "optimizer_params": {
            "learning_rate": 0.001, 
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
