"""
autoint 模型配置

AutoInt: Automatic Feature Interaction Learning  via Self-Attentive Neural Networks
论文: https://dl.acm.org/doi/10.1145/3357384.3357925
"""

from typing import Dict, Any

CONFIG: Dict[str, Any] = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 8,
        "task_names": [
            "is_click",
        ],
        "features": [
            {
                "name": "user_id",
                "group": [
                    "autoint1",
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "video_id",
                "group": [
                    "autoint1",
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "user_active_degree",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "is_live_streamer",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "is_video_author",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "follow_user_num_range",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "fans_user_num_range",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "friend_user_num_range",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "register_days_range",
                "group": [
                    "autoint1",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "author_id",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "video_type",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "upload_type",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "visible_status",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "music_id",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "music_type",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
            {
                "name": "tag",
                "group": [
                    "autoint2",
                    "autoint3",
                    "linear",
                ],
            },
        ],
    },
    "training": {
        "model_name": "autoint",
        "model_params": {
            "num_interaction_layers": 2,
            "attention_factor": 8,
            "num_heads": 2,
            "use_residual": True,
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