DATASET = "kuairand_data"


def _sparse(names, group=()):
    return [{"name": name, "group": list(group)} for name in names]


def sequential(name, length, model_params, *, retrieval=False, timestamps=False):
    context = ["dnn"] if not retrieval else []
    features = _sparse(("user_id", "video_id"), context)
    features.append({
        "name": "history_items", "type": "varlen_sparse", "emb_name": "video_id",
        "max_len": length, "combiner": None,
    })
    if timestamps:
        features.extend(_sparse(("tag",), context))
        features.extend([
            {"name": "history_tags", "type": "dense", "max_len": length, "dtype": "int64"},
            {"name": "history_gaps", "type": "dense", "max_len": length, "dtype": "int64"},
        ])

    return {
        "data": {
            "dataset_name": DATASET, "view": "sequential", "history_length": length,
            "clicked_only": retrieval, "include_time": timestamps,
        },
        "features": {
            "dataset_name": DATASET, "emb_dim": 16,
            "task_names": ["is_click"], "features": features,
        },
        "training": {
            "model_name": name, "model_params": model_params,
            "loss": [] if retrieval or timestamps else ["binary_crossentropy"],
            "metrics": [] if retrieval else ["binary_accuracy"],
            "optimizer": "adam", "batch_size": 256, "subsample_size": 300000,
        },
        "evaluation": (
            {"model_type": "retrieval", "ks": [5, 10], "neg_samples": 100, "seed": 42}
            if retrieval else {"model_type": "ranking"}
        ),
    }


def multitask(name, group, task_names, **parameters):
    return {
        "data": {"dataset_name": DATASET},
        "features": {
            "dataset_name": DATASET,
            "task_names": task_names,
            "features": _sparse((
                "user_id", "video_id", "author_id", "user_active_degree", "video_type",
                "upload_type", "visible_status", "music_type", "tag",
            ), [group]),
        },
        "training": {
            "model_name": name, "model_params": {"task_names": task_names, **parameters},
            "optimizer": "adam", "batch_size": 1024, "subsample_size": 300000,
            "loss": ["binary_crossentropy"] * len(task_names),
        },
        "evaluation": {"model_type": "ranking", "task_names": task_names},
    }
