import numpy as np
import torch


@torch.inference_mode()
def evaluate_retrieval_model(models, processed_data, evaluation_config):
    model, _, _ = models
    features = processed_data["test"]["features"]
    users = features["user_id"]
    targets = features["video_id"].reshape(-1)
    item_count = model.item_embedding.num_embeddings - 1
    count = min(evaluation_config.get("neg_samples", 100), item_count - 1)
    rng = np.random.default_rng(evaluation_config.get("seed", 42))
    batch_size = evaluation_config.get("batch_size", 128)
    ks = evaluation_config.get("ks", [5, 10])
    recall = {k: 0 for k in ks}
    ndcg = {k: 0.0 for k in ks}

    training = model.training
    model.eval()
    for start in range(0, len(users), batch_size):
        rows = np.arange(start, min(start + batch_size, len(users)))
        positive = targets[rows, None]
        negatives = np.stack([rng.choice(item_count - 1, count, replace=False) for _ in rows]) + 1
        negatives += negatives >= positive
        candidates = np.concatenate((positive, negatives), axis=1)
        batch = {name: value[rows] for name, value in features.items()}
        scores = model.candidate_scores(batch, candidates)
        better = (scores[:, 1:] > scores[:, :1]).sum(dim=1).cpu().numpy()
        ties = (scores[:, 1:] == scores[:, :1]).sum(dim=1).cpu().numpy()
        ranks = 1 + better + rng.integers(ties + 1)
        for k in ks:
            hits = ranks <= k
            recall[k] += hits.sum()
            ndcg[k] += (hits / np.log2(ranks + 1)).sum()
    model.train(training)

    return {
        **{f"recall@{k}": float(recall[k] / len(users)) for k in ks},
        **{f"ndcg@{k}": float(ndcg[k] / len(users)) for k in ks},
    }
