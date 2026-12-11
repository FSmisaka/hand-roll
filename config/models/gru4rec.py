from ._recommendation import sequential


CONFIG = sequential("gru4rec", 10, {
    "embedding_size": 64,
    "hidden_size": 128,
    "n_layers": 1,
    "dropout": 0.3,
    "neg_samples": 1,
}, retrieval=True)
