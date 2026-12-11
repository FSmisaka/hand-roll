from ._recommendation import sequential


CONFIG = sequential("sim", 520, {
    "search": "hard",
    "recent_length": 20,
    "top_k": 50,
    "num_heads": 4,
    "time_dim": 8,
    "alpha": 1.0,
    "beta": 1.0,
}, timestamps=True)
