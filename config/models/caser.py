from ._recommendation import sequential


CONFIG = sequential("caser", 10, {
    "d": 50,
    "nv": 4,
    "nh": 16,
    "drop": 0.5,
    "neg_samples": 3,
}, retrieval=True)
