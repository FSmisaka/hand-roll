from ._recommendation import sequential


CONFIG = sequential("sasrec", 200, {
    "embedding_size": 32,
    "mha_num": 2,
    "nums_heads": 1,
    "dropout": 0.2,
    "neg_samples": 1,
}, retrieval=True)
