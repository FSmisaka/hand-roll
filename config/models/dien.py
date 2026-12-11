from ._recommendation import sequential


CONFIG = sequential("dien", 20, {
    "dnn_units": [200, 80, 1],
    "interest_hidden_units": 64,
    "auxiliary_loss_weight": 0.1,
    "dropout_rate": 0.1,
})

for feature in CONFIG["features"]["features"][:2]:
    feature["group"].append("linear")
