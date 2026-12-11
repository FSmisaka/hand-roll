from ._recommendation import multitask


CONFIG = multitask("esmm", "dnn", ["is_click", "click_and_like"])
CONFIG["features"]["label_products"] = {"click_and_like": ["is_click", "is_like"]}
