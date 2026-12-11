from ._recommendation import multitask


CONFIG = multitask("mmoe", "mmoe", ["is_click", "long_view", "is_like"], expert_nums=4)
