from ._recommendation import multitask


CONFIG = multitask("ple", "ple", ["is_click", "long_view", "is_like"], ple_level_nums=2)
