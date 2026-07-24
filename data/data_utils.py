"""
数据 I/O 工具
"""

import pickle


def read_pkl_data(path):
    """读取 pickle 文件。"""
    with open(path, "rb") as f:
        data_dict = pickle.load(f)
    return data_dict
