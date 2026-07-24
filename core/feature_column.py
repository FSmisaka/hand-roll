"""
特征列定义

FeatureColumn 是框架中特征的统一描述单元，定义了特征的类型、嵌入参数、
所属组等元信息。所有模型通过 FeatureColumn 列表来理解特征结构。
"""

from typing import Union, List
from dataclasses import dataclass, field
from tensorflow.keras.initializers import Initializer


@dataclass
class FeatureColumn:
    """特征列配置类。

    Attributes:
        name: 特征名称，唯一标识符。
        emb_name: 嵌入表名称，默认与 name 相同。
                  可以是字符串列表（共享嵌入场景）。
        emb_dim: 嵌入维度。
        vocab_size: 词汇表大小，1 表示未指定。
        group: 特征所属组。模型通过 group 决定如何使用特征。
               例如: ['wide_deep', 'linear'] 表示该特征同时用于
               Wide&Deep 的 deep 部分和 wide 部分。
        type: 特征类型 - 'sparse'（稀疏）、'dense'（稠密）、
              'varlen_sparse'（变长稀疏/序列）。
        dimension: 稠密特征的维度。
        trainable: 嵌入是否可训练。
        max_len: 最大长度（序列特征的最大时间步）。
        combiner: 变长特征的聚合方式 ('mean', 'din', 'mha', 'dien')。
        l2_reg: L2 正则化系数。
        initializer: 嵌入初始化器。
        dtype: 数据类型。
        att_key_name: 注意力键名称（用于 DIN/DIEN 等注意力聚合）。
    """

    name: str
    emb_name: Union[str, List[str]] = None
    emb_dim: int = 4
    vocab_size: int = 1
    group: List[str] = field(default_factory=list)
    type: str = "sparse"
    dimension: int = 1
    trainable: bool = True
    max_len: int = 1
    combiner: str = "mean"
    l2_reg: float = 0.0
    initializer: Union[str, Initializer] = "uniform"
    dtype: str = "int32"
    att_key_name: str = None

    def __post_init__(self):
        if self.type in ["sparse", "varlen_sparse"] and self.emb_name is None:
            self.emb_name = self.name

        valid_types = ["sparse", "dense", "varlen_sparse"]
        if self.type not in valid_types:
            raise ValueError(
                f"Invalid type: {self.type}. Must be one of {valid_types}"
            )

        if self.type == "varlen_sparse":
            valid_combiners = ["mean", "din", "mha", "dien"]
            if self.combiner is not None:
                for t in self.combiner.split(","):
                    if t not in valid_combiners:
                        raise ValueError(
                            f"combiner: {self.combiner}. Must be one of {valid_combiners}"
                        )

        if self.combiner is not None and "din" in self.combiner:
            if self.att_key_name is None:
                raise ValueError("att_key_name required when combiner='din'")

        if self.combiner is not None and "dien" in self.combiner:
            if self.att_key_name is None:
                raise ValueError("att_key_name required when combiner='dien'")
