"""
Wide & Deep 模型

Wide & Deep Learning for Recommender Systems
(https://arxiv.org/abs/1606.07792)

架构:
- Wide 部分 (记忆): 线性模型 + 特征交叉，捕获历史共现模式
- Deep 部分 (泛化): Embedding + DNN，学习高阶特征交互
- 联合输出: sigmoid(Wide_logits + Deep_logits)
"""

import torch
from torch import nn

from core.layers import DNNs, Dense
from core.model_utils import CrossLogits, FeatureEmbeddings, LinearLogits, RankingModel, parse_group_feature_columns


class WideDeep(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        units = model_config.get("dnn_units", [64, 32])
        dropout = model_config.get("dnn_dropout_rate", 0.1)
        self.embeddings = FeatureEmbeddings(feature_columns)
        self.groups = {}
        self.deep = nn.ModuleList()
        for group, columns in parse_group_feature_columns(feature_columns).items():
            columns = self.embeddings.group_columns(columns, group)
            if columns:
                self.groups[group] = columns
                dimension = self.embeddings.group_dim(columns, group)
                self.deep.append(nn.Sequential(
                    DNNs(units, dropout_rate=dropout, input_dim=dimension),
                    Dense(units[-1] if units else dimension, 1),
                ))
        self.linear = LinearLogits(feature_columns)
        self.cross = CrossLogits(feature_columns)
        self.wide_deep_output = Dense(1, 1)

    def score(self, inputs):
        deep_logits = (
            tower(self.embeddings.group(inputs, columns, group))
            for (group, columns), tower in zip(self.groups.items(), self.deep)
        )
        logits = sum(deep_logits, self.linear(inputs) + self.cross(inputs))
        return torch.sigmoid(self.wide_deep_output(logits))


def build_wide_deep_model(feature_columns, model_config):
    return WideDeep(feature_columns, model_config), None, None
