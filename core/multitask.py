import torch
from torch import nn

from .layers import DNNs, Dense
from .model_utils import FeatureEmbeddings, RankingModel, parse_group_feature_columns


class SharedFeatures(RankingModel):
    def __init__(self, feature_columns, group):
        super().__init__(feature_columns)
        self.embeddings = FeatureEmbeddings(feature_columns)
        self.group = group
        columns = parse_group_feature_columns(feature_columns)[group]
        self.columns = self.embeddings.group_columns(columns, group)
        self.input_dim = self.embeddings.group_dim(self.columns, group)

    def encode(self, inputs):
        return self.embeddings.group(inputs, self.columns, self.group)


def expert_gate(input_dim, units, count, dropout=0.0):
    return nn.Sequential(
        DNNs(units, dropout_rate=dropout, input_dim=input_dim),
        Dense(units[-1] if units else input_dim, count, bias=False),
        nn.Softmax(dim=-1),
    )


def mix_experts(experts, weights):
    return (torch.stack(experts, dim=1) * weights.unsqueeze(-1)).sum(dim=1)
