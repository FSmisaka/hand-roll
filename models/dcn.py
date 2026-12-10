"""
DCN 模型

Deep & Cross Network for Recommender Systems
论文: https://arxiv.org/abs/1708.05123
"""

import torch
from torch import nn

from core.layers import DNNs, Dense
from core.model_utils import FeatureEmbeddings, RankingModel, parse_group_feature_columns


class DCN(nn.Module):
    def __init__(self, num_cross_layers, l2_reg=1e-5, *, input_dim):
        super().__init__()
        self.l2_reg = l2_reg
        self.ws = nn.ParameterList(
            nn.Parameter(nn.init.xavier_normal_(torch.empty(input_dim, 1)))
            for _ in range(num_cross_layers)
        )
        self.bs = nn.ParameterList(
            nn.Parameter(torch.zeros(input_dim)) for _ in range(num_cross_layers)
        )

    def forward(self, x_0):
        x_l = x_0
        for weight, bias in zip(self.ws, self.bs):
            x_l = x_0 * (x_l @ weight) + bias + x_l
        return x_l

    def regularization_loss(self):
        return self.l2_reg * sum(weight.square().sum() for weight in (*self.ws, *self.bs))


class DeepCrossNetwork(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        units = model_config.get("dnn_units", [64, 32])
        dropout = model_config.get("dnn_dropout_rate", 0.1)
        self.embeddings = FeatureEmbeddings(feature_columns)
        groups = parse_group_feature_columns(feature_columns)
        self.deep_columns = self.embeddings.group_columns(groups["deep"], "deep")
        self.cross_columns = self.embeddings.group_columns(groups["cross"], "cross")
        deep_dim = self.embeddings.group_dim(self.deep_columns, "deep")
        cross_dim = self.embeddings.group_dim(self.cross_columns, "cross")
        self.deep = DNNs(
            units, dropout_rate=dropout, use_bn=model_config.get("use_bn", False),
            input_dim=deep_dim,
        )
        self.cross = DCN(model_config.get("cross_layer", 3), input_dim=cross_dim)
        self.dcn_output = Dense((units[-1] if units else deep_dim) + cross_dim, 1)

    def score(self, inputs):
        deep = self.deep(self.embeddings.group(inputs, self.deep_columns, "deep"))
        cross = self.cross(self.embeddings.group(inputs, self.cross_columns, "cross"))
        return self.dcn_output(torch.cat((deep, cross), dim=-1)).sigmoid()


def build_dcn_model(feature_columns, model_config):
    return DeepCrossNetwork(feature_columns, model_config), None, None
