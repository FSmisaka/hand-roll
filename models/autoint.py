"""
autoint 模型

AutoInt: Automatic Feature Interaction Learning  via Self-Attentive Neural Networks
论文: https://dl.acm.org/doi/10.1145/3357384.3357925
"""

import torch
from torch import nn

from core.layers import Dense
from core.model_utils import FeatureEmbeddings, LinearLogits, RankingModel, parse_group_feature_columns, zero_logits


class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, attention_dim, num_heads, use_residual=True, *, embedding_dim):
        super().__init__()
        self.use_residual = use_residual
        self.query = nn.ModuleList(Dense(embedding_dim, attention_dim, bias=False) for _ in range(num_heads))
        self.key = nn.ModuleList(Dense(embedding_dim, attention_dim, bias=False) for _ in range(num_heads))
        self.value = nn.ModuleList(Dense(embedding_dim, attention_dim, bias=False) for _ in range(num_heads))
        self.output = Dense(attention_dim * num_heads, attention_dim, bias=False)

    def forward(self, inputs):
        heads = []
        for query, key, value in zip(self.query, self.key, self.value):
            scores = query(inputs) @ key(inputs).transpose(-1, -2)
            heads.append(scores.softmax(dim=-1) @ value(inputs))
        output = self.output(torch.cat(heads, dim=-1))
        if self.use_residual:
            output = output + inputs
        return output.relu()


class AutoInt(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        num_layers = model_config.get("num_interaction_layers", 2)
        attention_dim = model_config.get("attention_factor", 8)
        heads = model_config.get("num_heads", 2)
        residual = model_config.get("use_residual", True)
        self.embeddings = FeatureEmbeddings(feature_columns)
        self.groups = {}
        self.interactions = nn.ModuleList()
        for group, columns in parse_group_feature_columns(feature_columns).items():
            if not group.startswith("autoint"):
                continue
            columns = self.embeddings.group_columns(columns, group)
            self.groups[group] = columns
            embedding_dim = self.embeddings.table(columns[0], group).embedding_dim
            fields = self.embeddings.group_dim(columns, group) // embedding_dim
            dimensions = [embedding_dim] + [attention_dim] * num_layers
            self.interactions.append(nn.Sequential(
                *(MultiHeadAttentionLayer(attention_dim, heads, residual, embedding_dim=dimension)
                  for dimension in dimensions[:-1]),
                nn.Flatten(start_dim=1),
                Dense(fields * dimensions[-1], 1),
            ))
        self.linear = LinearLogits(feature_columns)
        self.autoint_output = Dense(1, 1)

    def score(self, inputs):
        interactions = (
            layer(self.embeddings.group(inputs, columns, group, flatten=False))
            for (group, columns), layer in zip(self.groups.items(), self.interactions)
        )
        logits = sum(interactions, zero_logits(inputs)) + self.linear(inputs)
        return self.autoint_output(logits).sigmoid()


def build_autoint_model(feature_columns, model_config):
    return AutoInt(feature_columns, model_config), None, None
