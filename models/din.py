import torch
from torch import nn

from core.layers import DNNs, Dense, FeedForwardLayer, get_activation
from core.model_utils import FeatureEmbeddings, LinearLogits, RankingModel, parse_din_feature_columns, parse_group_feature_columns


class DinAttentionLayer(nn.Module):
    def __init__(
        self, ffn_hidden_units=(80, 40), ffn_activation="dice", query_ffn=False,
        query_activation="prelu", *, query_dim, key_dim,
    ):
        super().__init__()
        self.query_ffn = nn.Identity()
        if query_ffn:
            self.query_ffn = nn.Sequential(Dense(query_dim, key_dim), get_activation(query_activation, key_dim))
        self.ffn = FeedForwardLayer(ffn_hidden_units, ffn_activation, input_dim=4 * key_dim)
        self.dense = Dense(ffn_hidden_units[-1] if ffn_hidden_units else 4 * key_dim, 1)
        self.scale = key_dim ** 0.5

    def forward(self, inputs, mask=None):
        query, keys = inputs
        query = self.query_ffn(query.squeeze(1)).unsqueeze(1)
        features = torch.cat((query.expand_as(keys), keys, query - keys, query * keys), dim=-1)
        scores = self.dense(self.ffn(features)).transpose(1, 2)
        if mask is not None:
            scores = scores.masked_fill(~mask[1].unsqueeze(1).bool(), -1e9)
        weights = (scores / self.scale).softmax(dim=-1)
        return (weights @ keys).squeeze(1)


class DIN(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        units = model_config.get("dnn_units", [128, 64, 1])
        self.embeddings = FeatureEmbeddings(feature_columns)
        groups = parse_group_feature_columns(feature_columns)
        self.dnn_columns = self.embeddings.group_columns(groups["dnn"], "dnn")
        columns = {fc.name: fc for fc in feature_columns}
        self.pairs = [(columns[query], columns[key]) for query, key in parse_din_feature_columns(feature_columns)]
        key_dims = [self.embeddings.table(key, "din_sequence").embedding_dim for _, key in self.pairs]
        self.attention = nn.ModuleList(
            DinAttentionLayer(query_dim=self.embeddings.table(query, "din_sequence").embedding_dim, key_dim=key_dim)
            for (query, _), key_dim in zip(self.pairs, key_dims)
        )
        dimension = self.embeddings.group_dim(self.dnn_columns, "dnn") + sum(key_dims)
        self.deep = DNNs(units, use_bn=True, input_dim=dimension)
        self.linear = LinearLogits(feature_columns)
        self.din_output = Dense(units[-1] if units else dimension, 1)

    def score(self, inputs):
        features = [self.embeddings.group(inputs, self.dnn_columns, "dnn")]
        for (query, key), attention in zip(self.pairs, self.attention):
            query_value = self.embeddings(query, inputs, "din_sequence")
            key_value = self.embeddings(key, inputs, "din_sequence")
            features.append(attention((query_value, key_value), mask=(None, inputs[key.name].ne(0))))
        logits = self.deep(torch.cat(features, dim=-1)) + self.linear(inputs)
        return self.din_output(logits).sigmoid()


def build_din_model(feature_columns, model_config):
    return DIN(feature_columns, model_config), None, None
