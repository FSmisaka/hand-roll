import torch
from torch import nn

from core.layers import DNNs, Dense
from core.model_utils import FeatureEmbeddings, LinearLogits, RankingModel, parse_group_feature_columns


class CIN(nn.Module):
    def __init__(self, cin_layer_list, l2_reg=1e-5, *, embedding_dim):
        super().__init__()
        self.cin_layers = nn.ModuleList(
            Dense(embedding_dim * previous, width, bias=False, l2_reg=l2_reg)
            for previous, width in zip([embedding_dim, *cin_layer_list], cin_layer_list)
        )

    def forward(self, x_0):
        x_l = x_0
        pooled = []
        for layer in self.cin_layers:
            interactions = x_0.unsqueeze(-1) * x_l.unsqueeze(-2)
            x_l = layer(interactions.flatten(2))
            pooled.append(x_l.sum(dim=1))
        return torch.cat(pooled, dim=1)


class XDeepFM(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        units = model_config.get("dnn_units")
        dropout = model_config.get("dnn_dropout_rate")
        cin_layers = model_config.get("cin_layer_list")
        self.embeddings = FeatureEmbeddings(feature_columns)
        columns = parse_group_feature_columns(feature_columns)["xdeepfm"]
        self.columns = self.embeddings.group_columns(columns, "xdeepfm")
        dimension = self.embeddings.group_dim(self.columns, "xdeepfm")
        embedding_dim = self.embeddings.table(self.columns[0], "xdeepfm").embedding_dim
        self.cin = CIN(cin_layers, model_config.get("l2_reg", 1e-5), embedding_dim=embedding_dim)
        self.deep = DNNs(units, dropout_rate=dropout, input_dim=dimension)
        self.linear = LinearLogits(feature_columns)
        self.output = Dense(1 + sum(cin_layers) + (units[-1] if units else dimension), 1)

    def score(self, inputs):
        features = self.embeddings.group(inputs, self.columns, "xdeepfm", flatten=False)
        combined = torch.cat(
            (self.linear(inputs), self.cin(features), self.deep(features.flatten(1))), dim=1
        )
        return self.output(combined).sigmoid()


def build_xdeepfm_model(feature_columns, model_config):
    return XDeepFM(feature_columns, model_config), None, None
