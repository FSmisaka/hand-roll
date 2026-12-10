"""
DeepFM 模型

DeepFM: A Factorization-Machine based Neural Network for CTR Prediction
论文: https://arxiv.org/abs/1703.04247v1
"""

from torch import nn

from core.layers import DNNs, Dense
from core.model_utils import FeatureEmbeddings, LinearLogits, RankingModel, parse_group_feature_columns


class FM(nn.Module):
    def forward(self, inputs):
        square_of_sum = inputs.sum(dim=1).square()
        sum_of_square = inputs.square().sum(dim=1)
        return 0.5 * (square_of_sum - sum_of_square).sum(dim=-1, keepdim=True)


class DeepFM(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        units = model_config.get("dnn_units")
        dropout = model_config.get("dnn_dropout_rate")
        self.embeddings = FeatureEmbeddings(feature_columns)
        columns = parse_group_feature_columns(feature_columns)["deepfm"]
        self.columns = self.embeddings.group_columns(columns, "deepfm")
        dimension = self.embeddings.group_dim(self.columns, "deepfm")
        self.fm = FM()
        self.deep = DNNs(units, dropout_rate=dropout, input_dim=dimension)
        self.deep_output = Dense(units[-1] if units else dimension, 1)
        self.linear = LinearLogits(feature_columns)

    def score(self, inputs):
        features = self.embeddings.group(inputs, self.columns, "deepfm", flatten=False)
        deep_logits = self.deep_output(self.deep(features.flatten(1)))
        return (self.linear(inputs) + self.fm(features) + deep_logits).sigmoid()


def build_deepfm_model(feature_columns, model_config):
    return DeepFM(feature_columns, model_config), None, None
