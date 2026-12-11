import torch
from torch import nn

from core.layers import get_activation
from core.sequence import NextItemModel


class Caser(NextItemModel):
    def __init__(self, feature_columns, model_config):
        width = model_config.get("d", 50)
        super().__init__(feature_columns, width, model_config.get("neg_samples", 3))
        length = self.history_length
        vertical = model_config.get("nv", 4)
        horizontal = model_config.get("nh", 16)
        self.conv_v = nn.Conv2d(1, vertical, (length, 1))
        self.conv_h = nn.ModuleList(
            nn.Conv2d(1, horizontal, (height, width)) for height in range(1, length + 1)
        )
        self.conv_activation = get_activation(model_config.get("ac_conv", "relu"), horizontal)
        self.projection = nn.Linear(vertical * width + horizontal * length, width)
        self.output_activation = get_activation(model_config.get("ac_fc", "relu"), width)
        self.dropout = nn.Dropout(model_config.get("drop", 0.5))
        nn.init.normal_(self.item_embedding.weight, std=1 / width)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def represent(self, history):
        embeddings = self.item_embedding(history).unsqueeze(1)
        vertical = self.conv_v(embeddings).flatten(1)
        horizontal = [self.conv_activation(conv(embeddings)).amax(dim=2).squeeze(-1) for conv in self.conv_h]
        combined = self.dropout(torch.cat([vertical, *horizontal], dim=1))
        return self.output_activation(self.projection(combined))


def build_caser_model(feature_columns, model_config):
    return Caser(feature_columns, model_config), None, None
