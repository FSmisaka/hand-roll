import torch
from torch import nn

from core.sequence import NextItemModel, last_valid


class GRU4Rec(NextItemModel):
    def __init__(self, feature_columns, model_config):
        width = model_config.get("embedding_size", 64)
        super().__init__(feature_columns, width, model_config.get("neg_samples", 1))
        hidden = model_config.get("hidden_size", 128)
        self.dropout = nn.Dropout(model_config.get("dropout", 0.3))
        self.gru = nn.GRU(width, hidden, model_config.get("n_layers", 1), bias=False, batch_first=True)
        self.projection = nn.Linear(hidden, width)
        nn.init.xavier_normal_(self.item_embedding.weight)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()
        for weight in self.gru.parameters():
            nn.init.xavier_uniform_(weight)

    def represent(self, history):
        order = history.eq(0).to(torch.int32).argsort(dim=1, stable=True)
        history = history.gather(1, order)
        states, _ = self.gru(self.dropout(self.item_embedding(history)))
        return last_valid(self.projection(states), history)


def build_gru4rec_model(feature_columns, model_config):
    return GRU4Rec(feature_columns, model_config), None, None
