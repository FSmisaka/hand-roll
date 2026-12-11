import torch
from torch import nn

from core.layers import DNNs, Dense
from core.sequence import NextItemModel, last_valid, masked_softmax, sample_negatives, sampled_bce


class CausalAttention(nn.Module):
    def __init__(self, width, heads, dropout, activation):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-3)
        self.query = Dense(width, width * heads)
        self.key = Dense(width, width * heads)
        self.value = Dense(width, width * heads)
        self.output = Dense(width * heads, width)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width, eps=1e-3),
            DNNs([width, width], dropout_rate=dropout, activation=activation, input_dim=width),
        )

    def forward(self, inputs, mask):
        query = self.query(self.norm(inputs)).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        key = self.key(inputs).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        value = self.value(inputs).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        logits = (query @ key.transpose(-1, -2)) * key.shape[-1] ** -0.5
        attention = self.dropout(masked_softmax(logits, mask))
        context = (attention @ value).transpose(1, 2).flatten(2)
        return self.ffn(inputs + self.output(context))


class SASRec(NextItemModel):
    def __init__(self, feature_columns, model_config):
        width = model_config.get("embedding_size", 32)
        super().__init__(feature_columns, width, model_config.get("neg_samples", 1))
        self.position = nn.Embedding(self.history_length, width)
        nn.init.xavier_uniform_(self.position.weight)
        self.position.weight.requires_grad_(model_config.get("pos_emb_trainable", True))
        self.blocks = nn.ModuleList(
            CausalAttention(width, model_config.get("nums_heads", 1), model_config.get("dropout", 0.2),
                            model_config.get("activation", "relu"))
            for _ in range(model_config.get("mha_num", 2))
        )
        self.norm = nn.LayerNorm(width, eps=1e-3)
        self.register_buffer("positions", torch.arange(self.history_length), persistent=False)
        self.register_buffer("causal", torch.ones(self.history_length, self.history_length, dtype=torch.bool).tril(), persistent=False)

    def encode(self, history):
        valid = history.ne(0)
        states = self.item_embedding(history) + self.position(self.positions)
        mask = self.causal[None, None] & valid[:, None, None, :]
        for block in self.blocks:
            states = block(states, mask)
        return self.norm(states)

    def represent(self, history):
        return last_valid(self.encode(history), history)

    def training_outputs(self, inputs, labels):
        inputs = self.prepare_inputs(inputs)
        history = inputs["history_items"]
        targets = torch.cat((history[:, 1:], inputs["video_id"]), dim=1)
        states = self.encode(history)
        negatives = sample_negatives(targets, self.item_embedding.num_embeddings, self.negative_count)
        valid = history.ne(0) & targets.ne(0)
        loss = sampled_bce(states, targets, self.item_embedding, negatives)
        loss = (loss * valid).sum() / valid.sum().clamp_min(1)
        prediction = (last_valid(states, history) * self.item_embedding(inputs["video_id"].squeeze(1))).sum(-1, keepdim=True)
        return prediction.sigmoid(), loss


def build_sasrec_model(feature_columns, model_config):
    return SASRec(feature_columns, model_config), None, None
