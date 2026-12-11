import torch
from torch import nn
from torch.nn import functional as F

from core.layers import DNNs, Dense
from core.model_utils import FeatureEmbeddings, LinearLogits, RankingModel, parse_group_feature_columns, zero_logits
from core.sequence import masked_softmax, sample_negatives


class InterestExtractor(nn.Module):
    def __init__(self, width, hidden, dropout, auxiliary_weight):
        super().__init__()
        self.gru = nn.GRU(width, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.auxiliary_weight = auxiliary_weight
        self.auxiliary = DNNs([64, 32, 1], dropout_rate=dropout, input_dim=hidden + width)

    def forward(self, history, embedding):
        order = history.eq(0).to(torch.int32).argsort(dim=1, stable=True)
        history = history.gather(1, order)
        behaviors = self.dropout(embedding(history))
        states, _ = self.gru(behaviors)
        return states, history

    def auxiliary_loss(self, states, history, embedding):
        targets = history[:, 1:]
        negatives = sample_negatives(targets, embedding.num_embeddings, 1).squeeze(-1)
        positive = self.auxiliary(torch.cat((states[:, :-1], embedding(targets)), dim=-1)).squeeze(-1)
        negative = self.auxiliary(torch.cat((states[:, :-1], embedding(negatives)), dim=-1)).squeeze(-1)
        mask = history[:, :-1].ne(0) & targets.ne(0)
        loss = (F.softplus(-positive) + F.softplus(negative)) * mask
        return self.auxiliary_weight * loss.sum() / mask.sum().clamp_min(1)


class InterestEvolution(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.attention = Dense(hidden, width, bias=False)
        self.input_gates = Dense(hidden, hidden * 3)
        self.state_gates = Dense(hidden, hidden * 2)
        self.candidate = Dense(hidden, hidden)

    def forward(self, states, target, mask):
        scores = (self.attention(states) * target.unsqueeze(1)).sum(dim=-1)
        attention = masked_softmax(scores, mask)
        state = torch.zeros_like(states[:, 0])
        inputs = self.input_gates(states)
        for gates, weight in zip(inputs.unbind(dim=1), attention.unbind(dim=1)):
            update, reset, candidate = gates.chunk(3, dim=-1)
            state_update, state_reset = self.state_gates(state).chunk(2, dim=-1)
            gate = (update + state_update).sigmoid() * weight.unsqueeze(-1)
            reset = (reset + state_reset).sigmoid()
            candidate = (candidate + self.candidate(reset * state)).tanh()
            state = torch.lerp(state, candidate, gate)
        return state


class DIEN(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        self.embeddings = FeatureEmbeddings(feature_columns)
        self.context = parse_group_feature_columns(feature_columns)["dnn"]
        columns = {column.name: column for column in feature_columns}
        self.target = columns["video_id"]
        width = self.target.emb_dim
        hidden = model_config.get("interest_hidden_units", 64)
        dropout = model_config.get("dropout_rate", 0.1)
        auxiliary_weight = model_config.get("auxiliary_loss_weight", 0.1) if model_config.get("use_auxiliary_loss", True) else 0.0
        self.extractor = InterestExtractor(width, hidden, dropout, auxiliary_weight)
        self.evolution = InterestEvolution(width, hidden)
        units = model_config.get("dnn_units", [200, 80, 1])
        dimension = self.embeddings.group_dim(self.context, "dnn") + hidden
        self.head = DNNs(units, use_bn=True, dropout_rate=dropout, input_dim=dimension)
        self.linear = LinearLogits(feature_columns) if model_config.get("linear_logits", True) else zero_logits
        self.output = Dense(units[-1], 1)

    def encode_click(self, inputs):
        table = self.embeddings.table(self.target)
        states, history = self.extractor(inputs["history_items"], table)
        target = table(inputs["video_id"].squeeze(1))
        interest = self.evolution(states, target, history.ne(0))
        context = self.embeddings.group(inputs, self.context, "dnn")
        logits = self.head(torch.cat((context, interest), dim=-1)) + self.linear(inputs)
        click = self.output(logits).sigmoid()
        return click, states, history

    def score(self, inputs):
        return self.encode_click(inputs)[0]

    def training_outputs(self, inputs, labels):
        click, states, history = self.encode_click(self.prepare_inputs(inputs))
        loss = click.new_zeros(())
        if self.extractor.auxiliary_weight:
            loss = self.extractor.auxiliary_loss(states, history, self.embeddings.table(self.target))
        return click, loss


def build_dien_model(feature_columns, model_config):
    return DIEN(feature_columns, model_config), None, None
