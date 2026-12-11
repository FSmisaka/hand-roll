import torch
from torch import nn
from torch.nn import functional as F

from core.layers import DNNs, Dense
from core.model_utils import FeatureEmbeddings, RankingModel, parse_group_feature_columns
from core.sequence import masked_softmax
from .din import DinAttentionLayer


class HardSearch(nn.Module):
    def forward(self, items, tags, category, target, embedding):
        mask = items.ne(0) & tags.eq(category) & category.ne(0)
        positions = torch.arange(items.shape[1], device=items.device, dtype=target.dtype)
        return positions.expand_as(items), mask, None

    def auxiliary_loss(self, logits, targets):
        return targets.new_zeros(())


class SoftSearch(nn.Module):
    def __init__(self, width, units, dropout, loss_weight):
        super().__init__()
        self.behavior = Dense(width, width, bias=False)
        self.target = Dense(width, width, bias=False)
        self.ctr = DNNs([*units, 1], dropout_rate=dropout, input_dim=2 * width)
        self.loss_weight = loss_weight

    def forward(self, items, tags, category, target, embedding):
        history = embedding(items)
        valid = items.ne(0)
        relevance = (self.behavior(history) * self.target(target).unsqueeze(1)).sum(dim=-1)
        pooled = (history * (relevance * valid).unsqueeze(-1)).sum(dim=1)
        logits = self.ctr(torch.cat((pooled, target), dim=-1))
        return relevance, valid, logits

    def auxiliary_loss(self, logits, targets):
        return self.loss_weight * F.binary_cross_entropy_with_logits(logits, targets)


class ExactSearch(nn.Module):
    def __init__(self, item_dim, time_dim, heads, time_buckets):
        super().__init__()
        self.heads = heads
        self.time_embedding = nn.Embedding(time_buckets, time_dim, padding_idx=0)
        self.behavior = Dense(item_dim + time_dim, heads * item_dim, bias=False)
        self.target = Dense(item_dim, heads * item_dim, bias=False)

    def forward(self, behaviors, gaps, target, valid):
        values = torch.cat((behaviors, self.time_embedding(gaps)), dim=-1)
        keys = self.behavior(values).unflatten(-1, (self.heads, -1))
        query = self.target(target).unflatten(-1, (self.heads, -1)).unsqueeze(1)
        scores = (keys * query).sum(dim=-1).transpose(1, 2)
        return (masked_softmax(scores, valid.unsqueeze(1)) @ values).flatten(1)


class SIM(RankingModel):
    def __init__(self, feature_columns, model_config):
        super().__init__(feature_columns)
        self.embeddings = FeatureEmbeddings(feature_columns)
        self.context = parse_group_feature_columns(feature_columns)["dnn"]
        columns = {column.name: column for column in feature_columns}
        self.target = columns["video_id"]
        width = self.target.emb_dim
        self.recent = model_config.get("recent_length", 20)
        self.top_k = model_config.get("top_k", 50)
        self.beta = model_config.get("beta", 1.0)
        heads = model_config.get("num_heads", 4)
        time_dim = model_config.get("time_dim", 8)
        units = model_config.get("dnn_units", [200, 80])
        dropout = model_config.get("dropout_rate", 0.1)
        self.search = {
            "hard": HardSearch,
            "soft": lambda: SoftSearch(width, units, dropout, model_config.get("alpha", 1.0)),
        }[model_config.get("search", "hard")]()
        self.exact = ExactSearch(width, time_dim, heads, model_config.get("time_buckets", 64))
        self.short_term = DinAttentionLayer(query_dim=width, key_dim=width)
        dimension = self.embeddings.group_dim(self.context, "dnn") + width + heads * (width + time_dim)
        self.ctr = DNNs([*units, 1], dropout_rate=dropout, input_dim=dimension)

    def score_branches(self, inputs):
        items = inputs["history_items"]
        table = self.embeddings.table(self.target)
        target = table(inputs["video_id"].squeeze(1))
        recent_items = items[:, -self.recent:]
        recent_valid = recent_items.ne(0)
        recent = table(recent_items) * recent_valid.unsqueeze(-1)
        short_term = self.short_term((target.unsqueeze(1), recent), mask=(None, recent_valid))

        long_history = items[:, :-self.recent]
        tags = inputs["history_tags"].squeeze(-1)[:, :-self.recent]
        scores, valid, gsu_logits = self.search(long_history, tags, inputs["tag"], target, table)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        indices = scores.topk(min(self.top_k, scores.shape[1]), dim=1).indices
        selected = table(long_history.gather(1, indices))
        gaps = inputs["history_gaps"].squeeze(-1)[:, :-self.recent].gather(1, indices)
        gaps = gaps.clamp_max(self.exact.time_embedding.num_embeddings - 1)
        interest = self.exact(selected, gaps, target, valid.gather(1, indices))
        context = self.embeddings.group(inputs, self.context, "dnn")
        ctr = self.ctr(torch.cat((context, short_term, interest), dim=-1))
        return ctr, gsu_logits

    def score(self, inputs):
        return self.score_branches(inputs)[0].sigmoid()

    def training_outputs(self, inputs, labels):
        ctr, gsu = self.score_branches(self.prepare_inputs(inputs))
        target = torch.as_tensor(labels[0], dtype=ctr.dtype, device=ctr.device).reshape_as(ctr)
        esu_loss = F.binary_cross_entropy_with_logits(ctr, target)
        return ctr.sigmoid(), self.beta * esu_loss + self.search.auxiliary_loss(gsu, target)


def build_sim_model(feature_columns, model_config):
    return SIM(feature_columns, model_config), None, None
