import torch
from torch import nn
from torch.nn import functional as F

from .model_utils import RankingModel


def masked_softmax(scores, mask):
    weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=-1)
    return weights.masked_fill(~mask, 0)


def sample_negatives(targets, vocab_size, count, generator=None):
    negatives = torch.randint(
        1, vocab_size - 1, (*targets.shape, count), device=targets.device, generator=generator
    )
    return negatives + (negatives >= targets.unsqueeze(-1))


def last_valid(states, items):
    positions = torch.arange(items.shape[1], device=items.device)
    last = torch.where(items.ne(0), positions, 0).amax(dim=1)
    state = states[torch.arange(len(items), device=items.device), last]
    return state * items.ne(0).any(dim=1, keepdim=True)


def sampled_bce(representations, targets, embedding, negatives):
    positive = (representations * embedding(targets)).sum(dim=-1)
    negative = (representations.unsqueeze(-2) * embedding(negatives)).sum(dim=-1)
    return F.softplus(-positive) + F.softplus(negative).mean(dim=-1)


class NextItemModel(RankingModel):
    def __init__(self, feature_columns, embedding_dim, negative_count):
        super().__init__(feature_columns)
        columns = {column.name: column for column in feature_columns}
        self.history_length = columns["history_items"].max_len
        self.item_embedding = nn.Embedding(columns["video_id"].vocab_size, embedding_dim, padding_idx=0)
        nn.init.uniform_(self.item_embedding.weight, -0.05, 0.05)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()
        self.negative_count = negative_count

    def score_items(self, history, candidates):
        return (self.represent(history).unsqueeze(1) * self.item_embedding(candidates)).sum(dim=-1)

    def candidate_scores(self, inputs, candidates):
        tensors = self.prepare_inputs(inputs)
        candidates = torch.as_tensor(candidates, device=self.item_embedding.weight.device, dtype=torch.long)
        return self.score_items(tensors["history_items"], candidates)

    def full_scores(self, history):
        return self.represent(history) @ self.item_embedding.weight[1:].T

    def score(self, inputs):
        return self.score_items(inputs["history_items"], inputs["video_id"]).sigmoid()

    def training_outputs(self, inputs, labels):
        inputs = self.prepare_inputs(inputs)
        targets = inputs["video_id"].squeeze(1)
        states = self.represent(inputs["history_items"])
        negatives = sample_negatives(targets, self.item_embedding.num_embeddings, self.negative_count)
        loss = sampled_bce(states, targets, self.item_embedding, negatives).mean()
        predictions = (states * self.item_embedding(targets)).sum(dim=-1, keepdim=True).sigmoid()
        return predictions, loss
