from itertools import combinations

import numpy as np
import torch
from torch import nn

from .layers import BiasOnly, Dense, SequenceMeanPoolingLayer


def _initialize(weight, initializer):
    if callable(initializer):
        with torch.no_grad():
            weight.copy_(initializer(weight))
        return
    {
        "uniform": lambda: nn.init.uniform_(weight, -0.05, 0.05),
        "random_uniform": lambda: nn.init.uniform_(weight, -0.05, 0.05),
        "normal": lambda: nn.init.normal_(weight, std=0.05),
        "random_normal": lambda: nn.init.normal_(weight, std=0.05),
        "zeros": lambda: nn.init.zeros_(weight),
        "ones": lambda: nn.init.ones_(weight),
        "glorot_uniform": lambda: nn.init.xavier_uniform_(weight),
        "glorot_normal": lambda: nn.init.xavier_normal_(weight),
    }[initializer.lower()]()


class Embedding(nn.Embedding):
    def __init__(self, vocab_size, dimension, initializer, l2_reg, trainable=True):
        super().__init__(vocab_size, dimension, _weight=torch.empty(vocab_size, dimension))
        _initialize(self.weight, initializer)
        self.weight.requires_grad_(trainable)
        self.l2_reg = l2_reg if trainable else 0.0

    def regularization_loss(self):
        return self.l2_reg * self.weight.square().sum()


def parse_group_feature_columns(feature_columns):
    groups = {}
    for fc in feature_columns:
        for group in fc.group:
            if group != "linear" and fc.emb_name is not None:
                groups.setdefault(group, []).append(fc)
    return groups


def parse_din_feature_columns(feature_columns):
    return [
        (fc.att_key_name, fc.name)
        for fc in feature_columns
        if fc.type == "varlen_sparse" and fc.combiner and "din" in fc.combiner.split(",")
    ]


class FeatureEmbeddings(nn.Module):
    def __init__(self, feature_columns, linear=False):
        super().__init__()
        self.names = {}
        self.tables = nn.ModuleList()
        for fc in feature_columns:
            if fc.type in ("sparse", "varlen_sparse"):
                names = [fc.emb_name] if isinstance(fc.emb_name, str) else fc.emb_name
                for name in names:
                    if name not in self.names:
                        self.names[name] = len(self.tables)
                        self.tables.append(Embedding(
                            fc.vocab_size, 1 if linear else fc.emb_dim,
                            fc.initializer, fc.l2_reg, fc.trainable,
                        ))
        self.pool = SequenceMeanPoolingLayer(keep_shape=True)

    def table(self, fc, group=None):
        name = fc.emb_name if isinstance(fc.emb_name, str) else f"{group}_{fc.name}"
        return self.tables[self.names[name]]

    def forward(self, fc, inputs, group=None):
        return self.table(fc, group)(inputs[fc.name])

    def group_columns(self, columns, group):
        return [
            fc for fc in columns
            if fc.type == "sparse" or fc.combiner is None
            or ("mean" in fc.combiner and "_sequence" not in group)
        ]

    def group_dim(self, columns, group):
        return sum(
            (fc.max_len if fc.type == "sparse" or fc.combiner is None else 1)
            * self.table(fc, group).embedding_dim
            for fc in columns
        )

    def group(self, inputs, columns, group, flatten=True):
        values = []
        for fc in columns:
            value = self(fc, inputs, group)
            if fc.type == "varlen_sparse" and fc.combiner is not None:
                value = self.pool(value, inputs[fc.name].ne(0))
            values.append(value.flatten(1) if flatten else value)
        return torch.cat(values, dim=-1 if flatten else 1)


class LinearLogits(nn.Module):
    def __init__(self, feature_columns, use_bias=False):
        super().__init__()
        columns = [fc for fc in feature_columns if "linear" in fc.group]
        self.sparse = [fc for fc in columns if fc.type == "sparse"]
        self.sequences = [fc for fc in columns if fc.type == "varlen_sparse"]
        self.dense = [fc for fc in columns if fc.type == "dense"]
        self.embeddings = FeatureEmbeddings(self.sparse + self.sequences, linear=True)
        dense_dim = sum(fc.dimension * fc.max_len for fc in self.dense)
        self.projection = Dense(dense_dim, dense_dim) if dense_dim else nn.Identity()
        self.bias = BiasOnly(1) if use_bias else nn.Identity()

    def forward(self, inputs):
        logits = [self.embeddings(fc, inputs, "linear").sum(dim=1) for fc in self.sparse]
        logits.extend(
            self.embeddings.pool(self.embeddings(fc, inputs, "linear"), inputs[fc.name].ne(0)).flatten(1)
            for fc in self.sequences
        )
        if self.dense:
            dense = torch.cat([inputs[fc.name].flatten(1) for fc in self.dense], dim=1)
            logits.append(self.projection(dense).sum(dim=1, keepdim=True))
        return self.bias(sum(logits, zero_logits(inputs)))


class CrossLogits(nn.Module):
    def __init__(self, feature_columns, use_bias=False):
        super().__init__()
        columns = [fc for fc in feature_columns if "cross" in fc.group and fc.type == "sparse"]
        self.pairs = list(combinations(columns, 2))
        self.tables = nn.ModuleList(
            Embedding(left.vocab_size * right.vocab_size, 1, "zeros", max(left.l2_reg, right.l2_reg))
            for left, right in self.pairs
        )
        self.bias = BiasOnly(1) if use_bias and self.pairs else nn.Identity()

    def forward(self, inputs):
        logits = (
            table(inputs[left.name] * right.vocab_size + inputs[right.name]).squeeze(-1)
            for (left, right), table in zip(self.pairs, self.tables)
        )
        return self.bias(sum(logits, zero_logits(inputs)))


def zero_logits(inputs):
    first = next(iter(inputs.values()))
    return first.new_zeros((len(first), 1), dtype=torch.float32)


@torch.no_grad()
def predict(model, features, batch_size=32):
    training = model.training
    model.eval()
    size = len(next(iter(features.values())))
    batches = [
        model({name: values[start:start + batch_size] for name, values in features.items()})
        for start in range(0, size, batch_size)
    ]
    model.train(training)
    if isinstance(batches[0], (list, tuple)):
        return [torch.cat(outputs).cpu().numpy() for outputs in zip(*batches)]
    return torch.cat(batches).cpu().numpy()


class RankingModel(nn.Module):
    def __init__(self, feature_columns):
        super().__init__()
        self.feature_columns = feature_columns
        self.register_buffer("_input_anchor", torch.empty(0), persistent=False)

    def forward(self, inputs):
        return self.score(self.prepare_inputs(inputs))

    def prepare_inputs(self, inputs):
        if not isinstance(inputs, dict):
            inputs = dict(zip((fc.name for fc in self.feature_columns), inputs))
        tensors = {}
        for fc in self.feature_columns:
            values = inputs[fc.name]
            if isinstance(values, np.ndarray) and values.dtype == object:
                values = np.stack(values)
            shape = (-1, fc.max_len)
            dtype = torch.long
            if fc.type == "dense":
                shape = (-1, fc.max_len, fc.dimension) if fc.max_len > 1 else (-1, fc.dimension)
                dtype = torch.long if fc.dtype == "int64" else self._input_anchor.dtype
            tensors[fc.name] = torch.as_tensor(
                values, device=self._input_anchor.device, dtype=dtype
            ).reshape(shape)
        return tensors

    def training_outputs(self, inputs, labels):
        return self(inputs), self._input_anchor.new_zeros(())

    def predict(self, features, batch_size=32, verbose=0):
        return predict(self, features, batch_size)

    def regularization_loss(self):
        return sum(
            (module.regularization_loss() for module in self.modules() if getattr(module, "l2_reg", 0)),
            self._input_anchor.new_zeros(()),
        )
