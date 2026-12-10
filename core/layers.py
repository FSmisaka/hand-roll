import torch
from torch import nn


class Dense(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, l2_reg=0.0):
        super().__init__(in_features, out_features, bias=bias)
        self.l2_reg = l2_reg

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def regularization_loss(self):
        return self.l2_reg * self.weight.square().sum()


class BatchNormalization(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))

    def forward(self, inputs):
        mean, var = self.running_mean, self.running_var
        if self.training:
            axes = tuple(range(inputs.ndim - 1))
            var, mean = torch.var_mean(inputs, dim=axes, unbiased=False)
            with torch.no_grad():
                self.running_mean.lerp_(mean, 0.01)
                self.running_var.lerp_(var, 0.01)
        return (inputs - mean) * torch.rsqrt(var + 1e-3) * self.weight + self.bias


class DNNs(nn.Module):
    def __init__(
        self, units, use_bn=False, dropout_rate=0.0, out_active=False,
        activation="relu", last_layer_name=None, *, input_dim,
    ):
        super().__init__()
        self.layers = nn.Sequential()
        for i, (in_dim, out_dim) in enumerate(zip([input_dim, *units], units)):
            last = i == len(units) - 1
            name = last_layer_name if last and last_layer_name else f"dense_{i}"
            self.layers.add_module(name, Dense(in_dim, out_dim))
            if use_bn and not last:
                self.layers.add_module(f"bn_{i}", BatchNormalization(out_dim))
            if not last or out_active:
                self.layers.add_module(f"activation_{i}", get_activation(activation, out_dim))
            if not last:
                self.layers.add_module(f"dropout_{i}", nn.Dropout(dropout_rate))

    def forward(self, inputs):
        return self.layers(inputs)


class PredictLayer(nn.Module):
    def __init__(
        self, task="binary", num_classes=1, as_logit=False, use_bias=False,
        activation=None, *, input_dim,
    ):
        super().__init__()
        output_activation = {"binary": "sigmoid", "multiclass": "softmax"}[task]
        self.activation = get_activation(activation if as_logit else output_activation, num_classes)
        if input_dim != num_classes:
            self.projection = Dense(input_dim, num_classes, bias=use_bias)
        else:
            self.projection = BiasOnly(1) if use_bias else nn.Identity()

    def forward(self, inputs):
        return self.activation(self.projection(inputs))


class Dice(nn.Module):
    def __init__(self, epsilon=1e-3):
        super().__init__()
        self.epsilon = epsilon
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        var, mean = torch.var_mean(inputs, dim=0, unbiased=False)
        probability = ((inputs - mean) * torch.rsqrt(var + self.epsilon)).sigmoid()
        return (self.alpha * (1 - probability) + probability) * inputs


class PReLU(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(features))

    def forward(self, inputs):
        return inputs.relu() - self.weight * (-inputs).relu()


class _CallableActivation(nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, inputs):
        return self.function(inputs)


def get_activation(activation, features):
    if activation is None:
        return nn.Identity()
    if isinstance(activation, str):
        return {
            "linear": nn.Identity,
            "relu": nn.ReLU,
            "prelu": lambda: PReLU(features),
            "dice": Dice,
            "sigmoid": nn.Sigmoid,
            "softmax": lambda: nn.Softmax(dim=-1),
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "selu": nn.SELU,
            "gelu": nn.GELU,
            "swish": nn.SiLU,
            "silu": nn.SiLU,
            "softplus": nn.Softplus,
            "softsign": nn.Softsign,
            "leaky_relu": lambda: nn.LeakyReLU(0.2),
        }[activation.lower()]()
    return activation if isinstance(activation, nn.Module) else _CallableActivation(activation)


class FeedForwardLayer(nn.Module):
    def __init__(
        self, hidden_units, activation="relu", l2_reg=0.0, dropout_rate=0.0,
        use_bn=False, *, input_dim,
    ):
        super().__init__()
        layers = []
        for in_dim, out_dim in zip([input_dim, *hidden_units], hidden_units):
            layers.append(Dense(in_dim, out_dim, l2_reg=l2_reg))
            if use_bn:
                layers.append(BatchNormalization(out_dim))
            layers.extend([get_activation(activation, out_dim), nn.Dropout(dropout_rate)])
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.layers(inputs)


class SequenceMeanPoolingLayer(nn.Module):
    def __init__(self, keep_shape=False, supports_masking=True):
        super().__init__()
        self.keep_shape = keep_shape
        self.supports_masking = supports_masking

    def forward(self, inputs, mask=None):
        if mask is None:
            return inputs.sum(dim=1, keepdim=self.keep_shape) / (inputs.shape[1] + 1e-8)
        mask = mask.unsqueeze(-1).to(inputs.dtype)
        total = (inputs * mask).sum(dim=1, keepdim=self.keep_shape)
        return total / (mask.sum(dim=1, keepdim=self.keep_shape) + 1e-8)


class BiasOnly(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(units))

    def forward(self, inputs):
        return inputs + self.bias
