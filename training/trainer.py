from copy import deepcopy
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from core.feature_column import FeatureColumn
from evaluation.metrics import auc, group_auc
from features.processor import apply_training_preprocessing
from models import get_model_builder
from .loss import contrastive_loss, mean_loss, sampledsoftmaxloss, sum_loss


def _binary_crossentropy(labels, predictions):
    predictions = predictions.clamp(1e-7, 1 - 1e-7)
    return F.binary_cross_entropy(predictions, labels.reshape_as(predictions))


def _mean_squared_error(labels, predictions):
    return F.mse_loss(predictions, labels.reshape_as(predictions))


def _mean_absolute_error(labels, predictions):
    return F.l1_loss(predictions, labels.reshape_as(predictions))


_LOSSES = {
    "binary_crossentropy": _binary_crossentropy,
    "mean_squared_error": _mean_squared_error,
    "mse": _mean_squared_error,
    "mean_absolute_error": _mean_absolute_error,
    "mae": _mean_absolute_error,
    "contrastive_loss": contrastive_loss,
    "sampledsoftmaxloss": sampledsoftmaxloss,
    "sum_loss": sum_loss,
    "mean_loss": mean_loss,
}


def _as_list(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _build_optimizer(name, model, options):
    options = dict(options)
    defaults = {
        "adam": {"lr": 0.001, "eps": 1e-7},
        "adamw": {"lr": 0.001, "eps": 1e-7, "weight_decay": 0.004},
        "adamax": {"lr": 0.001, "eps": 1e-7},
        "adagrad": {"lr": 0.001, "eps": 1e-7, "initial_accumulator_value": 0.1},
        "adadelta": {"lr": 0.001, "eps": 1e-7, "rho": 0.95},
        "rmsprop": {"lr": 0.001, "eps": 1e-7, "alpha": 0.9},
        "sgd": {"lr": 0.01},
    }[name]
    if "learning_rate" in options:
        options["lr"] = options.pop("learning_rate")
    if "epsilon" in options:
        options["eps"] = options.pop("epsilon")
    if "beta_1" in options or "beta_2" in options:
        options["betas"] = (options.pop("beta_1", 0.9), options.pop("beta_2", 0.999))
    if name == "rmsprop" and "rho" in options:
        options["alpha"] = options.pop("rho")
    clipnorm = options.pop("clipnorm", None)
    global_clipnorm = options.pop("global_clipnorm", None)
    clipvalue = options.pop("clipvalue", None)
    optimizer_type = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "adamax": torch.optim.Adamax,
        "adagrad": torch.optim.Adagrad,
        "adadelta": torch.optim.Adadelta,
        "rmsprop": torch.optim.RMSprop,
        "sgd": torch.optim.SGD,
    }[name]
    optimizer = optimizer_type(model.parameters(), **{**defaults, **options})

    def step():
        if clipnorm is not None:
            for parameter in model.parameters():
                nn.utils.clip_grad_norm_(parameter, clipnorm)
        elif global_clipnorm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), global_clipnorm)
        elif clipvalue is not None:
            nn.utils.clip_grad_value_(
                [parameter for parameter in model.parameters() if parameter.grad is not None], clipvalue
            )
        optimizer.step()

    return optimizer, step


class _EarlyStopping:
    def __init__(self, config):
        self.monitor = config.get("monitor", "val_auc")
        self.patience = config.get("patience", 3)
        self.min_delta = config.get("min_delta", 0.001)
        self.restore_best_weights = config.get("restore_best_weights", True)
        self.direction = -1 if self.monitor.endswith("loss") else 1
        self.best = -np.inf
        self.wait = 0
        self.best_weights = None

    def update(self, epoch, logs, model):
        value = logs.get(self.monitor)
        if value is None:
            return False
        score = self.direction * value
        if score > self.best + self.min_delta:
            self.best = score
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = deepcopy(model.state_dict())
            return False
        self.wait += 1
        if self.wait >= self.patience:
            if self.monitor == "val_gauc":
                print(f"\n早停触发: val_gauc 最佳 {self.best:.6f} (epoch {epoch + 1 - self.wait})")
            return True
        return False

    def restore(self, model):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)


def _run_epoch(model, features, labels, indices, batch_size, losses, weights, metric_names, progress=None, optimizer=None, step=None):
    model.train(optimizer is not None)
    total_loss = 0.0
    batch_predictions = []
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            inputs = {name: values[batch] for name, values in features.items()}
            targets = [values[batch] for values in labels]
            outputs, model_loss = model.training_outputs(inputs, targets)
            predictions = _as_list(outputs)
            batch_labels = [
                torch.as_tensor(values, device=pred.device, dtype=pred.dtype)
                for values, pred in zip(targets, predictions)
            ]
            loss = model_loss + model.regularization_loss() + sum(
                weight * loss_function(target, prediction)
                for weight, loss_function, target, prediction in zip(weights, losses, batch_labels, predictions)
            )
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                step()
            total_loss += loss.detach().item() * len(batch)
            if metric_names:
                batch_predictions.append(predictions[0].detach().cpu().numpy().reshape(-1))
            if progress is not None:
                progress.set_postfix(loss=f"{total_loss / (start + len(batch)):.4f}", refresh=False)
                progress.update()
    logs = {"loss": total_loss / len(indices)}
    if metric_names:
        y_true = labels[0][indices].reshape(-1)
        y_pred = np.concatenate(batch_predictions)
        for metric in metric_names:
            if metric in ("binary_accuracy", "accuracy", "acc"):
                logs[metric] = float(np.mean(y_true == (y_pred > 0.5)))
            elif metric == "auc":
                logs[metric] = auc(y_true, y_pred)
            elif metric == "gauc":
                user_ids = features["user_id"][indices].reshape(-1)
                logs[metric], _ = group_auc({"user_id": user_ids}, y_true, y_pred)
    return logs


def train_model(
    training_config: Dict[str, Any],
    feature_columns: List[FeatureColumn],
    processed_data: Dict[str, Any],
) -> Tuple[nn.Module, Any, Any]:
    builder = get_model_builder(training_config.get("model_name", "wide_deep"))
    model, user_model, item_model = builder(feature_columns, training_config.get("model_params", {}))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    optimizer, step = _build_optimizer(
        training_config.get("optimizer", "adam").lower(), model, training_config.get("optimizer_params", {})
    )
    losses = [
        _LOSSES[loss.lower()] if isinstance(loss, str) else loss
        for loss in _as_list(training_config.get("loss", ["binary_crossentropy"]))
    ]
    weights = training_config.get("loss_weights")
    weights = [1.0] * len(losses) if weights is None else _as_list(weights)
    metric_names = training_config.get("metrics", ["binary_accuracy"]) or []
    metric_names = [metric_names] if isinstance(metric_names, str) else metric_names
    batch_size = training_config.get("batch_size", 1024)
    epochs = training_config.get("epochs", 1)
    validation_split = training_config.get("validation_split", 0.2)
    shuffle = training_config.get("shuffle", True)

    training = processed_data["train"]
    features, labels = apply_training_preprocessing(
        training_config, training.get("features", training), training.get("labels")
    )
    labels = _as_list(labels)
    if len(labels) == 1 and len(losses) > 1:
        labels *= len(losses)

    stopping_config = training_config.get("early_stopping")
    stopping = _EarlyStopping(stopping_config) if stopping_config else None
    num_samples = len(next(iter(features.values())))
    if stopping and stopping.monitor == "val_gauc":
        indices = np.random.permutation(num_samples)
    else:
        indices = np.arange(num_samples)
    val_metrics = list(metric_names)
    if stopping and stopping.monitor in ("val_auc", "val_gauc"):
        val_metrics = list(dict.fromkeys([*val_metrics, stopping.monitor[4:]]))
    split = int(num_samples * (1 - validation_split))
    train_indices, val_indices = indices[:split], indices[split:]

    actual_epochs = 0
    stop = False
    for epoch in range(epochs):
        train_order = np.random.permutation(train_indices) if shuffle else train_indices
        with tqdm(
            total=(len(train_order) + batch_size - 1) // batch_size,
            desc=f"Epoch {epoch + 1}/{epochs}", unit="batch",
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        ) as progress:
            logs = _run_epoch(
                model, features, labels, train_order, batch_size, losses, weights, metric_names,
                progress, optimizer, step,
            )
        if len(val_indices):
            validation = _run_epoch(model, features, labels, val_indices, batch_size, losses, weights, val_metrics)
            logs.update({f"val_{name}": value for name, value in validation.items()})
        actual_epochs = epoch + 1
        stop = stopping and stopping.update(epoch, logs, model)
        print(f"  Epoch {actual_epochs} 完成 | loss: {logs['loss']:.4f} | val_loss: {logs.get('val_loss', '?')}")
        if stop:
            break

    if stopping and (stopping.monitor != "val_gauc" or stop):
        stopping.restore(model)
    model.eval()
    model._actual_epochs = actual_epochs
    print(f"  实际训练 epoch 数: {actual_epochs} / {epochs}")
    return model, user_model, item_model
