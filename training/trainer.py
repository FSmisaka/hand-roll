"""
模型训练模块

基于配置和已处理数据执行模型训练，支持:
- 神经网络模型 (TF Keras)
- 动态模型注册表查找
- Apple Silicon 兼容 (legacy Adam)
- gAUC 早停
"""

from typing import Dict, Any, List, Tuple, Union
import platform

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from core.feature_column import FeatureColumn
from features.processor import apply_training_preprocessing
from models import get_model_builder


class _GAUCStopping(tf.keras.callbacks.Callback):
    """基于验证集 gAUC 的早停回调。

    每个 epoch 结束后手动计算 gAUC (分组 AUC)，
    若 patience 个 epoch 内未改善则停止训练。
    """

    def __init__(
        self,
        val_features: Dict[str, np.ndarray],
        val_labels: Union[np.ndarray, List[np.ndarray]],
        patience: int = 3,
        min_delta: float = 0.001,
        restore_best_weights: bool = True,
        user_id_col: str = "user_id",
    ):
        super().__init__()
        self.val_features = val_features
        self.val_labels = val_labels
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.user_id_col = user_id_col
        self.best = -np.inf
        self.wait = 0
        self.best_weights = None

    def on_epoch_end(self, epoch: int, logs: dict = None) -> None:
        preds = self.model.predict(self.val_features, verbose=0)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        preds_flat = preds.flatten()

        labels = self.val_labels
        if isinstance(labels, list):
            labels = labels[0]
        labels_flat = (
            labels.flatten() if hasattr(labels, "flatten") else np.array(labels)
        )

        from evaluation.metrics import group_auc

        gauc, _ = group_auc(
            {self.user_id_col: self.val_features[self.user_id_col]},
            labels_flat,
            preds_flat,
        )

        logs = logs or {}
        logs["val_gauc"] = gauc

        if gauc > self.best + self.min_delta:
            self.best = gauc
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True
                if self.restore_best_weights and self.best_weights is not None:
                    self.model.set_weights(self.best_weights)
                print(
                    f"\n早停触发: val_gauc 最佳 {self.best:.6f} "
                    f"(epoch {epoch + 1 - self.wait})"
                )


def train_model(
    training_config: Dict[str, Any],
    feature_columns: List[FeatureColumn],
    processed_data: Dict[str, Any],
) -> Union[Tuple[tf.keras.Model, tf.keras.Model, tf.keras.Model], Any]:
    """
    基于配置和处理后的数据训练模型。

    Args:
        training_config: 训练配置字典:
            - model_name: 模型名称 (在 MODEL_REGISTRY 中注册)
            - model_params: 模型特定参数字典
            - optimizer: 优化器 (默认 'adam')
            - loss: 损失函数列表 (默认 ['binary_crossentropy'])
            - metrics: 指标列表 (默认 ['binary_accuracy'])
            - batch_size: 批次大小 (默认 1024)
            - epochs: 训练轮数 (默认 1)
            - validation_split: 验证集比例 (默认 0.2)
            - verbose: 详细程度 (默认 0)
            - subsample_size: 子采样大小
            - early_stopping: 早停配置
        feature_columns: FeatureColumn 列表。
        processed_data: 处理后的数据字典。

    Returns:
        神经网络模型: (main_model, user_model, item_model)
    """
    # 从注册表获取模型构建函数
    model_name = training_config.get("model_name", "wide_deep")
    build_function = get_model_builder(model_name)
    model_params = training_config.get("model_params", {})

    # 构建模型
    model, user_model, item_model = build_function(feature_columns, model_params)

    # 编译模型
    optimizer_name = training_config.get("optimizer", "adam")
    optimizer_params = training_config.get("optimizer_params", {})
    loss = training_config.get("loss", ["binary_crossentropy"])
    loss_weights = training_config.get("loss_weights", None)
    metrics = training_config.get("metrics", ["binary_accuracy"])

    # 处理自定义损失函数
    if isinstance(loss, str) and loss == "sampledsoftmaxloss":
        from .loss import sampledsoftmaxloss

        loss = sampledsoftmaxloss

    # Keras 3 兼容: 使用标准 Adam（无需 legacy，原生支持 Apple Silicon）
    if optimizer_name == "adam":
        optimizer = (
            tf.keras.optimizers.Adam(**optimizer_params)
            if optimizer_params
            else tf.keras.optimizers.Adam()
        )
    else:
        optimizer = optimizer_name

    compile_kwargs = {"optimizer": optimizer, "loss": loss, "metrics": metrics}
    if loss_weights is not None:
        compile_kwargs["loss_weights"] = loss_weights
    model.compile(**compile_kwargs)

    # 训练参数
    batch_size = training_config.get("batch_size", 1024)
    epochs = training_config.get("epochs", 1)
    validation_split = training_config.get("validation_split", 0.2)
    shuffle = training_config.get("shuffle", True)
    verbose = training_config.get("verbose", 0)

    # 训练前预处理
    if "features" in processed_data["train"]:
        train_features = processed_data["train"]["features"]
        train_labels = processed_data["train"].get("labels")
    else:
        train_features = processed_data["train"]
        train_labels = (
            processed_data["train"].get("labels")
            if isinstance(processed_data["train"], dict)
            else None
        )

    train_features, train_labels = apply_training_preprocessing(
        training_config, train_features, train_labels
    )

    labels_for_fit = train_labels
    if isinstance(labels_for_fit, list) and len(labels_for_fit) == 1:
        labels_for_fit = labels_for_fit[0]

    # 多输出模型: 复制标签
    if (
        isinstance(loss, list)
        and len(loss) > 1
        and not isinstance(labels_for_fit, list)
    ):
        labels_for_fit = [labels_for_fit] * len(loss)

    # 早停配置
    callbacks = []
    validation_data = None
    early_stopping_config = training_config.get("early_stopping")

    if early_stopping_config:
        monitor = early_stopping_config.get("monitor", "val_auc")
        patience = early_stopping_config.get("patience", 3)
        min_delta = early_stopping_config.get("min_delta", 0.001)
        restore_best_weights = early_stopping_config.get(
            "restore_best_weights", True
        )

        if monitor == "val_gauc":
            # gAUC 早停: 手动切分验证集
            n_samples = len(next(iter(train_features.values())))
            indices = np.random.permutation(n_samples)
            split_idx = int(n_samples * (1 - validation_split))
            train_idx, val_idx = indices[:split_idx], indices[split_idx:]

            val_features = {k: v[val_idx] for k, v in train_features.items()}
            train_features = {k: v[train_idx] for k, v in train_features.items()}

            if isinstance(labels_for_fit, list):
                val_labels = [l[val_idx] for l in labels_for_fit]
                labels_for_fit = [l[train_idx] for l in labels_for_fit]
            else:
                val_labels = labels_for_fit[val_idx]
                labels_for_fit = labels_for_fit[train_idx]

            callbacks.append(
                _GAUCStopping(
                    val_features=val_features,
                    val_labels=val_labels,
                    patience=patience,
                    min_delta=min_delta,
                    restore_best_weights=restore_best_weights,
                )
            )
            validation_data = (val_features, val_labels)
        else:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    patience=patience,
                    min_delta=min_delta,
                    restore_best_weights=restore_best_weights,
                )
            )

    fit_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "epochs": epochs,
        "verbose": verbose,
        "shuffle": shuffle,
    }
    if callbacks:
        fit_kwargs["callbacks"] = callbacks
    if validation_data is not None:
        fit_kwargs["validation_data"] = validation_data
    else:
        fit_kwargs["validation_split"] = validation_split

    class _EpochProgressCallback(tf.keras.callbacks.Callback):
        """单行 tqdm 进度条回调——实时显示 batch 进度，不刷屏。"""

        def __init__(self):
            super().__init__()
            self._pbar = None

        def on_epoch_begin(self, epoch, logs=None):
            steps = self.params.get("steps", None)
            total_epochs = self.params["epochs"]
            self._pbar = tqdm(
                total=steps,
                desc=f"Epoch {epoch + 1}/{total_epochs}",
                unit="batch",
                bar_format="{desc}: {percentage:3.0f}%|{bar}| "
                           "{n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            )

        def on_train_batch_end(self, batch, logs=None):
            if self._pbar is None:
                return
            if logs:
                loss = logs.get("loss", 0)
                self._pbar.set_postfix(loss=f"{loss:.4f}", refresh=False)
            self._pbar.update(1)

        def on_epoch_end(self, epoch, logs=None):
            if self._pbar is not None:
                self._pbar.close()
                self._pbar = None
            if logs:
                loss = logs.get("loss", "?")
                val_loss = logs.get("val_loss", "?")
                print(f"  Epoch {epoch + 1} 完成 | loss: {loss:.4f} | val_loss: {val_loss}")

    fit_kwargs.setdefault("callbacks", []).append(_EpochProgressCallback())

    history = model.fit(train_features, labels_for_fit, **fit_kwargs)

    actual_epochs = len(history.history["loss"])
    model._actual_epochs = actual_epochs
    print(f"  实际训练 epoch 数: {actual_epochs} / {epochs}")

    return model, user_model, item_model
