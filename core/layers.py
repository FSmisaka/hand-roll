"""
共享 Keras 层

包含框架中所有模型共用的神经网络层，如 DNNs、预测层、序列池化层等。
"""

from typing import Callable, List, Optional, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.regularizers import l2


# ─── 基础层 ───────────────────────────────────────────────────────


class DNNs(tf.keras.layers.Layer):
    """深度神经网络堆叠层。

    将多层全连接网络封装为单个 Keras Layer，支持 BN、Dropout 和激活函数。

    Args:
        units: 每层的单元数列表，如 [64, 32] 表示两层。
        use_bn: 是否使用 BatchNormalization。
        dropout_rate: Dropout 比率，0 表示不使用。
        out_active: 最后一层是否应用激活函数。
        activation: 激活函数名称。
        last_layer_name: 自定义最后一层名称前缀。
    """

    def __init__(
        self,
        units,
        use_bn=False,
        dropout_rate=0.0,
        out_active=False,
        activation="relu",
        last_layer_name=None,
        **kwargs,
    ):
        super(DNNs, self).__init__(**kwargs)
        self.units = units
        self.num_layers = len(units)
        self.out_active = out_active
        self.use_bn = use_bn
        self.dropout_rate = dropout_rate
        self.activation = tf.keras.layers.Activation(activation)
        self.dense_layers = []
        self.bn_layers = []
        self.last_layer_name = last_layer_name
        self.dropout = (
            None if dropout_rate <= 0 else tf.keras.layers.Dropout(dropout_rate)
        )

    def build(self, input_shape):
        if self.last_layer_name is not None:
            self.dense_layers = []
            for i, units in enumerate(self.units):
                if i == len(self.units) - 1:
                    self.dense_layers.append(
                        tf.keras.layers.Dense(units, name=f"{self.last_layer_name}_{i}")
                    )
                self.dense_layers.append(tf.keras.layers.Dense(units))
        else:
            self.dense_layers = [tf.keras.layers.Dense(unit) for unit in self.units]

        if self.use_bn:
            self.bn_layers = [
                tf.keras.layers.BatchNormalization()
                for _ in range(self.num_layers - 1)
            ]

        super(DNNs, self).build(input_shape)

    def call(self, inputs, training=None):
        for i in range(self.num_layers):
            inputs = self.dense_layers[i](inputs)
            if self.use_bn and i < self.num_layers - 1:
                inputs = self.bn_layers[i](inputs, training=training)
            if i < self.num_layers - 1 or self.out_active:
                inputs = self.activation(inputs)
            if self.dropout is not None and i < self.num_layers - 1:
                inputs = self.dropout(inputs, training=training)
        return inputs


class PredictLayer(tf.keras.layers.Layer):
    """预测层。

    将模型输出转换为最终预测结果，支持二分类和多分类。

    Args:
        task: 'binary' 或 'multiclass'。
        num_classes: 输出类别数。
        as_logit: True 则输出原始 logits，False 则应用激活函数。
        use_bias: 是否使用偏置。
    """

    def __init__(
        self,
        task: str = "binary",
        num_classes: int = 1,
        as_logit: bool = False,
        use_bias: bool = False,
        activation=None,
        **kwargs,
    ):
        if task not in ("binary", "multiclass"):
            raise ValueError(f"task must be binary or multiclass, got {task}")
        self.num_classes = num_classes
        self.use_bias = use_bias
        self.task = task
        self.as_logit = as_logit
        self.activation = activation
        if not as_logit:
            if task == "binary":
                self.activation = tf.nn.sigmoid
            elif task == "multiclass":
                self.activation = tf.nn.softmax
        self.dense_layer = None
        self.bias = None
        super(PredictLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        if input_shape[-1] != self.num_classes:
            self.dense_layer = tf.keras.layers.Dense(
                self.num_classes, use_bias=self.use_bias
            )
        else:
            if self.use_bias:
                self.bias = self.add_weight(
                    shape=(1,),
                    initializer=tf.keras.initializers.Zeros(),
                    name="global_bias",
                )
                self.dense_layer = lambda x: x + self.bias

    def call(self, inputs, *args, **kwargs):
        output = inputs
        if self.dense_layer is not None:
            output = self.dense_layer(output)
        if self.activation is not None:
            output = self.activation(output)
        return output

    def get_config(self):
        config = super(PredictLayer, self).get_config()
        config.update(
            {
                "task": self.task,
                "num_classes": self.num_classes,
                "as_logit": self.as_logit,
                "use_bias": self.use_bias,
            }
        )
        return config


class SequenceMeanPoolingLayer(tf.keras.layers.Layer):
    """序列平均池化层。

    对变长序列特征的 embedding 做 mask-weighted mean pooling。
    """

    def __init__(self, keep_shape=False, supports_masking=True, **kwargs):
        super(SequenceMeanPoolingLayer, self).__init__(**kwargs)
        self.keep_shape = keep_shape
        self.supports_masking = supports_masking
        self.eps = tf.constant(1e-8, dtype=tf.float32)

    def call(self, inputs, mask=None, *args, **kwargs):
        if mask is not None:
            mask = tf.cast(mask, dtype=tf.float32)
            mask = tf.expand_dims(mask, axis=-1)
            inputs *= mask

        valid_len = (
            tf.reduce_sum(mask, axis=1, keepdims=False)
            if mask is not None
            else tf.shape(inputs)[1]
        )
        valid_len = tf.cast(valid_len, dtype=tf.float32)
        output = tf.reduce_sum(inputs, axis=1) / (valid_len + self.eps)
        if self.keep_shape:
            output = tf.expand_dims(output, axis=1)
        return output

    def get_config(self):
        config = super(SequenceMeanPoolingLayer, self).get_config()
        config.update({"supports_masking": self.supports_masking})
        return config

    def compute_mask(self, inputs, mask=None):
        return None


class BiasOnly(tf.keras.layers.Layer):
    """仅添加可学习偏置的层。"""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.bias = self.add_weight(
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
            name="bias",
        )

    def call(self, inputs):
        return inputs + self.bias
