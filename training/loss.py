"""
自定义损失函数
"""

import tensorflow as tf
from tensorflow.keras import backend as K


def contrastive_loss(y_true, y_pred, temperature=0.1):
    """Batch 内对比损失 (InfoNCE)。"""
    batch_size = tf.shape(y_pred)[0]
    scaled_sim = y_pred / temperature
    pos_mask = tf.eye(batch_size)
    log_softmax = scaled_sim - tf.math.log(
        tf.reduce_sum(tf.exp(scaled_sim), axis=1, keepdims=True)
    )
    loss = -tf.reduce_sum(pos_mask * log_softmax, axis=1)
    return tf.reduce_mean(loss)


def sampledsoftmaxloss(y_true, y_pred):
    """sampled_softmax_loss 的包装（模型已计算 loss，此处仅取均值）。"""
    return K.mean(y_pred)


def sum_loss(y_true, y_pred):
    return K.sum(y_pred)


def mean_loss(y_true, y_pred):
    return K.mean(y_pred)
