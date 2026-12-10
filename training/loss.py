"""
自定义损失函数
"""

import torch
from torch.nn import functional as F


def contrastive_loss(y_true, y_pred, temperature=0.1):
    """Batch 内对比损失 (InfoNCE)。"""
    targets = torch.arange(y_pred.shape[0], device=y_pred.device)
    return F.cross_entropy(y_pred / temperature, targets)


def sampledsoftmaxloss(y_true, y_pred):
    """sampled_softmax_loss 的包装（模型已计算 loss，此处仅取均值）。"""
    return y_pred.mean()


def sum_loss(y_true, y_pred):
    return y_pred.sum()


def mean_loss(y_true, y_pred):
    return y_pred.mean()
