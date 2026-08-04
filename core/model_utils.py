"""
模型构建工具函数

提供所有模型共用的底层工具：输入层构建、embedding 表构建、
特征分组、特征拼接、线性/交叉 logits 计算等。
"""

from collections import OrderedDict

import tensorflow as tf
from keras.layers import Input, Embedding

from .layers import SequenceMeanPoolingLayer, BiasOnly


# ─── 输入层 ───────────────────────────────────────────────────────


def build_input_layer(feature_columns, prefix=""):
    """为每个特征列构建 Keras Input 层。

    Args:
        feature_columns: FeatureColumn 列表。
        prefix: 输入层名称前缀（用于区分不同模型的输入）。

    Returns:
        OrderedDict: {特征名: Input 层}
    """
    input_layer_dict = OrderedDict()
    for fc in feature_columns:
        if fc.type == "dense":
            if fc.max_len > 1:
                input_layer_dict[fc.name] = Input(
                    shape=(fc.max_len, fc.dimension),
                    name=prefix + fc.name,
                    dtype=fc.dtype,
                )
            else:
                input_layer_dict[fc.name] = Input(
                    shape=(fc.dimension,), name=prefix + fc.name, dtype=fc.dtype
                )
        else:
            input_layer_dict[fc.name] = Input(
                shape=(fc.max_len,), name=prefix + fc.name, dtype=fc.dtype
            )
    return input_layer_dict


# ─── Embedding 表 ─────────────────────────────────────────────────


def build_embedding_table_dict(feature_columns, prefix=""):
    """为所有稀疏/变长稀疏特征构建 Embedding 表。

    Args:
        feature_columns: FeatureColumn 列表。
        prefix: 嵌入表名称前缀。

    Returns:
        OrderedDict: {emb_name: Embedding 层}
    """
    embedding_table_dict = OrderedDict()
    for fc in feature_columns:
        if fc.type in ["sparse", "varlen_sparse"]:
            mask_zero = True if fc.type == "varlen_sparse" else False
            if isinstance(fc.emb_name, str) and fc.emb_name not in embedding_table_dict:
                embedding_table_dict[fc.emb_name] = Embedding(
                    input_dim=fc.vocab_size,
                    output_dim=fc.emb_dim if "linear" not in prefix else 1,
                    name=(prefix + fc.emb_name).replace("/", "_"),
                    embeddings_initializer=fc.initializer,
                    embeddings_regularizer=tf.keras.regularizers.l2(fc.l2_reg),
                    trainable=fc.trainable,
                    mask_zero=mask_zero,
                )
            elif isinstance(fc.emb_name, list):
                for emb_name in fc.emb_name:
                    if emb_name not in embedding_table_dict:
                        embedding_table_dict[emb_name] = Embedding(
                            input_dim=fc.vocab_size,
                            output_dim=fc.emb_dim if "linear" not in prefix else 1,
                            name=(prefix + emb_name).replace("/", "_"),
                            embeddings_initializer=fc.initializer,
                            embeddings_regularizer=tf.keras.regularizers.l2(fc.l2_reg),
                            trainable=fc.trainable,
                            mask_zero=mask_zero,
                        )
    return embedding_table_dict


# ─── 特征分组 ─────────────────────────────────────────────────────


def parse_group_feature_columns(feature_columns):
    """按 group 标签分类特征列。

    Args:
        feature_columns: FeatureColumn 列表。

    Returns:
        dict: {group_name: [FeatureColumn, ...]}
    """
    group_feature_columns = {}
    for fc in feature_columns:
        for group in fc.group:
            if group == "linear":
                continue
            if group not in group_feature_columns:
                group_feature_columns[group] = []
            group_feature_columns[group].append(fc)
    return group_feature_columns


def build_group_feature_embedding_table_dict(
    feature_columns, input_layer_dict, prefix="", return_embedding_table=False
):
    """按特征组构建 embedding 并完成 lookup。

    这是连接「特征定义」和「实际张量」的核心函数：
    1. 解析特征列 → 按 group 分组
    2. 构建 Embedding 表
    3. 对每个特征做 embedding lookup
    4. 对变长特征做 mean pooling

    Args:
        feature_columns: FeatureColumn 列表。
        input_layer_dict: build_input_layer 的输出。
        prefix: 嵌入表名称前缀。
        return_embedding_table: 是否同时返回 embedding 表字典。

    Returns:
        dict: {group_name: [embedding_tensor, ...]} 或
              (group_dict, embedding_table_dict)
    """
    group_feature_columns = parse_group_feature_columns(feature_columns)
    embedding_table_dict = build_embedding_table_dict(feature_columns, prefix=prefix)
    group_embedding_feature_dict = OrderedDict()

    for group_name, group_fc_list in group_feature_columns.items():
        for fc in group_fc_list:
            if fc.emb_name is None:
                continue

            if isinstance(fc.emb_name, str):
                embedding_table = embedding_table_dict[fc.emb_name]
            elif isinstance(fc.emb_name, list):
                embedding_table = embedding_table_dict[
                    group_name + "_" + fc.name
                ]
            else:
                continue

            if fc.type == "sparse":
                if group_name not in group_embedding_feature_dict:
                    group_embedding_feature_dict[group_name] = []
                group_embedding_feature_dict[group_name].append(
                    embedding_table(input_layer_dict[fc.name])
                )

            elif fc.type == "varlen_sparse":
                embed_list = embedding_table(input_layer_dict[fc.name])

                if fc.combiner is None:
                    if group_name not in group_embedding_feature_dict:
                        group_embedding_feature_dict[group_name] = {}
                    group_embedding_feature_dict[group_name][fc.name] = embed_list
                    continue

                if ("mean" in fc.combiner) and ("_sequence" not in group_name):
                    if group_name not in group_embedding_feature_dict:
                        group_embedding_feature_dict[group_name] = []
                    pooling_emb = SequenceMeanPoolingLayer(keep_shape=True)(embed_list)
                    group_embedding_feature_dict[group_name].append(pooling_emb)

    if return_embedding_table:
        return group_embedding_feature_dict, embedding_table_dict
    return group_embedding_feature_dict


# ─── 特征拼接 ─────────────────────────────────────────────────────


def concat_group_embedding(
    group_embedding_feature_dict, group_name, axis=-1, flatten=True
):
    """拼接一个组内的所有 embedding 张量。

    Args:
        group_embedding_feature_dict: build_group_feature_embedding_table_dict 的输出。
        group_name: 要拼接的组名。
        axis: 拼接轴。
        flatten: 是否在拼接后压平。

    Returns:
        tf.Tensor: 拼接后的张量。
    """
    group_embedding = group_embedding_feature_dict[group_name]
    if isinstance(group_embedding, dict):
        group_embedding_list = list(group_embedding.values())
    else:
        group_embedding_list = group_embedding
    if len(group_embedding_list) == 1:
        if flatten:
            return tf.keras.layers.Flatten()(group_embedding_list[0])
        return group_embedding_list[0]
    else:
        if flatten:
            # 各特征 emb_dim 可能不同，先各自 Flatten 再沿最后一维拼接
            flattened_list = [tf.keras.layers.Flatten()(emb) for emb in group_embedding_list]
            return tf.keras.layers.Concatenate(axis=-1)(flattened_list)
        concatenated = tf.keras.layers.Concatenate(axis=axis)(group_embedding_list)
        return concatenated


def concat_func(x_list, axis=-1, flatten=False):
    """通用张量拼接辅助函数。"""
    if len(x_list) == 1:
        return x_list[0] if not flatten else tf.keras.layers.Flatten()(x_list[0])
    else:
        concat_output = tf.keras.layers.Concatenate(axis=axis)(x_list)
        if flatten:
            concat_output = tf.keras.layers.Flatten()(concat_output)
    return concat_output


# ─── 张量运算 ─────────────────────────────────────────────────────


def add_tensor_func(tensor_list, name=None):
    """安全地将多个张量相加（使用 Keras Add 层以保持计算图）。"""
    if len(tensor_list) == 1:
        return (
            tensor_list[0]
            if name is None
            else tf.keras.layers.Identity(name=name)(tensor_list[0])
        )
    else:
        return tf.keras.layers.Add(name=name)(tensor_list)


# ─── Wide 部分: 线性 logits ──────────────────────────────────────


def get_linear_logits(
    input_layer_dict, feature_columns, use_bias=False, name="linear_logits"
):
    """计算 Wide 部分的线性 logits。

    对所有标记为 'linear' 组的特征，用 1 维 embedding 做 look-up，
    然后求和得到标量 logit。

    Args:
        input_layer_dict: build_input_layer 的输出。
        feature_columns: FeatureColumn 列表。
        use_bias: 是否加全局偏置。
        name: 输出层名称。

    Returns:
        tf.Tensor: shape (batch_size, 1)
    """
    linear_fc = [
        fc
        for fc in feature_columns
        if "linear" in fc.group and fc.type in ["sparse", "varlen_sparse"]
    ]
    linear_emb_table_dict = build_embedding_table_dict(linear_fc, prefix="linear/")
    linear_emb_list = []

    for fc in linear_fc:
        if fc.type == "sparse":
            linear_emb_list.append(
                linear_emb_table_dict[fc.emb_name](input_layer_dict[fc.name])
            )
        elif fc.type == "varlen_sparse":
            embed_list = linear_emb_table_dict[fc.emb_name](
                input_layer_dict[fc.name]
            )
            if fc.combiner == "mean":
                pooling_emb = SequenceMeanPoolingLayer()(embed_list)
            linear_emb_list.append(pooling_emb)

    linear_dense_fc = [
        fc for fc in feature_columns if "linear" in fc.group and fc.type == "dense"
    ]
    if len(linear_dense_fc) > 0:
        linear_dense_list = [input_layer_dict[fc.name] for fc in linear_dense_fc]
        linear_dense_feat = tf.keras.layers.Concatenate(axis=1)(linear_dense_list)
        linear_dense_feat = tf.keras.layers.Dense(
            linear_dense_feat.get_shape().as_list()[-1],
            activation=None,
            name="linear_dense",
        )(linear_dense_feat)
        linear_emb_list.append(linear_dense_feat)

    if len(linear_emb_list) == 0:
        linear_logits = tf.keras.layers.Lambda(
            lambda x: tf.zeros([tf.shape(x)[0], 1]),
            name="linear_zeros",
        )(list(input_layer_dict.values())[0])
    else:
        linear_emb_feat = tf.keras.layers.Concatenate(axis=1)(linear_emb_list)
        linear_logits = tf.keras.layers.Lambda(
            lambda x: tf.reduce_sum(x, axis=1, keepdims=True), name="linear_reduce_sum"
        )(linear_emb_feat)

    if use_bias:
        linear_logits = BiasOnly(1)(linear_logits)
    linear_logits = tf.keras.layers.Identity(name=name)(linear_logits)
    return linear_logits


# ─── Wide 部分: 交叉 logits ──────────────────────────────────────


def get_cross_logits(
    input_layer_dict, feature_columns, use_bias=False, name="cross_logits"
):
    """计算二阶特征交叉 logits。

    对所有标记为 'cross' 组的稀疏特征，两两组合成笛卡尔积索引，
    用独立的标量 Embedding 学习每个交叉对的权重。

    Args:
        input_layer_dict: build_input_layer 的输出。
        feature_columns: FeatureColumn 列表。
        use_bias: 是否加全局偏置。
        name: 输出层名称。

    Returns:
        tf.Tensor: shape (batch_size, 1)
    """
    cross_fc = [
        fc for fc in feature_columns if "cross" in fc.group and fc.type == "sparse"
    ]

    if len(cross_fc) < 2:
        return tf.keras.layers.Lambda(
            lambda x: tf.zeros([tf.shape(x)[0], 1]),
            name=name,
        )(list(input_layer_dict.values())[0])

    cross_weights = []
    for i in range(len(cross_fc)):
        for j in range(i + 1, len(cross_fc)):
            fc_i, fc_j = cross_fc[i], cross_fc[j]
            feat_i = input_layer_dict[fc_i.name]
            feat_j = input_layer_dict[fc_j.name]
            cross_vocab_size = fc_i.vocab_size * fc_j.vocab_size

            cross_emb = Embedding(
                input_dim=cross_vocab_size,
                output_dim=1,
                name=f"cross_{fc_i.name}_{fc_j.name}",
                embeddings_initializer="zeros",
                embeddings_regularizer=tf.keras.regularizers.l2(
                    max(fc_i.l2_reg, fc_j.l2_reg)
                ),
                trainable=True,
            )

            combined_index = feat_i * fc_j.vocab_size + feat_j
            cross_weight = cross_emb(combined_index)
            cross_weight = tf.keras.layers.Lambda(
                lambda x: tf.squeeze(x, axis=-1)
            )(cross_weight)
            cross_weights.append(cross_weight)

    if len(cross_weights) == 0:
        return tf.keras.layers.Lambda(
            lambda x: tf.zeros([tf.shape(x)[0], 1]),
            name=name,
        )(list(input_layer_dict.values())[0])

    if len(cross_weights) == 1:
        cross_logits = cross_weights[0]
    else:
        cross_logits = tf.keras.layers.Add()(cross_weights)

    if use_bias:
        cross_logits = BiasOnly(1)(cross_logits)
    cross_logits = tf.keras.layers.Identity(name=name)(cross_logits)
    return cross_logits
