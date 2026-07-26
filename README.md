# Hand-Roll: 手搓推荐算法

从零手写经典与前沿推荐算法，在 KuaiRand-1K 真实推荐数据集上训练与评估。

## 项目结构

```
hand-roll/
├── run.py                          # CLI 入口
├── experiment.py                   # 高层实验流水线
├── config/                         # 配置模块
│   ├── loader.py                   # Config 数据类 + 动态加载
│   ├── settings.py                 # 数据集路径配置
│   └── models/                     # 每个模型一个配置文件
│       └── wide_deep.py
├── core/                           # 模型无关的基础设施
│   ├── feature_column.py           # 特征列定义 (FeatureColumn)
│   ├── layers.py                   # 共享 Keras 层 (DNNs, PredictLayer, ...)
│   └── model_utils.py              # 模型构建工具 (build_input_layer, embedding, ...)
├── models/                         # 模型实现（可插拔）
│   ├── __init__.py                 # MODEL_REGISTRY 注册表
│   └── wide_deep.py                # Wide & Deep
├── data/                           # 数据流水线
│   ├── loader.py                   # 统一加载入口
│   ├── data_utils.py               # I/O 工具
│   ├── preprocess/
│   │   └── kuairand/               # KuaiRand 预处理子包
│   │       ├── __init__.py          # preprocess() 入口
│   │       ├── schema.py            # 字段定义（单一真相源）
│   │       ├── raw_loader.py        # Stage 1: 原始 CSV 读取
│   │       ├── feature_engineer.py  # Stage 2: 特征词典构建 + 编码
│   │       ├── sequence_builder.py  # Stage 3: 用户行为序列构建
│   │       └── assembler.py         # Stage 4: 分片 + 导出
│   ├── raw_data/                    # 原始数据集（不纳入版本控制）
│   │   └── kuairand/
│   │       └── KuaiRand-1K/
│   └── processed_data/              # 处理后的数据（可复现，不纳入版本控制）
│       ├── feature_dict/
│       └── train_eval_sample_final/
├── features/                       # 特征工程
│   └── processor.py                # FeatureColumn 构建 + 数据预处理
├── training/                       # 训练流水线
│   ├── trainer.py                  # 模型训练 (含 gAUC 早停)
│   └── loss.py                     # 自定义损失函数
├── evaluation/                     # 评估模块
│   ├── evaluator.py                # 评估分派 (ranking / retrieval)
│   └── metrics.py                  # AUC, gAUC
└── utils/                          # 通用工具
    └── helpers.py                  # 环境变量, 表格渲染
```

## 架构与数据流

项目的核心设计理念是 **配置驱动 + 分阶段处理**：

```
run.py --model wide_deep
  │
  ▼
experiment.py
  │
  ├─ 1. load_config('wide_deep')          # 动态加载 config/models/wide_deep.py
  ├─ 2. load_data(config.data)            # 加载/预处理数据
  │     ├─ 检查 processed_data/ 是否存在
  │     └─ 若无 → 触发预处理流水线:
  │           Stage 1: raw_loader    → 读取原始 CSV
  │           Stage 2: feature_engineer → 构建词典 + 编码
  │           Stage 3: encode + sequence → 全特征编码 + 序列构建
  │           Stage 4: assembler     → 分片 + 导出 pickle
  ├─ 3. prepare_features(config.features) # 构建 FeatureColumn 列表
  ├─ 4. train_model(config.training)      # 构建模型 → 编译 → 训练
  └─ 5. evaluate_model(models, ...)       # 预测 → AUC / gAUC
```

### 预处理分阶段设计

| 阶段 | 模块 | 职责 | 关键设计决策 |
|------|------|------|-------------|
| 1 | `raw_loader.py` | 读取全部三个日志文件 | 早期日志标为 `history`，仅用于序列构建 |
| 2 | `feature_engineer.py` | 构建特征词典 | **仅从 trainval 数据构建**，杜绝数据泄露 |
| 3 | `__init__.py` | 编码 + 序列构建 | trainval 全特征编码，history 最小编码 |
| 4 | `assembler.py` | 分片 + 导出 | 时间分片（最后一天为 test），numpy dict 格式 |

### 数据视图

不同模型需要不同的数据表示。当前支持：

| 视图 | 说明 | 适用模型 |
|------|------|---------|
| **flat** (默认) | 扁平特征字典，每行一个样本 | Wide&Deep, DeepFM, DCN, MMOE |
| **sequential** (计划) | 序列特征 + target item | HSTU, TIGER, SASRec, DIN |

`config/models/xxx.py` 中的 `data.view` 字段控制使用哪种视图。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将 KuaiRand-1K 数据集放入 `data/raw_data/kuairand/KuaiRand-1K/`：

```
data/raw_data/kuairand/KuaiRand-1K/
└── data/
    ├── log_standard_4_08_to_4_21_1k.csv
    ├── log_standard_4_22_to_5_08_1k.csv
    ├── log_random_4_22_to_5_08_1k.csv
    ├── user_features_1k.csv
    ├── video_features_basic_1k.csv
    └── video_features_statistic_1k.csv
```

数据集下载: [KuaiRand 官网](https://kuairand.com) 或执行:

```bash
wget https://chongming.myds.me:61364/data/KuaiRand-1K.tar.gz --no-check-certificate
tar -zxvf KuaiRand-1K.tar.gz -C data/raw_data/kuairand/
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

默认配置即可使用（`RAW_DATA_PATH=./data`, `PROCESSED_DATA_PATH=./processed_data`）。

### 4. 运行训练

```bash
# 训练 Wide & Deep（首次运行会自动预处理数据）
python run.py --model wide_deep

# 自定义训练参数
python run.py --model wide_deep --epochs 5 --batch-size 512

# 静默模式
python run.py --model wide_deep --quiet
```

首次运行会自动预处理数据（约需数分钟），处理后的数据缓存在 `processed_data/` 中，后续运行直接加载。

## 添加新模型

以添加 **DeepFM** 为例，需要三步：

### Step 1: 创建模型配置

`config/models/deepfm.py`:

```python
CONFIG = {
    "data": {
        "dataset_name": "kuairand_data",
    },
    "features": {
        "dataset_name": "kuairand_data",
        "emb_dim": 8,
        "task_names": ["is_click"],
        "features": [
            # 用户特征
            {"name": "user_id", "group": ["deep", "linear"]},
            {"name": "user_active_degree", "group": ["deep", "linear"]},
            # ... 更多特征
            # 物品特征
            {"name": "video_id", "group": ["deep", "linear"]},
            {"name": "author_id", "group": ["deep", "linear"]},
            # ...
        ],
    },
    "training": {
        "model_name": "deepfm",        # 与 MODEL_REGISTRY 中的 key 一致
        "model_params": {
            "dnn_units": [64, 32],
            "dnn_dropout_rate": 0.1,
        },
        "optimizer": "adam",
        "loss": ["binary_crossentropy"],
        "metrics": ["binary_accuracy"],
        "batch_size": 1024,
        "epochs": 1,
        "validation_split": 0.2,
        "verbose": 0,
        "subsample_size": 300000,
    },
    "evaluation": {
        "model_type": "ranking",
        "model_config": {
            "user_id_col": "user_id",
            "item_id_col": "video_id",
        },
    },
}
```

### Step 2: 实现模型构建函数

`models/deepfm.py`:

```python
import tensorflow as tf
from core.model_utils import (
    build_input_layer,
    build_group_feature_embedding_table_dict,
    concat_group_embedding,
    add_tensor_func,
    get_linear_logits,
)
from core.layers import DNNs

def build_deepfm_model(feature_columns, model_config):
    """构建 DeepFM 模型。"""
    dnn_units = model_config.get("dnn_units", [64, 32])
    dnn_dropout_rate = model_config.get("dnn_dropout_rate", 0.1)

    input_layer_dict = build_input_layer(feature_columns)
    group_embedding_feature_dict = build_group_feature_embedding_table_dict(
        feature_columns, input_layer_dict, prefix="embedding/"
    )

    # Deep 部分: DNN
    deep_features = {}
    for group_name in group_embedding_feature_dict:
        deep_features[group_name] = concat_group_embedding(
            group_embedding_feature_dict, group_name, axis=1, flatten=True
        )

    deep_logits = []
    for group_feature in deep_features.values():
        deep_out = DNNs(units=dnn_units, activation="relu",
                        dropout_rate=dnn_dropout_rate)(group_feature)
        deep_logits.append(tf.keras.layers.Dense(1)(deep_out))

    # FM 部分: 二阶特征交叉
    # ... FM 实现 ...

    # Wide 部分: 线性
    linear_logit = get_linear_logits(input_layer_dict, feature_columns)

    # 融合输出
    logits = add_tensor_func(deep_logits + [fm_logit, linear_logit])
    output = tf.keras.layers.Dense(1, activation="sigmoid")(logits)
    output = tf.keras.layers.Flatten()(output)

    model = tf.keras.Model(inputs=list(input_layer_dict.values()), outputs=output)
    return model, None, None
```

### Step 3: 注册模型

在 `models/__init__.py` 中：

```python
from .deepfm import build_deepfm_model

MODEL_REGISTRY = {
    "wide_deep": build_wide_deep_model,
    "deepfm": build_deepfm_model,          # 新增
}
```

完成后直接运行: `python run.py --model deepfm`

### 特征配置说明

`features.features` 中每个特征的定义：

| 字段 | 类型 | 说明 |
|------|------|------|
| `name` | str | 特征名，需与数据中的列名一致 |
| `group` | list | 特征所属组，模型据此决定如何使用。常见: `["deep"]`, `["deep", "linear"]`, `["deep", "fm"]` |
| `type` | str | 特征类型: `"sparse"` (默认), `"dense"`, `"varlen_sparse"` (序列) |
| `emb_name` | str | 嵌入表名，默认与 `name` 相同。多个特征可共享嵌入表 |
| `emb_dim` | int | 嵌入维度，默认使用全局 `emb_dim` |
| `max_len` | int | 序列特征的最大长度 |
| `combiner` | str | 变长特征的聚合方式: `"mean"`, `"din"`, `"mha"`, `"dien"` |

### 训练配置说明

`training` 部分的常用字段：

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `model_name` | 必填 | 模型在 MODEL_REGISTRY 中的 key |
| `model_params` | {} | 传递给模型构建函数的参数 |
| `batch_size` | 1024 | 批次大小 |
| `epochs` | 1 | 训练轮数 |
| `optimizer` | adam | 优化器 |
| `loss` | ["binary_crossentropy"] | 损失函数列表 |
| `metrics` | ["binary_accuracy"] | 指标列表 |
| `validation_split` | 0.2 | 验证集比例 |
| `subsample_size` | None | 训练子采样大小（None=全量） |
| `early_stopping` | None | 早停配置: `{"monitor": "val_gauc", "patience": 3}` |

## 修改特征工程

### 添加/移除特征

方法一：修改模型配置（推荐，影响范围最小）

编辑 `config/models/xxx.py` 的 `features.features` 列表，添加或移除特征项。可用的特征名见 `data/preprocess/kuairand/schema.py`。

方法二：修改全局特征 Schema

编辑 `data/preprocess/kuairand/schema.py`，然后删除 `processed_data/` 重新预处理:

```bash
rm -rf processed_data/
python run.py --model wide_deep
```

### 调整特征工程策略

所有特征工程逻辑集中在 `data/preprocess/kuairand/` 中：

| 想改什么 | 改哪个文件 |
|---------|-----------|
| 分桶策略（qcut → 等距/自定义） | `assembler.py: _bin_dense_features()` |
| 缺失值填充策略 | `feature_engineer.py: encode_features()` |
| LabelEncode 的 OOV 处理 | `feature_engineer.py: _safe_label_encode()` |
| 序列构建逻辑 | `sequence_builder.py: build_click_history()` |
| 新增/修改字段定义 | `schema.py` |
| 分片策略（时间/随机/用户） | `assembler.py: assemble()` |

### 添加新数据集

1. 在 `data/preprocess/` 下仿照 `kuairand/` 创建新数据集的子包
2. 在 `config/settings.py` 的 `DATASET_CONFIG` 中添加路径配置
3. 在 `data/loader.py` 的 `load_data()` 中添加数据集分支

## KuaiRand 数据集

### 数据集概览

[KuaiRand](https://kuairand.com) 是快手 App 发布的去偏序列推荐数据集。

| 属性 | KuaiRand-1K |
|------|------------|
| 用户数 | 1,000 |
| 视频数 | ~4,370,000 |
| 交互数 | ~11,700,000 |
| 用户特征 | 30 |
| 物品特征 | 62 (基础 + 统计) |
| 反馈信号 | 12 (click, like, follow, ...) |
| 推荐场景 | 15 个 policies |
| 时间戳 | ✔️ 毫秒级 |

### 数据文件使用

| 文件 | 行数 | 在我们的流程中的用途 |
|------|------|---------------------|
| `log_standard_4_08_to_4_21` | ~5M | 用户行为历史 → 构建序列特征 |
| `log_standard_4_22_to_5_08` | ~6.6M | **训练/验证/测试** + 序列继续 |
| `log_random_4_22_to_5_08` | ~43K | 已加载（可用于去偏学习） |
| `user_features_1k` | 1,000 | 用户侧特征 |
| `video_features_basic_1k` | ~4.37M | 视频基础特征 |
| `video_features_statistic_1k` | ~4.37M | 视频统计特征（日均值） |

### 可用的反馈标签

12 个反馈信号可用于多任务学习（MMOE / PLE）：

`is_click`, `is_like`, `is_follow`, `is_comment`, `is_forward`,
`is_hate`, `long_view`, `is_profile_enter`

模型配置中修改 `task_names` 即可启用多任务:

```python
"task_names": ["is_click", "is_like", "is_follow"],
```

## 已实现 / 计划中的模型

### 判别式推荐 (CTR 预估)

- [x] **Wide & Deep** — Wide & Deep Learning for Recommender Systems
- [ ] **DeepFM** — 用 FM 替代 Wide 部分的二阶交叉
- [ ] **DCN / DCN-V2** — 引入 Cross Network 学习有界特征交叉
- [ ] **DIN** — 用户行为序列 + 注意力机制
- [ ] **DIEN** — 兴趣演化网络
- [ ] **MMOE** — 多任务学习的专家混合
- [ ] **PLE** — 渐进式分层提取（MMOE 改进）

### 生成式推荐 (Next-Item / Sequential)

- [ ] **SASRec** — 基于 Self-Attention 的序列推荐
- [ ] **HSTU** — 层次化序列转导单元
- [ ] **TIGER** — 基于 RQ-VAE 的生成式检索

## 评估指标

| 指标 | 说明 |
|------|------|
| **AUC** | 全局 ROC-AUC，衡量整体排序质量 |
| **gAUC** | Group AUC，按用户分组计算 AUC 后取均值。更能反映模型对单用户的排序能力 |

gAUC 早停: 在训练配置中设置 `"early_stopping": {"monitor": "val_gauc", "patience": 3}`

## 开发约定

- 模型构建函数签名: `build_xxx_model(feature_columns, model_config) -> (model, user_model, item_model)`
- 排序模型: `user_model=None`, `item_model=None`
- 模型输出通过 `feature_columns` 的 `group` 字段控制特征使用
- `linear` group → Wide 部分; 默认为 `deep` group
- 配置文件是唯一的参数来源，不在代码中硬编码超参
