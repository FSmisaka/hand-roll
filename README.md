# Hand-Roll: 手搓推荐算法

手搓推荐算法，在 KuaiRand 数据集上训练与评估。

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
│   │   ├── KuaiRand-1K/             # 1K 变体（默认）
│   │   └── KuaiRand-27K/            # 27K 变体（完整数据集）
│   └── processed_data/              # 处理后的数据（与原数据同名目录，不纳入版本控制）
│       ├── KuaiRand-1K/             # --variant 1K 的缓存
│       │   ├── feature_dict/
│       │   └── train_eval_sample_final/
│       └── KuaiRand-27K/            # --variant 27K 的缓存
│           ├── feature_dict/
│           └── train_eval_sample_final/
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

### 0. cc

claude --resume 494a8108-5954-40ee-8d37-3930d2c51d70

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

#### Apple Silicon (M 系列芯片) 用户

PyPI 上较新版本的 TensorFlow（2.19+）macOS wheel 可能不含 Metal GPU 支持，导致训练掉到 CPU 上，速度慢 50-100 倍。推荐使用 Python 3.11 + `tensorflow-macos` + `tensorflow-metal`：

```bash
conda create -n hand-gpu python=3.11 -y
conda activate hand-gpu
pip install tensorflow-macos==2.16.2 tensorflow-metal==1.2.0
pip install -r requirements.txt
pip install mlflow
```

> 此方案已验证 Apple M4 Pro Metal GPU 正常工作。Python 3.13 用户暂时无法使用 Metal GPU（PyPI 上 TF 2.20/2.21 均为 CPU-only 构建）。

### 2. 准备数据

项目支持 **KuaiRand-1K**（默认，轻量级）和 **KuaiRand-27K**（完整数据集）两个变体。

#### KuaiRand-1K

将数据集放入 `data/raw_data/KuaiRand-1K/`：

```
data/raw_data/KuaiRand-1K/
└── data/
    ├── log_standard_4_08_to_4_21_1k.csv
    ├── log_standard_4_22_to_5_08_1k.csv
    ├── log_random_4_22_to_5_08_1k.csv
    ├── user_features_1k.csv
    ├── video_features_basic_1k.csv
    └── video_features_statistic_1k.csv
```

下载: [KuaiRand 官网](https://kuairand.com) 或执行:

```bash
wget https://chongming.myds.me:61364/data/KuaiRand-1K.tar.gz --no-check-certificate
tar -zxvf KuaiRand-1K.tar.gz -C data/raw_data/
```

#### KuaiRand-27K

27K 的日志文件和视频统计特征被拆分为多个 part 文件（自动拼接）：

```
data/raw_data/KuaiRand-27K/
└── data/
    ├── log_standard_4_08_to_4_21_27k_part1.csv
    ├── log_standard_4_08_to_4_21_27k_part2.csv
    ├── log_standard_4_22_to_5_08_27k_part1.csv
    ├── log_standard_4_22_to_5_08_27k_part2.csv
    ├── log_random_4_22_to_5_08_27k.csv
    ├── user_features_27k.csv
    ├── video_features_basic_27k.csv
    ├── video_features_statistic_27k_part1.csv
    ├── video_features_statistic_27k_part2.csv
    └── video_features_statistic_27k_part3.csv
```

下载:

```bash
wget https://chongming.myds.me:61364/data/KuaiRand-27K.tar.gz --no-check-certificate
tar -zxvf KuaiRand-27K.tar.gz -C data/raw_data/
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

默认配置即可使用。`.env` 中的 `KUAIRAND_VARIANT` 仅设置**默认值**，每次运行都可通过 CLI 覆盖。

### 4. 运行训练

```bash
# 使用默认变体（1K）训练 Wide & Deep
python run.py --model wide_deep

# 使用 27K 完整数据集训练（一键切换，无需清理缓存）
python run.py --model wide_deep --variant 27K

# 自定义训练参数
python run.py --model wide_deep --variant 1K --epochs 5 --batch-size 512

# 静默模式
python run.py --model wide_deep --quiet
```

首次使用某个变体时会自动预处理数据（1K 约数分钟，27K 约 30-60 分钟），处理后的数据缓存在 `data/processed_data/KuaiRand-{variant}/` 中。**不同变体的缓存彼此独立，后续运行直接加载。**

```bash
# 快速验证：先用 1K 调试，再切 27K 正式训练
python run.py --model wide_deep --variant 1K   # 预处理 1K → 训练
python run.py --model wide_deep --variant 27K  # 预处理 27K → 训练（1K 缓存不受影响）
python run.py --model wide_deep --variant 1K   # 直接加载 1K 缓存，秒级启动
```

## 实验追踪 (MLflow)

项目内置了 [MLflow](https://mlflow.org) 集成，每次运行 `python run.py` 时会**自动记录**所有配置参数和评估指标，无需额外代码。

### 安装

```bash
pip install mlflow
```

MLflow 是**可选依赖**——不安装时项目正常运行，只是不记录实验数据。

### 默认行为

运行训练后，MLflow 会在项目根目录下创建 `mlruns/` 目录，存储所有实验记录：

```bash
python run.py --model wide_deep --variant 1K
# 训练完成后，参数和指标自动记录到 mlruns/
```

### 查看实验结果

启动 MLflow UI 在浏览器中查看、对比实验：

```bash
mlflow ui --disable-security-middleware
```

> MLflow 3.x 默认启用了安全中间件，会拦截浏览器请求。本地开发环境下使用
> `--disable-security-middleware` 关闭即可正常访问 `http://127.0.0.1:5000`。

在 UI 中可以：
- 按指标排序（如按 `gauc` 降序找最佳模型）
- 对比不同运行的参数差异（如 `training.batch_size` 1024 vs 2048）
- 筛选实验（按 `model` / `variant` tag）

### 禁用 MLflow

```bash
python run.py --model wide_deep --no-mlflow
```

### 记录内容

| 类别 | 记录项 | 说明 |
|------|--------|------|
| **Parameters** | `data.*`, `features.*`, `training.*`, `evaluation.*` | 来自 `config/models/xxx.py` 的 CONFIG 扁平化展开 |
| **Metrics** | `auc`, `gauc`, `val_user` 等 | 来自 `evaluation/` 的评估指标 |
| **Tags** | `model`, `variant` | 便于筛选 |

> **注意：** 超长列表（如 `features.features` 的特征定义列表）不会被记录，避免参数面板过于冗长。关键训练超参（batch_size, epochs, optimizer, dnn_units 等）会被完整记录。

详细的 MLflow 配置选项见 [官方文档](https://mlflow.org/docs/latest/tracking.html)。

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

编辑 `data/preprocess/kuairand/schema.py`，然后删除对应变体的缓存重新预处理:

```bash
rm -rf data/processed_data/KuaiRand-1K/        # 或 data/processed_data/KuaiRand-27K/
python run.py --model wide_deep --variant 1K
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

约定：原始数据直接放在 `data/raw_data/` 下，处理后数据放在 `data/processed_data/` 下的同名目录中，预处理代码放在 `data/preprocess/` 下。

1. 将原始数据集目录直接放入 `data/raw_data/`（例如 `data/raw_data/NewDataset/`）
2. 在 `data/preprocess/` 下仿照 `kuairand/` 创建新数据集的预处理子包
3. 在 `config/settings.py` 的 `build_dataset_config()` 中添加处理后数据的路径配置（使用与原始数据相同的目录名）
4. 在 `data/loader.py` 的 `load_data()` 中添加数据集分支

## KuaiRand 数据集

### 数据集概览

[KuaiRand](https://kuairand.com) 是快手 App 发布的去偏序列推荐数据集。
官方提供三个版本，本项目支持其中两个：

| 属性 | KuaiRand-1K | KuaiRand-27K |
|------|------------|-------------|
| 用户数 | 1,000 | 27,285 |
| 视频数 | ~4,370,000 | ~32,040,000 |
| 交互数 | ~11,700,000 | ~322,280,000 |
| 用户特征 | 30 | 30 |
| 物品特征 | 62 (基础 + 统计) | 62 (基础 + 统计) |
| 反馈信号 | 12 (click, like, follow, ...) | 12 |
| 推荐场景 | 15 个 policies | 15 个 policies |
| 时间戳 | ✔️ 毫秒级 | ✔️ 毫秒级 |
| 压缩大小 | ~1GB | ~9.2GB |
| 解压大小 | ~4.3GB | ~46GB |

- **KuaiRand-1K** — 从 27K 中抽样 1,000 用户，适合快速实验和开发调试
- **KuaiRand-27K** — 完整数据集，适合正式训练和论文复现

### 数据文件使用

| 文件 | 1K 行数 | 27K 行数 | 在我们的流程中的用途 |
|------|--------|---------|---------------------|
| 早期标准日志 | ~5M | ~80M (2 parts) | 用户行为历史 → 构建序列特征 |
| 后期标准日志 | ~6.6M | ~106M (2 parts) | **训练/验证/测试** + 序列继续 |
| 随机曝光日志 | ~43K | ~510K | 已加载（可用于去偏学习） |
| 用户特征 | 1,000 | 27,285 | 用户侧特征 |
| 视频基础特征 | ~4.37M | ~32M | 视频基础特征 |
| 视频统计特征 | ~4.37M | ~32M (3 parts) | 视频统计特征（日均值） |

### 可用的反馈标签

12 个反馈信号可用于多任务学习（MMOE / PLE）：

`is_click`, `is_like`, `is_follow`, `is_comment`, `is_forward`,
`is_hate`, `long_view`, `is_profile_enter`

模型配置中修改 `task_names` 即可启用多任务:

```python
"task_names": ["is_click", "is_like", "is_follow"],
```

### 切换数据集变体

通过 **CLI 参数** `--variant` 在运行时自由选择数据集，无需修改配置文件或手动清理缓存。

```bash
# 1K 快速实验（默认）
python run.py --model wide_deep --variant 1K

# 27K 完整训练
python run.py --model wide_deep --variant 27K
```

也可以在 `.env` 中设置默认变体（CLI 参数会覆盖它）：

```bash
# .env
KUAIRAND_VARIANT=1K   # 默认值，--variant 可覆盖
```

**缓存机制：** 不同变体的预处理数据存放在独立子目录，可共存：

```
data/processed_data/
├── KuaiRand-1K/                  ← --variant 1K 的缓存
│   ├── feature_dict/
│   │   ├── kuairand_vocabulary.pkl
│   │   └── kuairand_feature_dict.pkl
│   └── train_eval_sample_final/
│       └── kuairand_train_eval.pkl
└── KuaiRand-27K/                 ← --variant 27K 的缓存
    ├── feature_dict/
    │   ├── kuairand_vocabulary.pkl
    │   └── kuairand_feature_dict.pkl
    └── train_eval_sample_final/
        └── kuairand_train_eval.pkl
```

### 数据集配置原理

项目通过 **分层配置 + CLI 注入** 实现灵活的数据集切换：

```
python run.py --variant 27K      ← CLI 参数（最高优先级）
  │
experiment.py                    ← 注入 variant 到 config.data / config.features
  │
config/settings.py               ← build_dataset_config(variant) → variant-scoped 输出路径
  │
data/loader.py                   ← 根据 variant 定位输入目录 + 检查/触发预处理
  │
data/preprocess/kuairand/
  ├── schema.py                  ← get_log_files(variant) / get_feature_files(variant)
  ├── raw_loader.py              ← _read_multi_part() 自动拼接多 part 文件
  ├── feature_engineer.py        ← 变体无关
  ├── sequence_builder.py        ← 变体无关
  └── assembler.py               ← 变体无关
```

| 模块 | 变体相关？ | 说明 |
|------|----------|------|
| `run.py` | ✅ CLI 入口 | `--variant {1K,27K}` 参数 |
| `experiment.py` | ✅ 注入层 | 将 variant 注入 config dict，流向所有下游 |
| `settings.py` | ✅ 路径构建 | `build_dataset_config(variant)` 返回 variant-scoped 路径 |
| `schema.py` | ✅ 文件名清单 | `get_log_files(variant)` 返回不同文件名列表 |
| `raw_loader.py` | ✅ 文件读取 | `_read_multi_part()` 自动拼接多 part 文件 |
| `loader.py` | ✅ 路由 | 根据 variant 选择原始数据目录 + 输出目录 |
| `feature_engineer.py` | ❌ | 特征词典构建和编码对两个变体完全相同 |
| `sequence_builder.py` | ❌ | 序列构建逻辑完全相同 |
| `assembler.py` | ❌ | 分片/分桶/导出逻辑完全相同 |

## 已实现 / 计划中的模型

### 判别式推荐 (CTR 预估)

#### 特征交叉

- [x] **Wide & Deep** — Wide & Deep Learning for Recommender Systems
- [x] **DeepFM** — 用 FM 替代 Wide 部分的二阶交叉
- [x] **DCN / DCN-V2** — 引入 Cross Network 学习有界特征交叉
- [ ] **xDeepFM** —  
- [ ] **AutoInt** - 

#### 序列建模

- [ ] **GRU4Rec** - 
- [ ] **SASRec** - 
- [ ] **DIN** — 用户行为序列 + 注意力机制
- [ ] **DSIN** - 
- [ ] **DIEN** — 兴趣演化网络
- [ ] **SIM** - 

#### 多目标优化

- [ ] **MMOE** — 多任务学习的专家混合
- [ ] **ESMM** - 
- [ ] **PLE** — 渐进式分层提取（MMOE 改进）
- [ ] **PEPNet** -

#### 统一建模

- [ ] **RankMixer** -
- [ ] **UniMixer** - 
- [ ] **HyFormer** -
- [ ] **UniRank** - 
- [ ] **OneTrans** - 

### 生成式推荐 (Next-Item / Sequential)

#### 端到端探索

- [ ] **TIGER** — 基于 RQ-VAE 的生成式检索
- [ ] **OneRec** -
- [ ] **OneSearch** - 
- [ ] **OneSug** - 

#### Scaling law

- [ ] **HSTU** — 层次化序列转导单元
- [ ] **GenRank** - 
- [ ] **MTGR** - 
- [ ] **RankMixer** - 
- [ ] **OneTrans** -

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
