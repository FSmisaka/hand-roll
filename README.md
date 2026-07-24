# Hand-Roll: 手搓推荐算法

手搓经典推荐算法模型的

## 项目结构

```
hand-roll/
├── run.py                     # CLI 入口
├── experiment.py              # 高层实验流水线
├── config/                    # 配置模块
│   ├── loader.py              # Config 数据类 + 动态加载
│   ├── settings.py            # 数据集路径配置
│   └── models/                # 每个模型一个配置文件
├── core/                      # 模型无关的基础设施
│   ├── feature_column.py      # 特征列定义
│   ├── layers.py              # 共享 Keras 层
│   └── model_utils.py         # 模型构建工具函数
├── models/                    # 模型实现（可插拔）
│   ├── __init__.py            # MODEL_REGISTRY 注册表
│   └── wide_deep.py           # Wide & Deep
├── data/                      # 数据流水线
├── features/                  # 特征工程
├── training/                  # 训练流水线
├── evaluation/                # 评估模块
└── utils/                     # 通用工具
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env 设置数据路径

# 3. 准备数据（将 KuaiRand-1K 数据放入 data/kuairand/KuaiRand-1K/）

# 4. 运行训练
python run.py --model wide_deep
```

## 添加新模型

1. 在 `config/models/` 创建模型配置
2. 在 `models/` 创建模型构建函数
3. 在 `models/__init__.py` 的 `MODEL_REGISTRY` 中注册

## 已实现模型

- [x] Wide & Deep
- [ ] DeepFM (待实现)
- [ ] DCN (待实现)
