"""
模型注册表

所有模型通过 MODEL_REGISTRY 注册。添加新模型:
1. 在此目录创建模型文件 (如 deepfm.py)
2. 在 MODEL_REGISTRY 中注册
3. 在 config/models/ 中创建对应配置文件

训练器通过 model_name 从此注册表查找模型构建函数，
实现了配置与实现的完全解耦。
"""

from typing import Dict, Callable, Any

from .wide_deep import build_wide_deep_model
from .dcn import build_dcn_model
from .deepfm import build_deepfm_model
from .xdeepfm import build_xdeepfm_model
from .autoint import build_autoint_model
from .din import build_din_model
from .dien import build_dien_model
from .sim import build_sim_model
from .sasrec import build_sasrec_model
from .caser import build_caser_model
from .gru4rec import build_gru4rec_model
from .mmoe import build_mmoe_model
from .ple import build_ple_model
from .esmm import build_esmm_model

# 模型注册表: {model_name: build_function}
MODEL_REGISTRY: Dict[str, Callable[..., Any]] = {
    "wide_deep": build_wide_deep_model,
    "dcn": build_dcn_model,
    "deepfm": build_deepfm_model,
    "xdeepfm": build_xdeepfm_model,
    "autoint": build_autoint_model,
    "din": build_din_model,
    "dien": build_dien_model,
    "sim": build_sim_model,
    "sasrec": build_sasrec_model,
    "caser": build_caser_model,
    "gru4rec": build_gru4rec_model,
    "mmoe": build_mmoe_model,
    "ple": build_ple_model,
    "esmm": build_esmm_model,
}

def get_model_builder(model_name: str):
    """
    根据模型名称获取构建函数。

    Args:
        model_name: 模型名称，需在 MODEL_REGISTRY 中注册。

    Returns:
        模型构建函数 callable(feature_columns, model_config)。

    Raises:
        KeyError: 模型未注册。
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise KeyError(
            f"未知模型: '{model_name}'。可用模型: {available}"
        )
    return MODEL_REGISTRY[model_name]


__all__ = ["MODEL_REGISTRY", "get_model_builder"]
