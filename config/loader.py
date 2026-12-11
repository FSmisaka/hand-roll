"""
配置加载模块

使用 dataclass 封装配置，支持按模型名称动态加载模型专属配置。
"""

import importlib
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class Config:
    """统一配置类，包含实验的所有配置部分。"""

    data: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)


def load_config(model_name: str) -> Config:
    """
    根据模型名称动态加载配置。

    配置查找顺序:
    1. config/models/<model_name>.py 中的 CONFIG 字典

    Args:
        model_name: 模型名称，如 'wide_deep'

    Returns:
        Config 对象

    Raises:
        ImportError: 如果模型配置文件不存在
    """
    module_path = f"config.models.{model_name}"

    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        available = _list_available_models()
        raise ImportError(
            f"模型 '{model_name}' 的配置文件不存在 ({module_path}.py)。"
            f"可用模型: {available}"
        ) from e

    if not hasattr(module, "CONFIG"):
        raise ValueError(f"{module_path}.py 必须定义 CONFIG 字典")

    config_dict = module.CONFIG

    return Config(
        data=config_dict.get("data", {}),
        features=config_dict.get("features", {}),
        training=config_dict.get("training", {}),
        evaluation=config_dict.get("evaluation", {}),
    )


def _list_available_models() -> list:
    """列出 config/models/ 下所有可用的模型配置。"""
    import os
    from pathlib import Path

    config_dir = Path(__file__).parent / "models"
    if not config_dir.exists():
        return []

    models = []
    for f in config_dir.glob("*.py"):
        if not f.name.startswith("_"):
            models.append(f.stem)
    return sorted(models)
