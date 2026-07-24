"""
模型配置注册 - 导入所有模型配置使其可被发现。
"""

# 导入所有模型配置模块，使 load_config 能动态发现它们
from . import wide_deep  # noqa: F401
