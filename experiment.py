"""
实验运行器

封装「配置 → 数据 → 特征 → 训练 → 评估」的完整实验流水线。
"""

from typing import Dict, Any, List, Tuple, Union

from config import load_config, Config
from data import load_data
from features import prepare_features
from training import train_model
from evaluation import evaluate_model
from utils import build_metrics_table, build_model_comparison_table


def run_experiment(
    model_name: str,
    variant: str = "1K",
    verbose: bool = True,
    return_metrics: bool = False,
) -> Dict[str, Any]:
    """
    运行完整的推荐模型实验流程。

    这是一个高层封装，将加载配置、加载数据、准备特征、
    训练模型和评估模型串联为一次调用。

    Args:
        model_name: 模型配置名称，如 'wide_deep'。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。
        verbose: 是否打印评估指标表格。
        return_metrics: 是否返回评估指标字典。

    Returns:
        如果 return_metrics=True，返回评估指标字典。

    Example:
        >>> metrics = run_experiment('wide_deep', variant='27K', return_metrics=True)
    """
    # 1. 加载配置
    config = load_config(model_name)

    # 将 variant 注入配置（下游模块据此选择正确的数据路径）
    config.data["variant"] = variant
    config.features["variant"] = variant

    # 2. 加载数据
    train_data, test_data = load_data(config.data)

    # 3. 准备特征
    feature_columns, processed_data = prepare_features(
        config.features, train_data, test_data, verbose=verbose
    )

    # 4. 训练模型
    models = train_model(config.training, feature_columns, processed_data)

    # 5. 评估模型
    metrics = evaluate_model(
        models, processed_data, config.evaluation, feature_columns
    )

    if verbose:
        print(build_metrics_table(metrics))

    if return_metrics:
        return metrics
    return None


def compare_models(
    models: List[str],
    variant: str = "1K",
    verbose: bool = True,
    return_results: bool = False,
) -> Union[None, Tuple[Dict[str, Dict[str, Any]], str]]:
    """
    训练并评估多个模型，比较指标。

    Args:
        models: 模型名称列表，如 ['wide_deep', 'deepfm']。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。
        verbose: 是否打印比较表格。
        return_results: 是否返回结果字典。

    Returns:
        (results_dict, table_string) 如果 return_results=True。
    """
    # 加载所有配置
    normalized: List[Tuple[str, Config]] = [
        (name, load_config(name)) for name in models
    ]

    results: Dict[str, Dict[str, Any]] = {}

    for display_name, cfg in normalized:
        try:
            cfg.data["variant"] = variant
            cfg.features["variant"] = variant
            train_data, test_data = load_data(cfg.data)
            feature_columns, processed_data = prepare_features(
                cfg.features, train_data, test_data, verbose=False
            )
            model_tuple = train_model(
                cfg.training, feature_columns, processed_data
            )
            metrics = evaluate_model(
                model_tuple, processed_data, cfg.evaluation, feature_columns
            )
            results[str(display_name)] = metrics
        except Exception as e:
            results[str(display_name)] = {"error": str(e)}

    # 构建比较表格
    any_error = any("error" in m for m in results.values())
    if any_error:
        model_to_metrics: Dict[str, Dict[str, Any]] = {}
        for name, m in results.items():
            if "error" in m:
                model_to_metrics[name] = {"error": m["error"]}
            else:
                model_to_metrics[name] = m
        table = build_model_comparison_table(model_to_metrics)
    else:
        table = build_model_comparison_table(results)

    if verbose:
        print(table)

    if return_results:
        return results, table
    return None
