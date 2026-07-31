"""
实验运行器

封装「配置 → 数据 → 特征 → 训练 → 评估」的完整实验流水线。
"""

import logging
from typing import Dict, Any, List, Tuple, Union

from config import load_config, Config
from data import load_data
from features import prepare_features
from training import train_model
from evaluation import evaluate_model
from utils import build_metrics_table, build_model_comparison_table, set_seed

logger = logging.getLogger(__name__)

# ── MLflow（可选依赖）──────────────────────────────────────────
try:
    import mlflow

    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore
    MLFLOW_AVAILABLE = False


def _flatten_config(config: Config, max_list_len: int = 10) -> Dict[str, Any]:
    """
    将嵌套的 Config 扁平化为 MLflow 可接受的单层字典。

    MLflow log_params 只接受 string/float/int/bool 值，
    因此列表和深层嵌套字典会被转换为字符串。

    Args:
        config: 项目 Config 对象。
        max_list_len: 列表长于此值时跳过，避免记录超长特征列表。

    Returns:
        扁平化后的参数字典。
    """
    result: Dict[str, Any] = {}

    for section_name, section_value in config.__dict__.items():
        if not isinstance(section_value, dict):
            continue
        for key, value in section_value.items():
            flat_key = f"{section_name}.{key}"
            if isinstance(value, (str, int, float, bool)):
                result[flat_key] = value
            elif isinstance(value, list):
                if len(value) <= max_list_len:
                    result[flat_key] = str(value)
                # 长列表（如特征列表）跳过，避免噪音
            elif isinstance(value, dict):
                # 嵌套字典（如 model_params, model_config）展平到下一级
                for sub_k, sub_v in value.items():
                    if isinstance(sub_v, (str, int, float, bool)):
                        result[f"{flat_key}.{sub_k}"] = sub_v
                    elif isinstance(sub_v, list) and len(sub_v) <= max_list_len:
                        result[f"{flat_key}.{sub_k}"] = str(sub_v)

    return result


def _start_mlflow_run(
    model_name: str, variant: str, config: Config, tags: Dict[str, str] | None = None
) -> None:
    """启动 MLflow run 并记录参数。"""
    if not MLFLOW_AVAILABLE:
        return
    try:
        mlflow.set_experiment(model_name)
        mlflow.start_run(run_name=f"{model_name}_{variant}")
        mlflow.log_params(_flatten_config(config))
        mlflow.set_tag("variant", variant)
        mlflow.set_tag("model", model_name)
        if tags:
            mlflow.set_tags(tags)
    except Exception as e:
        logger.warning("MLflow 启动失败: %s", e)


def _end_mlflow_run(metrics: Dict[str, Any] | None = None) -> None:
    """记录指标并结束 MLflow run。"""
    if not MLFLOW_AVAILABLE:
        return
    try:
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.end_run()
    except Exception as e:
        logger.warning("MLflow 记录失败: %s", e)


def run_experiment(
    model_name: str,
    variant: str = "1K",
    verbose: bool = True,
    return_metrics: bool = False,
    use_mlflow: bool = True,
    seed: int = 42,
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
        use_mlflow: 是否使用 MLflow 记录参数和指标（默认 True，需要安装 mlflow）。
        seed: 随机种子（默认 42），确保结果可复现。

    Returns:
        如果 return_metrics=True，返回评估指标字典。

    Example:
        >>> metrics = run_experiment('wide_deep', variant='27K', return_metrics=True)
    """
    # 0. 设置随机种子（必须在模型构建和训练之前）
    set_seed(seed)

    # 1. 加载配置
    config = load_config(model_name)

    # 将 variant 注入配置（下游模块据此选择正确的数据路径）
    config.data["variant"] = variant
    config.features["variant"] = variant

    # ── MLflow: 启动 run，记录参数 ──────────────────────────
    if use_mlflow:
        _start_mlflow_run(model_name, variant, config)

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

    # ── MLflow: 记录指标，结束 run ──────────────────────────
    if use_mlflow:
        _end_mlflow_run(metrics)

    if return_metrics:
        return metrics
    return None


def compare_models(
    models: List[str],
    variant: str = "1K",
    verbose: bool = True,
    return_results: bool = False,
    use_mlflow: bool = False,
    seed: int = 42,
) -> Union[None, Tuple[Dict[str, Dict[str, Any]], str]]:
    """
    训练并评估多个模型，比较指标。

    Args:
        models: 模型名称列表，如 ['wide_deep', 'deepfm']。
        variant: 数据集变体，``"1K"`` 或 ``"27K"``。
        verbose: 是否打印比较表格。
        return_results: 是否返回结果字典。
        use_mlflow: 是否使用 MLflow 记录每个模型的参数和指标（默认 False）。
        seed: 随机种子（默认 42），确保结果可复现。

    Returns:
        (results_dict, table_string) 如果 return_results=True。
    """
    set_seed(seed)
    # 加载所有配置
    normalized: List[Tuple[str, Config]] = [
        (name, load_config(name)) for name in models
    ]

    results: Dict[str, Dict[str, Any]] = {}

    for display_name, cfg in normalized:
        try:
            cfg.data["variant"] = variant
            cfg.features["variant"] = variant

            if use_mlflow:
                _start_mlflow_run(display_name, variant, cfg)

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

            if use_mlflow:
                _end_mlflow_run(metrics)
        except Exception as e:
            results[str(display_name)] = {"error": str(e)}
            if use_mlflow:
                try:
                    mlflow.end_run(status="FAILED")
                except Exception:
                    pass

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
