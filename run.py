#!/usr/bin/env python
"""
CLI 入口 - 手搓推荐算法训练框架

用法:
    python run.py --model wide_deep          # 训练 Wide & Deep
    python run.py --model wide_deep --epochs 5  # 覆盖训练轮数
    python run.py --compare wide_deep deepfm  # 比较多个模型 (需先实现)
"""

import argparse

from experiment import run_experiment, compare_models


def main():
    parser = argparse.ArgumentParser(
        description="手搓推荐算法 - 离线训练框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
        示例:
        python run.py --model wide_deep
        python run.py --compare wide_deep
        """,
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default="wide_deep",
        help="模型名称 (默认: wide_deep)",
    )
    parser.add_argument(
        "--compare", "-c",
        nargs="+",
        type=str,
        help="比较多个模型，如: --compare wide_deep deepfm",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="静默模式（不打印指标表格）",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="1K",
        choices=["1K", "27K"],
        help="数据集变体: 1K (默认，1,000 用户) 或 27K (27,000 用户)",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="禁用 MLflow 实验追踪",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，用于确保结果可复现（默认: 42）",
    )

    args = parser.parse_args()

    if args.compare:
        print(f"比较模型: {', '.join(args.compare)} (variant={args.variant})")
        compare_models(
            args.compare,
            variant=args.variant,
            verbose=not args.quiet,
            return_results=False,
            use_mlflow=not args.no_mlflow,
            seed=args.seed,
        )
    else:
        print(f"运行模型: {args.model} (variant={args.variant})")
        metrics = run_experiment(
            args.model,
            variant=args.variant,
            verbose=not args.quiet,
            return_metrics=True,
            use_mlflow=not args.no_mlflow,
            seed=args.seed,
        )
        if metrics:
            print(f"\n训练完成！指标: {list(metrics.keys())}")


if __name__ == "__main__":
    main()
