#!/usr/bin/env python3
"""run_optimizer.py — 参数寻优脚本。

用法：
  # Grid Search（默认）
  python scripts/run_optimizer.py --start 20220101 --end 20241231

  # Optuna 贝叶斯寻优（更快）
  python scripts/run_optimizer.py --start 20220101 --method optuna --n-trials 50

  # 指定优化目标
  python scripts/run_optimizer.py --start 20220101 --metric excess_return
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_optimizer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Top-Down Quant Param Optimizer")
    p.add_argument("--start", default="20220101")
    p.add_argument("--end", default=None)
    p.add_argument("--method", default="grid", choices=["grid", "optuna"])
    p.add_argument("--metric", default="sharpe", choices=["sharpe", "excess_return", "calmar"])
    p.add_argument("--n-trials", type=int, default=50, help="Optuna 试验次数")
    p.add_argument("--no-ml", action="store_true")
    p.add_argument("--universe", default="zz1000")
    p.add_argument("--out", default=None, help="结果 CSV 保存路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from data_source.loader import load_market_data
    import data_source.stock_multi_factor as smf
    from layers.market import StyleTimer
    from layers.industry import build_industry_selector
    from layers.stock import build_stock_picker
    from strategy.param_optimizer import ParamOptimizer, ParamGrid
    from config import DATA_CACHE_DIR

    logger.info("加载数据...")
    mf_df = smf.load_panel(prefer_cache=True)
    if mf_df.empty:
        raise RuntimeError("mf_df 为空，请先 sync_data.py")

    style_timer = StyleTimer(mf_df=mf_df)
    industry_selector = build_industry_selector(mf_df=mf_df)
    stock_picker = build_stock_picker(mf_df=mf_df, use_ml=not args.no_ml, universe_key=args.universe)

    end_date = args.end or "20991231"
    logger.info("加载行情数据 %s ~ %s...", args.start, end_date)
    market_data, benchmark_prices = load_market_data(start_date=args.start, end_date=end_date)

    grid = ParamGrid(
        rebalance_freqs=["W", "2W", "M"],
        top_n_stocks_list=[20, 30, 50],
        top_k_styles_list=[2, 3],
        top_k_industries_list=[4, 6, 8],
        weight_schemes=["equal"],
    )

    optimizer = ParamOptimizer(
        style_timer=style_timer,
        industry_selector=industry_selector,
        stock_picker=stock_picker,
        market_data=market_data,
        benchmark_prices=benchmark_prices,
        grid=grid,
        metric=args.metric,
    )

    if args.method == "optuna":
        result = optimizer.run_optuna(n_trials=args.n_trials)
    else:
        result = optimizer.run(verbose=True)

    print("\n" + "=" * 60)
    print(f"优化目标: {result.metric_name}")
    print(f"最优参数: {result.best_params}")
    print(f"最优得分: {result.best_score:.4f}")
    print("=" * 60)
    print("\nTop-10 结果:")
    print(result.all_results.head(10).to_string(index=False))

    out_path = args.out or str(DATA_CACHE_DIR / "optim_results.csv")
    result.all_results.to_csv(out_path, index=False)
    logger.info("结果已保存: %s", out_path)


if __name__ == "__main__":
    main()
