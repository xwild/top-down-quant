#!/usr/bin/env python3
"""run_backtest.py — 自上而下策略回测入口。

用法：
  python scripts/run_backtest.py --start 20220101 --end 20241231
  python scripts/run_backtest.py --start 20220101 --freq M --top-n 30
  python scripts/run_backtest.py --start 20220101 --dry-run
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    L1_TOP_K_STYLES,
    L2_TOP_K_INDUSTRIES,
    L3_TOP_N_STOCKS,
    DEFAULT_INITIAL_CAPITAL,
)
from data_source.loader import load_market_data
import data_source.stock_multi_factor as smf
from layers.market import StyleTimer
from layers.industry import build_industry_selector
from layers.stock import build_stock_picker
from strategy.top_down_strategy import TopDownStrategy
from strategies.base import BacktestConfig
from engine.backtest import BacktestEngine
from report.html_report import generate_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_backtest")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Top-Down Quant Backtest")
    p.add_argument("--start", default="20220101", help="回测开始日期 YYYYMMDD")
    p.add_argument("--end", default=None, help="回测结束日期 YYYYMMDD（默认今日）")
    p.add_argument("--freq", default="M", choices=["D", "W", "2W", "M"], help="调仓频率")
    p.add_argument("--top-k-styles", type=int, default=L1_TOP_K_STYLES, help="L1 强势风格数")
    p.add_argument("--top-k-industries", type=int, default=L2_TOP_K_INDUSTRIES, help="L2 精选行业数")
    p.add_argument("--top-n", type=int, default=L3_TOP_N_STOCKS, help="L3 持仓数量")
    p.add_argument("--weight", default="equal", choices=["equal", "score"], help="持仓权重方案")
    p.add_argument("--universe", default="zz1000", help="ML 模型 universe key")
    p.add_argument("--no-ml", action="store_true", help="禁用 ML 模型评分（纯因子排序）")
    p.add_argument("--dry-run", action="store_true", help="仅输出当前三层决策，不运行回测")
    p.add_argument("--capital", type=float, default=DEFAULT_INITIAL_CAPITAL, help="初始资金（元）")
    p.add_argument("--out", default=None, help="HTML 报告输出路径（默认 data/cache/report.html）")
    return p.parse_args()


def build_strategy(args: argparse.Namespace) -> TopDownStrategy:
    logger.info("== 加载数据 ==")
    mf_df = smf.load_panel(prefer_cache=True)
    if mf_df.empty:
        raise RuntimeError("stock_multi_factor 面板为空，请先运行: python scripts/sync_data.py")
    logger.info("mf_df: %d 行", len(mf_df))

    logger.info("== L1: 初始化风格择时器 ==")
    style_timer = StyleTimer(mf_df=mf_df)

    logger.info("== L2: 初始化行业选择器 ==")
    industry_selector = build_industry_selector(mf_df=mf_df)

    logger.info("== L3: 初始化个股选择器 ==")
    stock_picker = build_stock_picker(
        mf_df=mf_df,
        use_ml=not args.no_ml,
        universe_key=args.universe,
    )

    config = BacktestConfig(
        initial_capital=args.capital,
        rebalance_freq=args.freq,
        top_n=args.top_n,
    )

    strategy = TopDownStrategy(
        config=config,
        style_timer=style_timer,
        industry_selector=industry_selector,
        stock_picker=stock_picker,
        top_k_styles=args.top_k_styles,
        top_k_industries=args.top_k_industries,
        top_n_stocks=args.top_n,
        weight_scheme=args.weight,
    )
    logger.info("策略已构建: %s", strategy.name)
    return strategy


def dry_run(strategy: TopDownStrategy) -> None:
    """输出当期三层决策，不执行回测。"""
    import pandas as pd
    from datetime import date

    today = int(date.today().strftime("%Y%m%d"))
    date_ts = pd.Timestamp(str(today))

    logger.info("=== DRY RUN: %d ===", today)

    styles = strategy.style_timer.get_active_styles(today, top_k=strategy.top_k_styles)
    print(f"\n[L1] 当前强势风格: {styles}")

    industries = strategy.industry_selector.select_industries(
        today, styles, top_k=strategy.top_k_industries
    )
    print(f"[L2] 精选行业: {industries}")

    weights = strategy.stock_picker.select_stocks(
        today, industries, styles,
        total_n=strategy.top_n_stocks,
        weight_scheme=strategy.weight_scheme,
    )
    print(f"[L3] 持仓股票 ({len(weights)} 只):")
    for code, w in sorted(weights.items(), key=lambda x: -x[1])[:20]:
        print(f"  {code}: {w:.2%}")
    if len(weights) > 20:
        print(f"  ... 共 {len(weights)} 只")


def main() -> None:
    args = parse_args()
    strategy = build_strategy(args)

    if args.dry_run:
        dry_run(strategy)
        return

    logger.info("== 加载行情数据 ==")
    end_date = args.end or "20991231"
    market_data, benchmark_prices = load_market_data(
        start_date=args.start,
        end_date=end_date,
    )

    logger.info("== 运行回测 ==")
    engine = BacktestEngine(config=strategy.config)
    result = engine.run(strategy, market_data, benchmark_prices=benchmark_prices)

    logger.info("== 回测完成 ==")
    _print_summary(result)

    out_path = args.out or str(ROOT / "data" / "cache" / "report.html")
    logger.info("生成报告: %s", out_path)
    generate_report(
        result=result,
        decision_log=strategy.decision_log,
        out_path=out_path,
    )
    print(f"\n报告已生成: {out_path}")


def _print_summary(result) -> None:
    from engine.metrics import calc_metrics

    nav = result.nav
    report = calc_metrics(nav)

    print("\n" + "=" * 50)
    print(f"策略:   年化收益={report.annual_return:.2%}  "
          f"Sharpe={report.sharpe_ratio:.2f}  "
          f"MaxDD={report.max_drawdown:.2%}")
    print(f"基准:   年化收益={report.benchmark_annual_return:.2%}")
    excess = report.annual_return - report.benchmark_annual_return
    print(f"超额收益: {excess:.2%}  IR={report.information_ratio:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
