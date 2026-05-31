"""参数寻优 — ParamOptimizer

通过 Grid Search（或可选 Optuna 贝叶斯寻优）搜索最优参数组合：
  - 调仓频率：W / 2W / M
  - 持仓数量：20 / 30 / 50
  - L1 强势风格数：2 / 3
  - L2 精选行业数：4 / 6 / 8
  - L3 持仓权重方案：equal / score

优化目标：年化 Sharpe 比率（默认）或年化超额收益。
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ParamGrid:
    """Grid Search 参数空间定义。"""
    rebalance_freqs: list[str] = field(default_factory=lambda: ["W", "2W", "M"])
    top_n_stocks_list: list[int] = field(default_factory=lambda: [20, 30, 50])
    top_k_styles_list: list[int] = field(default_factory=lambda: [2, 3])
    top_k_industries_list: list[int] = field(default_factory=lambda: [4, 6, 8])
    weight_schemes: list[str] = field(default_factory=lambda: ["equal"])

    def all_combinations(self) -> list[dict[str, Any]]:
        keys = [
            "rebalance_freq",
            "top_n_stocks",
            "top_k_styles",
            "top_k_industries",
            "weight_scheme",
        ]
        values = [
            self.rebalance_freqs,
            self.top_n_stocks_list,
            self.top_k_styles_list,
            self.top_k_industries_list,
            self.weight_schemes,
        ]
        return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


@dataclass
class OptimResult:
    """参数寻优结果。"""
    best_params: dict[str, Any]
    best_score: float
    metric_name: str
    all_results: pd.DataFrame   # 所有参数组合及得分


class ParamOptimizer:
    """基于 Grid Search 的参数寻优器。

    Parameters
    ----------
    style_timer : StyleTimer
        已构建的 L1 风格择时器。
    industry_selector : IndustrySelector
        已构建的 L2 行业选择器。
    stock_picker : StockPicker
        已构建的 L3 个股选择器。
    market_data : MarketData
        回测行情数据（含 close / open / high / low）。
    benchmark_prices : pd.Series | None
        基准价格序列。
    grid : ParamGrid | None
        参数搜索空间，None 则使用默认值。
    metric : str
        优化目标："sharpe" | "excess_return" | "calmar"。
    initial_capital : float
        回测初始资金。
    """

    def __init__(
        self,
        style_timer,
        industry_selector,
        stock_picker,
        market_data,
        benchmark_prices: pd.Series | None = None,
        grid: ParamGrid | None = None,
        metric: str = "sharpe",
        initial_capital: float = 5_000_000.0,
    ) -> None:
        self.style_timer = style_timer
        self.industry_selector = industry_selector
        self.stock_picker = stock_picker
        self.market_data = market_data
        self.benchmark_prices = benchmark_prices
        self.grid = grid or ParamGrid()
        self.metric = metric
        self.initial_capital = initial_capital

    def run(self, verbose: bool = True) -> OptimResult:
        """运行 Grid Search 并返回最优参数。"""
        from strategies.base import BacktestConfig
        from strategy.top_down_strategy import TopDownStrategy
        from engine.backtest import BacktestEngine
        from engine.metrics import calc_metrics

        combos = self.grid.all_combinations()
        total = len(combos)
        logger.info("Grid Search: %d 组参数", total)

        rows: list[dict[str, Any]] = []
        best_score = float("-inf")
        best_params: dict[str, Any] = {}

        for i, params in enumerate(combos, 1):
            t0 = time.perf_counter()
            try:
                config = BacktestConfig(
                    initial_capital=self.initial_capital,
                    rebalance_freq=params["rebalance_freq"],
                    top_n=params["top_n_stocks"],
                )
                strategy = TopDownStrategy(
                    config=config,
                    style_timer=self.style_timer,
                    industry_selector=self.industry_selector,
                    stock_picker=self.stock_picker,
                    top_k_styles=params["top_k_styles"],
                    top_k_industries=params["top_k_industries"],
                    top_n_stocks=params["top_n_stocks"],
                    weight_scheme=params["weight_scheme"],
                )
                engine = BacktestEngine(config=config)
                result = engine.run(strategy, self.market_data, self.benchmark_prices)
                report = calc_metrics(result.nav)
                score = self._extract_score(report)
                elapsed = time.perf_counter() - t0

                row = {**params, self.metric: score, "elapsed_s": round(elapsed, 1)}
                rows.append(row)

                if score > best_score:
                    best_score = score
                    best_params = params.copy()

                if verbose:
                    logger.info(
                        "[%d/%d] freq=%s N=%d Ki=%d Ks=%d w=%s → %s=%.3f (%.1fs)",
                        i, total,
                        params["rebalance_freq"],
                        params["top_n_stocks"],
                        params["top_k_industries"],
                        params["top_k_styles"],
                        params["weight_scheme"],
                        self.metric, score, elapsed,
                    )

            except Exception as e:
                logger.warning("[%d/%d] 参数 %s 回测失败: %s", i, total, params, e)
                rows.append({**params, self.metric: float("nan"), "elapsed_s": 0.0})

        all_df = pd.DataFrame(rows).sort_values(self.metric, ascending=False).reset_index(drop=True)

        logger.info(
            "Grid Search 完成！最优参数: %s → %s=%.4f",
            best_params, self.metric, best_score,
        )
        return OptimResult(
            best_params=best_params,
            best_score=best_score,
            metric_name=self.metric,
            all_results=all_df,
        )

    def run_optuna(
        self,
        n_trials: int = 30,
        timeout: float | None = 600.0,
    ) -> OptimResult:
        """可选：使用 Optuna 贝叶斯寻优（更高效）。"""
        try:
            import optuna
        except ImportError:
            raise RuntimeError("Optuna 未安装，请运行: pip install optuna")

        from strategies.base import BacktestConfig
        from strategy.top_down_strategy import TopDownStrategy
        from engine.backtest import BacktestEngine
        from engine.metrics import calc_metrics

        rows: list[dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> float:
            freq = trial.suggest_categorical("rebalance_freq", ["W", "2W", "M"])
            n = trial.suggest_categorical("top_n_stocks", [20, 30, 50])
            ks = trial.suggest_int("top_k_styles", 2, 4)
            ki = trial.suggest_categorical("top_k_industries", [4, 6, 8])
            ws = trial.suggest_categorical("weight_scheme", ["equal", "score"])

            config = BacktestConfig(
                initial_capital=self.initial_capital,
                rebalance_freq=freq,
                top_n=n,
            )
            strategy = TopDownStrategy(
                config=config,
                style_timer=self.style_timer,
                industry_selector=self.industry_selector,
                stock_picker=self.stock_picker,
                top_k_styles=ks,
                top_k_industries=ki,
                top_n_stocks=n,
                weight_scheme=ws,
            )
            try:
                engine = BacktestEngine(config=config)
                result = engine.run(strategy, self.market_data, self.benchmark_prices)
                report = calc_metrics(result.nav)
                score = self._extract_score(report)
                rows.append({"rebalance_freq": freq, "top_n_stocks": n,
                              "top_k_styles": ks, "top_k_industries": ki,
                              "weight_scheme": ws, self.metric: score})
                return score
            except Exception as e:
                logger.warning("Optuna trial 失败: %s", e)
                return float("-inf")

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, timeout=timeout)

        bp = study.best_params
        all_df = pd.DataFrame(rows).sort_values(self.metric, ascending=False)

        return OptimResult(
            best_params=bp,
            best_score=study.best_value,
            metric_name=self.metric,
            all_results=all_df.reset_index(drop=True),
        )

    def _extract_score(self, report) -> float:
        if self.metric == "sharpe":
            return float(report.sharpe_ratio)
        elif self.metric == "excess_return":
            return float(report.annual_return - report.benchmark_annual_return)
        elif self.metric == "calmar":
            return float(report.calmar_ratio)
        else:
            return float(report.sharpe_ratio)
