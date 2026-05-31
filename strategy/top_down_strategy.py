"""TopDownStrategy — 三层自上而下量化策略。

调仓时序：
  1. L1 StyleTimer.get_active_styles(date)
  2. L2 IndustrySelector.select_industries(date, styles)
  3. L3 StockPicker.select_stocks(date, industries, styles)
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from strategies.base import Strategy, BacktestConfig
from layers.market import StyleTimer
from layers.industry import IndustrySelector
from layers.stock import StockPicker

logger = logging.getLogger(__name__)


class TopDownStrategy(Strategy):
    """三层自上而下策略。

    Parameters
    ----------
    config : BacktestConfig
        基础回测参数（调仓频率、初始资金等）。
    style_timer : StyleTimer
        L1 风格择时器（已初始化）。
    industry_selector : IndustrySelector
        L2 行业选择器（已初始化）。
    stock_picker : StockPicker
        L3 个股选择器（已初始化）。
    top_k_styles : int
        L1 选取强势风格数量。
    top_k_industries : int
        L2 选取行业数量。
    top_n_stocks : int
        L3 最终持仓数量。
    weight_scheme : str
        "equal" | "score"，L3 持仓权重方案。
    """

    def __init__(
        self,
        config: BacktestConfig,
        style_timer: StyleTimer,
        industry_selector: IndustrySelector,
        stock_picker: StockPicker,
        top_k_styles: int = 3,
        top_k_industries: int = 6,
        top_n_stocks: int = 30,
        weight_scheme: str = "equal",
    ) -> None:
        super().__init__(config)
        self.style_timer = style_timer
        self.industry_selector = industry_selector
        self.stock_picker = stock_picker
        self.top_k_styles = top_k_styles
        self.top_k_industries = top_k_industries
        self.top_n_stocks = top_n_stocks
        self.weight_scheme = weight_scheme

        # 每次调仓的决策日志
        self._decision_log: list[dict[str, Any]] = []

    # ── Strategy API ──────────────────────────────────────────────────────────

    def generate_weights(
        self,
        price_matrix: pd.DataFrame,
        date: pd.Timestamp,
    ) -> dict[str, float]:
        date_int = int(date.strftime("%Y%m%d"))

        # L1
        active_styles = self.style_timer.get_active_styles(date_int, top_k=self.top_k_styles)

        # L2
        selected_industries = self.industry_selector.select_industries(
            date_int, active_styles, top_k=self.top_k_industries
        )

        # L3
        weights = self.stock_picker.select_stocks(
            date_int,
            industry_pool=selected_industries,
            active_styles=active_styles,
            total_n=self.top_n_stocks,
            weight_scheme=self.weight_scheme,
        )

        # 记录决策
        self._decision_log.append({
            "date": date_int,
            "active_styles": active_styles,
            "selected_industries": selected_industries,
            "n_stocks": len(weights),
        })

        logger.info(
            "[%d] 风格=%s | 行业=%s | 持仓=%d 只",
            date_int,
            ", ".join(active_styles),
            ", ".join(selected_industries),
            len(weights),
        )

        if not weights:
            logger.warning("[%d] 无有效持仓，可能是行业/股票池为空", date_int)

        return weights

    def should_rebalance(
        self,
        date: pd.Timestamp,
        prev_date: pd.Timestamp | None,
    ) -> bool:
        """根据 config.rebalance_freq 决定是否调仓。"""
        freq = self.config.rebalance_freq.upper()
        if prev_date is None:
            return True

        if freq == "D":
            return True
        elif freq == "W":
            return date.isocalendar()[1] != prev_date.isocalendar()[1]
        elif freq == "2W":
            week_now = date.isocalendar()[1]
            week_prev = prev_date.isocalendar()[1]
            return abs(week_now - week_prev) >= 2 or date.year != prev_date.year
        elif freq == "M":
            return date.month != prev_date.month or date.year != prev_date.year
        else:
            return date.month != prev_date.month or date.year != prev_date.year

    @property
    def decision_log(self) -> list[dict[str, Any]]:
        return self._decision_log.copy()

    @property
    def name(self) -> str:
        return f"TopDown(S{self.top_k_styles}I{self.top_k_industries}N{self.top_n_stocks}_{self.config.rebalance_freq})"
