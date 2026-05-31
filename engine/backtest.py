"""回测引擎核心：驱动策略逐日运行，记录净值与交易明细"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from strategies.base import Strategy, BacktestConfig
from engine.portfolio import Portfolio
from data_source.loader import MarketData

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """回测输出数据"""

    nav: pd.DataFrame          # 每日净值：columns=[nav, strategy_ret, benchmark_ret]
    trades: pd.DataFrame       # 交易记录
    positions: pd.DataFrame    # 每日持仓快照（宽表 date x ts_code = 持股数）
    config: BacktestConfig
    strategy_name: str


class BacktestEngine:
    """向量化回测引擎（基于 Pandas）

    执行流程：
        1. 每日用昨日收盘价更新持仓市值
        2. 调仓日：调用 strategy.generate_weights() 获取目标权重
        3. 计算差值 -> 先卖出 -> 再买入（避免资金不足）
        4. 扣除手续费、印花税、滑点
        5. 记录净值、持仓、交易
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def run(
        self,
        strategy: Strategy,
        market_data: MarketData | pd.DataFrame,
        benchmark_prices: pd.Series | None = None,
    ) -> BacktestResult:
        """运行回测

        Args:
            strategy: 策略实例
            market_data: OHLC 行情（MarketData）或收盘价宽表（兼容旧接口）
            benchmark_prices: 基准收盘价 Series，index=trade_date

        Returns:
            BacktestResult
        """
        if isinstance(market_data, pd.DataFrame):
            md = MarketData.from_close_only(market_data)
        else:
            md = market_data

        price_matrix = md.close
        cfg = self.config
        limit_up_mask, limit_down_mask = md.compute_limit_mask(cfg.limit_threshold)
        portfolio = Portfolio(cfg.initial_capital)
        trade_dates = price_matrix.index.sort_values()

        nav_records: list[dict] = []
        trade_records: list[dict] = []
        position_records: list[dict] = []

        current_weights: dict[str, float] = {}
        prev_date: pd.Timestamp | None = None

        for date in trade_dates:
            prices_today = price_matrix.loc[date].dropna().to_dict()

            # 判断是否调仓日
            if strategy.should_rebalance(date, prev_date):
                target_weights = strategy.generate_weights(
                    price_matrix[price_matrix.index <= date], date
                )
                trades = self._rebalance(
                    portfolio,
                    target_weights,
                    prices_today,
                    date,
                    cfg,
                    limit_up_mask.loc[date],
                    limit_down_mask.loc[date],
                )
                trade_records.extend(trades)
                current_weights = target_weights

            # 记录当日净值
            total_val = portfolio.total_value(prices_today)
            nav_records.append({"trade_date": date, "nav": total_val})

            # 记录持仓快照
            snap = {"trade_date": date}
            snap.update({code: shares for code, shares in portfolio.holdings.items()})
            position_records.append(snap)

            prev_date = date

        nav_df = pd.DataFrame(nav_records).set_index("trade_date")
        nav_df["strategy_ret"] = nav_df["nav"].pct_change().fillna(0)

        if benchmark_prices is not None:
            bm = benchmark_prices.reindex(nav_df.index).ffill()
            nav_df["benchmark_ret"] = bm.pct_change().fillna(0)
            nav_df["benchmark_nav"] = (1 + nav_df["benchmark_ret"]).cumprod() * cfg.initial_capital
        else:
            nav_df["benchmark_ret"] = 0.0
            nav_df["benchmark_nav"] = cfg.initial_capital

        trades_df = pd.DataFrame(trade_records) if trade_records else _empty_trades()
        positions_df = (
            pd.DataFrame(position_records).set_index("trade_date").fillna(0)
            if position_records
            else pd.DataFrame()
        )

        return BacktestResult(
            nav=nav_df,
            trades=trades_df,
            positions=positions_df,
            config=cfg,
            strategy_name=strategy.name,
        )

    # ── 私有方法 ───────────────────────────────────────────────────────────────

    def _rebalance(
        self,
        portfolio: Portfolio,
        target_weights: dict[str, float],
        prices: dict[str, float],
        date: pd.Timestamp,
        cfg: BacktestConfig,
        limit_up: pd.Series,
        limit_down: pd.Series,
    ) -> list[dict]:
        """执行调仓：先卖出不在目标池的股票，再买入目标股票。

        涨跌停约束：涨停禁止买入，跌停禁止卖出（按板块 + ST 阈值，或全局 limit_threshold 覆盖）。
        """
        records: list[dict] = []
        total_val = portfolio.total_value(prices)
        if total_val <= 0:
            return records

        def _is_limit_up(code: str) -> bool:
            if code not in limit_up.index:
                return False
            return bool(limit_up.get(code, False))

        def _is_limit_down(code: str) -> bool:
            if code not in limit_down.index:
                return False
            return bool(limit_down.get(code, False))

        # ── 1. 卖出：清仓所有目标权重为 0 的持仓 ──────────────────────────────
        for code in list(portfolio.holdings.keys()):
            if target_weights.get(code, 0) == 0:
                if _is_limit_down(code):
                    logger.debug("跌停无法卖出 %s @ %s", code, date.date())
                    continue
                price = prices.get(code)
                if price is None or price <= 0:
                    continue
                price_with_slip = price * (1 - cfg.slippage)
                proceeds = portfolio.sell_all(
                    code, price_with_slip, cfg.commission_rate,
                    cfg.stamp_tax_rate, cfg.min_commission
                )
                if proceeds > 0:
                    records.append(_trade_record(date, code, "sell", price_with_slip, proceeds / price_with_slip))

        # ── 2. 重新计算总市值（卖出后资金变化）─────────────────────────────────
        total_val = portfolio.total_value(prices)

        # ── 3. 买入：按目标权重买入 ────────────────────────────────────────────
        for code, w in target_weights.items():
            if w <= 0:
                continue
            if _is_limit_up(code):
                logger.debug("涨停无法买入 %s @ %s", code, date.date())
                continue
            price = prices.get(code)
            if price is None or price <= 0:
                continue
            price_with_slip = price * (1 + cfg.slippage)

            target_value = total_val * w
            current_value = portfolio.positions.get(code, None)
            current_val = current_value.market_value(price) if current_value and current_value.shares > 0 else 0.0

            diff = target_value - current_val
            if diff <= cfg.min_commission:
                continue

            commission = max(diff * cfg.commission_rate, cfg.min_commission)
            spent = portfolio.buy(code, price_with_slip, diff, commission)
            if spent > 0:
                shares_bought = (spent - commission) / price_with_slip
                records.append(_trade_record(date, code, "buy", price_with_slip, shares_bought))

        return records


def _trade_record(date: pd.Timestamp, ts_code: str, direction: str, price: float, shares: float) -> dict:
    return {
        "trade_date": date,
        "ts_code": ts_code,
        "direction": direction,
        "price": round(price, 4),
        "shares": round(shares, 2),
        "amount": round(price * shares, 2),
    }


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=["trade_date", "ts_code", "direction", "price", "shares", "amount"])
