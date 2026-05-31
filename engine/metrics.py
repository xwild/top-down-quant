"""绩效指标计算模块"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.02  # 年化无风险利率
TRADING_DAYS_PER_YEAR = 252


@dataclass
class MetricsReport:
    """回测绩效汇总"""

    # 收益
    total_return: float          # 累计收益率
    annual_return: float         # 年化收益率
    benchmark_total_return: float
    benchmark_annual_return: float

    # 风险
    annual_volatility: float     # 年化波动率
    max_drawdown: float          # 最大回撤
    max_drawdown_days: int       # 最大回撤持续天数

    # 风险调整收益
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Alpha / Beta
    alpha: float
    beta: float

    # 交易统计
    win_rate: float              # 胜率（按月度收益）
    profit_loss_ratio: float     # 盈亏比
    information_ratio: float     # 相对基准的信息比率

    # 月度收益矩阵（用于热力图）
    monthly_returns: pd.DataFrame   # index=year, columns=month

    def to_dict(self) -> dict:
        return {
            "累计收益率": f"{self.total_return:.2%}",
            "年化收益率": f"{self.annual_return:.2%}",
            "基准累计收益率": f"{self.benchmark_total_return:.2%}",
            "基准年化收益率": f"{self.benchmark_annual_return:.2%}",
            "年化波动率": f"{self.annual_volatility:.2%}",
            "最大回撤": f"{self.max_drawdown:.2%}",
            "最大回撤持续天数": self.max_drawdown_days,
            "夏普比率": f"{self.sharpe_ratio:.3f}",
            "信息比率 (IR)": f"{self.information_ratio:.3f}",
            "Sortino 比率": f"{self.sortino_ratio:.3f}",
            "Calmar 比率": f"{self.calmar_ratio:.3f}",
            "Alpha": f"{self.alpha:.4f}",
            "Beta": f"{self.beta:.4f}",
            "月度胜率": f"{self.win_rate:.2%}",
            "盈亏比": f"{self.profit_loss_ratio:.2f}",
        }


def calc_metrics(nav_df: pd.DataFrame) -> MetricsReport:
    """计算全部绩效指标

    Args:
        nav_df: BacktestResult.nav，columns 含 [nav, strategy_ret, benchmark_ret, benchmark_nav]
    """
    rets = nav_df["strategy_ret"].fillna(0)
    bm_rets = nav_df["benchmark_ret"].fillna(0)
    n_days = len(rets)
    n_years = n_days / TRADING_DAYS_PER_YEAR

    nav_series = nav_df["nav"]
    initial_nav = nav_series.iloc[0]
    final_nav = nav_series.iloc[-1]

    total_return = final_nav / initial_nav - 1
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    bm_nav = nav_df.get("benchmark_nav", pd.Series([initial_nav] * n_days))
    bm_total = bm_nav.iloc[-1] / bm_nav.iloc[0] - 1
    bm_annual = (1 + bm_total) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    annual_vol = float(rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    mdd, mdd_days = _max_drawdown(nav_series)
    sharpe = _sharpe(rets)
    sortino = _sortino(rets)
    calmar = annual_return / abs(mdd) if abs(mdd) > 1e-9 else 0.0
    alpha, beta = _alpha_beta(rets, bm_rets)
    monthly_df = _monthly_returns(nav_df)
    win_rate, pl_ratio = _monthly_win_rate(monthly_df)
    ir = calc_information_ratio(nav_df)

    return MetricsReport(
        total_return=total_return,
        annual_return=annual_return,
        benchmark_total_return=bm_total,
        benchmark_annual_return=bm_annual,
        annual_volatility=annual_vol,
        max_drawdown=mdd,
        max_drawdown_days=mdd_days,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        alpha=alpha,
        beta=beta,
        win_rate=win_rate,
        profit_loss_ratio=pl_ratio,
        information_ratio=ir,
        monthly_returns=monthly_df,
    )


def calc_information_ratio(nav_df: pd.DataFrame) -> float:
    """相对基准超额收益的信息比率（年化）。"""
    rets = nav_df["strategy_ret"].fillna(0)
    bm_rets = nav_df["benchmark_ret"].fillna(0)
    excess = rets - bm_rets
    te = float(excess.std())
    if te < 1e-12 or len(excess) < 2:
        return 0.0
    return float(excess.mean() / te * np.sqrt(TRADING_DAYS_PER_YEAR))


# ── 私有计算函数 ───────────────────────────────────────────────────────────────

def _max_drawdown(nav: pd.Series) -> tuple[float, int]:
    """最大回撤及持续天数"""
    cummax = nav.cummax()
    drawdown = (nav - cummax) / cummax
    mdd = float(drawdown.min())

    try:
        trough_date = drawdown.idxmin()
        peak_date = nav.loc[:trough_date].idxmax()
        end_pos = nav.index.get_loc(trough_date)
        peak_pos = nav.index.get_loc(peak_date)
        mdd_days = int(end_pos) - int(peak_pos)
    except Exception:
        mdd_days = 0

    return mdd, mdd_days


def _sharpe(rets: pd.Series) -> float:
    daily_rf = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
    excess = rets - daily_rf
    std = excess.std()
    if std < 1e-10:
        return 0.0
    return float(excess.mean() / std * np.sqrt(TRADING_DAYS_PER_YEAR))


def _sortino(rets: pd.Series) -> float:
    daily_rf = RISK_FREE_RATE / TRADING_DAYS_PER_YEAR
    excess = rets - daily_rf
    downside = excess[excess < 0]
    downside_std = np.sqrt((downside**2).mean()) if len(downside) > 0 else 1e-10
    if downside_std < 1e-10:
        return 0.0
    return float(excess.mean() / downside_std * np.sqrt(TRADING_DAYS_PER_YEAR))


def _alpha_beta(rets: pd.Series, bm_rets: pd.Series) -> tuple[float, float]:
    """用 OLS 线性回归计算 Alpha / Beta（年化）"""
    if bm_rets.std() < 1e-10:
        return 0.0, 1.0
    aligned = pd.DataFrame({"r": rets, "bm": bm_rets}).dropna()
    if len(aligned) < 10:
        return 0.0, 1.0
    cov = np.cov(aligned["r"], aligned["bm"])
    beta = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 1e-12 else 1.0
    alpha_daily = float(aligned["r"].mean() - beta * aligned["bm"].mean())
    alpha_annual = alpha_daily * TRADING_DAYS_PER_YEAR
    return alpha_annual, beta


def _monthly_returns(nav_df: pd.DataFrame) -> pd.DataFrame:
    """计算月度收益矩阵，index=year, columns=month(1-12)"""
    monthly = nav_df["nav"].resample("ME").last().pct_change().dropna()
    if monthly.empty:
        return pd.DataFrame()
    df = monthly.reset_index()
    df.columns = ["date", "ret"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    pivot = df.pivot(index="year", columns="month", values="ret")
    pivot.columns.name = None
    pivot.index.name = None
    return pivot


def _monthly_win_rate(monthly_df: pd.DataFrame) -> tuple[float, float]:
    """按月度收益计算胜率和盈亏比"""
    if monthly_df.empty:
        return 0.0, 1.0
    vals = monthly_df.values.flatten()
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 0.0, 1.0
    wins = vals[vals > 0]
    losses = vals[vals < 0]
    win_rate = len(wins) / len(vals)
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 1e-10
    pl_ratio = avg_win / avg_loss if avg_loss > 1e-10 else 0.0
    return win_rate, pl_ratio
