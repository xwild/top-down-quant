"""统一因子分析库：十分组 / Rank IC / ICIR / 衰减分析。

合并了三处重复实现：
  - stock/factor_analysis/volatility_decile.compute_daily_decile_returns
  - stock/factor_analysis/multi_factor_decile.compute_daily_decile_returns
  - stock/factor_analysis/informed_trading_ic.compute_daily_decile_returns_for_factor

所有旧模块保持对本模块的向后兼容导入，不改变调用方代码。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

N_DECILES = 10
GROUP_IDS = [str(i) for i in range(1, N_DECILES + 1)]

PERF_PERIODS = {
    "1D": 1,
    "1W": 5,
    "1M": 21,
    "3M": 63,
    "6M": 126,
    "YTD": -1,
    "1Y": 252,
    "3Y": 756,
    "5Y": 1260,
    "10Y": 2520,
}

PERF_PERIOD_LABELS = {
    "1D": "1天",
    "1W": "1周",
    "1M": "1月",
    "3M": "3月",
    "6M": "6月",
    "YTD": "YTD",
    "1Y": "1年",
    "3Y": "3年",
    "5Y": "5年",
    "10Y": "10年",
}

PERF_PERIOD_ORDER = list(PERF_PERIODS.keys())


# ── 基础工具 ──────────────────────────────────────────────────────────────────

def _round_or_none(v: Any, decimals: int = 6) -> float | None:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    return round(float(v), decimals)


def assign_decile_groups(values: pd.Series, n_groups: int = N_DECILES) -> pd.Series:
    """横截面十分位标签 1..n_groups（按因子值升序分组）。"""
    s = pd.to_numeric(values, errors="coerce")
    valid = s.dropna()
    out = pd.Series(index=s.index, dtype="object")
    if len(valid) < n_groups:
        return out
    ranks = valid.rank(method="first")
    n = len(valid)
    labels = pd.Series(index=valid.index, dtype="object")
    for g in range(1, n_groups + 1):
        lower = (g - 1) * n / n_groups
        upper = g * n / n_groups
        if g == 1:
            mask = ranks <= upper
        elif g == n_groups:
            mask = ranks > lower
        else:
            mask = (ranks > lower) & (ranks <= upper)
        labels.loc[mask] = str(g)
    out.loc[labels.index] = labels
    return out


def compound_performance(daily_ret: pd.Series) -> dict[str, float | None]:
    """多周期复合收益（1D/1W/1M/3M/6M/YTD/1Y/3Y/5Y/10Y）。"""
    s = pd.to_numeric(daily_ret, errors="coerce").dropna().sort_index()
    if len(s) < 2:
        return {}
    price = (1 + s).cumprod()
    latest = float(price.iloc[-1])
    perf: dict[str, float | None] = {}
    for pname, days in PERF_PERIODS.items():
        if pname == "YTD":
            yr = price.index[-1].year
            mask = price.index.year == yr
            if mask.any():
                base = float(price[mask].iloc[0])
                perf["YTD"] = _round_or_none(latest / base - 1) if base else None
            continue
        if days and len(price) > days:
            base = float(price.iloc[-(days + 1)])
            perf[pname] = _round_or_none(latest / base - 1) if base else None
    return perf


def annualized_return(daily_ret: pd.Series) -> float | None:
    s = pd.to_numeric(daily_ret, errors="coerce").dropna()
    if len(s) < 2:
        return None
    total = float((1 + s).prod() - 1)
    years = len(s) / 252.0
    if years <= 0:
        return None
    return _round_or_none((1 + total) ** (1 / years) - 1)


def build_spread_series(group_returns: pd.DataFrame) -> pd.Series:
    """构建 G10 - G1 多空 spread 日收益序列。"""
    if group_returns.empty:
        return pd.Series(dtype=float)
    wide = group_returns.pivot(index="record_date", columns="group", values="ew_return")
    if "1" not in wide.columns or "10" not in wide.columns:
        return pd.Series(dtype=float)
    spread = wide["10"] - wide["1"]
    spread.index = pd.to_datetime(spread.index)
    return spread.dropna().sort_index()


def cum_index_from_returns(rets: pd.Series) -> pd.Series:
    s = pd.to_numeric(rets, errors="coerce").dropna().sort_index()
    if s.empty:
        return s
    return (1 + s).cumprod()


# 向后兼容的私有别名（被 informed_trading_ic 引用）
_round_or_none = _round_or_none
_build_spread_series = build_spread_series


# ── 核心分析：十分组 + Rank IC ──────────────────────────────────────────────

def compute_daily_decile_returns(
    panel: pd.DataFrame,
    membership: pd.DataFrame,
    factor_col: str,
    return_col: str = "current_return",
    *,
    n_groups: int = N_DECILES,
    high_is_better: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """每日横截面十分组分析。

    Args:
        panel: 含 ts_code, record_date, factor_col, return_col 的面板
        membership: PIT 成分表，含 record_date, ts_code 列（由 build_pit_membership 生成）
        factor_col: 因子列名
        return_col: 收益列名（默认 current_return）
        n_groups: 分组数（默认 10）
        high_is_better: True 时 G{n_groups} 为因子最高组；False 时反转因子值再分组

    Returns:
        (group_returns, ic_df)
        group_returns: record_date / group / ew_return / n_stocks
        ic_df: record_date / ic（Spearman Rank IC）
    """
    cols = ["ts_code", "record_date", factor_col, return_col]
    missing = [c for c in cols if c not in panel.columns]
    if missing:
        return pd.DataFrame(), pd.DataFrame()

    merged = panel[cols].merge(membership, on=["record_date", "ts_code"], how="inner")
    if merged.empty:
        return pd.DataFrame(), pd.DataFrame()
    merged["record_dt"] = pd.to_datetime(merged["record_date"].astype(str), format="%Y%m%d")

    group_rows: list[dict] = []
    ic_rows: list[dict] = []

    for dt, day_df in merged.groupby("record_dt", sort=True):
        sub = day_df[[factor_col, return_col]].copy()
        sub[factor_col] = pd.to_numeric(sub[factor_col], errors="coerce")
        sub[return_col] = pd.to_numeric(sub[return_col], errors="coerce")
        sub = sub.dropna(subset=[factor_col])
        if len(sub) < n_groups:
            continue

        factor_vals = sub[factor_col] if high_is_better else -sub[factor_col]
        groups = assign_decile_groups(factor_vals, n_groups)
        sub = sub.assign(group=groups).dropna(subset=["group"])

        ic_valid = sub.dropna(subset=[return_col])
        if len(ic_valid) >= 10:
            ic_val, _ = spearmanr(ic_valid[factor_col], ic_valid[return_col])
            if not np.isnan(ic_val):
                ic_rows.append({"record_date": dt, "ic": float(ic_val)})

        g_ids = [str(i) for i in range(1, n_groups + 1)]
        for gid in g_ids:
            g = sub.loc[sub["group"] == gid, return_col].dropna()
            if g.empty:
                continue
            group_rows.append(
                {
                    "record_date": dt,
                    "group": gid,
                    "ew_return": float(g.mean()),
                    "n_stocks": int(len(g)),
                }
            )

    gr = pd.DataFrame(group_rows)
    ic = pd.DataFrame(ic_rows)
    if not gr.empty:
        gr = gr.sort_values(["record_date", "group"]).reset_index(drop=True)
    if not ic.empty:
        ic = ic.sort_values("record_date").reset_index(drop=True)
    return gr, ic


def compute_ic_summary(ic_series: pd.Series) -> dict[str, float | None]:
    """计算 IC 汇总：均值、标准差、ICIR（年化）、方向胜率。"""
    if ic_series.empty:
        return {"ic_mean": None, "ic_std": None, "icir": None, "direction_win_rate": None}
    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std()) if len(ic_series) > 1 else None
    icir = (
        _round_or_none(ic_mean / ic_std * np.sqrt(252))
        if ic_std and ic_std > 0
        else None
    )
    direction_win = float((ic_series > 0).mean())
    return {
        "ic_mean": _round_or_none(ic_mean),
        "ic_std": _round_or_none(ic_std),
        "icir": icir,
        "direction_win_rate": _round_or_none(direction_win),
    }


def analyze_factor_universe(
    panel: pd.DataFrame,
    universe_key: str,
    weights_df: pd.DataFrame,
    factor_col: str,
    factor_label: str = "",
    return_col: str = "current_return",
    *,
    high_is_better: bool = True,
    n_groups: int = N_DECILES,
) -> dict[str, Any]:
    """单因子 × 单指数十分组分析，返回完整结果字典。"""
    from data_source.index_constituents import INDEX_UNIVERSES, build_pit_membership

    meta = INDEX_UNIVERSES.get(universe_key, {"label": universe_key, "index_code": universe_key})

    if factor_col not in panel.columns:
        return {
            "universe_key": universe_key,
            "factor_col": factor_col,
            "factor_label": factor_label or factor_col,
            "label": meta["label"],
            "error": f"因子列 {factor_col!r} 不存在",
        }

    record_dates = panel["record_date"].unique()
    membership = build_pit_membership(weights_df, record_dates)
    group_returns, ic_df = compute_daily_decile_returns(
        panel, membership, factor_col, return_col,
        n_groups=n_groups,
        high_is_better=high_is_better,
    )

    if group_returns.empty:
        return {
            "universe_key": universe_key,
            "factor_col": factor_col,
            "factor_label": factor_label or factor_col,
            "label": meta["label"],
            "index_code": meta.get("index_code", ""),
            "error": "分组收益为空（成分或因子样本不足）",
        }

    as_of = pd.to_datetime(group_returns["record_date"].max())
    start = pd.to_datetime(group_returns["record_date"].min())

    g_ids = [str(i) for i in range(1, n_groups + 1)]
    latest_perf: dict[str, dict[str, Any]] = {}
    timeseries: dict[str, dict[str, list]] = {}
    for gid in g_ids + ["spread"]:
        if gid == "spread":
            rets = build_spread_series(group_returns)
            label = "G10-G1"
        else:
            sub = group_returns.loc[group_returns["group"] == gid].sort_values("record_date")
            rets = sub.set_index(pd.to_datetime(sub["record_date"]))["ew_return"]
            label = f"G{gid}"

        cum = cum_index_from_returns(rets)
        n_stocks_today = None
        if gid != "spread":
            mask = (
                (group_returns["group"] == gid)
                & (pd.to_datetime(group_returns["record_date"]) == as_of)
            )
            if mask.any():
                n_stocks_today = int(group_returns.loc[mask, "n_stocks"].iloc[-1])
        latest_perf[gid] = {
            "label": label,
            "performance": compound_performance(rets),
            "annualized_full": annualized_return(rets),
            "n_stocks": n_stocks_today,
        }
        timeseries[gid] = {
            "dates": [d.strftime("%Y-%m-%d") for d in cum.index],
            "cum_index": [_round_or_none(v, 4) for v in cum.values],
        }

    ic_series = (
        ic_df.set_index(pd.to_datetime(ic_df["record_date"]))["ic"]
        if not ic_df.empty
        else pd.Series(dtype=float)
    )
    ic_summary = compute_ic_summary(ic_series)
    ic_cum = ic_series.cumsum() if not ic_series.empty else pd.Series(dtype=float)
    spread_rets = build_spread_series(group_returns)

    return {
        "universe_key": universe_key,
        "factor_col": factor_col,
        "factor_label": factor_label or factor_col,
        "label": meta["label"],
        "index_code": meta.get("index_code", ""),
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": as_of.strftime("%Y-%m-%d"),
        "n_days": int(group_returns["record_date"].nunique()),
        "latest_perf": latest_perf,
        "timeseries": timeseries,
        "summary": {
            "spread_1y": compound_performance(spread_rets).get("1Y"),
            "spread_ytd": compound_performance(spread_rets).get("YTD"),
            "spread_ann": annualized_return(spread_rets),
            **ic_summary,
        },
        "ic_timeseries": {
            "dates": [d.strftime("%Y-%m-%d") for d in ic_cum.index],
            "ic_cum": [_round_or_none(v, 4) for v in ic_cum.values],
            "ic_daily": [_round_or_none(v, 4) for v in ic_series.values],
        },
    }
