"""行业等权价格指数：由成分股收盘价合成，供行业直接配置回测。"""
from __future__ import annotations

import logging

import pandas as pd

from data_source.citics_industry_mapping import get_stocks_in_industry

logger = logging.getLogger(__name__)


def build_industry_price_matrix(
    stock_prices: pd.DataFrame,
    membership: pd.DataFrame,
    industries: list[str],
    *,
    universe_by_date: dict[int, set[str]] | None = None,
    min_stocks: int = 3,
) -> pd.DataFrame:
    """构建行业等权价格指数矩阵。

    每个行业指数 = 当日成分股（可选 universe 过滤）等权平均日收益的累积乘积，首日 = 100。
    """
    if stock_prices.empty or not industries:
        return pd.DataFrame()

    stock_ret = stock_prices.pct_change(fill_method=None)
    dates = stock_prices.index
    out = pd.DataFrame(index=dates, columns=industries, dtype=float)
    levels = {ind: 100.0 for ind in industries}

    for i, dt in enumerate(dates):
        if i == 0:
            for ind in industries:
                out.loc[dt, ind] = levels[ind]
            continue

        date_int = int(dt.strftime("%Y%m%d"))
        universe: set[str] | None = None
        if universe_by_date:
            avail = sorted(d for d in universe_by_date if d <= date_int)
            if avail:
                universe = universe_by_date[avail[-1]]

        day_ret = stock_ret.loc[dt]
        for ind in industries:
            stocks = get_stocks_in_industry(ind, date_int, membership)
            if universe is not None:
                stocks = [s for s in stocks if s in universe]
            stocks = [s for s in stocks if s in day_ret.index and pd.notna(day_ret.get(s))]
            if len(stocks) < min_stocks:
                out.loc[dt, ind] = levels[ind]
                continue
            r = float(day_ret[stocks].mean())
            levels[ind] *= 1.0 + r
            out.loc[dt, ind] = levels[ind]

    valid = [c for c in out.columns if out[c].notna().any()]
    logger.info(
        "行业价格指数: %d × %d（%s ~ %s）",
        len(out), len(valid), out.index.min().date(), out.index.max().date(),
    )
    return out[valid] if valid else out
