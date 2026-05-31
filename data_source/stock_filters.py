"""A 股 ST 过滤与 daily_basic 市值缓存。"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import pandas as pd
import tushare as ts

from config import (
    DATA_CACHE_DIR,
    MIN_MARKET_CAP_WAN,
    TUSHARE_RATE_LIMIT_SLEEP,
    TUSHARE_TOKEN,
)

logger = logging.getLogger(__name__)

STOCK_BASIC_CACHE = DATA_CACHE_DIR / "stock_basic.parquet"
DAILY_BASIC_MV_CACHE = DATA_CACHE_DIR / "daily_basic_mv.parquet"

_ST_PATTERN = re.compile(r"ST", re.I)


def _get_pro():
    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN 未配置，请在 .env 中设置")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def load_stock_basic(*, refresh: bool = False) -> pd.DataFrame:
    if STOCK_BASIC_CACHE.exists() and not refresh:
        return pd.read_parquet(STOCK_BASIC_CACHE)
    pro = _get_pro()
    df = pro.stock_basic(
        exchange="",
        list_status="L",
        fields="ts_code,name,list_status",
    )
    time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
    if df is None or df.empty:
        return pd.DataFrame(columns=["ts_code", "name"])
    df = df[["ts_code", "name"]].drop_duplicates("ts_code")
    STOCK_BASIC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(STOCK_BASIC_CACHE, index=False)
    return df


def load_st_codes(*, refresh: bool = False) -> frozenset[str]:
    """返回当前名称含 ST 的股票代码集合。"""
    df = load_stock_basic(refresh=refresh)
    if df.empty:
        return frozenset()
    mask = df["name"].astype(str).str.contains(_ST_PATTERN, na=False)
    return frozenset(df.loc[mask, "ts_code"].tolist())


def _normalize_mv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["trade_date", "ts_code", "total_mv"])
    out = df[["ts_code", "trade_date", "total_mv"]].copy()
    out["trade_date"] = pd.to_numeric(out["trade_date"], errors="coerce")
    out["total_mv"] = pd.to_numeric(out["total_mv"], errors="coerce")
    out = out.dropna(subset=["trade_date", "ts_code"])
    out["trade_date"] = out["trade_date"].astype(int)
    return out.drop_duplicates(subset=["trade_date", "ts_code"])


def load_daily_basic_mv(
    start: str | int,
    end: str | int,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    """按交易日拉取全市场 total_mv 并缓存。"""
    start_i, end_i = int(start), int(end)
    existing = pd.DataFrame(columns=["trade_date", "ts_code", "total_mv"])
    if DAILY_BASIC_MV_CACHE.exists() and not refresh:
        existing = pd.read_parquet(DAILY_BASIC_MV_CACHE)
        existing = _normalize_mv(existing)
        have = set(existing["trade_date"].unique())
    else:
        have = set()

    pro = _get_pro()
    cal = pro.trade_cal(
        exchange="SSE",
        start_date=str(start_i),
        end_date=str(end_i),
        is_open="1",
    )
    time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
    if cal is None or cal.empty:
        open_days: list[int] = []
    else:
        open_days = [int(x) for x in cal["cal_date"].tolist()]

    frames: list[pd.DataFrame] = [existing] if not existing.empty else []
    fetched = 0
    for d in open_days:
        if d in have and not refresh:
            continue
        try:
            df = pro.daily_basic(
                trade_date=str(d),
                fields="ts_code,trade_date,total_mv",
            )
        except Exception as exc:
            logger.warning("daily_basic %s 失败: %s", d, exc)
            df = None
        time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        if df is not None and not df.empty:
            frames.append(_normalize_mv(df))
            fetched += 1

    if not frames:
        return pd.DataFrame(columns=["trade_date", "ts_code", "total_mv"])

    out = pd.concat(frames, ignore_index=True)
    out = _normalize_mv(out)
    out = out[(out["trade_date"] >= start_i) & (out["trade_date"] <= end_i)]
    DAILY_BASIC_MV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(DAILY_BASIC_MV_CACHE, index=False)
    logger.info("daily_basic_mv 缓存: %d 行, 新增交易日 %d", len(out), fetched)
    return out


def filter_universe_on_date(
    date: pd.Timestamp | int,
    candidates: set[str] | list[str],
    mv_df: pd.DataFrame,
    st_codes: frozenset[str],
    *,
    min_mv_wan: float | None = None,
) -> list[str]:
    """信号日过滤：去 ST、保留市值 >= 阈值。"""
    min_wan = float(min_mv_wan if min_mv_wan is not None else MIN_MARKET_CAP_WAN)
    if isinstance(date, pd.Timestamp):
        d_int = int(date.strftime("%Y%m%d"))
    else:
        d_int = int(date)

    pool = [c for c in candidates if c not in st_codes]
    if not pool or mv_df.empty:
        return pool

    day_mv = mv_df.loc[mv_df["trade_date"] == d_int, ["ts_code", "total_mv"]]
    if day_mv.empty:
        return []
    mv_map = day_mv.set_index("ts_code")["total_mv"]
    out: list[str] = []
    for code in pool:
        mv = mv_map.get(code)
        if mv is None or pd.isna(mv):
            continue
        if float(mv) >= min_wan:
            out.append(code)
    return out
