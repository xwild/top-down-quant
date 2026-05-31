"""宽基指数成分股：Tushare index_weight 历史拉取 + point-in-time membership。"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import pandas as pd
import tushare as ts

from config import DATA_CACHE_DIR, TUSHARE_RATE_LIMIT_SLEEP, TUSHARE_TOKEN

logger = logging.getLogger(__name__)

INDEX_UNIVERSES: dict[str, dict[str, str]] = {
    "hs300": {"index_code": "000300.SH", "label": "沪深300"},
    "zz500": {"index_code": "000905.SH", "label": "中证500"},
    "zz1000": {"index_code": "000852.SH", "label": "中证1000"},
    "zz2000": {"index_code": "932000.CSI", "label": "中证2000"},
}


def _slug(index_code: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", index_code).strip("_").lower()


def cache_path(index_code: str) -> Path:
    return DATA_CACHE_DIR / f"index_weight_{_slug(index_code)}.parquet"


def _get_pro():
    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN 未配置，请在 .env 中设置")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def _normalize_weights(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["trade_date", "ts_code", "weight"])
    code_col = "con_code" if "con_code" in df.columns else "ts_code"
    cols = [c for c in ("trade_date", code_col, "weight") if c in df.columns]
    out = df[cols].copy()
    out = out.rename(columns={code_col: "ts_code"})
    out["trade_date"] = pd.to_numeric(out["trade_date"], errors="coerce")
    out = out.dropna(subset=["trade_date", "ts_code"])
    out["trade_date"] = out["trade_date"].astype(int)
    if "weight" in out.columns:
        out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    return out.drop_duplicates(subset=["trade_date", "ts_code"]).sort_values(
        ["trade_date", "ts_code"]
    )


def fetch_index_weight_history(
    index_code: str,
    *,
    force: bool = False,
) -> pd.DataFrame:
    """拉取指数成分权重历史并缓存为 parquet。"""
    path = cache_path(index_code)
    if path.exists() and not force:
        return pd.read_parquet(path)

    pro = _get_pro()
    frames: list[pd.DataFrame] = []

    # 按年分段拉取，避免单次响应过大或截断
    for year in range(2005, pd.Timestamp.today().year + 2):
        start = f"{year}0101"
        end = f"{year}1231"
        try:
            df = pro.index_weight(index_code=index_code, start_date=start, end_date=end)
        except Exception as exc:
            logger.warning("index_weight %s %s-%s 失败: %s", index_code, start, end, exc)
            df = None
        time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        if df is not None and not df.empty:
            frames.append(df)

    if not frames:
        try:
            df = pro.index_weight(index_code=index_code)
            time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
            if df is not None and not df.empty:
                frames.append(df)
        except Exception as exc:
            logger.warning("index_weight %s 全量拉取失败: %s", index_code, exc)

    if not frames:
        logger.warning("未获取到 %s 成分数据", index_code)
        return pd.DataFrame(columns=["trade_date", "ts_code", "weight"])

    out = _normalize_weights(pd.concat(frames, ignore_index=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    logger.info("已缓存 %s 成分: %d 行, %d 个调仓日", index_code, len(out), out["trade_date"].nunique())
    return out


def load_index_weight_history(
    index_code: str,
    *,
    refresh: bool = False,
) -> pd.DataFrame:
    path = cache_path(index_code)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    return fetch_index_weight_history(index_code, force=True)


def build_pit_membership(
    weights_df: pd.DataFrame,
    record_dates: pd.Series | list[int] | set[int],
) -> pd.DataFrame:
    """对每个 record_date，取最新 trade_date <= record_date 的成分快照。

    Returns:
        DataFrame[record_date, ts_code]
    """
    w = _normalize_weights(weights_df)
    if w.empty:
        return pd.DataFrame(columns=["record_date", "ts_code"])

    rec = pd.Series(sorted({int(x) for x in record_dates}), name="record_date").to_frame()
    rec["record_dt"] = pd.to_datetime(rec["record_date"].astype(str), format="%Y%m%d")

    snap_dates = (
        w[["trade_date"]]
        .drop_duplicates()
        .assign(snap_dt=lambda d: pd.to_datetime(d["trade_date"].astype(str), format="%Y%m%d"))
        .sort_values("snap_dt")
    )

    mapped = pd.merge_asof(
        rec.sort_values("record_dt"),
        snap_dates,
        left_on="record_dt",
        right_on="snap_dt",
        direction="backward",
    )
    mapped = mapped.dropna(subset=["trade_date"])

    members = w.rename(columns={"trade_date": "snap_trade_date"})
    out = mapped[["record_date", "trade_date"]].merge(
        members,
        left_on="trade_date",
        right_on="snap_trade_date",
        how="inner",
    )[["record_date", "ts_code"]]
    return out.drop_duplicates().reset_index(drop=True)


def load_all_universe_weights(*, refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {
        key: load_index_weight_history(meta["index_code"], refresh=refresh)
        for key, meta in INDEX_UNIVERSES.items()
    }
