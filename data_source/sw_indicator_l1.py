"""申万一级行业风格因子 sw_indicator_l1：分块 MySQL 同步 + 本地 parquet 缓存。"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import (
    SW_CORE_INDUSTRY_FACTOR_COLUMNS,
    SW_INDICATOR_L1_META,
    SW_INDICATOR_L1_PARQUET,
    SW_SYNC_CHUNK_DAYS,
    SW_SYNC_SLEEP_SEC,
)
from data_source.zc_mysql import read_sql

logger = logging.getLogger(__name__)

DB = "structured_data"
TABLE = "sw_indicator_l1"
SOURCE_LABEL = "structured_data.sw_indicator_l1 (level=l1)"

# MySQL 列名（与 structured_data.sw_indicator_l1 一致）
DB_COLUMNS: dict[str, str] = {
    "ts_code": "ts_code",
    "name": "name",
    "trade_date": "trade_date",
    "sw_rsi": "RSI",
    "sw_return": "sw_return",
    "sw_volatility": "volatility",
    "sw_beta": "beta",
    "sw_avg_valuation_percent": "avg_valuation_percent",
    "sw_prosperity_z3": "industry_prosperity_z_score3",
    "sw_info_ratio": "info_ratio",
}

DEFAULT_SYNC_COLUMNS: tuple[str, ...] = (
    "ts_code",
    "name",
    "trade_date",
    *SW_CORE_INDUSTRY_FACTOR_COLUMNS,
)

_KEY_COLS = frozenset({"ts_code", "trade_date"})


def _ensure_cache_dir() -> None:
    for p in (SW_INDICATOR_L1_PARQUET, SW_INDICATOR_L1_META):
        Path(p).parent.mkdir(parents=True, exist_ok=True)


def _resolve_columns(columns: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    cols = tuple(columns) if columns else DEFAULT_SYNC_COLUMNS
    unknown = [c for c in cols if c not in DB_COLUMNS]
    if unknown:
        raise ValueError(f"未知列: {unknown}，可选: {list(DB_COLUMNS)}")
    if "ts_code" not in cols or "trade_date" not in cols:
        raise ValueError("columns 必须包含 ts_code 与 trade_date")
    return cols


def _select_sql(columns: tuple[str, ...]) -> str:
    return ", ".join(DB_COLUMNS[c] for c in columns)


def load_meta() -> dict:
    try:
        return json.loads(Path(SW_INDICATOR_L1_META).read_text(encoding="utf-8"))
    except OSError:
        return {}


def save_meta(meta: dict) -> None:
    _ensure_cache_dir()
    Path(SW_INDICATOR_L1_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_chunk(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=list(columns))
    rename = {v: k for k, v in DB_COLUMNS.items() if v in df.columns}
    df = df.rename(columns=rename)
    df["trade_date"] = pd.to_numeric(df["trade_date"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["trade_date"])
    df["trade_date"] = df["trade_date"].astype(int)
    for col in columns:
        if col in _KEY_COLS or col == "name":
            continue
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[list(columns)]


def fetch_distinct_dates(*, after: int | None = None) -> list[int]:
    sql = f"""
        SELECT DISTINCT trade_date AS d
        FROM {TABLE}
        WHERE level = 'l1'
    """
    params: list = []
    if after is not None:
        sql += " AND trade_date > %s"
        params.append(after)
    sql += " ORDER BY d"
    rows = read_sql(sql, tuple(params), database=DB)
    return [int(x) for x in rows["d"].tolist()]


def fetch_chunk(
    date_from: int,
    date_to: int,
    *,
    columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    cols = _resolve_columns(columns)
    sql = f"""
        SELECT {_select_sql(cols)}
        FROM {TABLE}
        WHERE level = 'l1' AND trade_date BETWEEN %s AND %s
        ORDER BY trade_date, ts_code
    """
    return _normalize_chunk(read_sql(sql, (date_from, date_to), database=DB), cols)


def load_panel_parquet() -> pd.DataFrame:
    path = Path(SW_INDICATOR_L1_PARQUET)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_panel(*, prefer_cache: bool = True) -> pd.DataFrame:
    if prefer_cache:
        panel = load_panel_parquet()
        if not panel.empty:
            return panel
    raise FileNotFoundError(
        f"本地 sw_indicator_l1 不存在: {SW_INDICATOR_L1_PARQUET}\n"
        "请先运行: python scripts/sync_sw_indicator_l1.py"
    )


def _flush_panel(existing: pd.DataFrame, cols: tuple[str, ...]) -> None:
    if existing.empty:
        return
    out = existing[list(cols)].sort_values(["trade_date", "ts_code"]).reset_index(drop=True)
    out.to_parquet(SW_INDICATOR_L1_PARQUET, index=False)
    save_meta(
        {
            "last_trade_date": int(out["trade_date"].max()),
            "first_trade_date": int(out["trade_date"].min()),
            "row_count": int(len(out)),
            "n_industries": int(out["ts_code"].nunique()),
            "columns": list(cols),
            "source": SOURCE_LABEL,
            "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }
    )


def sync_panel(
    *,
    full: bool = False,
    columns: tuple[str, ...] | list[str] | None = None,
    chunk_days: int | None = None,
    sleep_sec: float | None = None,
) -> dict:
    cols = _resolve_columns(columns)
    _ensure_cache_dir()
    meta = load_meta()
    after = None if full else meta.get("last_trade_date")

    if full and Path(SW_INDICATOR_L1_PARQUET).exists():
        Path(SW_INDICATOR_L1_PARQUET).unlink()

    dates = fetch_distinct_dates(after=after)
    if not dates and not full:
        return {"status": "noop", "message": "无新日期", "meta": meta}
    if full and not dates:
        dates = fetch_distinct_dates(after=None)

    existing = pd.DataFrame() if full else load_panel_parquet()
    chunk_size = max(1, int(chunk_days if chunk_days is not None else SW_SYNC_CHUNK_DAYS))
    pause = max(0.0, float(sleep_sec if sleep_sec is not None else SW_SYNC_SLEEP_SEC))
    n_chunks = (len(dates) + chunk_size - 1) // chunk_size if dates else 0
    chunks_fetched = 0
    rows_added = 0

    for i in range(0, len(dates), chunk_size):
        chunk_dates = dates[i : i + chunk_size]
        chunk_idx = i // chunk_size + 1
        df = fetch_chunk(chunk_dates[0], chunk_dates[-1], columns=cols)
        if df.empty:
            if pause > 0:
                time.sleep(pause)
            continue

        chunks_fetched += 1
        rows_added += len(df)
        if existing.empty:
            existing = df
        else:
            existing = pd.concat([existing, df], ignore_index=True)
            existing = existing.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")

        _flush_panel(existing, cols)
        logger.info(
            "[chunk %d/%d] %d~%d +%d 行 · 累计 %d 行 · sleep %.1fs",
            chunk_idx,
            n_chunks,
            chunk_dates[0],
            chunk_dates[-1],
            len(df),
            len(existing),
            pause,
        )
        if pause > 0:
            time.sleep(pause)

    if existing.empty:
        return {"status": "error", "message": "未拉取到任何数据"}

    return {
        "status": "ok",
        "chunks": chunks_fetched,
        "rows_added": rows_added,
        "meta": load_meta(),
    }


def sync_all(
    *,
    full: bool = False,
    columns: tuple[str, ...] | list[str] | None = None,
    chunk_days: int | None = None,
    sleep_sec: float | None = None,
) -> dict:
    sync_result = sync_panel(
        full=full,
        columns=columns,
        chunk_days=chunk_days,
        sleep_sec=sleep_sec,
    )
    if sync_result.get("status") == "error":
        return sync_result
    if sync_result.get("status") == "noop" and not Path(SW_INDICATOR_L1_PARQUET).exists():
        return {"status": "error", "message": "无缓存且无可同步数据"}
    return sync_result


def panel_ready() -> bool:
    return Path(SW_INDICATOR_L1_PARQUET).exists()
