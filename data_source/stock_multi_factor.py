"""A 股 stock_multi_factor：分块 MySQL 同步 + 本地 parquet 缓存。"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import (
    STOCK_MF_A_META,
    STOCK_MF_A_PARQUET,
    STOCK_MF_SYNC_CHUNK_DAYS,
    STOCK_MF_SYNC_MAX_CONCURRENCY,
    STOCK_MF_SYNC_SLEEP_SEC,
    STYLE_FACTOR_COLUMNS,
)
from data_source.zc_mysql import read_sql

logger = logging.getLogger(__name__)

DB = "structured_data"
TABLE = "stock_multi_factor"
ASSET_TYPE = "A"
SOURCE_LABEL = "structured_data.stock_multi_factor (A股)"

# 逻辑列名 -> MySQL 列名
DB_COLUMNS: dict[str, str] = {
    "ts_code": "TS_CODE",
    "record_date": "RECORD_DATE",
    "size": "SIZE",
    "momentum": "MOMENTUM",
    "growth": "GROWTH",
    "liquidity": "LIQUIDITY",
    "volatility": "VOLATILITY",
    "earning": "EARNING",
    "dividend": "DIVIDEND",
    "current_return": "CURRENT_RETURN",
}

DEFAULT_SYNC_COLUMNS: tuple[str, ...] = (
    "ts_code",
    "record_date",
    *STYLE_FACTOR_COLUMNS,
    "current_return",
)

_KEY_COLS = frozenset({"ts_code", "record_date"})


def _ensure_cache_dir() -> None:
    for p in (STOCK_MF_A_PARQUET, STOCK_MF_A_META):
        Path(p).parent.mkdir(parents=True, exist_ok=True)


def _resolve_columns(columns: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    cols = tuple(columns) if columns else DEFAULT_SYNC_COLUMNS
    unknown = [c for c in cols if c not in DB_COLUMNS]
    if unknown:
        raise ValueError(f"未知列: {unknown}，可选: {list(DB_COLUMNS)}")
    if "ts_code" not in cols or "record_date" not in cols:
        raise ValueError("columns 必须包含 ts_code 与 record_date")
    return cols


def _select_sql(columns: tuple[str, ...]) -> str:
    return ", ".join(DB_COLUMNS[c] for c in columns)


def load_meta() -> dict:
    try:
        return json.loads(Path(STOCK_MF_A_META).read_text(encoding="utf-8"))
    except OSError:
        return {}


def save_meta(meta: dict) -> None:
    _ensure_cache_dir()
    Path(STOCK_MF_A_META).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_chunk(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=list(columns))
    rename = {DB_COLUMNS[c]: c for c in columns}
    df = df.rename(columns=rename)
    df["record_date"] = df["record_date"].astype(int)
    for col in columns:
        if col in _KEY_COLS:
            continue
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[list(columns)]


def fetch_distinct_dates(*, after: int | None = None) -> list[int]:
    """从 MySQL 拉取 A 股可用交易日列表。"""
    sql = f"""
        SELECT DISTINCT RECORD_DATE AS d
        FROM {TABLE}
        WHERE ASSET_TYPE = %s
    """
    params: list = [ASSET_TYPE]
    if after is not None:
        sql += " AND RECORD_DATE > %s"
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
    """从 MySQL 拉取指定日期区间的面板（仅 SELECT 所需列）。"""
    cols = _resolve_columns(columns)
    sql = f"""
        SELECT {_select_sql(cols)}
        FROM {TABLE}
        WHERE ASSET_TYPE = %s AND RECORD_DATE BETWEEN %s AND %s
        ORDER BY RECORD_DATE, TS_CODE
    """
    return _normalize_chunk(read_sql(sql, (ASSET_TYPE, date_from, date_to), database=DB), cols)


def load_panel_parquet() -> pd.DataFrame:
    """读取本地 parquet 缓存；不存在时返回空 DataFrame。"""
    path = Path(STOCK_MF_A_PARQUET)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def load_panel(*, prefer_cache: bool = True) -> pd.DataFrame:
    """加载 A 股风格因子面板，默认只读本地缓存。"""
    if prefer_cache:
        panel = load_panel_parquet()
        if not panel.empty:
            return panel
    raise FileNotFoundError(
        f"本地 panel 不存在: {STOCK_MF_A_PARQUET}\n"
        "请先运行: python scripts/sync_stock_multi_factor.py"
    )


def style_factor_columns() -> tuple[str, ...]:
    """风格因子列（不含 current_return）。"""
    meta = load_meta()
    cols = meta.get("columns") or list(DEFAULT_SYNC_COLUMNS)
    return tuple(c for c in cols if c in STYLE_FACTOR_COLUMNS)


def _flush_panel(existing: pd.DataFrame, cols: tuple[str, ...]) -> None:
    if existing.empty:
        return
    out = existing[list(cols)].sort_values(["record_date", "ts_code"]).reset_index(drop=True)
    out.to_parquet(STOCK_MF_A_PARQUET, index=False)
    save_meta(
        {
            "last_record_date": int(out["record_date"].max()),
            "first_record_date": int(out["record_date"].min()),
            "row_count": int(len(out)),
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
    """增量或全量同步 MySQL -> 本地 parquet（串行分块 + 块间 sleep + checkpoint）。"""
    if STOCK_MF_SYNC_MAX_CONCURRENCY != 1:
        logger.warning(
            "STOCK_MF_SYNC_MAX_CONCURRENCY=%s，MySQL 同步仍强制串行执行",
            STOCK_MF_SYNC_MAX_CONCURRENCY,
        )

    cols = _resolve_columns(columns)
    _ensure_cache_dir()
    meta = load_meta()
    after = None if full else meta.get("last_record_date")

    if full and Path(STOCK_MF_A_PARQUET).exists():
        Path(STOCK_MF_A_PARQUET).unlink()

    dates = fetch_distinct_dates(after=after)
    if not dates and not full:
        return {"status": "noop", "message": "无新日期", "meta": meta}

    if full and not dates:
        dates = fetch_distinct_dates(after=None)

    existing = pd.DataFrame() if full else load_panel_parquet()
    if not existing.empty and full:
        existing = existing.reindex(columns=list(cols), copy=False)

    chunk_size = max(1, int(chunk_days if chunk_days is not None else STOCK_MF_SYNC_CHUNK_DAYS))
    pause = max(0.0, float(sleep_sec if sleep_sec is not None else STOCK_MF_SYNC_SLEEP_SEC))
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
            existing = existing.drop_duplicates(subset=["ts_code", "record_date"], keep="last")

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

    new_meta = load_meta()
    return {
        "status": "ok",
        "chunks": chunks_fetched,
        "rows_added": rows_added,
        "meta": new_meta,
    }


def sync_all(
    *,
    full: bool = False,
    columns: tuple[str, ...] | list[str] | None = None,
    chunk_days: int | None = None,
    sleep_sec: float | None = None,
) -> dict:
    """同步 MySQL 数据到本地 parquet。"""
    sync_result = sync_panel(
        full=full,
        columns=columns,
        chunk_days=chunk_days,
        sleep_sec=sleep_sec,
    )
    if sync_result.get("status") == "error":
        return sync_result
    if sync_result.get("status") == "noop" and not Path(STOCK_MF_A_PARQUET).exists():
        return {"status": "error", "message": "无缓存且无可同步数据"}
    return sync_result


def panel_ready() -> bool:
    return Path(STOCK_MF_A_PARQUET).exists()


def factor_columns() -> tuple[str, ...]:
    meta = load_meta()
    cols = meta.get("columns")
    if cols:
        return tuple(c for c in cols if c not in _KEY_COLS)
    return tuple(c for c in DEFAULT_SYNC_COLUMNS if c not in _KEY_COLS)
