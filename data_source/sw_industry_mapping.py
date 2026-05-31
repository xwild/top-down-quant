"""Tushare 申万一级行业 ↔ 股票 PIT 映射。"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import tushare as ts

from config import SW_L1_STOCK_MAP_PARQUET, TUSHARE_RATE_LIMIT_SLEEP, TUSHARE_TOKEN

logger = logging.getLogger(__name__)


def _pro():
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def fetch_sw_l1_universe() -> pd.DataFrame:
    """申万2021一级行业列表。"""
    pro = _pro()
    for src in ("SW2021", "SW"):
        try:
            df = pro.index_classify(level="L1", src=src)
            time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
            if df is not None and not df.empty:
                df = df.copy()
                if "index_code" in df.columns and "l1_code" not in df.columns:
                    df["l1_code"] = df["index_code"]
                if "industry_name" in df.columns and "l1_name" not in df.columns:
                    df["l1_name"] = df["industry_name"]
                df["l1_code"] = df["l1_code"].astype(str)
                if not df["l1_code"].str.endswith(".SI").all():
                    df["l1_code"] = df["l1_code"].apply(
                        lambda x: x if str(x).endswith(".SI") else f"{str(x).split('.')[0]}.SI"
                    )
                return df[["l1_code", "l1_name"]].drop_duplicates()
        except Exception as exc:
            logger.warning("index_classify src=%s 失败: %s", src, exc)
    return pd.DataFrame(columns=["l1_code", "l1_name"])


def fetch_l1_membership_history(l1_code: str) -> pd.DataFrame:
    """单个申万一级行业成分历史（index_member，含 in/out_date）。"""
    pro = _pro()
    df = pro.index_member(index_code=l1_code)
    time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    stock_col = "con_code" if "con_code" in out.columns else "ts_code"
    out = out.rename(columns={stock_col: "ts_code", "index_code": "l1_code"})
    out["l1_code"] = l1_code
    return out


def build_full_membership() -> pd.DataFrame:
    """拉取全部申万一级行业成分历史并合并。"""
    universe = fetch_sw_l1_universe()
    if universe.empty:
        raise RuntimeError("index_classify 未返回申万一级行业")

    frames: list[pd.DataFrame] = []
    codes = universe["l1_code"].tolist()
    for i, l1_code in enumerate(codes, 1):
        df = fetch_l1_membership_history(l1_code)
        if df.empty:
            logger.warning("[%d/%d] %s 无成分", i, len(codes), l1_code)
            continue
        name_row = universe.loc[universe["l1_code"] == l1_code, "l1_name"]
        l1_name = name_row.iloc[0] if not name_row.empty else ""
        if "l1_name" not in df.columns or df["l1_name"].isna().all():
            df["l1_name"] = l1_name
        frames.append(df)
        logger.info("[%d/%d] %s +%d 行", i, len(codes), l1_code, len(df))

    if not frames:
        return pd.DataFrame()

    merged = pd.concat(frames, ignore_index=True)
    merged["ts_code"] = merged["ts_code"].astype(str)
    merged["l1_code"] = merged["l1_code"].astype(str)
    merged["in_date"] = pd.to_numeric(merged["in_date"], errors="coerce").astype("Int64")
    if "out_date" in merged.columns:
        merged["out_date"] = pd.to_numeric(merged["out_date"], errors="coerce")
    else:
        merged["out_date"] = pd.NA
    if "l1_name" not in merged.columns:
        name_map = universe.set_index("l1_code")["l1_name"].to_dict()
        merged["l1_name"] = merged["l1_code"].map(name_map)

    merged = merged.dropna(subset=["ts_code", "l1_code", "in_date"])
    merged["in_date"] = merged["in_date"].astype(int)
    return merged.sort_values(["ts_code", "in_date"]).reset_index(drop=True)


def save_membership(df: pd.DataFrame) -> Path:
    path = Path(SW_L1_STOCK_MAP_PARQUET)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_membership() -> pd.DataFrame:
    path = Path(SW_L1_STOCK_MAP_PARQUET)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def mapping_ready() -> bool:
    return Path(SW_L1_STOCK_MAP_PARQUET).exists()


def _normalize_out_date(val) -> int | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(int(val)) if not isinstance(val, str) else val.strip()
    if not s or s in ("None", "nan", "20991231", "20990101"):
        return None
    if s.startswith("2099"):
        return None
    try:
        return int(s[:8])
    except ValueError:
        return None


def stock_sw_l1_on_date(
    stock: str,
    record_date: int,
    membership: pd.DataFrame,
) -> str | None:
    """PIT：record_date 当日股票所属申万一级行业代码。"""
    sub = membership.loc[membership["ts_code"] == stock]
    if sub.empty:
        return None
    d = int(record_date)
    for row in sub.itertuples(index=False):
        in_d = int(row.in_date)
        out_d = _normalize_out_date(getattr(row, "out_date", None))
        if in_d <= d and (out_d is None or d <= out_d):
            return str(row.l1_code)
    return None


def build_pit_from_keys(
    keys: pd.DataFrame,
    membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """keys 含 record_date, ts_code；返回 PIT l1_code。"""
    mem = membership if membership is not None else load_membership()
    if mem.empty or keys.empty:
        return pd.DataFrame(columns=["record_date", "ts_code", "l1_code"])

    mem = mem.copy()
    mem["out_date_filled"] = mem["out_date"].apply(
        lambda x: _normalize_out_date(x) or 20991231
    )
    merged = keys[["record_date", "ts_code"]].merge(mem, on="ts_code", how="inner")
    mask = (merged["record_date"] >= merged["in_date"]) & (
        merged["record_date"] <= merged["out_date_filled"]
    )
    hit = merged.loc[mask].sort_values(["record_date", "ts_code", "in_date"])
    return hit.drop_duplicates(["record_date", "ts_code"], keep="last")[
        ["record_date", "ts_code", "l1_code"]
    ].reset_index(drop=True)


def build_pit_stock_industry(
    stocks: list[str] | set[str],
    record_dates: list[int] | set[int],
    membership: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """构建 (record_date, ts_code) -> l1_code 长表。"""
    import itertools

    pairs = [
        {"record_date": int(d), "ts_code": s}
        for d, s in itertools.product(sorted(set(record_dates)), sorted(set(stocks)))
    ]
    if not pairs:
        return pd.DataFrame(columns=["record_date", "ts_code", "l1_code"])
    return build_pit_from_keys(pd.DataFrame(pairs), membership)


def mapping_coverage(panel: pd.DataFrame, pit: pd.DataFrame) -> dict:
    """统计 PIT 映射覆盖率。"""
    if panel.empty:
        return {"coverage": 0.0, "n_mapped": 0, "n_total": 0}
    keys = panel[["record_date", "ts_code"]].drop_duplicates()
    merged = keys.merge(pit, on=["record_date", "ts_code"], how="left")
    n_total = len(merged)
    n_mapped = int(merged["l1_code"].notna().sum())
    return {
        "coverage": round(n_mapped / n_total, 4) if n_total else 0.0,
        "n_mapped": n_mapped,
        "n_total": n_total,
    }
