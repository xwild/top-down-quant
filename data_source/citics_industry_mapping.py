"""中信行业（CITICS）PIT 成分映射：拉取 L1/L2 行业列表及成员股历史并缓存。

数据结构（citics_industry_map.parquet）：
    ts_code     | 股票代码（Tushare 格式，如 600000.SH）
    l1_code     | 中信 L1 行业指数代码（如 CI005001.WI）
    l1_name     | 中信 L1 行业名称
    l2_code     | 中信 L2 行业指数代码（若股票归属 L1 直属则与 l1 相同）
    l2_name     | 中信 L2 行业名称
    in_date     | 纳入日期（YYYYMMDD int）
    out_date    | 移出日期（YYYYMMDD int，NaN 表示当前仍在）
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import tushare as ts

from config import (
    CITICS_INDUSTRY_MAP_PARQUET,
    CITICS_INDUSTRY_META,
    TUSHARE_RATE_LIMIT_SLEEP,
    TUSHARE_TOKEN,
)

logger = logging.getLogger(__name__)

_PARQUET = CITICS_INDUSTRY_MAP_PARQUET
_META = CITICS_INDUSTRY_META

# Tushare index_member 返回的成员列可能叫 con_code 或 ts_code
_MEMBER_COL_CANDIDATES = ("con_code", "ts_code")


def _pro():
    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN 未配置，请在 .env 中设置")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def _ensure_dir() -> None:
    for p in (_PARQUET, _META):
        Path(p).parent.mkdir(parents=True, exist_ok=True)


def _normalize_date(val) -> int | None:
    """将各种日期格式归一化为 YYYYMMDD int，无效值返回 None。"""
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    s = str(int(val)) if not isinstance(val, str) else val.strip()
    if not s or s in ("None", "nan", "") or s.startswith("2099"):
        return None
    try:
        return int(s[:8])
    except ValueError:
        return None


def _member_col(df: pd.DataFrame) -> str:
    for c in _MEMBER_COL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"index_member 返回中找不到成员列，当前列: {list(df.columns)}")


# ── Tushare 拉取 ──────────────────────────────────────────────────────────────

def fetch_citics_hierarchy() -> tuple[pd.DataFrame, pd.DataFrame]:
    """拉取 CITICS L1 和 L2 行业列表。

    Returns:
        (l1_df, l2_df)：各含 index_code, industry_name 两列
    """
    pro = _pro()
    frames: dict[str, pd.DataFrame] = {}
    for level in ("L1", "L2"):
        df = None
        for src in ("CITICS", "CITICS2011"):
            try:
                df = pro.index_classify(level=level, src=src)
                time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
                if df is not None and not df.empty:
                    break
            except Exception as exc:
                logger.warning("index_classify level=%s src=%s 失败: %s", level, src, exc)
        if df is None or df.empty:
            logger.warning("CITICS %s 行业列表为空", level)
            df = pd.DataFrame(columns=["index_code", "industry_name"])
        else:
            # 兼容 index_code / l1_code 列名
            if "index_code" not in df.columns and "l1_code" in df.columns:
                df = df.rename(columns={"l1_code": "index_code"})
            if "industry_name" not in df.columns and "name" in df.columns:
                df = df.rename(columns={"name": "industry_name"})
            df = df[["index_code", "industry_name"]].drop_duplicates()
            df["index_code"] = df["index_code"].astype(str)
        frames[level] = df
        logger.info("CITICS %s: %d 个行业", level, len(df))
    return frames["L1"], frames["L2"]


def fetch_members_for_industry(index_code: str, *, retries: int = 2) -> pd.DataFrame:
    """拉取单个行业的成分股历史。"""
    pro = _pro()
    for attempt in range(retries + 1):
        try:
            df = pro.index_member(index_code=index_code)
            time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
            if df is not None and not df.empty:
                return df.copy()
            return pd.DataFrame()
        except Exception as exc:
            logger.warning(
                "index_member index_code=%s attempt=%d 失败: %s",
                index_code, attempt + 1, exc,
            )
            if attempt < retries:
                time.sleep(TUSHARE_RATE_LIMIT_SLEEP * 3)
    return pd.DataFrame()


def _normalize_members(
    df: pd.DataFrame,
    l2_code: str,
    l2_name: str,
    l1_code: str,
    l1_name: str,
) -> pd.DataFrame:
    """规范化成分股 DataFrame，填入行业代码/名称信息。"""
    if df.empty:
        return pd.DataFrame()
    mc = _member_col(df)
    out = df[[mc]].rename(columns={mc: "ts_code"}).copy()
    out["ts_code"] = out["ts_code"].astype(str).str.strip()
    out = out[out["ts_code"].str.len() > 0].copy()

    # 日期处理
    for src_col, tgt_col in [("in_date", "in_date"), ("out_date", "out_date")]:
        if src_col in df.columns:
            out[tgt_col] = df[src_col].apply(_normalize_date)
        else:
            out[tgt_col] = None

    out = out.dropna(subset=["ts_code", "in_date"])
    out["in_date"] = out["in_date"].astype(int)

    out["l2_code"] = l2_code
    out["l2_name"] = l2_name
    out["l1_code"] = l1_code
    out["l1_name"] = l1_name
    return out[["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]]


# ── 构建与持久化 ──────────────────────────────────────────────────────────────

def build_full_membership() -> pd.DataFrame:
    """拉取全部 CITICS L1 + L2 成分历史并合并为宽表。"""
    l1_df, l2_df = fetch_citics_hierarchy()

    # 建立 L2 → L1 映射（通过 Tushare index_classify parent_code 字段，若无则猜测）
    # 若 l2_df 含 parent_code 列则直接用
    parent_map: dict[str, tuple[str, str]] = {}  # l2_code → (l1_code, l1_name)
    if not l2_df.empty:
        if "parent_code" in l2_df.columns:
            l1_lookup = (
                l1_df.set_index("index_code")["industry_name"].to_dict()
                if not l1_df.empty else {}
            )
            for _, row in l2_df.iterrows():
                pc = str(row.get("parent_code", "") or "")
                l1_name = l1_lookup.get(pc, "")
                parent_map[str(row["index_code"])] = (pc, l1_name)

    frames: list[pd.DataFrame] = []
    total_l1 = len(l1_df)
    total_l2 = len(l2_df)

    # ① 处理 L2 行业成分
    for i, row in enumerate(l2_df.itertuples(index=False), 1):
        l2_code = str(row.index_code)
        l2_name = str(row.industry_name)
        l1_code, l1_name = parent_map.get(l2_code, ("", ""))

        df = fetch_members_for_industry(l2_code)
        if df.empty:
            logger.warning("[L2 %d/%d] %s(%s) 无成分", i, total_l2, l2_name, l2_code)
            continue
        norm = _normalize_members(df, l2_code, l2_name, l1_code, l1_name)
        if not norm.empty:
            frames.append(norm)
            logger.info("[L2 %d/%d] %s +%d 条", i, total_l2, l2_name, len(norm))

    # ② 处理 L1 行业成分（补充 L2 未覆盖的股票）
    for i, row in enumerate(l1_df.itertuples(index=False), 1):
        l1_code = str(row.index_code)
        l1_name = str(row.industry_name)
        df = fetch_members_for_industry(l1_code)
        if df.empty:
            logger.warning("[L1 %d/%d] %s(%s) 无成分", i, total_l1, l1_name, l1_code)
            continue
        # L1 成员：l2 字段与 l1 相同（表示直属 L1 层）
        norm = _normalize_members(df, l1_code, l1_name, l1_code, l1_name)
        if not norm.empty:
            frames.append(norm)
            logger.info("[L1 %d/%d] %s +%d 条", i, total_l1, l1_name, len(norm))

    if not frames:
        return pd.DataFrame(
            columns=["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]
        )

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["ts_code", "l2_code", "in_date"], keep="last")
    return merged.sort_values(["l2_code", "ts_code", "in_date"]).reset_index(drop=True)


def save_membership(df: pd.DataFrame) -> None:
    _ensure_dir()
    df.to_parquet(_PARQUET, index=False)
    meta = {
        "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "rows": len(df),
        "n_stocks": int(df["ts_code"].nunique()),
        "n_l2_industries": int(df["l2_code"].nunique()),
        "n_l1_industries": int(df["l1_code"].nunique()),
    }
    Path(_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("已保存 CITICS 映射: %d 行，%d 只股票，%d 个 L2 行业", len(df), meta["n_stocks"], meta["n_l2_industries"])


def load_membership() -> pd.DataFrame:
    if not Path(_PARQUET).exists():
        return pd.DataFrame(
            columns=["ts_code", "l1_code", "l1_name", "l2_code", "l2_name", "in_date", "out_date"]
        )
    return pd.read_parquet(_PARQUET)


def mapping_ready() -> bool:
    return Path(_PARQUET).exists() and Path(_PARQUET).stat().st_size > 0


def load_meta() -> dict:
    try:
        return json.loads(Path(_META).read_text(encoding="utf-8"))
    except OSError:
        return {}


# ── PIT 查询接口 ──────────────────────────────────────────────────────────────

def get_stocks_in_industry(
    industry_name: str,
    date: int,
    membership: pd.DataFrame,
) -> list[str]:
    """PIT：返回 date 当日属于指定行业的股票列表。

    Args:
        industry_name: 行业名称（中文），优先匹配 L2，再匹配 L1
        date:          查询日期，YYYYMMDD int
        membership:    load_membership() 返回的 DataFrame

    Returns:
        股票代码列表（Tushare 格式），空列表表示未找到或无成分
    """
    if membership.empty:
        return []

    # 优先 L2 精确匹配
    sub = membership[membership["l2_name"] == industry_name]
    if sub.empty:
        # 再尝试 L1
        sub = membership[membership["l1_name"] == industry_name]
    if sub.empty:
        logger.debug("行业 '%s' 在 CITICS 映射中未找到", industry_name)
        return []

    # PIT 过滤
    d = int(date)
    out_filled = sub["out_date"].apply(lambda x: int(x) if pd.notna(x) and x else 99991231)
    mask = (sub["in_date"] <= d) & (out_filled >= d)
    return sub.loc[mask, "ts_code"].unique().tolist()


def get_industry_code(
    industry_name: str,
    membership: pd.DataFrame,
    prefer_level: str = "L2",
) -> str | None:
    """通过行业名称反查行业指数代码。

    Args:
        prefer_level: "L2" 或 "L1"
    """
    if membership.empty:
        return None
    if prefer_level == "L2":
        rows = membership[membership["l2_name"] == industry_name]
        if not rows.empty:
            return str(rows["l2_code"].iloc[0])
        rows = membership[membership["l1_name"] == industry_name]
        if not rows.empty:
            return str(rows["l1_code"].iloc[0])
    else:
        rows = membership[membership["l1_name"] == industry_name]
        if not rows.empty:
            return str(rows["l1_code"].iloc[0])
        rows = membership[membership["l2_name"] == industry_name]
        if not rows.empty:
            return str(rows["l2_code"].iloc[0])
    return None


def list_industry_names(membership: pd.DataFrame) -> dict[str, list[str]]:
    """返回所有可用行业名称，按 L1/L2 分类。"""
    if membership.empty:
        return {"L1": [], "L2": []}
    return {
        "L1": sorted(membership["l1_name"].dropna().unique().tolist()),
        "L2": sorted(membership["l2_name"].dropna().unique().tolist()),
    }


def build_pit_stocks_by_date(
    schedule_industries: list[str],
    schedule_dates: list[int],
    membership: pd.DataFrame,
) -> dict[tuple[int, str], list[str]]:
    """批量构建 (date, industry_name) → stock_list 映射，避免重复查询。"""
    result: dict[tuple[int, str], list[str]] = {}
    for d in schedule_dates:
        for name in schedule_industries:
            result[(d, name)] = get_stocks_in_industry(name, d, membership)
    return result
