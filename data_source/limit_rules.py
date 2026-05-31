"""A 股涨跌停阈值：按板块与 ST 状态区分。

规则（名义涨跌幅 → 判定阈值 = 名义 - 0.5%，与 Qlib limit_threshold 一致）：
    - 主板（沪 60/601/603/605、深 00/001）：10% → 9.5%
    - 创业板（300/301）、科创板（688/689）：20% → 19.5%
    - 北交所（BJ / 8、4、92 开头）：30% → 29.5%
    - ST / *ST（任意板块）：5% → 4.5%，优先于板块规则

ST 状态来自 Tushare ``namechange`` 历史简称（带本地缓存）。
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_CACHE_DIR, TUSHARE_RATE_LIMIT_SLEEP

logger = logging.getLogger(__name__)

ST_INTERVALS_CACHE = DATA_CACHE_DIR / "st_name_intervals.parquet"
ST_CHECKED_CACHE = DATA_CACHE_DIR / "st_checked_codes.txt"  # 已向 Tushare 查过的全部股票（含无 ST）

# 内存级 ST 区间缓存（全量加载一次后驻留，避免每次调仓日重复读盘/请求）
_ST_INTERVALS_MEM: pd.DataFrame | None = None
_ST_INTERVALS_MEM_CODES: frozenset[str] = frozenset()  # 有 ST 记录的股票
_ST_CHECKED_CODES: frozenset[str] = frozenset()         # 已向 Tushare 查询过的全部股票（含无 ST 的）


def _load_checked_codes() -> frozenset[str]:
    """从磁盘加载「已检查过的股票」集合。"""
    if not ST_CHECKED_CACHE.exists():
        return frozenset()
    try:
        return frozenset(ST_CHECKED_CACHE.read_text(encoding="utf-8").splitlines())
    except Exception:
        return frozenset()


def _save_checked_codes(codes: frozenset[str]) -> None:
    """将「已检查过的股票」集合持久化到磁盘。"""
    try:
        ST_CHECKED_CACHE.write_text("\n".join(sorted(codes)), encoding="utf-8")
    except Exception:
        pass

# 名义涨跌幅
LIMIT_PCT_MAIN = 0.10
LIMIT_PCT_GROWTH = 0.20   # 创业板、科创板
LIMIT_PCT_BSE = 0.30        # 北交所
LIMIT_PCT_ST = 0.05

# 判定容差（避免四舍五入误差）
LIMIT_EPS = 0.005


def is_st_stock_name(name: str) -> bool:
    """简称是否处于 ST / *ST 等特殊处理状态。"""
    if not name or not str(name).strip():
        return False
    u = str(name).strip().upper()
    return bool(
        re.match(r"^(\*ST|ST|SST|S\*ST)", u)
        or u.startswith("*ST")
        or (u.startswith("ST") and len(u) > 2)
    )


def board_limit_pct(ts_code: str) -> float:
    """根据代码推断板块名义涨跌停幅度（不含 ST）。"""
    code, _, exch = ts_code.partition(".")
    code = code.strip()
    exch = exch.upper()

    if exch == "BJ" or code.startswith(("8", "4", "92")):
        return LIMIT_PCT_BSE
    if code.startswith(("688", "689")):
        return LIMIT_PCT_GROWTH
    if code.startswith(("300", "301")):
        return LIMIT_PCT_GROWTH
    return LIMIT_PCT_MAIN


def limit_threshold_from_pct(nominal_pct: float) -> float:
    return nominal_pct - LIMIT_EPS


def effective_limit_threshold(ts_code: str, *, is_st: bool = False) -> float:
    pct = LIMIT_PCT_ST if is_st else board_limit_pct(ts_code)
    return limit_threshold_from_pct(pct)


def threshold_series_for_codes(
    ts_codes: list[str] | pd.Index,
    st_flags: pd.Series | None = None,
) -> pd.Series:
    """每只股票静态阈值（无 ST 或 ST 为常数时使用）。"""
    codes = list(ts_codes)
    st_flags = st_flags if st_flags is not None else pd.Series(False, index=codes)
    return pd.Series(
        {
            code: effective_limit_threshold(code, is_st=bool(st_flags.get(code, False)))
            for code in codes
        },
        dtype=float,
    )


def build_limit_threshold_matrix(
    close: pd.DataFrame,
    st_mask: pd.DataFrame | None = None,
    uniform_threshold: float | None = None,
) -> pd.DataFrame:
    """构建与 close 同形的涨跌停判定阈值矩阵。"""
    if uniform_threshold is not None:
        return pd.DataFrame(uniform_threshold, index=close.index, columns=close.columns)

    base = threshold_series_for_codes(close.columns)
    matrix = pd.DataFrame(
        np.tile(base.values, (len(close.index), 1)),
        index=close.index,
        columns=close.columns,
    )

    if st_mask is not None:
        st_aligned = st_mask.reindex(index=close.index, columns=close.columns).fillna(False)
        st_threshold = limit_threshold_from_pct(LIMIT_PCT_ST)
        matrix = matrix.where(~st_aligned, st_threshold)

    return matrix


def load_st_intervals(ts_codes: list[str] | pd.Index, *, force: bool = False) -> pd.DataFrame:
    """加载 ST 简称生效区间：columns=[ts_code, start_date, end_date]。

    优先使用模块级内存缓存（由 prefetch_st_intervals 预热），
    避免每次调仓日重复读盘或请求 Tushare。
    """
    global _ST_INTERVALS_MEM, _ST_INTERVALS_MEM_CODES, _ST_CHECKED_CODES
    codes = sorted(set(ts_codes))
    code_set = frozenset(codes)

    # 内存缓存命中：所有 codes 已被检查过（含无 ST 记录的股票）
    if not force and _ST_INTERVALS_MEM is not None and code_set <= _ST_CHECKED_CODES:
        if _ST_INTERVALS_MEM.empty:
            return _ST_INTERVALS_MEM
        return _ST_INTERVALS_MEM[_ST_INTERVALS_MEM["ts_code"].isin(codes)].copy()

    # 加载磁盘「已检查」缓存，补充内存
    disk_checked = _load_checked_codes()
    if disk_checked:
        _ST_CHECKED_CODES = _ST_CHECKED_CODES | disk_checked

    if not force and _ST_INTERVALS_MEM is not None and code_set <= _ST_CHECKED_CODES:
        if _ST_INTERVALS_MEM.empty:
            return _ST_INTERVALS_MEM
        return _ST_INTERVALS_MEM[_ST_INTERVALS_MEM["ts_code"].isin(codes)].copy()

    if not force and ST_INTERVALS_CACHE.exists():
        cached = pd.read_parquet(ST_INTERVALS_CACHE)
        cached["start_date"] = pd.to_datetime(cached["start_date"])
        if "end_date" in cached.columns:
            cached["end_date"] = pd.to_datetime(cached["end_date"])
        # missing = 既不在 ST 记录里、也没在「已检查」集合里的
        already_checked = set(cached["ts_code"]) | _ST_CHECKED_CODES
        missing = [c for c in codes if c not in already_checked]
        if not missing:
            # 全部已检查（有 ST 的在 cached，无 ST 的在 checked），更新内存
            _ST_INTERVALS_MEM = cached.copy()
            _ST_INTERVALS_MEM_CODES = frozenset(cached["ts_code"].unique())
            _ST_CHECKED_CODES = _ST_CHECKED_CODES | code_set
            return cached[cached["ts_code"].isin(codes)].copy()

    new_rows = _fetch_st_intervals(missing if ST_INTERVALS_CACHE.exists() and not force else codes)
    if ST_INTERVALS_CACHE.exists() and not force and missing:
        cached = pd.read_parquet(ST_INTERVALS_CACHE)
        cached["start_date"] = pd.to_datetime(cached["start_date"])
        if "end_date" in cached.columns:
            cached["end_date"] = pd.to_datetime(cached["end_date"])
        combined = pd.concat([cached, new_rows], ignore_index=True)
    else:
        combined = new_rows

    if not combined.empty:
        combined = combined.drop_duplicates(subset=["ts_code", "start_date"]).sort_values(
            ["ts_code", "start_date"]
        )
        combined.to_parquet(ST_INTERVALS_CACHE, index=False)

    # 更新内存缓存（_ST_CHECKED_CODES 包含所有已查询过的 codes，不管有无 ST 记录）
    _ST_INTERVALS_MEM = combined.copy() if not combined.empty else pd.DataFrame(columns=["ts_code", "start_date", "end_date"])
    _ST_INTERVALS_MEM_CODES = frozenset(combined["ts_code"].unique()) if not combined.empty else frozenset()
    _ST_CHECKED_CODES = _ST_CHECKED_CODES | frozenset(codes)
    # 持久化「已检查」集合，供下次进程启动时复用
    _save_checked_codes(_ST_CHECKED_CODES)

    if combined.empty:
        return combined
    return combined[combined["ts_code"].isin(codes)].copy()


def prefetch_st_intervals(ts_codes: list[str] | pd.Index, *, force: bool = False) -> None:
    """一次性预加载所有候选股票的 ST 区间到内存，供后续回测复用。

    在运行任何需要 ST 过滤的回测前调用此函数，可避免每次调仓日重复读盘/请求。
    _ST_CHECKED_CODES 会记录所有已查询过的股票（含从未 ST 的），保证后续缓存命中。
    """
    global _ST_INTERVALS_MEM, _ST_INTERVALS_MEM_CODES, _ST_CHECKED_CODES
    all_codes = sorted(set(ts_codes))

    # 先从磁盘加载已检查集合，计算真正需要 Tushare 拉取的部分
    disk_checked = _load_checked_codes()
    _ST_CHECKED_CODES = _ST_CHECKED_CODES | disk_checked
    truly_missing = [c for c in all_codes if c not in _ST_CHECKED_CODES]

    if not truly_missing and ST_INTERVALS_CACHE.exists() and not force:
        # 全部已在磁盘缓存，直接加载到内存
        logger.info("ST 区间全部命中磁盘缓存（%d 只已检查），直接加载…", len(all_codes))
        cached = pd.read_parquet(ST_INTERVALS_CACHE)
        cached["start_date"] = pd.to_datetime(cached["start_date"])
        if "end_date" in cached.columns:
            cached["end_date"] = pd.to_datetime(cached["end_date"])
        _ST_INTERVALS_MEM = cached
        _ST_INTERVALS_MEM_CODES = frozenset(cached["ts_code"].unique())
        _ST_CHECKED_CODES = _ST_CHECKED_CODES | frozenset(all_codes)
    else:
        logger.info("预加载 ST 区间（%d 只，其中 %d 只需从 Tushare 获取）…", len(all_codes), len(truly_missing))
        intervals = load_st_intervals(all_codes, force=force)
        _ST_INTERVALS_MEM = intervals.copy() if not intervals.empty else pd.DataFrame(columns=["ts_code", "start_date", "end_date"])
        _ST_INTERVALS_MEM_CODES = frozenset(intervals["ts_code"].unique()) if not intervals.empty else frozenset()
        _ST_CHECKED_CODES = _ST_CHECKED_CODES | frozenset(all_codes)
        _save_checked_codes(_ST_CHECKED_CODES)

    logger.info(
        "ST 区间预加载完成：%d 条记录 · %d 只有 ST 记录 · %d 只已检查",
        len(_ST_INTERVALS_MEM) if _ST_INTERVALS_MEM is not None else 0,
        len(_ST_INTERVALS_MEM_CODES),
        len(_ST_CHECKED_CODES),
    )


def build_st_mask(close: pd.DataFrame, *, force_refresh: bool = False) -> pd.DataFrame:
    """按交易日 × 股票构建 ST 状态掩码。"""
    intervals = load_st_intervals(close.columns, force=force_refresh)
    mask = pd.DataFrame(False, index=close.index, columns=close.columns)

    if intervals.empty:
        return mask

    for code in close.columns:
        sub = intervals[intervals["ts_code"] == code]
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            start = pd.Timestamp(row["start_date"])
            end = row["end_date"]
            end = pd.Timestamp(end) if pd.notna(end) else close.index.max()
            in_range = (close.index >= start) & (close.index <= end)
            mask.loc[in_range, code] = True

    return mask


def _fetch_st_intervals(ts_codes: list[str]) -> pd.DataFrame:
    if not ts_codes:
        return pd.DataFrame(columns=["ts_code", "start_date", "end_date"])

    try:
        import tushare as ts
        from config import TUSHARE_TOKEN

        if not TUSHARE_TOKEN:
            logger.warning("未配置 TUSHARE_TOKEN，无法拉取 ST 历史，仅按板块区分涨跌停")
            return pd.DataFrame(columns=["ts_code", "start_date", "end_date"])

        ts.set_token(TUSHARE_TOKEN)
        pro = ts.pro_api()
    except Exception as exc:
        logger.warning("Tushare 初始化失败，ST 涨跌停规则不可用: %s", exc)
        return pd.DataFrame(columns=["ts_code", "start_date", "end_date"])

    rows: list[dict] = []
    for i, code in enumerate(ts_codes):
        try:
            df = pro.namechange(ts_code=code, fields="ts_code,name,start_date,end_date")
            time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        except Exception as exc:
            logger.debug("namechange %s 失败: %s", code, exc)
            continue

        if df is None or df.empty:
            continue

        in_st = False
        st_start: pd.Timestamp | None = None
        for _, rec in df.sort_values("start_date").iterrows():
            name = str(rec.get("name", ""))
            start = pd.to_datetime(rec.get("start_date"), errors="coerce")
            end = pd.to_datetime(rec.get("end_date"), errors="coerce")
            if pd.isna(start):
                continue

            now_st = is_st_stock_name(name)
            if now_st and not in_st:
                in_st = True
                st_start = start
            elif not now_st and in_st:
                rows.append({"ts_code": code, "start_date": st_start, "end_date": end})
                in_st = False
                st_start = None

        if in_st and st_start is not None:
            rows.append({"ts_code": code, "start_date": st_start, "end_date": pd.NaT})

        if (i + 1) % 50 == 0:
            logger.info("ST 简称区间拉取进度 %d / %d", i + 1, len(ts_codes))

    if not rows:
        return pd.DataFrame(columns=["ts_code", "start_date", "end_date"])
    return pd.DataFrame(rows)


def describe_limit_rules(ts_codes: list[str] | pd.Index) -> pd.DataFrame:
    """汇总各代码板块与名义涨跌幅（调试 / 文档用）。"""
    codes = list(ts_codes)
    return pd.DataFrame(
        {
            "ts_code": codes,
            "board_limit_pct": [board_limit_pct(c) for c in codes],
            "threshold": [effective_limit_threshold(c) for c in codes],
        }
    )
