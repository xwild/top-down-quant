"""Qlib 数据存储模块。

将本地 Parquet 缓存（OHLCV、stock_multi_factor、sw_indicator_l1）转换为
Qlib .day.bin 二进制格式，支持批量写入与增量更新。

目录结构：
    data/qlib_data/
    ├── sync_meta.json              # 同步元数据（checkpoint）
    ├── calendars/day.txt           # 全局交易日历
    ├── instruments/all.txt         # 股票列表（symbol, start, end）
    └── features/
        ├── sh600000/
        │   ├── open.day.bin        # OHLCV
        │   ├── close.day.bin
        │   ├── high.day.bin
        │   ├── low.day.bin
        │   ├── volume.day.bin
        │   ├── amount.day.bin
        │   ├── factor.day.bin      # 复权因子（暂填 1.0）
        │   ├── size.day.bin        # 风格因子
        │   ├── momentum.day.bin
        │   ├── growth.day.bin
        │   ├── liquidity.day.bin
        │   ├── volatility.day.bin
        │   ├── earning.day.bin
        │   ├── dividend.day.bin
        │   ├── sw_rsi.day.bin      # 行业因子
        │   ├── sw_return.day.bin
        │   ├── sw_volatility.day.bin
        │   ├── sw_beta.day.bin
        │   └── sw_info_ratio.day.bin
        └── sz000001/
            └── ...

Bin 文件格式（与 Qlib 官方兼容）：
    [start_index: float32] [value_0: float32] [value_1: float32] ...
    start_index 是该股票首个数据日在全局日历中的偏移索引。
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import (
    DATA_CACHE_DIR,
    QLIB_DATA_DIR,
    QLIB_META_PATH,
    BENCHMARK_CODE,
    STYLE_FACTOR_COLUMNS,
    SW_CORE_INDUSTRY_FACTOR_COLUMNS,
)

logger = logging.getLogger(__name__)

# ── 字段常量 ───────────────────────────────────────────────────────────────────

OHLCV_FIELDS = ("open", "close", "high", "low", "volume", "amount", "factor")
STYLE_FACTOR_FIELDS: tuple[str, ...] = STYLE_FACTOR_COLUMNS
INDUSTRY_FACTOR_FIELDS: tuple[str, ...] = SW_CORE_INDUSTRY_FACTOR_COLUMNS

# Tushare daily 列名 -> Qlib 字段名
_TUSHARE_TO_QLIB_COL = {
    "open": "open",
    "close": "close",
    "high": "high",
    "low": "low",
    "vol": "volume",
    "amount": "amount",
}


# ── 代码格式转换 ───────────────────────────────────────────────────────────────
# 统一使用 data_source.symbol，此处保留别名供向后兼容
from data_source.symbol import ts_to_qlib as ts_code_to_qlib_symbol  # noqa: E402
from data_source.symbol import qlib_to_ts as qlib_symbol_to_ts_code  # noqa: E402


# ── 全局日历 ──────────────────────────────────────────────────────────────────

def read_calendar(qlib_dir: Path) -> list[str]:
    """读取全局日历，返回 YYYY-MM-DD 字符串列表（升序）。"""
    cal_path = qlib_dir / "calendars" / "day.txt"
    if not cal_path.exists():
        return []
    lines = [l.strip() for l in cal_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines


def write_calendar(dates: list[str], qlib_dir: Path) -> None:
    """将 YYYY-MM-DD 字符串列表写入日历文件（去重排序）。"""
    cal_dir = qlib_dir / "calendars"
    cal_dir.mkdir(parents=True, exist_ok=True)
    unique = sorted(set(dates))
    (cal_dir / "day.txt").write_text("\n".join(unique) + "\n", encoding="utf-8")
    logger.info("日历已写入：%d 个交易日", len(unique))


def extend_calendar(new_dates: list[str], qlib_dir: Path) -> list[str]:
    """将新交易日合并到现有日历，返回合并后的完整日历。"""
    existing = read_calendar(qlib_dir)
    merged = sorted(set(existing) | set(new_dates))
    write_calendar(merged, qlib_dir)
    return merged


def date_to_idx(calendar: list[str]) -> dict[str, int]:
    """日历日期 -> 全局索引映射。"""
    return {d: i for i, d in enumerate(calendar)}


# ── Instruments ───────────────────────────────────────────────────────────────

def read_instruments(qlib_dir: Path) -> dict[str, dict]:
    """读取 instruments/all.txt，返回 {symbol: {start, end}} 字典。"""
    inst_path = qlib_dir / "instruments" / "all.txt"
    if not inst_path.exists():
        return {}
    result: dict[str, dict] = {}
    for line in inst_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            result[parts[0]] = {"start": parts[1], "end": parts[2]}
    return result


def write_instruments(symbol_info: dict[str, dict], qlib_dir: Path) -> None:
    """写入 instruments/all.txt。symbol_info: {symbol: {start, end}}"""
    inst_dir = qlib_dir / "instruments"
    inst_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{sym}\t{info['start']}\t{info['end']}"
        for sym, info in sorted(symbol_info.items())
    ]
    (inst_dir / "all.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Instruments 已写入：%d 只标的", len(symbol_info))


def update_instruments(new_info: dict[str, dict], qlib_dir: Path) -> None:
    """合并更新 instruments（仅更新 end_date，新标的追加）。"""
    existing = read_instruments(qlib_dir)
    for sym, info in new_info.items():
        if sym in existing:
            existing[sym]["end"] = max(existing[sym]["end"], info["end"])
            existing[sym]["start"] = min(existing[sym]["start"], info["start"])
        else:
            existing[sym] = info
    write_instruments(existing, qlib_dir)


# ── Bin 文件读写 ───────────────────────────────────────────────────────────────

def read_bin(bin_path: Path) -> tuple[int, np.ndarray]:
    """读取 .day.bin，返回 (start_index, values_array)。"""
    if not bin_path.exists():
        return 0, np.array([], dtype=np.float32)
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if len(raw) < 1:
        return 0, np.array([], dtype=np.float32)
    start_idx = int(raw[0])
    return start_idx, raw[1:]


def write_bin(bin_path: Path, start_idx: int, values: np.ndarray) -> None:
    """写入 .day.bin 文件（完整覆盖写）。"""
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.empty(len(values) + 1, dtype=np.float32)
    arr[0] = np.float32(start_idx)
    arr[1:] = values.astype(np.float32)
    arr.tofile(str(bin_path))


def write_symbol_field(
    symbol: str,
    field: str,
    cal_idx: dict[str, int],
    calendar: list[str],
    dated_values: dict[str, float],
    qlib_dir: Path,
) -> None:
    """将单只股票单个字段写入 bin 文件（全量覆盖）。

    Args:
        symbol: Qlib 格式代码（小写，如 sz000001）
        field: 字段名（如 close）
        cal_idx: 日历日期 -> 索引映射
        calendar: 全局日历列表
        dated_values: {YYYY-MM-DD: value} 映射
        qlib_dir: Qlib 根目录
    """
    if not dated_values:
        return
    dates_present = sorted(dated_values.keys())
    first_date = dates_present[0]
    last_date = dates_present[-1]
    if first_date not in cal_idx or last_date not in cal_idx:
        return
    start_idx = cal_idx[first_date]
    end_idx = cal_idx[last_date]
    n = end_idx - start_idx + 1
    values = np.full(n, np.nan, dtype=np.float32)
    for d, v in dated_values.items():
        if d in cal_idx:
            pos = cal_idx[d] - start_idx
            if 0 <= pos < n:
                values[pos] = float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan
    bin_path = qlib_dir / "features" / symbol / f"{field}.day.bin"
    write_bin(bin_path, start_idx, values)


def append_symbol_field(
    symbol: str,
    field: str,
    cal_idx: dict[str, int],
    calendar: list[str],
    new_dated_values: dict[str, float],
    qlib_dir: Path,
) -> None:
    """将新数据追加到已有 bin 文件（增量更新）。

    若该 symbol/field 的 bin 文件不存在，等同于全量写入。
    若新数据日期比现有数据更早，则回退为全量重写。
    """
    if not new_dated_values:
        return
    bin_path = qlib_dir / "features" / symbol / f"{field}.day.bin"
    existing_start, existing_vals = read_bin(bin_path)
    n_existing = len(existing_vals)

    new_dates_sorted = sorted(new_dated_values.keys())
    if not bin_path.exists() or n_existing == 0:
        write_symbol_field(symbol, field, cal_idx, calendar, new_dated_values, qlib_dir)
        return

    # 已有数据的末尾日期
    last_existing_idx = existing_start + n_existing - 1
    if last_existing_idx >= len(calendar):
        write_symbol_field(symbol, field, cal_idx, calendar, new_dated_values, qlib_dir)
        return
    last_existing_date = calendar[last_existing_idx]

    # 新数据最早日期早于已有末尾 -> 全量重写（历史补充场景）
    if new_dates_sorted[0] <= last_existing_date:
        # 合并已有数据和新数据
        combined: dict[str, float] = {}
        for i, v in enumerate(existing_vals):
            d_idx = existing_start + i
            if d_idx < len(calendar):
                combined[calendar[d_idx]] = float(v)
        combined.update(new_dated_values)
        write_symbol_field(symbol, field, cal_idx, calendar, combined, qlib_dir)
        return

    # 纯追加：新数据全部在末尾之后
    first_new_date = new_dates_sorted[0]
    if first_new_date not in cal_idx:
        return
    first_new_idx = cal_idx[first_new_date]
    last_new_date = new_dates_sorted[-1]
    if last_new_date not in cal_idx:
        return
    last_new_idx = cal_idx[last_new_date]

    new_n = last_new_idx - first_new_idx + 1
    new_vals = np.full(new_n, np.nan, dtype=np.float32)
    for d, v in new_dated_values.items():
        if d in cal_idx:
            pos = cal_idx[d] - first_new_idx
            if 0 <= pos < new_n:
                new_vals[pos] = float(v)

    # 中间可能有 gap（新数据起始 > 现有结束 + 1），gap 填 NaN
    gap_n = first_new_idx - (existing_start + n_existing)
    if gap_n > 0:
        combined_vals = np.concatenate([
            existing_vals,
            np.full(gap_n, np.nan, dtype=np.float32),
            new_vals,
        ])
    else:
        combined_vals = np.concatenate([existing_vals, new_vals])

    write_bin(bin_path, existing_start, combined_vals)


# ── Meta 管理 ─────────────────────────────────────────────────────────────────

def load_meta(qlib_dir: Path | None = None) -> dict:
    """读取同步元数据。"""
    path = Path(qlib_dir or QLIB_DATA_DIR) / "sync_meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def save_meta(meta: dict, qlib_dir: Path | None = None) -> None:
    """写入同步元数据。"""
    path = Path(qlib_dir or QLIB_DATA_DIR) / "sync_meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ── OHLCV Pipeline ────────────────────────────────────────────────────────────

def dump_ohlcv_panel_to_qlib(
    panel_df: pd.DataFrame,
    qlib_dir: Path,
    *,
    incremental: bool = False,
) -> dict[str, dict]:
    """将全 A 股 OHLCV 面板写入 Qlib bin 格式。

    Args:
        panel_df: 包含列 ts_code, trade_date(YYYYMMDD str), open, high, low,
                  close, vol, amount 的面板（trade_date 为 str 或 int）
        qlib_dir: Qlib 根目录
        incremental: True 则追加；False 则全量覆盖

    Returns:
        symbol_info dict，可传给 update_instruments
    """
    if panel_df.empty:
        return {}

    df = panel_df.copy()
    df["trade_date"] = df["trade_date"].astype(str).str.zfill(8)
    # 转为 YYYY-MM-DD 格式
    df["_date_fmt"] = pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["_date_fmt"])

    calendar = read_calendar(qlib_dir)
    cal_idx = date_to_idx(calendar)
    symbol_info: dict[str, dict] = {}

    write_fn = append_symbol_field if incremental else write_symbol_field

    by_code = df.groupby("ts_code")
    total = len(by_code)
    for i, (ts_code, grp) in enumerate(by_code, 1):
        symbol = ts_code_to_qlib_symbol(ts_code)
        grp = grp.dropna(subset=["_date_fmt"]).sort_values("_date_fmt")

        for src_col, qlib_col in _TUSHARE_TO_QLIB_COL.items():
            if src_col not in grp.columns:
                continue
            dated = dict(zip(grp["_date_fmt"], grp[src_col]))
            write_fn(symbol, qlib_col, cal_idx, calendar, dated, qlib_dir)

        # factor 列（复权因子，暂填 1.0）
        dated_factor = {d: 1.0 for d in grp["_date_fmt"]}
        write_fn(symbol, "factor", cal_idx, calendar, dated_factor, qlib_dir)

        dates_sorted = sorted(grp["_date_fmt"])
        symbol_info[symbol] = {
            "start": dates_sorted[0],
            "end": dates_sorted[-1],
        }
        if i % 500 == 0 or i == total:
            logger.info("OHLCV bin 写入进度：%d/%d", i, total)

    return symbol_info


def _ohlcv_chunk_callback(
    chunk_start: str,
    chunk_end: str,
    chunk_df: pd.DataFrame,
    qlib_dir: Path,
    calendar: list[str],
    cal_idx: dict[str, int],
    symbol_info: dict[str, dict],
    incremental: bool,
    meta: dict,
) -> None:
    """download_all_a_daily 的 on_chunk 回调，每块数据实时写入 Qlib。

    全量与增量均使用 append_symbol_field：
    - 全量模式：全量开始前已清除旧 OHLCV bin；chunk 按时间顺序到来，
      第一个 chunk 因无已有文件降级为 write_symbol_field，后续纯追加。
    - 增量模式：追加到现有 bin 末尾。
    """
    if chunk_df.empty:
        return
    df = chunk_df.copy()
    df["trade_date"] = df["trade_date"].astype(str).str.zfill(8)
    df["_date_fmt"] = pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["_date_fmt"])

    for ts_code, grp in df.groupby("ts_code"):
        symbol = ts_code_to_qlib_symbol(ts_code)
        grp = grp.sort_values("_date_fmt")
        for src_col, qlib_col in _TUSHARE_TO_QLIB_COL.items():
            if src_col not in grp.columns:
                continue
            dated = dict(zip(grp["_date_fmt"], grp[src_col]))
            append_symbol_field(symbol, qlib_col, cal_idx, calendar, dated, qlib_dir)
        dated_factor = {d: 1.0 for d in grp["_date_fmt"]}
        append_symbol_field(symbol, "factor", cal_idx, calendar, dated_factor, qlib_dir)
        dates_sorted = sorted(grp["_date_fmt"])
        if symbol in symbol_info:
            symbol_info[symbol]["end"] = max(symbol_info[symbol]["end"], dates_sorted[-1])
            symbol_info[symbol]["start"] = min(symbol_info[symbol]["start"], dates_sorted[0])
        else:
            symbol_info[symbol] = {"start": dates_sorted[0], "end": dates_sorted[-1]}

    # checkpoint
    meta["ohlcv_last_date"] = chunk_end
    meta["synced_at"] = _now_utc()
    save_meta(meta, qlib_dir)
    update_instruments(symbol_info, qlib_dir)
    logger.info("OHLCV chunk %s~%s 已写入 Qlib", chunk_start, chunk_end)


# ── 因子 Pipeline ─────────────────────────────────────────────────────────────

def dump_factors_to_qlib(
    panel_df: pd.DataFrame,
    factor_cols: tuple[str, ...] | list[str],
    qlib_dir: Path,
    *,
    date_col: str = "record_date",
    code_col: str = "ts_code",
    incremental: bool = False,
    chunk_size: int = 50,
    sleep_sec: float = 0.0,
) -> None:
    """将因子面板（stock_multi_factor）写入 Qlib bin 格式。

    Args:
        panel_df: 含 ts_code, record_date(YYYYMMDD int/str), 各因子列 的面板
        factor_cols: 要写入的因子列名
        qlib_dir: Qlib 根目录
        date_col: 日期列名
        code_col: 股票代码列名
        incremental: 是否增量追加
        chunk_size: 每批处理的股票数（用于进度控制，不控速）
        sleep_sec: 每批间 sleep（I/O 保护）
    """
    if panel_df.empty:
        return

    df = panel_df.copy()
    df[date_col] = df[date_col].astype(str).str.zfill(8)
    df["_date_fmt"] = pd.to_datetime(df[date_col], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["_date_fmt", code_col])

    calendar = read_calendar(qlib_dir)
    cal_idx = date_to_idx(calendar)
    write_fn = append_symbol_field if incremental else write_symbol_field

    codes = df[code_col].unique()
    total = len(codes)
    for batch_start in range(0, total, chunk_size):
        batch_codes = codes[batch_start : batch_start + chunk_size]
        sub = df[df[code_col].isin(batch_codes)]
        for ts_code, grp in sub.groupby(code_col):
            symbol = ts_code_to_qlib_symbol(ts_code)
            grp = grp.sort_values("_date_fmt")
            for col in factor_cols:
                if col not in grp.columns:
                    continue
                dated = {
                    d: float(v) if pd.notna(v) else np.nan
                    for d, v in zip(grp["_date_fmt"], grp[col])
                }
                write_fn(symbol, col, cal_idx, calendar, dated, qlib_dir)
        if sleep_sec > 0:
            time.sleep(sleep_sec)
        done = min(batch_start + chunk_size, total)
        logger.info("因子 bin 写入进度：%d/%d", done, total)


# ── 行业因子 Pipeline ─────────────────────────────────────────────────────────

def dump_industry_factors_to_qlib(
    stock_panel: pd.DataFrame,
    sw_panel: pd.DataFrame,
    mapping_df: pd.DataFrame,
    qlib_dir: Path,
    *,
    incremental: bool = False,
) -> None:
    """将申万一级行业因子 Join 到个股后写入 Qlib bin 格式。

    Args:
        stock_panel: 含 ts_code, record_date 的个股面板（用于确定 (date, code) 键集合）
        sw_panel: sw_indicator_l1 面板，含 ts_code(行业代码), trade_date, 各行业因子列
        mapping_df: sw_l1_stock_map，含 ts_code, l1_code, in_date, out_date
        qlib_dir: Qlib 根目录
        incremental: 是否增量追加
    """
    from data_source.sw_industry_mapping import build_pit_from_keys

    if stock_panel.empty or sw_panel.empty or mapping_df.empty:
        logger.warning("行业因子 dump 跳过：输入数据为空")
        return

    sp = stock_panel[["ts_code", "record_date"]].copy()
    sp["record_date"] = pd.to_numeric(sp["record_date"], errors="coerce").dropna().astype(int)
    sp = sp.dropna(subset=["record_date"])
    sp["record_date"] = sp["record_date"].astype(int)

    # PIT 映射：(record_date, ts_code) -> l1_code
    pit = build_pit_from_keys(sp, mapping_df)
    if pit.empty:
        logger.warning("行业因子 dump：PIT 映射结果为空，跳过")
        return

    sw = sw_panel.copy()
    sw["trade_date"] = pd.to_numeric(sw["trade_date"], errors="coerce").astype("Int64")
    sw = sw.dropna(subset=["trade_date"])
    sw["trade_date"] = sw["trade_date"].astype(int)
    sw_cols = ["ts_code", "trade_date"] + [c for c in SW_CORE_INDUSTRY_FACTOR_COLUMNS if c in sw.columns]
    sw = sw[sw_cols].rename(columns={"ts_code": "l1_code", "trade_date": "record_date"})

    # 合并：个股 -> PIT l1_code -> 行业因子
    enriched = pit.merge(sw, on=["record_date", "l1_code"], how="left")
    if enriched.empty:
        logger.warning("行业因子 dump：merge 后结果为空")
        return

    # 转换为 Qlib 格式的 panel
    enriched["_date_str"] = enriched["record_date"].astype(str).str.zfill(8)
    enriched["_date_fmt"] = pd.to_datetime(
        enriched["_date_str"], format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    enriched = enriched.dropna(subset=["_date_fmt"])

    calendar = read_calendar(qlib_dir)
    cal_idx = date_to_idx(calendar)
    write_fn = append_symbol_field if incremental else write_symbol_field

    codes = enriched["ts_code"].unique()
    total = len(codes)
    for i, ts_code in enumerate(codes, 1):
        symbol = ts_code_to_qlib_symbol(ts_code)
        grp = enriched[enriched["ts_code"] == ts_code].sort_values("_date_fmt")
        for col in SW_CORE_INDUSTRY_FACTOR_COLUMNS:
            if col not in grp.columns:
                continue
            dated = {
                d: float(v) if pd.notna(v) else np.nan
                for d, v in zip(grp["_date_fmt"], grp[col])
            }
            write_fn(symbol, col, cal_idx, calendar, dated, qlib_dir)
        if i % 500 == 0 or i == total:
            logger.info("行业因子 bin 写入进度：%d/%d", i, total)


# ── Alpha360 Pipeline ─────────────────────────────────────────────────────────

def _build_alpha360_fields() -> dict[str, str]:
    """构建官方 Qlib Alpha360 字段表达式 -> bin 文件名 的映射。

    与官方 qlib Alpha360DL.get_feature_config() 完全对应，共 360 个特征：
    - CLOSE59~CLOSE0:  Ref($close, i)/$close             (60 个)
    - OPEN59~OPEN0:    Ref($open, i)/$close              (60 个)
    - HIGH59~HIGH0:    Ref($high, i)/$close              (60 个)
    - LOW59~LOW0:      Ref($low, i)/$close               (60 个)
    - VWAP59~VWAP0:    Ref($amount/($volume+1e-12), i)/$close (60 个，替代 $vwap)
    - VOLUME59~VOLUME0: Ref($volume, i)/($volume+1e-12)  (60 个)

    注：官方 qlib 数据集包含独立的 vwap.day.bin；本项目以
    $amount/($volume+1e-12) 等价替代，归一化比值与官方一致。
    """
    fields: list[str] = []
    names: list[str] = []

    # CLOSE: Ref($close, i)/$close，i=59..1，最后 $close/$close
    for i in range(59, 0, -1):
        fields.append(f"Ref($close, {i})/$close")
        names.append(f"CLOSE{i}")
    fields.append("$close/$close")
    names.append("CLOSE0")

    # OPEN: Ref($open, i)/$close
    for i in range(59, 0, -1):
        fields.append(f"Ref($open, {i})/$close")
        names.append(f"OPEN{i}")
    fields.append("$open/$close")
    names.append("OPEN0")

    # HIGH: Ref($high, i)/$close
    for i in range(59, 0, -1):
        fields.append(f"Ref($high, {i})/$close")
        names.append(f"HIGH{i}")
    fields.append("$high/$close")
    names.append("HIGH0")

    # LOW: Ref($low, i)/$close
    for i in range(59, 0, -1):
        fields.append(f"Ref($low, {i})/$close")
        names.append(f"LOW{i}")
    fields.append("$low/$close")
    names.append("LOW0")

    # VWAP: 用 $amount/($volume+1e-12) 替代官方 $vwap
    for i in range(59, 0, -1):
        fields.append(f"Ref($amount/($volume+1e-12), {i})/$close")
        names.append(f"VWAP{i}")
    fields.append("($amount/($volume+1e-12))/$close")
    names.append("VWAP0")

    # VOLUME: Ref($volume, i)/($volume+1e-12)
    for i in range(59, 0, -1):
        fields.append(f"Ref($volume, {i})/($volume+1e-12)")
        names.append(f"VOLUME{i}")
    fields.append("$volume/($volume+1e-12)")
    names.append("VOLUME0")

    return {expr: f"alpha360_{name.lower()}" for expr, name in zip(fields, names)}


def compute_and_dump_alpha360(
    qlib_dir: Path,
    *,
    incremental: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """基于已写入的 OHLCV bin 文件，计算官方 Alpha360 因子并写入 Qlib bin。

    Args:
        qlib_dir:    Qlib 数据根目录
        incremental: True 则增量追加（从上次 checkpoint 开始）；False 则全量覆盖
        start_date:  强制起始日期（YYYYMMDD 或 YYYY-MM-DD），覆盖 meta checkpoint
        end_date:    结束日期（默认取日历最后一天）

    Returns:
        同步结果 dict，字段：status / n_symbols / n_fields / start_date / end_date / message
    """
    try:
        import qlib
        from qlib.constant import REG_CN
        from qlib.data import D
    except ImportError:
        logger.warning("pyqlib 未安装，跳过 Alpha360 计算。如需此功能请运行: pip install pyqlib")
        return {"status": "error", "message": "pyqlib 未安装"}

    qlib_dir_str = str(qlib_dir.resolve())
    qlib.init(provider_uri=qlib_dir_str, region=REG_CN)
    logger.info("Qlib 已初始化，开始计算 Alpha360 因子...")

    calendar = read_calendar(qlib_dir)
    if not calendar:
        logger.error("日历为空，无法计算 Alpha360")
        return {"status": "error", "message": "日历为空"}
    cal_idx = date_to_idx(calendar)

    instruments_info = read_instruments(qlib_dir)
    if not instruments_info:
        logger.error("Instruments 为空，无法计算 Alpha360")
        return {"status": "error", "message": "Instruments 为空"}

    meta = load_meta(qlib_dir)

    def _norm_date(d: str) -> str:
        """将 YYYYMMDD 或 YYYY-MM-DD 统一转为 YYYY-MM-DD。"""
        if d and len(d) == 8 and "-" not in d:
            return pd.to_datetime(d, format="%Y%m%d").strftime("%Y-%m-%d")
        return d

    # ── 确定全局计算起止范围 ──────────────────────────────────────────────────
    if start_date:
        global_start = _norm_date(start_date)
    elif incremental:
        last = meta.get("alpha360_last_date", "")
        if last:
            last_dt = pd.to_datetime(_norm_date(last), format="%Y-%m-%d", errors="coerce")
            global_start = (last_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            logger.info("Alpha360 增量模式：从 %s 开始", global_start)
        else:
            global_start = calendar[0]
            logger.info("Alpha360 增量模式（无 checkpoint）：从日历第一天 %s 全量计算", global_start)
    else:
        global_start = calendar[0]

    global_end = _norm_date(end_date) if end_date else calendar[-1]

    if global_start > global_end:
        return {"status": "noop", "message": f"无需更新 (start={global_start} > end={global_end})"}

    cal_dates_in_range = [d for d in calendar if global_start <= d <= global_end]
    if not cal_dates_in_range:
        return {"status": "noop", "message": f"日历中无交易日 ({global_start} ~ {global_end})"}

    # ── 计算 360 个字段表达式映射 ─────────────────────────────────────────────
    alpha360_fields = _build_alpha360_fields()
    _ref_field = "alpha360_close0"  # 用于检测某只股票是否已有 alpha360 数据

    total = len(instruments_info)
    n_ok = 0

    for i, (symbol, info) in enumerate(sorted(instruments_info.items()), 1):
        sym_end = _norm_date(info["end"])
        sym_start_meta = _norm_date(info["start"])

        # 判断该股票是否已有 alpha360 数据
        ref_bin = qlib_dir / "features" / symbol / f"{_ref_field}.day.bin"
        has_existing = ref_bin.exists()

        if incremental and has_existing:
            # 增量：从全局 start 开始追加（已有数据不重算）
            sym_start = max(global_start, sym_start_meta)
            write_fn = append_symbol_field
        else:
            # 全量 or 新股（无历史 bin）：从上市日期起算（保证数据完整）
            sym_start = sym_start_meta
            write_fn = write_symbol_field

        sym_end_bounded = min(global_end, sym_end)
        if sym_start > sym_end_bounded:
            continue

        try:
            data = D.features(
                [symbol.upper()],
                list(alpha360_fields.keys()),
                start_time=sym_start,
                end_time=sym_end_bounded,
                freq="day",
            )
        except Exception as exc:
            logger.warning("Alpha360 计算失败 %s: %s", symbol, exc)
            continue

        if data is None or data.empty:
            continue

        try:
            data = data.xs(symbol.upper(), level="instrument")
        except KeyError:
            continue

        for expr_name, field_name in alpha360_fields.items():
            if expr_name not in data.columns:
                continue
            series = data[expr_name].dropna()
            if series.empty:
                continue
            dated = {
                d.strftime("%Y-%m-%d"): float(v)
                for d, v in zip(series.index, series.values)
            }
            write_fn(symbol, field_name, cal_idx, calendar, dated, qlib_dir)

        n_ok += 1
        if i % 200 == 0 or i == total:
            logger.info("Alpha360 写入进度：%d/%d（本次更新 %d 只）", i, total, n_ok)

    # ── 更新 meta checkpoint ──────────────────────────────────────────────────
    meta["alpha360_last_date"] = global_end.replace("-", "")
    meta["alpha360_n_fields"] = len(alpha360_fields)
    meta["synced_at"] = _now_utc()
    save_meta(meta, qlib_dir)

    logger.info("Alpha360 计算完成，共 %d 只股票，%d 个字段", n_ok, len(alpha360_fields))
    return {
        "status": "ok",
        "n_symbols": n_ok,
        "n_fields": len(alpha360_fields),
        "start_date": global_start,
        "end_date": global_end,
    }


# ── 全量/增量同步入口 ──────────────────────────────────────────────────────────

_OHLCV_BIN_FIELDS = tuple(_TUSHARE_TO_QLIB_COL.values()) + ("factor",)


def _clear_ohlcv_bins(qlib_dir: Path) -> None:
    """全量同步前清除所有股票目录中的 OHLCV bin 文件。

    只删除 OHLCV 相关字段（open/close/high/low/volume/amount/factor），
    保留因子和 alpha360 bin 文件不受影响。
    """
    features_dir = qlib_dir / "features"
    if not features_dir.exists():
        return
    n_deleted = 0
    for sym_dir in features_dir.iterdir():
        if not sym_dir.is_dir():
            continue
        for field in _OHLCV_BIN_FIELDS:
            p = sym_dir / f"{field}.day.bin"
            if p.exists():
                p.unlink()
                n_deleted += 1
    if n_deleted:
        logger.info("全量模式：已清除 %d 个旧 OHLCV bin 文件", n_deleted)


def sync_ohlcv(
    start_date: str,
    end_date: str,
    qlib_dir: Path,
    *,
    incremental: bool = False,
    chunk_days: int = 5,
    sleep_sec: float = 0.5,
    retry_max: int = 3,
    retry_base_sec: float = 1.0,
) -> dict:
    """从 Tushare 拉取全 A 股 OHLCV 并写入 Qlib。

    Args:
        start_date: YYYYMMDD
        end_date:   YYYYMMDD
        qlib_dir:   Qlib 根目录
        incremental: True 则追加；False 则重建
        chunk_days: 每块交易日数
        sleep_sec:  每次 Tushare 请求后 sleep 秒数
        retry_max:  限频重试次数
        retry_base_sec: 退避基数

    Returns:
        同步结果 dict
    """
    from data_source.downloader import DataDownloader

    dl = DataDownloader()
    meta = load_meta(qlib_dir)

    # 确定实际拉取范围
    if incremental:
        last_date = meta.get("ohlcv_last_date", "")
        if last_date:
            # 将 YYYYMMDD 转为 YYYY-MM-DD 再比较
            last_dt = pd.to_datetime(last_date, format="%Y%m%d", errors="coerce")
            start_dt = pd.to_datetime(start_date, format="%Y%m%d", errors="coerce")
            if last_dt >= start_dt:
                # 从 last_date 的下一个交易日开始
                next_start = (last_dt + pd.Timedelta(days=1)).strftime("%Y%m%d")
                start_date = next_start
                logger.info("增量模式：从 %s 开始同步", start_date)

    # 获取交易日历
    trade_dates = dl.fetch_trade_calendar(start_date, end_date)
    if not trade_dates:
        logger.info("无需同步的交易日（%s ~ %s）", start_date, end_date)
        return {"status": "noop", "message": "无新交易日"}

    # 将交易日写入全局日历（YYYYMMDD -> YYYY-MM-DD 转换）
    formatted_dates = [
        pd.to_datetime(d, format="%Y%m%d").strftime("%Y-%m-%d")
        for d in trade_dates
    ]
    merged_cal = extend_calendar(formatted_dates, qlib_dir)
    cal_idx = date_to_idx(merged_cal)

    symbol_info: dict[str, dict] = {}
    if incremental:
        symbol_info = read_instruments(qlib_dir)
    else:
        # 全量模式：清除各股票目录中的旧 OHLCV bin 文件，
        # 确保 chunk 按时间顺序 append_symbol_field 时不会受旧数据干扰。
        _clear_ohlcv_bins(qlib_dir)

    meta.update({
        "ohlcv_start_date": start_date,
        "synced_at": _now_utc(),
    })

    def _on_chunk(chunk_start: str, chunk_end: str, chunk_df: pd.DataFrame) -> None:
        _ohlcv_chunk_callback(
            chunk_start, chunk_end, chunk_df,
            qlib_dir, merged_cal, cal_idx, symbol_info, incremental, meta,
        )

    logger.info(
        "开始 OHLCV 同步：%s ~ %s，共 %d 个交易日，chunk=%d",
        start_date, end_date, len(trade_dates), chunk_days,
    )
    dl.download_all_a_daily(
        trade_dates,
        sleep_sec=sleep_sec,
        retry_max=retry_max,
        retry_base_sec=retry_base_sec,
        chunk_size=chunk_days,
        on_chunk=_on_chunk,
    )

    meta["ohlcv_last_date"] = trade_dates[-1]
    meta["ohlcv_n_symbols"] = len(symbol_info)
    meta["synced_at"] = _now_utc()
    save_meta(meta, qlib_dir)
    update_instruments(symbol_info, qlib_dir)

    return {
        "status": "ok",
        "n_dates": len(trade_dates),
        "n_symbols": len(symbol_info),
        "start": start_date,
        "end": end_date,
    }


def sync_style_factors(
    qlib_dir: Path,
    *,
    incremental: bool = False,
    mysql_chunk_days: int = 10,
    mysql_sleep_sec: float = 0.5,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """将 stock_multi_factor 风格因子写入 Qlib bin。

    优先使用本地 parquet 缓存。若缓存不存在则从 MySQL 同步后再写入。
    """
    from data_source import stock_multi_factor as smf

    meta = load_meta(qlib_dir)

    if not smf.panel_ready():
        logger.info("stock_multi_factor 缓存不存在，触发 MySQL 同步...")
        smf.sync_panel(
            full=(not incremental),
            chunk_days=mysql_chunk_days,
            sleep_sec=mysql_sleep_sec,
        )

    panel = smf.load_panel_parquet()
    if panel.empty:
        return {"status": "error", "message": "stock_multi_factor 面板为空"}

    # 日期过滤
    if start_date or (incremental and meta.get("factors_last_date")):
        cutoff = start_date or meta.get("factors_last_date")
        cutoff_int = int(cutoff)
        panel = panel[panel["record_date"] > cutoff_int]
    if end_date:
        panel = panel[panel["record_date"] <= int(end_date)]

    if panel.empty:
        return {"status": "noop", "message": "无新因子数据"}

    factor_cols = [c for c in STYLE_FACTOR_COLUMNS if c in panel.columns]
    if "current_return" in panel.columns:
        factor_cols.append("current_return")

    dump_factors_to_qlib(
        panel,
        factor_cols,
        qlib_dir,
        incremental=incremental,
    )

    last_date = int(panel["record_date"].max())
    meta["factors_last_date"] = str(last_date)
    meta["factors_n_symbols"] = int(panel["ts_code"].nunique())
    meta["synced_at"] = _now_utc()
    save_meta(meta, qlib_dir)

    return {
        "status": "ok",
        "n_rows": len(panel),
        "last_date": last_date,
        "factor_cols": factor_cols,
    }


def sync_industry_factors(
    qlib_dir: Path,
    *,
    incremental: bool = False,
    mysql_chunk_days: int = 10,
    mysql_sleep_sec: float = 0.5,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict:
    """将申万一级行业因子 Join 到个股后写入 Qlib bin。"""
    from data_source import sw_indicator_l1 as swi
    from data_source.sw_industry_mapping import load_membership

    meta = load_meta(qlib_dir)

    # 确保行业因子缓存就绪
    if not swi.panel_ready():
        logger.info("sw_indicator_l1 缓存不存在，触发 MySQL 同步...")
        swi.sync_panel(
            full=(not incremental),
            chunk_days=mysql_chunk_days,
            sleep_sec=mysql_sleep_sec,
        )

    sw_panel = swi.load_panel_parquet()
    if sw_panel.empty:
        return {"status": "error", "message": "sw_indicator_l1 面板为空"}

    # 确保 PIT 映射就绪
    mapping_df = load_membership()
    if mapping_df.empty:
        return {"status": "error", "message": "sw_l1_stock_map 不存在，请先运行 build_sw_l1_mapping.py"}

    # 从 stock_multi_factor 获取个股 (date, code) 键集合
    from data_source import stock_multi_factor as smf
    if not smf.panel_ready():
        return {"status": "error", "message": "stock_multi_factor 缓存不存在，请先同步风格因子"}
    stock_panel = smf.load_panel_parquet()[["ts_code", "record_date"]]

    # 日期过滤
    if start_date or (incremental and meta.get("industry_factors_last_date")):
        cutoff = start_date or meta.get("industry_factors_last_date")
        cutoff_int = int(cutoff)
        stock_panel = stock_panel[stock_panel["record_date"] > cutoff_int]
        sw_panel_filtered = sw_panel[sw_panel["trade_date"] > cutoff_int]
    else:
        sw_panel_filtered = sw_panel

    if end_date:
        stock_panel = stock_panel[stock_panel["record_date"] <= int(end_date)]
        sw_panel_filtered = sw_panel_filtered[sw_panel_filtered["trade_date"] <= int(end_date)]

    if stock_panel.empty:
        return {"status": "noop", "message": "无新行业因子数据"}

    dump_industry_factors_to_qlib(
        stock_panel,
        sw_panel_filtered,
        mapping_df,
        qlib_dir,
        incremental=incremental,
    )

    last_date = int(stock_panel["record_date"].max())
    meta["industry_factors_last_date"] = str(last_date)
    meta["synced_at"] = _now_utc()
    save_meta(meta, qlib_dir)

    return {
        "status": "ok",
        "n_rows": len(stock_panel),
        "last_date": last_date,
    }


# ── Qlib 初始化（保持向后兼容）────────────────────────────────────────────────

def init_qlib(qlib_dir: str | Path | None = None) -> None:
    """初始化 Qlib，指向本地数据目录。"""
    try:
        import qlib
        from qlib.constant import REG_CN
    except ImportError:
        logger.warning("pyqlib 未安装，跳过 Qlib 初始化")
        return
    qlib_dir_str = str(Path(qlib_dir or QLIB_DATA_DIR).resolve())
    qlib.init(provider_uri=qlib_dir_str, region=REG_CN)
    logger.info("Qlib 已初始化，数据目录: %s", qlib_dir_str)


def ensure_qlib_data(
    qlib_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """确保 Qlib 数据目录就绪（向后兼容接口）。"""
    qlib_dir_path = Path(qlib_dir or QLIB_DATA_DIR)
    cal_file = qlib_dir_path / "calendars" / "day.txt"
    if cal_file.exists() and not force:
        logger.info("Qlib 数据已存在，跳过转换")
        return qlib_dir_path
    logger.info("Qlib 日历文件不存在，请先运行: python scripts/sync_qlib_data.py --full")
    return qlib_dir_path
