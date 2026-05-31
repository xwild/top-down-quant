"""从本地缓存加载数据的快捷函数"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_CACHE_DIR, BENCHMARK_CODE, QLIB_DATA_DIR

logger = logging.getLogger(__name__)


# ── Tushare Parquet 缓存 ──────────────────────────────────────────────────────

def load_price_matrix_from_parquet(
    start_date: str | None = None,
    end_date: str | None = None,
    field: str = "close",
    cache_dir: Path | None = None,
    adj: str = "qfq",
    min_valid_fraction: float = 0.0,
) -> pd.DataFrame:
    """直接从 data/cache/*_qfq.parquet 构建价格矩阵（比 Qlib 格式更新）。

    Args:
        start_date:  起始日期（含），格式 YYYYMMDD 或 YYYY-MM-DD
        end_date:    结束日期（含），格式同上
        field:       字段名（close / open / high / low）
        cache_dir:   parquet 目录，默认 DATA_CACHE_DIR
        adj:         后缀（qfq = 前复权）
        min_valid_fraction: 丢弃有效值比例低于阈值的股票列（0=不丢）

    Returns:
        DataFrame，index=交易日（DatetimeIndex），columns=ts_code
    """
    from concurrent.futures import ThreadPoolExecutor
    import re

    dir_ = Path(cache_dir or DATA_CACHE_DIR)
    pattern = re.compile(r"^(\d{6}\.[A-Z]{2})_" + adj + r"\.parquet$")

    files = [f for f in dir_.iterdir() if pattern.match(f.name)]
    if not files:
        logger.warning("在 %s 中未找到 *_%s.parquet 文件", dir_, adj)
        return pd.DataFrame()

    start_ts = pd.Timestamp(start_date) if start_date else None
    end_ts = pd.Timestamp(end_date) if end_date else None

    def _load(fp: Path):
        m = pattern.match(fp.name)
        if not m:
            return None
        ts_code = m.group(1)
        try:
            df = pd.read_parquet(fp)
            df["trade_date"] = pd.to_datetime(df["trade_date"].astype(str), format="%Y%m%d")
            df = df.sort_values("trade_date")
            if start_ts is not None:
                df = df[df["trade_date"] >= start_ts]
            if end_ts is not None:
                df = df[df["trade_date"] <= end_ts]
            if df.empty or field not in df.columns:
                return None
            return ts_code, df.set_index("trade_date")[field]
        except Exception:
            return None

    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(_load, files):
            if r is not None:
                results.append(r)

    if not results:
        return pd.DataFrame()

    mat = pd.DataFrame({code: s for code, s in results}).sort_index()

    if min_valid_fraction > 0:
        frac = mat.notna().mean(axis=0)
        mat = mat.loc[:, frac >= min_valid_fraction]

    logger.info(
        "load_price_matrix_from_parquet: %d × %d （%s ~ %s）",
        len(mat), len(mat.columns),
        mat.index.min().date() if len(mat) else "?",
        mat.index.max().date() if len(mat) else "?",
    )
    return mat


def load_stock_data(ts_code: str, adj: str = "qfq") -> pd.DataFrame:
    """从缓存加载股票日线数据"""
    cache_file = DATA_CACHE_DIR / f"{ts_code}_{adj}.parquet"
    if not cache_file.exists():
        raise FileNotFoundError(f"缓存文件不存在: {cache_file}")
    df = pd.read_parquet(cache_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values("trade_date").reset_index(drop=True)


def load_benchmark_data(ts_code: str = BENCHMARK_CODE) -> pd.DataFrame:
    """从缓存加载基准指数数据"""
    cache_file = DATA_CACHE_DIR / f"{ts_code}_index.parquet"
    if not cache_file.exists():
        raise FileNotFoundError(f"基准缓存文件不存在: {cache_file}")
    df = pd.read_parquet(cache_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values("trade_date").reset_index(drop=True)


def build_price_matrix(
    stock_data: dict[str, pd.DataFrame],
    field: str = "close",
) -> pd.DataFrame:
    """将多股票数据组合成宽表 (trade_date x ts_code)"""
    frames = {
        code: df.set_index("trade_date")[field].rename(code)
        for code, df in stock_data.items()
        if field in df.columns
    }
    if not frames:
        return pd.DataFrame()
    return pd.DataFrame(frames).sort_index()


# ── Qlib 本地二进制文件 ───────────────────────────────────────────────────────

from data_source.symbol import qlib_to_ts as _qlib_symbol_to_ts_code  # noqa: E402
from data_source.symbol import ts_to_qlib as _ts_code_to_qlib_symbol  # noqa: E402


def _read_qlib_bin(bin_path: Path, calendar_len: int) -> np.ndarray:
    """读取 Qlib .day.bin 文件，返回对齐到全局日历的 float64 数组。

    Qlib bin 格式：首个 float32 为 start_index，后续为 N 个 float32 数据值。
    """
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if len(raw) < 2:
        return np.full(calendar_len, np.nan)
    start_idx = int(raw[0])
    values = raw[1:].astype(np.float64)
    arr = np.full(calendar_len, np.nan)
    end_pos = min(start_idx + len(values), calendar_len)
    count = end_pos - start_idx
    if count > 0 and start_idx < calendar_len:
        arr[start_idx:end_pos] = values[:count]
    return arr


def _read_qlib_calendar(qlib_dir: Path) -> pd.DatetimeIndex:
    cal_path = qlib_dir / "calendars" / "day.txt"
    if not cal_path.exists():
        raise FileNotFoundError(
            f"Qlib 日历文件不存在: {cal_path}\n"
            "请先运行 `python run_qlib.py --dump-only` 将 Parquet 缓存转换为 Qlib 格式"
        )
    lines = [l.strip() for l in cal_path.read_text().splitlines() if l.strip()]
    return pd.to_datetime(lines, format="%Y-%m-%d")


def load_price_matrix_from_qlib(
    start_date: str | None = None,
    end_date: str | None = None,
    field: str = "close",
    qlib_dir: str | Path | None = None,
) -> pd.DataFrame:
    """从 Qlib 本地 .day.bin 文件读取价格矩阵，无需 Tushare 或网络访问。

    Args:
        start_date: 起始日期（含），格式 YYYYMMDD 或 YYYY-MM-DD
        end_date:   结束日期（含），格式同上
        field:      字段名，对应 Qlib features 目录下的文件名（close/open/high/low/volume）
        qlib_dir:   Qlib 数据目录，默认使用 config.QLIB_DATA_DIR

    Returns:
        DataFrame，index=交易日（DatetimeIndex），columns=ts_code（如 600000.SH）
    """
    qlib_dir = Path(qlib_dir or QLIB_DATA_DIR)
    calendar = _read_qlib_calendar(qlib_dir)
    cal_len = len(calendar)

    # 日期过滤掩码
    mask = np.ones(cal_len, dtype=bool)
    if start_date:
        mask &= calendar >= pd.Timestamp(start_date)
    if end_date:
        mask &= calendar <= pd.Timestamp(end_date)
    filtered_dates = calendar[mask]
    filtered_idx = np.where(mask)[0]

    features_dir = qlib_dir / "features"
    if not features_dir.exists():
        raise FileNotFoundError(f"Qlib features 目录不存在: {features_dir}")

    series: dict[str, np.ndarray] = {}
    for symbol_dir in sorted(features_dir.iterdir()):
        if not symbol_dir.is_dir():
            continue
        bin_path = symbol_dir / f"{field}.day.bin"
        if not bin_path.exists():
            continue
        ts_code = _qlib_symbol_to_ts_code(symbol_dir.name)
        full_arr = _read_qlib_bin(bin_path, cal_len)
        series[ts_code] = full_arr[filtered_idx]

    if not series:
        return pd.DataFrame()

    return pd.DataFrame(series, index=filtered_dates)


def load_benchmark_from_qlib(
    start_date: str | None = None,
    end_date: str | None = None,
    benchmark_code: str | None = None,
    qlib_dir: str | Path | None = None,
) -> pd.Series | None:
    """从 Qlib 本地文件读取基准指数收盘价序列。

    Returns:
        pd.Series（index=交易日），若基准数据不存在则返回 None
    """
    qlib_dir = Path(qlib_dir or QLIB_DATA_DIR)
    bm_code = benchmark_code or BENCHMARK_CODE
    symbol = _ts_code_to_qlib_symbol(bm_code).lower()

    bin_path = qlib_dir / "features" / symbol / "close.day.bin"
    if not bin_path.exists():
        return None

    calendar = _read_qlib_calendar(qlib_dir)
    cal_len = len(calendar)

    mask = np.ones(cal_len, dtype=bool)
    if start_date:
        mask &= calendar >= pd.Timestamp(start_date)
    if end_date:
        mask &= calendar <= pd.Timestamp(end_date)

    full_arr = _read_qlib_bin(bin_path, cal_len)
    s = pd.Series(full_arr[mask], index=calendar[mask], name="close")
    s = s.dropna()
    return s if not s.empty else None


# ── OHLC 行情面板（回测用）────────────────────────────────────────────────────

@dataclass
class MarketData:
    """多股票 OHLC 宽表，index=trade_date，columns=ts_code。"""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    st_mask: pd.DataFrame | None = None

    @classmethod
    def from_close_only(cls, close: pd.DataFrame) -> MarketData:
        """仅收盘价可用时，用 close 填充其余字段（涨跌停仍按 close 涨跌幅判断）。"""
        close = close.sort_index()
        return cls(open=close, high=close, low=close, close=close, st_mask=None)

    def with_st_mask(self, st_mask: pd.DataFrame | None) -> MarketData:
        """返回附带 ST 掩码的副本。"""
        return MarketData(
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            st_mask=st_mask,
        )

    def compute_limit_mask(
        self,
        uniform_threshold: float | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """根据收盘价相对昨收的涨跌幅与板块/ST 阈值，判断涨跌停（不可成交）掩码。"""
        from data_source.limit_rules import build_limit_threshold_matrix

        prev_close = self.close.shift(1)
        ret = (self.close - prev_close) / prev_close.replace(0, np.nan)
        thresholds = build_limit_threshold_matrix(
            self.close,
            st_mask=self.st_mask,
            uniform_threshold=uniform_threshold,
        )
        limit_up = (ret >= thresholds).fillna(False)
        limit_down = (ret <= -thresholds).fillna(False)
        return limit_up, limit_down


def build_market_data(stock_data: dict[str, pd.DataFrame]) -> MarketData:
    """将 Tushare 下载结果组合为 OHLC 宽表。"""
    def _field_matrix(field: str) -> pd.DataFrame:
        frames = {
            code: df.set_index("trade_date")[field].rename(code)
            for code, df in stock_data.items()
            if field in df.columns
        }
        if not frames:
            return pd.DataFrame()
        return pd.DataFrame(frames).sort_index()

    close = _field_matrix("close")
    if close.empty:
        return MarketData.from_close_only(pd.DataFrame())
    open_df = _field_matrix("open").reindex(index=close.index, columns=close.columns)
    high_df = _field_matrix("high").reindex(index=close.index, columns=close.columns)
    low_df = _field_matrix("low").reindex(index=close.index, columns=close.columns)
    return MarketData(open=open_df, high=high_df, low=low_df, close=close)


def load_ohlc_from_qlib(
    start_date: str | None = None,
    end_date: str | None = None,
    qlib_dir: str | Path | None = None,
) -> MarketData:
    """从 Qlib 本地二进制文件读取 OHLC 矩阵。"""
    close = load_price_matrix_from_qlib(
        start_date=start_date, end_date=end_date, field="close", qlib_dir=qlib_dir
    )
    if close.empty:
        return MarketData.from_close_only(close)

    kwargs = {"start_date": start_date, "end_date": end_date, "qlib_dir": qlib_dir}
    open_df = load_price_matrix_from_qlib(field="open", **kwargs).reindex(
        index=close.index, columns=close.columns
    )
    high_df = load_price_matrix_from_qlib(field="high", **kwargs).reindex(
        index=close.index, columns=close.columns
    )
    low_df = load_price_matrix_from_qlib(field="low", **kwargs).reindex(
        index=close.index, columns=close.columns
    )
    return MarketData(open=open_df, high=high_df, low=low_df, close=close)


def load_market_data(
    start_date: str,
    end_date: str,
    *,
    load_st: bool = True,
) -> tuple[MarketData, pd.Series | None]:
    """加载回测用真实 OHLC 行情：优先 Qlib 本地文件，不可用时回退 Tushare。"""
    from data_source.limit_rules import build_st_mask

    try:
        market = load_ohlc_from_qlib(start_date=start_date, end_date=end_date)
        if market.close.empty:
            raise RuntimeError("Qlib OHLC 矩阵为空")
        bm_prices = load_benchmark_from_qlib(start_date=start_date, end_date=end_date)
        logger.info(
            "Qlib OHLC 加载完成：%d 天 x %d 只股票",
            len(market.close),
            len(market.close.columns),
        )
    except (FileNotFoundError, RuntimeError) as exc:
        logger.warning("Qlib 本地数据不可用（%s），回退到 Tushare 下载...", exc)
        from data_source.downloader import DataDownloader

        downloader = DataDownloader()
        hs300 = downloader.get_hs300_stocks()
        stock_data = downloader.download_batch(hs300, start_date, end_date, adj="qfq")
        bm_data = downloader.download_benchmark(start_date, end_date)
        market = build_market_data(stock_data)
        bm_prices = bm_data.set_index("trade_date")["close"] if not bm_data.empty else None
        logger.info(
            "Tushare OHLC 加载完成：%d 天 x %d 只股票",
            len(market.close),
            len(market.close.columns),
        )

    if load_st and not market.close.empty:
        st_mask = build_st_mask(market.close)
        st_count = int(st_mask.sum().sum())
        if st_count:
            logger.info("ST 状态掩码：%d 条日×股 ST 记录", st_count)
        market = market.with_st_mask(st_mask)

    return market, bm_prices
