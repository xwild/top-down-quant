"""商品期货主力合约日线数据模块。

数据来源：akshare `futures_main_sina`（新浪财经主力合约日线），日度更新。
缓存：data/cache/futures_{symbol}.parquet（每个品种独立文件）。

信号逻辑：
  N 日收益率 = (今日收盘 - N日前收盘) / N日前收盘
  N 日收益率 > threshold → 价格上涨趋势 → 产能景气代理 → pass

CITICS 行业 → 期货品种映射：
  有色金属         → CU0(铜), AL0(铝), ZN0(锌)
  电力电器设备     → CU0, AL0（铜铝是主要原材料）
  基础化工         → MA0(甲醇)
  钢铁             → RB0(螺纹钢), I0(铁矿石)
  机械             → RB0（钢铁为主要原材料，价格反映需求）
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "futures"

# ── CITICS 行业 → 期货品种映射 ─────────────────────────────────────────────────
CITIC_TO_FUTURES: dict[str, list[str]] = {
    "有色金属":     ["CU0", "AL0", "ZN0"],
    "电力电器设备": ["CU0", "AL0"],
    "基础化工":     ["MA0"],
    "钢铁":         ["RB0", "I0"],
    "机械":         ["RB0"],
}

# akshare futures_main_sina 品种代码
_SYMBOL_LIST = ["CU0", "AL0", "ZN0", "RB0", "I0", "MA0"]

# 历史回拉起始日期
_DEFAULT_START = "20210101"


# ── 数据获取与缓存 ─────────────────────────────────────────────────────────────

def _cache_path(symbol: str) -> Path:
    return _CACHE_DIR / f"futures_{symbol}.parquet"


def fetch_futures(symbol: str, start_date: str = _DEFAULT_START, end_date: str | None = None) -> pd.DataFrame:
    """拉取单个主力合约日线（akshare futures_main_sina）。

    Returns DataFrame with columns: date(Timestamp), close(float)
    """
    import akshare as ak

    if end_date is None:
        end_date = datetime.now().strftime("%Y%m%d")

    logger.info("akshare: 拉取 %s 主力合约 %s~%s ...", symbol, start_date, end_date)
    df = ak.futures_main_sina(symbol=symbol, start_date=start_date, end_date=end_date)
    if df is None or df.empty:
        raise RuntimeError(f"{symbol} 返回空数据")

    # 统一列名：日期列 → date，收盘价列 → close
    date_col = "日期" if "日期" in df.columns else df.columns[0]
    # 取收盘价（动态结算价或收盘价）
    if "动态结算价" in df.columns:
        close_col = "动态结算价"
    elif "收盘价" in df.columns:
        close_col = "收盘价"
    else:
        close_col = df.columns[4]  # fallback: 第5列通常是收盘

    result = df[[date_col, close_col]].copy()
    result.columns = ["date", "close"]
    result["date"] = pd.to_datetime(result["date"])
    result["close"] = pd.to_numeric(result["close"], errors="coerce")
    result = result.dropna().sort_values("date").reset_index(drop=True)
    logger.info("  %s: %d 条（%s ~ %s）", symbol, len(result),
                result["date"].iloc[0].date(), result["date"].iloc[-1].date())
    return result


def build_futures_cache(symbols: list[str] | None = None, force: bool = False) -> dict[str, pd.DataFrame]:
    """拉取并缓存所有品种数据，返回 {symbol: DataFrame} 字典。"""
    if symbols is None:
        symbols = _SYMBOL_LIST
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}

    for symbol in symbols:
        path = _cache_path(symbol)
        existing = pd.DataFrame()
        if path.exists() and not force:
            existing = pd.read_parquet(path)

        if existing.empty:
            start_date = _DEFAULT_START
        else:
            last_date = pd.to_datetime(existing["date"].max())
            start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")

        # 结束日取最近的工作日（避免请求周末/今日无数据）
        now = datetime.now()
        # 若今天是周六(5)或周日(6)，回退到上周五
        days_back = max(0, now.weekday() - 4)  # 0=Mon..4=Fri,5=Sat,6=Sun
        last_trade_day = (now - timedelta(days=days_back)).strftime("%Y%m%d")
        end_date = last_trade_day

        if start_date > end_date:
            logger.info("期货 %s 缓存已是最新（%s）", symbol, existing["date"].max() if not existing.empty else "无")
            result[symbol] = existing
            continue

        try:
            new_df = fetch_futures(symbol, start_date=start_date, end_date=end_date)
        except Exception as exc:
            logger.warning("拉取 %s 失败：%s", symbol, exc)
            result[symbol] = existing
            continue

        if not existing.empty:
            combined = pd.concat([existing, new_df], ignore_index=True)
            combined["date"] = pd.to_datetime(combined["date"])
            combined = combined.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        else:
            combined = new_df

        combined.to_parquet(path, index=False)
        result[symbol] = combined

    return result


def load_futures(symbols: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """加载期货缓存（不存在则尝试拉取）。"""
    if symbols is None:
        symbols = _SYMBOL_LIST
    result: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = _cache_path(symbol)
        if path.exists():
            result[symbol] = pd.read_parquet(path)
        else:
            logger.info("期货缓存 %s 不存在，尝试拉取...", symbol)
            try:
                result[symbol] = fetch_futures(symbol)
                _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                result[symbol].to_parquet(path, index=False)
            except Exception as exc:
                logger.warning("无法加载 %s: %s", symbol, exc)
                result[symbol] = pd.DataFrame()
    return result


# ── N 日趋势计算 ───────────────────────────────────────────────────────────────

def get_futures_trend(
    symbol: str,
    date_int: int,
    n_days: int = 20,
    futures_cache: dict[str, pd.DataFrame] | None = None,
) -> tuple[float | None, bool | None]:
    """计算 N 日价格趋势（PIT 严格）。

    Args:
        symbol:        期货品种代码（如 'CU0'）
        date_int:      查询日期 YYYYMMDD
        n_days:        趋势回看交易日数
        futures_cache: 预加载的缓存字典

    Returns:
        (trend_pct, is_uptrend)：trend_pct 为 N 日收益率（%），is_uptrend 为 trend>0
    """
    if futures_cache is None:
        futures_cache = load_futures([symbol])

    df = futures_cache.get(symbol)
    if df is None or df.empty:
        return None, None

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    query_date = pd.to_datetime(str(date_int), format="%Y%m%d")

    # PIT: 只用 <= query_date 的数据
    avail = df[df["date"] <= query_date].sort_values("date")
    if len(avail) < n_days + 1:
        return None, None

    close_today = float(avail["close"].iloc[-1])
    close_n_ago = float(avail["close"].iloc[-(n_days + 1)])

    if close_n_ago <= 0:
        return None, None

    trend_pct = (close_today - close_n_ago) / close_n_ago * 100
    return trend_pct, trend_pct > 0


def get_citic_futures_signal(
    ind_name: str,
    date_int: int,
    n_days: int = 20,
    futures_cache: dict[str, pd.DataFrame] | None = None,
) -> tuple[float | None, bool | None]:
    """获取 CITICS 行业的期货趋势信号（多品种取均值）。

    Returns:
        (avg_trend_pct, is_uptrend)
    """
    symbols = CITIC_TO_FUTURES.get(ind_name)
    if not symbols:
        return None, None

    if futures_cache is None:
        futures_cache = load_futures(symbols)

    trends = []
    for sym in symbols:
        t, _ = get_futures_trend(sym, date_int, n_days=n_days, futures_cache=futures_cache)
        if t is not None:
            trends.append(t)

    if not trends:
        return None, None

    avg = sum(trends) / len(trends)
    return avg, avg > 0


# ── FuturesSignal 类 ───────────────────────────────────────────────────────────

class FuturesSignal:
    """基于商品期货主力合约 N 日趋势的行业周期信号。

    Args:
        futures_cache: 预加载的 {symbol: DataFrame} 字典（None = 自动加载）
        n_days:        趋势计算回看交易日数（默认 20）
        trend_threshold: 趋势阈值（%），默认 0.0（任何正收益即通过）
    """

    def __init__(
        self,
        futures_cache: dict[str, pd.DataFrame] | None = None,
        *,
        n_days: int = 20,
        trend_threshold: float = 0.0,
    ) -> None:
        self._cache = futures_cache
        self._n = n_days
        self._threshold = trend_threshold

    @property
    def name(self) -> str:
        return f"Futures_{self._n}d"

    def _ensure_cache(self) -> None:
        if self._cache is None:
            self._cache = load_futures()

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        symbols = CITIC_TO_FUTURES.get(ind_name)
        if not symbols:
            return False, "no_futures_mapping"

        self._ensure_cache()
        trend, is_up = get_citic_futures_signal(
            ind_name, date_int, n_days=self._n, futures_cache=self._cache
        )

        if trend is None:
            return False, "no_futures_data"

        if trend > self._threshold:
            return True, f"fut_trend={trend:+.1f}%"
        return False, f"fut_trend={trend:+.1f}%<={self._threshold}"
