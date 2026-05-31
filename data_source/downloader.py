"""Tushare 数据下载器：下载 A 股日线数据并缓存为 Parquet 文件"""
from __future__ import annotations

import time
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import pandas as pd
import tushare as ts

from config import (
    TUSHARE_TOKEN,
    DATA_CACHE_DIR,
    BENCHMARK_CODE,
    TUSHARE_RATE_LIMIT_SLEEP,
    QLIB_SYNC_SLEEP_SEC,
    QLIB_SYNC_RETRY_MAX,
    QLIB_SYNC_RETRY_BASE_SEC,
)

logger = logging.getLogger(__name__)


class DataDownloader:
    """批量下载并缓存 Tushare Pro 日线数据"""

    def __init__(self, token: str = TUSHARE_TOKEN):
        ts.set_token(token)
        self.pro = ts.pro_api()

    # ── 公开接口 ───────────────────────────────────────────────────────────────

    def get_hs300_stocks(self, trade_date: Optional[str] = None) -> list[str]:
        """获取沪深 300 成分股列表，返回 ts_code 列表"""
        cache_file = DATA_CACHE_DIR / "hs300_stocks.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            return df["ts_code"].tolist()

        params: dict = {"index_code": "000300.SH"}
        if trade_date:
            params["trade_date"] = trade_date
        df = self.pro.index_weight(**params)
        time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        # index_weight 返回的成分股代码字段为 con_code
        code_col = "con_code" if "con_code" in df.columns else "ts_code"
        df = df[[code_col]].rename(columns={code_col: "ts_code"}).drop_duplicates().reset_index(drop=True)
        df.to_parquet(cache_file, index=False)
        logger.info("沪深 300 成分股已缓存，共 %d 只", len(df))
        return df["ts_code"].tolist()

    def download_stock(
        self,
        ts_code: str,
        start_date: str,
        end_date: str,
        adj: str = "qfq",
        force: bool = False,
    ) -> pd.DataFrame:
        """下载单只股票的前复权日线数据（带本地缓存）

        返回列: trade_date, open, high, low, close, vol, amount
        """
        cache_file = DATA_CACHE_DIR / f"{ts_code}_{adj}.parquet"

        if cache_file.exists() and not force:
            df = pd.read_parquet(cache_file)
            if not df.empty and _cache_covers_start(df["trade_date"].min(), start_date):
                mask = (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
                result = df[mask].copy()
                if not result.empty:
                    return _post_process(result)

        df = self._fetch_stock(ts_code, start_date, end_date, adj)
        if df.empty:
            return df

        # 合并到已有缓存
        if cache_file.exists():
            old = pd.read_parquet(cache_file)
            df = (
                pd.concat([old, df], ignore_index=True)
                .drop_duplicates(subset="trade_date")
                .sort_values("trade_date")
                .reset_index(drop=True)
            )

        df.to_parquet(cache_file, index=False)
        mask = (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
        return _post_process(df[mask].copy())

    def download_batch(
        self,
        ts_codes: list[str],
        start_date: str,
        end_date: str,
        adj: str = "qfq",
        force: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """批量下载，返回 {ts_code: DataFrame}。缓存命中时跳过 sleep。"""
        result: dict[str, pd.DataFrame] = {}
        total = len(ts_codes)
        for i, code in enumerate(ts_codes):
            cache_file = DATA_CACHE_DIR / f"{code}_{adj}.parquet"
            from_cache = False
            try:
                # 检查是否可以直接从缓存读取（不触发网络请求）
                if not force and cache_file.exists():
                    cached_df = pd.read_parquet(cache_file)
                    if not cached_df.empty:
                        mask = (cached_df["trade_date"] >= start_date) & (cached_df["trade_date"] <= end_date)
                        result_df = cached_df[mask].copy()
                        # 缓存覆盖请求起始日期，或股票上市晚于请求起始日（IPO 日期在 start_date 之后）
                        cache_min = cached_df["trade_date"].min()
                        if not result_df.empty and (
                            _cache_covers_start(cache_min, start_date)
                            or str(cache_min) > start_date  # 股票上市晚于起始日，缓存有效
                        ):
                            result[code] = _post_process(result_df)
                            from_cache = True
                            if (i + 1) % 500 == 0:
                                logger.info("[%d/%d] 从缓存加载（最近一批）", i + 1, total)
                            continue

                logger.info("[%d/%d] 正在下载 %s", i + 1, total, code)
                df = self.download_stock(code, start_date, end_date, adj, force)
                if not df.empty:
                    result[code] = df
            except Exception as exc:
                logger.warning("下载 %s 失败: %s", code, exc)
            if not from_cache:
                time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        logger.info("批量下载完成：成功 %d / %d", len(result), total)
        return result

    def download_benchmark(
        self,
        start_date: str,
        end_date: str,
        ts_code: str = BENCHMARK_CODE,
        force: bool = False,
    ) -> pd.DataFrame:
        """下载指数日线数据（沪深 300）"""
        cache_file = DATA_CACHE_DIR / f"{ts_code}_index.parquet"

        if cache_file.exists() and not force:
            df = pd.read_parquet(cache_file)
            if not df.empty and _cache_covers_start(df["trade_date"].min(), start_date):
                mask = (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
                result = df[mask].copy()
                if not result.empty:
                    return _post_process(result)

        df = self.pro.index_daily(ts_code=ts_code, start_date=start_date, end_date=end_date)
        time.sleep(TUSHARE_RATE_LIMIT_SLEEP)
        if df is None or df.empty:
            logger.warning("指数 %s 数据为空", ts_code)
            return pd.DataFrame()

        cols = ["trade_date", "open", "high", "low", "close", "vol", "amount"]
        df = df[[c for c in cols if c in df.columns]].sort_values("trade_date").reset_index(drop=True)

        if cache_file.exists():
            old = pd.read_parquet(cache_file)
            df = (
                pd.concat([old, df], ignore_index=True)
                .drop_duplicates(subset="trade_date")
                .sort_values("trade_date")
                .reset_index(drop=True)
            )

        df.to_parquet(cache_file, index=False)
        mask = (df["trade_date"] >= start_date) & (df["trade_date"] <= end_date)
        return _post_process(df[mask].copy())

    def fetch_trade_calendar(
        self,
        start_date: str,
        end_date: str,
        exchange: str = "SSE",
    ) -> list[str]:
        """从 Tushare 获取交易日历，返回 YYYYMMDD 字符串列表。"""
        cache_file = DATA_CACHE_DIR / f"trade_cal_{exchange}_{start_date}_{end_date}.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            return df["cal_date"].astype(str).tolist()

        df = _retry_request(
            lambda: self.pro.trade_cal(
                exchange=exchange,
                start_date=start_date,
                end_date=end_date,
                is_open="1",
                fields="cal_date",
            ),
            sleep_sec=QLIB_SYNC_SLEEP_SEC,
            retry_max=QLIB_SYNC_RETRY_MAX,
            retry_base_sec=QLIB_SYNC_RETRY_BASE_SEC,
        )
        if df is None or df.empty:
            return []
        df = df.sort_values("cal_date")
        df.to_parquet(cache_file, index=False)
        return df["cal_date"].astype(str).tolist()

    def download_all_a_daily(
        self,
        trade_dates: list[str],
        *,
        sleep_sec: float | None = None,
        retry_max: int | None = None,
        retry_base_sec: float | None = None,
        chunk_size: int = 5,
        on_chunk: "Callable[[str, str, pd.DataFrame], None] | None" = None,
    ) -> dict[str, pd.DataFrame]:
        """按交易日批量拉取全 A 股日线数据（不复权）。

        使用 pro.daily(trade_date=YYYYMMDD) 每次拉取单日全市场约 5000 行，
        比逐股下载效率高几个数量级。

        Args:
            trade_dates: YYYYMMDD 字符串列表（已排序）
            sleep_sec: 每次请求后 sleep 秒数，None 使用配置默认值
            retry_max: 限频重试次数，None 使用配置默认值
            retry_base_sec: 指数退避基数，None 使用配置默认值
            chunk_size: 每块包含的交易日数，用于进度日志
            on_chunk: 每块完成后的回调 (start_date, end_date, chunk_df)，
                      供 qlib_storage 实时写入 bin 文件

        Returns:
            {ts_code: DataFrame(trade_date, open, high, low, close, vol, amount)}
            trade_date 为 YYYYMMDD 字符串格式（与 Tushare 原始格式一致）
        """
        _sleep = sleep_sec if sleep_sec is not None else QLIB_SYNC_SLEEP_SEC
        _retry = retry_max if retry_max is not None else QLIB_SYNC_RETRY_MAX
        _base = retry_base_sec if retry_base_sec is not None else QLIB_SYNC_RETRY_BASE_SEC

        result: dict[str, list[pd.DataFrame]] = {}
        total = len(trade_dates)
        n_chunks = (total + chunk_size - 1) // chunk_size if total else 0

        for chunk_idx, i in enumerate(range(0, total, chunk_size), 1):
            chunk_dates = trade_dates[i : i + chunk_size]
            chunk_start = chunk_dates[0]
            chunk_end = chunk_dates[-1]
            chunk_frames: list[pd.DataFrame] = []

            for date in chunk_dates:
                df = _retry_request(
                    lambda d=date: self.pro.daily(trade_date=d),
                    sleep_sec=_sleep,
                    retry_max=_retry,
                    retry_base_sec=_base,
                )
                if df is None or df.empty:
                    continue
                cols = ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"]
                df = df[[c for c in cols if c in df.columns]].copy()
                for col in ["open", "high", "low", "close", "vol", "amount"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                chunk_frames.append(df)

            if chunk_frames:
                chunk_df = pd.concat(chunk_frames, ignore_index=True)
                if on_chunk is not None:
                    on_chunk(chunk_start, chunk_end, chunk_df)
                for code, grp in chunk_df.groupby("ts_code"):
                    result.setdefault(code, []).append(
                        grp.drop(columns=["ts_code"]).sort_values("trade_date").reset_index(drop=True)
                    )

            logger.info(
                "[chunk %d/%d] %s~%s 已处理 %d 个交易日",
                chunk_idx,
                n_chunks,
                chunk_start,
                chunk_end,
                len(chunk_dates),
            )

        return {
            code: pd.concat(frames, ignore_index=True)
            .drop_duplicates("trade_date")
            .sort_values("trade_date")
            .reset_index(drop=True)
            for code, frames in result.items()
        }

    # ── 私有方法 ───────────────────────────────────────────────────────────────

    def _fetch_stock(
        self, ts_code: str, start_date: str, end_date: str, adj: str
    ) -> pd.DataFrame:
        try:
            df = ts.pro_bar(
                ts_code=ts_code,
                adj=adj,
                start_date=start_date,
                end_date=end_date,
                freq="D",
            )
        except Exception as exc:
            logger.error("pro_bar 请求失败 %s: %s", ts_code, exc)
            return pd.DataFrame()

        if df is None or df.empty:
            return pd.DataFrame()

        cols = ["trade_date", "open", "high", "low", "close", "vol", "amount"]
        df = df[[c for c in cols if c in df.columns]].sort_values("trade_date").reset_index(drop=True)
        return df


# ── 辅助函数 ───────────────────────────────────────────────────────────────────

def _cache_covers_start(cache_min_date, start_date: str, grace_days: int = 10) -> bool:
    """判断缓存的最早日期是否覆盖请求的起始日期。

    允许 grace_days 天的宽限（处理节假日、周末等非交易日偏差），
    但若缓存最早日期比请求起始日期晚超过 grace_days 天，则认为缓存不足。
    """
    import pandas as pd
    cache_min = pd.to_datetime(str(cache_min_date), format="%Y%m%d", errors="coerce")
    req_start = pd.to_datetime(start_date, format="%Y%m%d", errors="coerce")
    if pd.isna(cache_min) or pd.isna(req_start):
        return False
    return (cache_min - req_start).days <= grace_days


def _post_process(df: pd.DataFrame) -> pd.DataFrame:
    """统一列类型：trade_date -> datetime，数值列 -> float"""
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for col in ["open", "high", "low", "close", "vol", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("trade_date").reset_index(drop=True)
    return df


def _retry_request(
    fn: Callable[[], pd.DataFrame | None],
    *,
    sleep_sec: float = 0.5,
    retry_max: int = 3,
    retry_base_sec: float = 1.0,
) -> pd.DataFrame | None:
    """带指数退避重试的 Tushare 请求包装器。

    Args:
        fn: 无参可调用对象，返回 DataFrame 或 None
        sleep_sec: 每次成功请求后的 sleep 间隔（秒）
        retry_max: 最大重试次数
        retry_base_sec: 退避基数，实际等待 base * 2^attempt 秒

    Returns:
        DataFrame 或 None（全部重试失败时）
    """
    last_exc: Exception | None = None
    for attempt in range(retry_max + 1):
        try:
            result = fn()
            time.sleep(sleep_sec)
            return result
        except Exception as exc:
            last_exc = exc
            wait = retry_base_sec * (2 ** attempt)
            logger.warning(
                "Tushare 请求失败（attempt %d/%d）: %s，%.1fs 后重试",
                attempt + 1,
                retry_max + 1,
                exc,
                wait,
            )
            time.sleep(wait)
    logger.error("Tushare 请求超过最大重试次数，放弃: %s", last_exc)
    return None
