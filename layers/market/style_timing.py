"""L1 风格择时 — StyleTimer

数据格式：
  stock_multi_factor 长格式 DataFrame
    columns: ts_code, record_date, size, momentum, growth,
             liquidity, volatility, earning, dividend, current_return

算法：
1. pivot → 因子宽格式（date × ts_code）
2. 每日截面排序 → top/bottom n_quantiles 组 → 多空日收益
3. 多窗口（20/60/120 日）动量得分加权合成
4. 均值回归惩罚（长期 z-score 过高时施压）
5. 输出强势风格集合及得分字典
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

STYLE_COLS: tuple[str, ...] = (
    "size", "momentum", "growth", "liquidity", "volatility", "earning", "dividend"
)

# 高值有利 → +1；低值有利 → -1
STYLE_DIRECTION: dict[str, int] = {
    "size": -1,
    "momentum": 1,
    "growth": 1,
    "liquidity": 1,
    "volatility": -1,
    "earning": 1,
    "dividend": 1,
}

MOMENTUM_WINDOWS = (20, 60, 120)
MOMENTUM_WEIGHTS = (0.5, 0.3, 0.2)


class StyleTimer:
    """L1 风格择时器。

    Parameters
    ----------
    mf_df : pd.DataFrame
        长格式 DataFrame，必须含列：
        ``ts_code``, ``record_date``, 以及各风格因子列，
        以及 ``current_return``（或通过 return_df 传入）。
    return_df : pd.DataFrame | None
        可选，宽格式（index=record_date int, columns=ts_code）个股日收益率。
        若 None 则从 mf_df 的 current_return 字段读取。
    """

    def __init__(
        self,
        mf_df: pd.DataFrame,
        return_df: pd.DataFrame | None = None,
        momentum_windows: Sequence[int] = MOMENTUM_WINDOWS,
        momentum_weights: Sequence[float] = MOMENTUM_WEIGHTS,
        reversion_zscore_thresh: float = 2.0,
        n_quantiles: int = 5,
    ) -> None:
        self.momentum_windows = list(momentum_windows)
        self.momentum_weights = list(momentum_weights)
        self.reversion_zscore_thresh = reversion_zscore_thresh
        self.n_quantiles = n_quantiles

        self._style_returns: pd.DataFrame | None = None
        self._style_scores: pd.DataFrame | None = None

        self._build(mf_df, return_df)

    # ── Public API ─────────────────────────────────────────────────────────────

    def score_styles(self, date: int) -> dict[str, float]:
        """返回指定日期各风格综合得分（越高越强势）。"""
        scores = self._style_scores
        assert scores is not None
        if date not in scores.index:
            avail = scores.index[scores.index <= date]
            if len(avail) == 0:
                return {s: 0.0 for s in STYLE_COLS}
            date = avail[-1]
        return scores.loc[date].to_dict()

    def get_active_styles(self, date: int, top_k: int = 3) -> list[str]:
        """返回 top_k 个强势风格（按得分降序）。"""
        scores = self.score_styles(date)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [s for s, _ in ranked[:top_k]]

    @property
    def style_returns(self) -> pd.DataFrame:
        assert self._style_returns is not None
        return self._style_returns

    @property
    def style_scores(self) -> pd.DataFrame:
        assert self._style_scores is not None
        return self._style_scores

    # ── Build ──────────────────────────────────────────────────────────────────

    def _build(self, mf_df: pd.DataFrame, return_df: pd.DataFrame | None) -> None:
        logger.info("StyleTimer: pivot 因子面板...")
        factor_panels = self._pivot_factors(mf_df)

        if return_df is not None:
            ret_panel = return_df
        elif "current_return" in factor_panels:
            ret_panel = factor_panels["current_return"]
        else:
            raise ValueError(
                "mf_df 中无 current_return 列，且未传入 return_df"
            )

        logger.info("StyleTimer: 计算风格多空日收益...")
        self._style_returns = self._compute_style_returns(factor_panels, ret_panel)

        logger.info("StyleTimer: 计算风格综合得分...")
        self._style_scores = self._compute_scores(self._style_returns)

        logger.info(
            "StyleTimer: 初始化完成，%d 个交易日，%d 个风格",
            len(self._style_returns),
            len(self._style_returns.columns),
        )

    @staticmethod
    def _pivot_factors(mf_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """
        长格式 → 每个因子一张宽格式表（index=record_date int, columns=ts_code）
        """
        date_col = "record_date" if "record_date" in mf_df.columns else "trade_date"
        factor_cols = [
            c for c in mf_df.columns
            if c not in {"ts_code", date_col}
        ]
        panels: dict[str, pd.DataFrame] = {}
        for col in factor_cols:
            try:
                wide = mf_df.pivot_table(
                    index=date_col, columns="ts_code", values=col, aggfunc="last"
                )
                wide.index = wide.index.astype(int)
                panels[col] = wide
            except Exception as e:
                logger.warning("pivot 失败 [%s]: %s", col, e)
        return panels

    def _compute_style_returns(
        self,
        factor_panels: dict[str, pd.DataFrame],
        ret_panel: pd.DataFrame,
    ) -> pd.DataFrame:
        """每日横截面：top 组 - bottom 组，多空日收益。"""
        ret_panel = ret_panel.copy()
        ret_panel.index = ret_panel.index.astype(int)

        common_dates = sorted(
            set(ret_panel.index).intersection(
                *(factor_panels[s].index for s in STYLE_COLS if s in factor_panels)
            )
        )

        result: dict[str, list[float]] = {s: [] for s in STYLE_COLS}
        date_list: list[int] = []

        n_q = self.n_quantiles
        for date in common_dates:
            ret_row = ret_panel.loc[date].dropna()
            for style in STYLE_COLS:
                if style not in factor_panels:
                    result[style].append(np.nan)
                    continue
                factor_row = factor_panels[style].loc[date].dropna()
                common_codes = factor_row.index.intersection(ret_row.index)
                if len(common_codes) < n_q * 2:
                    result[style].append(np.nan)
                    continue

                fvals = factor_row.loc[common_codes]
                rvals = ret_row.loc[common_codes]
                try:
                    labels = pd.qcut(fvals, n_q, labels=False, duplicates="drop")
                except Exception:
                    result[style].append(np.nan)
                    continue

                top_ret = rvals[labels == labels.max()].mean()
                bot_ret = rvals[labels == labels.min()].mean()
                direction = STYLE_DIRECTION.get(style, 1)
                result[style].append(float(direction * (top_ret - bot_ret)))

            date_list.append(date)

        df = pd.DataFrame(result, index=date_list)
        df.index.name = "trade_date"
        return df

    def _compute_scores(self, style_rets: pd.DataFrame) -> pd.DataFrame:
        """多窗口动量 + 均值回归 → 截面 z-score 综合得分。"""
        windows = self.momentum_windows
        weights = self.momentum_weights

        combined: pd.DataFrame | None = None
        for w, wt in zip(windows, weights):
            cum_ret = style_rets.rolling(w, min_periods=max(1, w // 2)).sum()
            mean_ = cum_ret.mean(axis=1)
            std_ = cum_ret.std(axis=1).replace(0, np.nan)
            zscore = cum_ret.sub(mean_, axis=0).div(std_, axis=0)
            part = wt * zscore
            combined = part if combined is None else combined.add(part, fill_value=0.0)

        # 均值回归惩罚
        long_cum = style_rets.rolling(60, min_periods=30).sum()
        long_mean = long_cum.mean(axis=1)
        long_std = long_cum.std(axis=1).replace(0, np.nan)
        long_z = long_cum.sub(long_mean, axis=0).div(long_std, axis=0)
        thresh = self.reversion_zscore_thresh
        penalty = long_z.clip(lower=-thresh, upper=thresh) * (-0.3)

        scores = combined.add(penalty, fill_value=0.0)

        # 最终截面标准化
        s_mean = scores.mean(axis=1)
        s_std = scores.std(axis=1).replace(0, np.nan)
        scores = scores.sub(s_mean, axis=0).div(s_std, axis=0)
        return scores.dropna(how="all")


# ── 工厂函数 ───────────────────────────────────────────────────────────────────

def build_style_timer(use_cache: bool = True) -> StyleTimer:
    """从本地缓存加载 mf 面板并构建 StyleTimer。"""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import data_source.stock_multi_factor as smf

    logger.info("加载 stock_multi_factor 面板 (缓存)...")
    mf_df = smf.load_panel(prefer_cache=use_cache)
    if mf_df.empty:
        raise RuntimeError(
            "stock_multi_factor 面板为空，请先运行: python scripts/sync_data.py"
        )
    logger.info("面板行数: %d", len(mf_df))
    return StyleTimer(mf_df=mf_df)
