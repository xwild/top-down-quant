"""L2 行业精选 — IndustrySelector

算法：
1. 从 sw_indicator_l1 面板提取行业 RSI / 收益 / 波动率 / beta / 信息比率
2. 趋势维度（40%）：行业 20/60 日动量 + RSI 位置
3. 产能维度（30%）：NBS 产能利用率 QoQ 变化（若可用）
4. 风格匹配（30%）：行业内成分股风格暴露与 L1 强势风格的相关性
5. 综合得分排序，选 Top-K 行业
"""
from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TREND_WEIGHT = 0.40
CAPACITY_WEIGHT = 0.30
STYLE_MATCH_WEIGHT = 0.30


class IndustrySelector:
    """L2 行业精选器。

    Parameters
    ----------
    sw_panel : pd.DataFrame
        申万一级行业因子长格式，含列：
        ts_code, name, trade_date, sw_rsi, sw_return, sw_volatility,
        sw_beta, sw_info_ratio
    mf_df : pd.DataFrame
        stock_multi_factor 长格式（用于风格匹配评分），含 ts_code, record_date,
        各风格因子列。
    sw_membership : pd.DataFrame
        申万一级行业 → 成分股映射（load_membership() 返回）
    capacity_df : pd.DataFrame | None
        产能利用率时序（index=date, columns=行业名 or category），可选。
    trend_weight, capacity_weight, style_match_weight : float
        三个维度的权重。
    """

    def __init__(
        self,
        sw_panel: pd.DataFrame,
        mf_df: pd.DataFrame,
        sw_membership: pd.DataFrame,
        capacity_df: pd.DataFrame | None = None,
        trend_weight: float = TREND_WEIGHT,
        capacity_weight: float = CAPACITY_WEIGHT,
        style_match_weight: float = STYLE_MATCH_WEIGHT,
    ) -> None:
        self.trend_weight = trend_weight
        self.capacity_weight = capacity_weight
        self.style_match_weight = style_match_weight

        # 预计算各行业宽格式因子表
        self._industry_panels = self._build_industry_panels(sw_panel)
        self._trend_scores: pd.DataFrame = self._compute_trend_scores()
        self._capacity_df = capacity_df  # 可 None
        self._mf_df = mf_df
        self._sw_membership = sw_membership

        # 缓存各日期风格匹配分（懒计算）
        self._style_match_cache: dict[tuple[int, tuple[str, ...]], pd.Series] = {}

        logger.info(
            "IndustrySelector: %d 个行业, %d 个交易日",
            len(self._industry_panels),
            len(self._trend_scores),
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def score_industries(
        self,
        date: int,
        active_styles: list[str],
    ) -> pd.DataFrame:
        """返回各行业得分 DataFrame（index=行业名, columns=[trend, capacity, style_match, total]）。"""
        trend = self._get_trend_score(date)
        capacity = self._get_capacity_score(date)
        style_match = self._get_style_match_score(date, active_styles)

        industries = trend.index.union(capacity.index).union(style_match.index)
        df = pd.DataFrame(index=industries)
        df["trend"] = trend
        df["capacity"] = capacity
        df["style_match"] = style_match
        df = df.fillna(0.0)

        # 各维度截面标准化后加权
        for col in ["trend", "capacity", "style_match"]:
            s = df[col]
            std = s.std()
            df[col] = (s - s.mean()) / std if std > 0 else 0.0

        df["total"] = (
            self.trend_weight * df["trend"]
            + self.capacity_weight * df["capacity"]
            + self.style_match_weight * df["style_match"]
        )
        return df.sort_values("total", ascending=False)

    def select_industries(
        self,
        date: int,
        active_styles: list[str],
        top_k: int = 6,
    ) -> list[str]:
        """返回 top_k 个行业名称（按综合得分降序）。"""
        scored = self.score_industries(date, active_styles)
        return scored.head(top_k).index.tolist()

    # ── Private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_industry_panels(sw_panel: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame]]:
        """
        返回 {行业名: {因子名: 时序 Series(index=trade_date)}}
        """
        date_col = "trade_date" if "trade_date" in sw_panel.columns else "record_date"
        name_col = "name" if "name" in sw_panel.columns else "ts_code"
        factor_cols = [
            c for c in sw_panel.columns
            if c not in {"ts_code", "name", date_col}
        ]
        panels: dict[str, dict[str, pd.DataFrame]] = {}
        for ind_name, grp in sw_panel.groupby(name_col):
            grp = grp.sort_values(date_col)
            grp[date_col] = grp[date_col].astype(int)
            grp = grp.set_index(date_col)[factor_cols]
            panels[str(ind_name)] = {col: grp[col] for col in factor_cols}
        return panels

    def _compute_trend_scores(self) -> pd.DataFrame:
        """预计算所有行业所有日期的趋势得分（宽格式：index=date, columns=行业名）。"""
        ret_series: dict[str, pd.Series] = {}
        rsi_series: dict[str, pd.Series] = {}

        for ind, factors in self._industry_panels.items():
            if "sw_return" in factors:
                ret_series[ind] = factors["sw_return"].dropna()
            if "sw_rsi" in factors:
                rsi_series[ind] = factors["sw_rsi"].dropna()

        if not ret_series:
            return pd.DataFrame()

        ret_df = pd.DataFrame(ret_series).sort_index()
        rsi_df = pd.DataFrame(rsi_series).sort_index()

        # 20 / 60 日动量
        mom20 = ret_df.rolling(20, min_periods=10).sum()
        mom60 = ret_df.rolling(60, min_periods=30).sum()
        mom_score = 0.6 * mom20 + 0.4 * mom60

        # RSI：50~70 区间最优（趋势而非超买）
        rsi_score = rsi_df.apply(lambda s: _rsi_to_score(s), axis=0)

        trend = 0.7 * _zscore_df(mom_score) + 0.3 * _zscore_df(rsi_score)
        return trend

    def _get_trend_score(self, date: int) -> pd.Series:
        """取指定日期行业趋势得分。"""
        df = self._trend_scores
        if df.empty:
            return pd.Series(dtype=float)
        if date not in df.index:
            avail = df.index[df.index <= date]
            if len(avail) == 0:
                return pd.Series(0.0, index=df.columns)
            date = avail[-1]
        return df.loc[date].fillna(0.0)

    def _get_capacity_score(self, date: int) -> pd.Series:
        """产能利用率信号；若无数据则返回全 0。"""
        if self._capacity_df is None or self._capacity_df.empty:
            industries = list(self._industry_panels.keys())
            return pd.Series(0.0, index=industries)

        cap = self._capacity_df
        cap.index = cap.index.astype(int) if not isinstance(cap.index, pd.DatetimeIndex) else cap.index

        if date not in cap.index:
            avail = cap.index[cap.index <= date]
            if len(avail) == 0:
                return pd.Series(0.0, index=cap.columns)
            date = avail[-1]

        row = cap.loc[date]
        # QoQ 变化：取最近 2 期之差
        idx_pos = cap.index.get_loc(date)
        if idx_pos >= 1:
            prev_date = cap.index[idx_pos - 1]
            qoq = cap.loc[date] - cap.loc[prev_date]
        else:
            qoq = pd.Series(0.0, index=cap.columns)

        score = 0.5 * _zscore_series(row) + 0.5 * _zscore_series(qoq)
        return score.fillna(0.0)

    def _get_style_match_score(
        self,
        date: int,
        active_styles: list[str],
    ) -> pd.Series:
        """计算各行业与强势风格的匹配得分。"""
        key = (date, tuple(sorted(active_styles)))
        if key in self._style_match_cache:
            return self._style_match_cache[key]

        score = self._compute_style_match(date, active_styles)
        self._style_match_cache[key] = score
        return score

    def _compute_style_match(
        self,
        date: int,
        active_styles: list[str],
    ) -> pd.Series:
        """
        对每个行业，计算其成分股在 active_styles 上的平均因子暴露，
        取 active_styles 平均作为行业风格匹配分。
        """
        if not active_styles or self._mf_df.empty or self._sw_membership.empty:
            return pd.Series(0.0, index=list(self._industry_panels.keys()))

        date_col = "record_date" if "record_date" in self._mf_df.columns else "trade_date"

        # 取最近可用的 mf 数据
        avail_dates = self._mf_df[date_col].unique()
        avail_dates = sorted(d for d in avail_dates if int(d) <= date)
        if not avail_dates:
            return pd.Series(0.0, index=list(self._industry_panels.keys()))
        latest = avail_dates[-1]

        mf_today = self._mf_df[self._mf_df[date_col] == latest].set_index("ts_code")
        style_cols = [s for s in active_styles if s in mf_today.columns]
        if not style_cols:
            return pd.Series(0.0, index=list(self._industry_panels.keys()))

        # 取股票→行业映射（PIT）
        d = int(date)
        mem = self._sw_membership
        # stock_sw_l1_on_date 返回 {ts_code: l1_name}
        in_window = mem[
            (mem["in_date"].fillna(0).astype(int) <= d)
            & ((mem["out_date"].isna()) | (mem["out_date"].astype(float).astype("Int64") > d))
        ]
        if in_window.empty:
            return pd.Series(0.0, index=list(self._industry_panels.keys()))

        # 合并风格因子
        name_col = "l1_name" if "l1_name" in in_window.columns else "sw_name"
        merged = in_window[["ts_code", name_col]].merge(
            mf_today[style_cols].reset_index(),
            on="ts_code",
            how="inner",
        )
        if merged.empty:
            return pd.Series(0.0, index=list(self._industry_panels.keys()))

        merged[style_cols] = merged[style_cols].apply(
            lambda s: (s - s.mean()) / (s.std() or 1.0)
        )
        merged["style_score"] = merged[style_cols].mean(axis=1)
        agg = merged.groupby(name_col)["style_score"].mean()
        return agg.fillna(0.0)


# ── 工具函数 ───────────────────────────────────────────────────────────────────

def _zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    mean_ = df.mean(axis=1)
    std_ = df.std(axis=1).replace(0, np.nan)
    return df.sub(mean_, axis=0).div(std_, axis=0).fillna(0.0)


def _zscore_series(s: pd.Series) -> pd.Series:
    std = s.std()
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=s.index)
    return (s - s.mean()) / std


def _rsi_to_score(rsi: pd.Series) -> pd.Series:
    """RSI 转换：50~70 得高分，<30 或 >80 得低分。"""
    score = np.zeros(len(rsi))
    v = rsi.values
    score = np.where((v >= 50) & (v <= 70), 1.0, score)
    score = np.where((v > 70) & (v <= 80), 0.5, score)
    score = np.where((v < 50) & (v >= 40), 0.0, score)
    score = np.where((v < 40) | (v > 80), -1.0, score)
    return pd.Series(score, index=rsi.index)


# ── 工厂函数 ───────────────────────────────────────────────────────────────────

def build_industry_selector(
    mf_df: pd.DataFrame,
    use_cache: bool = True,
) -> IndustrySelector:
    """从缓存加载 sw_indicator_l1 + sw_membership 并构建 IndustrySelector。"""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

    import data_source.sw_indicator_l1 as swi
    import data_source.sw_industry_mapping as swim

    logger.info("加载 sw_indicator_l1 面板...")
    sw_panel = swi.load_panel(prefer_cache=use_cache)
    if sw_panel.empty:
        raise RuntimeError("sw_indicator_l1 面板为空，请先运行: python scripts/sync_data.py")

    logger.info("加载申万行业成分...")
    membership = swim.load_membership()

    cap_df: pd.DataFrame | None = None
    try:
        from data_source.cyclical_signal import load_capacity_signal
        cap_df = load_capacity_signal()
        logger.info("产能利用率信号加载成功")
    except Exception as e:
        logger.warning("产能利用率信号加载失败（将跳过）: %s", e)

    return IndustrySelector(
        sw_panel=sw_panel,
        mf_df=mf_df,
        sw_membership=membership,
        capacity_df=cap_df,
    )
