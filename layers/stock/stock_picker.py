"""L3 个股选择 — StockPicker

算法（多维打分）：
  - Alpha360 ML 预测分  (40%)：LightGBM 预测未来收益 rank
  - 风格匹配分         (20%)：个股风格暴露与 L1 强势风格的一致性
  - 基本面分           (20%)：earning + growth + dividend 横截面 rank
  - 技术面分           (20%)：momentum 因子 - volatility 惩罚

在 L2 选出的行业内，按综合分排序选 Top-N 只（可等权 or 得分加权）。
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 风格因子方向
_STYLE_DIRECTION: dict[str, int] = {
    "size": -1, "momentum": 1, "growth": 1,
    "liquidity": 1, "volatility": -1, "earning": 1, "dividend": 1,
}


class StockPicker:
    """L3 个股选择器。

    Parameters
    ----------
    mf_df : pd.DataFrame
        stock_multi_factor 长格式（ts_code, record_date, style_factors, current_return）
    sw_membership : pd.DataFrame
        申万一级行业成分映射（ts_code, l1_name, in_date, out_date）
    ml_bundle : dict | None
        预加载的 LightGBM / Logistic joblib bundle（含 feature_cols, pipeline）。
        若 None 则跳过 ML 评分，退化为纯因子排序。
    ml_feature_cols : list[str] | None
        ML 模型所需特征列名（从 bundle["feature_cols"] 读取）
    w_alpha360 / w_style / w_fundamental / w_technical : float
        各维度权重（总和应为 1）。
    """

    def __init__(
        self,
        mf_df: pd.DataFrame,
        sw_membership: pd.DataFrame,
        ml_bundle: dict[str, Any] | None = None,
        ml_feature_cols: list[str] | None = None,
        w_alpha360: float = 0.40,
        w_style: float = 0.20,
        w_fundamental: float = 0.20,
        w_technical: float = 0.20,
    ) -> None:
        self.w_alpha360 = w_alpha360
        self.w_style = w_style
        self.w_fundamental = w_fundamental
        self.w_technical = w_technical

        self._mf_df = mf_df
        self._sw_membership = sw_membership
        self._ml_bundle = ml_bundle
        self._ml_feature_cols = ml_feature_cols or (
            list(ml_bundle.get("feature_cols", [])) if ml_bundle else []
        )

        # 宽格式缓存（懒加载）
        self._factor_panels: dict[str, pd.DataFrame] | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def score_stocks(
        self,
        date: int,
        industry_pool: list[str],
        active_styles: list[str],
    ) -> pd.DataFrame:
        """
        对 industry_pool 内所有候选股打分。

        Returns
        -------
        pd.DataFrame
            index=ts_code, columns=[alpha360, style, fundamental, technical, total]
        """
        candidates = self._get_candidates(date, industry_pool)
        if not candidates:
            return pd.DataFrame(columns=["alpha360", "style", "fundamental", "technical", "total"])

        panels = self._get_factor_panels()
        mf_today = self._get_mf_today(date, candidates)

        alpha_scores = self._compute_alpha360(mf_today)
        style_scores = self._compute_style_match(mf_today, active_styles)
        fund_scores = self._compute_fundamental(mf_today)
        tech_scores = self._compute_technical(date, candidates, mf_today, panels)

        df = pd.DataFrame({
            "alpha360": alpha_scores,
            "style": style_scores,
            "fundamental": fund_scores,
            "technical": tech_scores,
        }, index=candidates)

        df = df.apply(_rank_zscore, axis=0)  # 各维度截面标准化

        # 若 ML 无效，重新分配权重到其余维度
        if alpha_scores.isna().all() or alpha_scores.abs().sum() == 0:
            total_other = self.w_style + self.w_fundamental + self.w_technical
            w_s = self.w_style / total_other if total_other > 0 else 1 / 3
            w_f = self.w_fundamental / total_other if total_other > 0 else 1 / 3
            w_t = self.w_technical / total_other if total_other > 0 else 1 / 3
            df["total"] = w_s * df["style"].fillna(0) + w_f * df["fundamental"].fillna(0) + w_t * df["technical"].fillna(0)
        else:
            df["total"] = (
                self.w_alpha360 * df["alpha360"].fillna(0)
                + self.w_style * df["style"].fillna(0)
                + self.w_fundamental * df["fundamental"].fillna(0)
                + self.w_technical * df["technical"].fillna(0)
            )
        return df.sort_values("total", ascending=False)

    def select_stocks(
        self,
        date: int,
        industry_pool: list[str],
        active_styles: list[str],
        total_n: int = 30,
        weight_scheme: str = "equal",
    ) -> dict[str, float]:
        """
        选 total_n 只股票并分配权重。

        Parameters
        ----------
        weight_scheme : "equal" | "score"
            等权 or 按得分加权。

        Returns
        -------
        dict[str, float]  ts_code -> 权重（总和 = 1）
        """
        scored = self.score_stocks(date, industry_pool, active_styles)
        if scored.empty:
            return {}

        top = scored.head(total_n)
        codes = top.index.tolist()

        if weight_scheme == "score":
            raw = top["total"].clip(lower=0)
            total = raw.sum()
            weights = (raw / total).to_dict() if total > 0 else {c: 1 / len(codes) for c in codes}
        else:
            weights = {c: 1 / len(codes) for c in codes}

        return weights

    # ── Private ────────────────────────────────────────────────────────────────

    def _get_candidates(self, date: int, industry_pool: list[str]) -> list[str]:
        """从 sw_membership 中取 industry_pool 内、date 当日的候选股票。"""
        mem = self._sw_membership
        if mem.empty:
            return []

        d = int(date)
        name_col = "l1_name" if "l1_name" in mem.columns else "sw_name"
        if name_col not in mem.columns:
            name_col = mem.columns[-1]

        in_window = mem[
            mem[name_col].isin(industry_pool)
            & (mem["in_date"].fillna(0).astype(int) <= d)
            & ((mem["out_date"].isna()) | (mem["out_date"].astype(float).astype("Int64") > d))
        ]
        return in_window["ts_code"].unique().tolist()

    def _get_mf_today(
        self,
        date: int,
        candidates: list[str],
    ) -> pd.DataFrame:
        """取 date（或最近可用日期）候选股票的因子快照。"""
        df = self._mf_df
        date_col = "record_date" if "record_date" in df.columns else "trade_date"

        avail = sorted(d for d in df[date_col].unique() if int(d) <= date)
        if not avail:
            return pd.DataFrame()
        latest = avail[-1]
        sub = df[df[date_col] == latest]
        sub = sub[sub["ts_code"].isin(candidates)]
        return sub.set_index("ts_code").drop(columns=[date_col], errors="ignore")

    def _get_factor_panels(self) -> dict[str, pd.DataFrame]:
        if self._factor_panels is None:
            self._factor_panels = _build_factor_panels(self._mf_df)
        return self._factor_panels

    def _compute_alpha360(self, mf_today: pd.DataFrame) -> pd.Series:
        """ML 模型预测分（若无模型则返回全 NaN）。"""
        if self._ml_bundle is None or mf_today.empty:
            return pd.Series(np.nan, index=mf_today.index)

        feature_cols = self._ml_feature_cols
        available = [c for c in feature_cols if c in mf_today.columns]
        if not available:
            return pd.Series(np.nan, index=mf_today.index)

        X = mf_today[available].copy()
        X = X.fillna(X.median())
        try:
            from models.registry import predict_scores
            preds = predict_scores(self._ml_bundle, X)
            return pd.Series(preds, index=mf_today.index)
        except Exception as e:
            logger.warning("ML 预测失败: %s", e)
            return pd.Series(np.nan, index=mf_today.index)

    def _compute_style_match(
        self,
        mf_today: pd.DataFrame,
        active_styles: list[str],
    ) -> pd.Series:
        """个股风格与强势风格的匹配分（各强势因子方向修正后均值）。"""
        if mf_today.empty or not active_styles:
            return pd.Series(0.0, index=mf_today.index)

        scores = pd.Series(0.0, index=mf_today.index)
        count = 0
        for style in active_styles:
            if style not in mf_today.columns:
                continue
            direction = _STYLE_DIRECTION.get(style, 1)
            s = mf_today[style].copy()
            scores += direction * _rank_zscore(s)
            count += 1

        if count > 0:
            scores /= count
        return scores

    @staticmethod
    def _compute_fundamental(mf_today: pd.DataFrame) -> pd.Series:
        """基本面：earning + growth + dividend 的横截面均值 rank。"""
        if mf_today.empty:
            return pd.Series(dtype=float)

        parts = []
        for col in ["earning", "growth", "dividend"]:
            if col in mf_today.columns:
                parts.append(_rank_zscore(mf_today[col]))

        if not parts:
            return pd.Series(0.0, index=mf_today.index)
        return pd.concat(parts, axis=1).mean(axis=1)

    @staticmethod
    def _compute_technical(
        date: int,
        candidates: list[str],
        mf_today: pd.DataFrame,
        panels: dict[str, pd.DataFrame],
    ) -> pd.Series:
        """技术面：momentum 因子 - volatility 惩罚（从宽格式面板读取）。"""
        if mf_today.empty:
            return pd.Series(dtype=float)

        parts = []
        if "momentum" in mf_today.columns:
            parts.append(_rank_zscore(mf_today["momentum"]))
        if "volatility" in mf_today.columns:
            # 低波动有利 → 取负
            parts.append(-1 * _rank_zscore(mf_today["volatility"]))

        if not parts:
            return pd.Series(0.0, index=mf_today.index)
        return pd.concat(parts, axis=1).mean(axis=1)


# ── 工具函数 ───────────────────────────────────────────────────────────────────

def _rank_zscore(s: pd.Series) -> pd.Series:
    """横截面 rank 后 z-score 标准化。"""
    s = s.dropna()
    if s.empty or s.std() == 0:
        return pd.Series(0.0, index=s.index)
    ranked = s.rank(pct=True)
    return (ranked - ranked.mean()) / ranked.std()


def _build_factor_panels(mf_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """pivot 长格式 mf_df → {factor: 宽格式 DataFrame(date × ts_code)}。"""
    date_col = "record_date" if "record_date" in mf_df.columns else "trade_date"
    factor_cols = [c for c in mf_df.columns if c not in {"ts_code", date_col}]
    panels: dict[str, pd.DataFrame] = {}
    for col in factor_cols:
        try:
            wide = mf_df.pivot_table(index=date_col, columns="ts_code", values=col, aggfunc="last")
            wide.index = wide.index.astype(int)
            panels[col] = wide
        except Exception as e:
            logger.debug("pivot[%s] 失败: %s", col, e)
    return panels


# ── 工厂函数 ───────────────────────────────────────────────────────────────────

def build_stock_picker(
    mf_df: pd.DataFrame,
    use_ml: bool = True,
    universe_key: str = "zz1000",
    model_suffix: str = "_sw",
    **kwargs: Any,
) -> StockPicker:
    """构建 StockPicker，可选加载 ML 模型。"""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import data_source.sw_industry_mapping as swim

    membership = swim.load_membership()

    ml_bundle = None
    ml_feature_cols: list[str] = []
    if use_ml:
        try:
            from models.registry import ModelRegistry
            registry = ModelRegistry()
            ml_bundle = registry.get(universe_key, "lgbm_reg", model_suffix=model_suffix)
            ml_feature_cols = list(ml_bundle.get("feature_cols", []))
            logger.info(
                "已加载 ML 模型 [%s_lgbm_reg%s]，特征列数: %d",
                universe_key, model_suffix, len(ml_feature_cols),
            )
        except Exception as e:
            logger.warning("ML 模型加载失败（将跳过 Alpha360 评分）: %s", e)

    return StockPicker(
        mf_df=mf_df,
        sw_membership=membership,
        ml_bundle=ml_bundle,
        ml_feature_cols=ml_feature_cols,
        **kwargs,
    )
