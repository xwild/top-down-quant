"""制造业 PMI 月度数据模块（akshare）。

数据来源：akshare `macro_china_pmi_yearly`（NBS 官方制造业 PMI）。
发布时间：每月最后一天，当月数据。
频率：月度，比 NBS 季度产能利用率快 2-3 个月。

信号逻辑：
  PMI > 50 = 制造业整体扩张 → 全制造业行业通过
  PMI < 50 = 制造业收缩 → 所有行业均不通过（严格模式）
  或：用于辅助条件（与其他信号组合）

注意：PMI 只有整体制造业信号，无行业细分。
有效行业 = 所有在 NBS 有产能映射的制造业行业（CITIC_TO_NBS 中的行业）。
非制造业行业（建筑、零售等）不纳入 PMI 信号覆盖。
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "mfg_pmi.parquet"

# PMI 对制造业行业有效（在 NBS 产能数据中有对应）
PMI_COVERED_INDUSTRIES: frozenset[str] = frozenset({
    "有色金属", "电子元器件", "电子硬件", "半导体", "通信设备",
    "电力电器设备", "机械", "基础化工", "国防军工", "发电及电网", "钢铁",
})


# ── 数据获取与缓存 ─────────────────────────────────────────────────────────────

def fetch_pmi() -> pd.DataFrame:
    """从 akshare 拉取制造业 PMI 历史数据。

    Returns DataFrame with columns: date(YYYY-MM-DD str), pmi(float)
    """
    import akshare as ak

    logger.info("akshare: 拉取制造业 PMI...")
    df = ak.macro_china_pmi_yearly()
    if df is None or df.empty:
        raise RuntimeError("macro_china_pmi_yearly 返回空数据")

    # 列：商品, 日期, 今值, 预测值, 前值
    # 日期格式 YYYY-MM-DD（发布日，约月末）
    result = df[["日期", "今值"]].copy()
    result.columns = ["publish_date", "pmi"]
    result["publish_date"] = pd.to_datetime(result["publish_date"])
    result["pmi"] = pd.to_numeric(result["pmi"], errors="coerce")
    result = result.dropna(subset=["pmi"]).sort_values("publish_date").reset_index(drop=True)
    # 从发布日推算对应的统计月份（发布日为月末，即当月 PMI）
    result["stat_month"] = result["publish_date"].dt.to_period("M").astype(str)
    logger.info("  PMI: %d 条（%s ~ %s）", len(result),
                result["publish_date"].iloc[0].date(), result["publish_date"].iloc[-1].date())
    return result


def build_pmi_cache(force: bool = False) -> pd.DataFrame:
    """拉取并缓存 PMI 数据（全量覆盖，数据量小）。"""
    if _CACHE_PATH.exists() and not force:
        existing = pd.read_parquet(_CACHE_PATH)
        # 检查是否有新数据（若最新发布日在 30 天内则直接复用）
        if not existing.empty:
            last = pd.to_datetime(existing["publish_date"].max())
            from datetime import datetime
            days_since = (datetime.now() - last).days
            if days_since < 30:
                logger.info("PMI 缓存已是最新（最后更新 %s，%d 天前）", last.date(), days_since)
                return existing

    try:
        df = fetch_pmi()
    except Exception as exc:
        logger.error("拉取 PMI 失败：%s", exc)
        if _CACHE_PATH.exists():
            return pd.read_parquet(_CACHE_PATH)
        return pd.DataFrame()

    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE_PATH, index=False)
    return df


def load_pmi() -> pd.DataFrame:
    """加载 PMI 缓存（若不存在则尝试拉取）。"""
    if _CACHE_PATH.exists():
        return pd.read_parquet(_CACHE_PATH)
    return build_pmi_cache()


# ── PIT 查询 ──────────────────────────────────────────────────────────────────

def get_pmi_on_date(
    date_int: int,
    pmi_df: pd.DataFrame | None = None,
) -> tuple[float | None, float | None]:
    """PIT 查询：截至 date_int 最新可用 PMI 及与上月环比变动。

    Returns:
        (pmi_value, pmi_mom_change)  其中 mom = 当月 - 上月
    """
    if pmi_df is None:
        pmi_df = load_pmi()
    if pmi_df is None or pmi_df.empty:
        return None, None

    df = pmi_df.copy()
    df["_pub_int"] = pd.to_datetime(df["publish_date"]).dt.strftime("%Y%m%d").astype(int)
    available = df[df["_pub_int"] <= date_int].sort_values("_pub_int")

    if available.empty:
        return None, None

    latest_pmi = float(available["pmi"].iloc[-1])
    if len(available) >= 2:
        prev_pmi = float(available["pmi"].iloc[-2])
        mom = latest_pmi - prev_pmi
    else:
        mom = None

    return latest_pmi, mom


# ── PmiSignal 类 ───────────────────────────────────────────────────────────────

class PmiSignal:
    """基于 NBS 官方制造业 PMI 的全制造业信号。

    Args:
        pmi_df:        预加载的 PMI DataFrame（None = 自动加载缓存）
        threshold:     PMI 门槛值，默认 50.0（扩张/收缩分界线）
        use_mom:       True = 还需要 PMI 环比上升（比上月高）才通过
        covered_only:  True = 只对 PMI_COVERED_INDUSTRIES 中的行业生效；
                       False = 对所有行业都返回相同信号
    """

    def __init__(
        self,
        pmi_df: pd.DataFrame | None = None,
        *,
        threshold: float = 50.0,
        use_mom: bool = False,
        covered_only: bool = True,
    ) -> None:
        self._df = pmi_df
        self._threshold = threshold
        self._use_mom = use_mom
        self._covered_only = covered_only

    @property
    def name(self) -> str:
        suffix = "_MoM" if self._use_mom else ""
        return f"PMI>{self._threshold:.0f}{suffix}"

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        if self._covered_only and ind_name not in PMI_COVERED_INDUSTRIES:
            return False, "not_mfg_industry"

        if self._df is None:
            self._df = load_pmi()

        pmi, mom = get_pmi_on_date(date_int, self._df)

        if pmi is None:
            return False, "no_pmi_data"

        if pmi <= self._threshold:
            return False, f"PMI={pmi:.1f}<={self._threshold}"

        if self._use_mom:
            if mom is None or mom <= 0:
                return False, f"PMI={pmi:.1f}>50 but MoM={mom:+.1f}" if mom is not None else f"PMI={pmi:.1f} no_mom"
            return True, f"PMI={pmi:.1f} MoM={mom:+.1f}"

        return True, f"PMI={pmi:.1f}>{self._threshold}"
