"""Tushare 工业生产者出厂价格指数（PPI）月度数据模块。

数据来源：Tushare Pro `cn_ppi` 接口（需 600 积分 token）。
提供 3 大类分项：采掘业、原料业、加工业的 YoY / MoM。
发布时间：每月 10-15 日（上月数据），比 NBS 季度产能数据早约 1.5 个月。

CITICS 行业 → PPI 大类映射：
  采掘业  → 有色金属、钢铁（矿采端）
  原料业  → 有色金属、基础化工、钢铁（冶炼端）
  加工业  → 机械、电力电器设备、通信设备、半导体、电子元器件、国防军工

信号逻辑：
  MoM > 0 = 出厂价格环比回升 = 产能景气向上 → pass
  YoY > 0 = 同比改善 → pass（消除季节性，可选）
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "tushare_ppi.parquet"

# ── CITICS 行业 → PPI 大类映射 ─────────────────────────────────────────────────
# 值为 Tushare cn_ppi 字段名列表（同行业取均值）
#   采掘业：ppi_mp_qm_mom / yoy
#   原料业：ppi_mp_rm_mom / yoy
#   加工业：ppi_mp_p_mom  / yoy

CITIC_TO_PPI: dict[str, list[str]] = {
    # 采掘业：有色金属原矿 & 铁矿等采矿端
    "有色金属":     ["qm", "rm"],   # 采掘+原料双重信号
    "钢铁":         ["qm", "rm"],
    # 原料业：化工原材料
    "基础化工":     ["rm"],
    # 加工业：各下游制造
    "机械":         ["p"],
    "电力电器设备": ["p"],
    "通信设备":     ["p"],
    "半导体":       ["p"],
    "电子元器件":   ["p"],
    "电子硬件":     ["p"],
    "国防军工":     ["p"],
}

# 大类代号 → mom/yoy 字段前缀
_CATEGORY_PREFIX = {
    "qm": "ppi_mp_qm",   # 采掘业
    "rm": "ppi_mp_rm",   # 原料业
    "p":  "ppi_mp_p",    # 加工业
}


# ── 数据获取与缓存 ─────────────────────────────────────────────────────────────

def _get_tushare_token() -> str:
    """从环境变量或 config 读取 Tushare token。"""
    token = os.environ.get("TUSHARE_TOKEN", "")
    if not token:
        try:
            from config import TUSHARE_TOKEN as _t
            token = _t
        except Exception:
            pass
    return token


def fetch_ppi(start_m: str = "201801", end_m: str | None = None) -> pd.DataFrame:
    """从 Tushare 拉取 cn_ppi 数据。

    Args:
        start_m: 起始月份 YYYYMM
        end_m:   结束月份，默认当月
    Returns:
        DataFrame，行=月份（降序），列含 month, ppi_mp_qm_mom, ppi_mp_rm_mom,
        ppi_mp_p_mom, ppi_mp_qm_yoy, ppi_mp_rm_yoy, ppi_mp_p_yoy 等
    """
    import tushare as ts

    token = _get_tushare_token()
    if not token:
        raise RuntimeError("未找到 TUSHARE_TOKEN，请配置环境变量或 config.py")

    ts.set_token(token)
    pro = ts.pro_api()

    if end_m is None:
        from datetime import datetime
        end_m = datetime.now().strftime("%Y%m")

    logger.info("Tushare: 拉取 cn_ppi %s ~ %s ...", start_m, end_m)
    df = pro.cn_ppi(start_m=start_m, end_m=end_m)
    if df is None or df.empty:
        raise RuntimeError(f"cn_ppi 返回空数据（{start_m}~{end_m}）")

    # month 列：字符串 YYYYMM，按升序排列
    df = df.sort_values("month").reset_index(drop=True)
    logger.info("  返回 %d 条记录（%s ~ %s）", len(df), df["month"].iloc[0], df["month"].iloc[-1])
    return df


def build_ppi_table(force: bool = False) -> pd.DataFrame:
    """拉取并缓存 PPI 数据。

    Args:
        force: True = 全量重新拉取；False = 仅追加缺失月份
    """
    existing = pd.DataFrame()
    if _CACHE_PATH.exists() and not force:
        existing = pd.read_parquet(_CACHE_PATH)

    if existing.empty:
        start_m = "201801"
    else:
        last_month = str(existing["month"].max())
        # 从上次最后月份的下一个月开始
        y, m = int(last_month[:4]), int(last_month[4:])
        m += 1
        if m > 12:
            y += 1; m = 1
        start_m = f"{y}{m:02d}"

    from datetime import datetime
    now = datetime.now()
    # PPI 月度数据在下月中旬（约 15 日）才发布：
    #   M 月数据 → M+1 月 15 日左右发布
    # 因此 end_m 最多只能请求到"上月"（当月数据必定尚未发布）；
    # 若今天是当月 15 日之前，则上月数据也可能还未入库，退回上上月。
    end_y, end_mo = now.year, now.month - 1   # 上月
    if end_mo < 1:
        end_y -= 1; end_mo = 12
    if now.day < 16:                           # 15 日前再退一月
        end_mo -= 1
        if end_mo < 1:
            end_y -= 1; end_mo = 12
    end_m = f"{end_y}{end_mo:02d}"

    if start_m > end_m:
        logger.info("PPI 缓存已是最新（%s）", existing["month"].max() if not existing.empty else "无")
        return existing

    try:
        new_df = fetch_ppi(start_m=start_m, end_m=end_m)
    except Exception as exc:
        logger.error("拉取 Tushare PPI 失败：%s", exc)
        return existing

    if not existing.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["month"]).sort_values("month").reset_index(drop=True)
    else:
        combined = new_df

    _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(_CACHE_PATH, index=False)
    logger.info("PPI 缓存已更新：%d 条（%s ~ %s）", len(combined),
                combined["month"].iloc[0], combined["month"].iloc[-1])
    return combined


def load_ppi() -> pd.DataFrame:
    """加载 PPI 缓存（若不存在则尝试拉取）。"""
    if _CACHE_PATH.exists():
        return pd.read_parquet(_CACHE_PATH)
    logger.info("PPI 缓存不存在，尝试拉取...")
    return build_ppi_table()


# ── PIT 查询 ──────────────────────────────────────────────────────────────────

def _date_int_to_month(date_int: int) -> str:
    """将 YYYYMMDD 整数转为 YYYYMM 字符串。"""
    return str(date_int)[:6]


def get_ppi_on_date(date_int: int, ppi_df: pd.DataFrame | None = None) -> pd.Series | None:
    """PIT 查询：截至 date_int，最新一期 PPI 数据行（作为 Series 返回）。

    发布日约为每月 10-15 日，month=YYYYMM 的数据在当月中旬发布。
    保守处理：month=YYYYMM 的数据在 YYYYMM+1 月 1 日（即下一月）才可用，
    防止前向偏差。
    """
    if ppi_df is None:
        ppi_df = load_ppi()
    if ppi_df is None or ppi_df.empty:
        return None

    query_month = _date_int_to_month(date_int)  # YYYYMM

    # PPI 发布约在当月 15 日，用 YYYYMM15 作为发布日估计
    ppi_df = ppi_df.copy()
    ppi_df["_pub_date"] = ppi_df["month"].astype(str) + "15"

    available = ppi_df[ppi_df["_pub_date"].astype(int) <= date_int]
    if available.empty:
        return None
    return available.iloc[-1]


def get_ppi_signal_for_industry(
    ind_name: str,
    date_int: int,
    ppi_df: pd.DataFrame | None = None,
    use_yoy: bool = False,
) -> tuple[float | None, float | None]:
    """获取 CITICS 行业的 PPI 信号（level=yoy值, trend=mom值）。

    Args:
        ind_name: CITICS 行业名
        date_int: 查询日期 YYYYMMDD
        use_yoy:  True=返回 yoy；默认 False=返回 mom 作为趋势

    Returns:
        (yoy_or_none, mom_or_none)
    """
    cats = CITIC_TO_PPI.get(ind_name)
    if not cats:
        return None, None

    if ppi_df is None:
        ppi_df = load_ppi()

    row = get_ppi_on_date(date_int, ppi_df)
    if row is None:
        return None, None

    yoy_vals, mom_vals = [], []
    for cat in cats:
        prefix = _CATEGORY_PREFIX.get(cat)
        if not prefix:
            continue
        yoy_col = f"{prefix}_yoy"
        mom_col = f"{prefix}_mom"
        if yoy_col in row.index and pd.notna(row[yoy_col]):
            yoy_vals.append(float(row[yoy_col]))
        if mom_col in row.index and pd.notna(row[mom_col]):
            mom_vals.append(float(row[mom_col]))

    yoy = sum(yoy_vals) / len(yoy_vals) if yoy_vals else None
    mom = sum(mom_vals) / len(mom_vals) if mom_vals else None
    return yoy, mom


# ── PpiSignal 类 ───────────────────────────────────────────────────────────────

class PpiSignal:
    """基于 Tushare 分类 PPI 的行业周期信号。

    Args:
        ppi_df:     预加载的 PPI DataFrame（None = 自动加载缓存）
        use_yoy:    True = 用 YoY > 0 作为信号（消除季节性）；False = 用 MoM > 0
        categories: 限制生效的大类列表 ('qm'/'rm'/'p')；None = 全部映射中的类别
    """

    def __init__(
        self,
        ppi_df: pd.DataFrame | None = None,
        *,
        use_yoy: bool = False,
        categories: list[str] | None = None,
    ) -> None:
        self._df = ppi_df
        self._use_yoy = use_yoy
        self._cats_filter = set(categories) if categories else None

    @property
    def name(self) -> str:
        suffix = "YoY" if self._use_yoy else "MoM"
        if self._cats_filter:
            cats_str = "+".join(sorted(self._cats_filter))
            return f"PPI_{cats_str}_{suffix}"
        return f"PPI_{suffix}"

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        cats = CITIC_TO_PPI.get(ind_name)
        if not cats:
            return False, "no_ppi_mapping"

        # 应用类别过滤
        if self._cats_filter:
            cats = [c for c in cats if c in self._cats_filter]
        if not cats:
            return False, "no_ppi_mapping_after_filter"

        if self._df is None:
            from data_source.tushare_ppi import load_ppi
            self._df = load_ppi()

        row = get_ppi_on_date(date_int, self._df)
        if row is None:
            return False, "no_ppi_data"

        trend_vals = []
        trend_label = "yoy" if self._use_yoy else "mom"
        for cat in cats:
            prefix = _CATEGORY_PREFIX.get(cat)
            if not prefix:
                continue
            col = f"{prefix}_{trend_label}"
            if col in row.index and pd.notna(row[col]):
                trend_vals.append(float(row[col]))

        if not trend_vals:
            return False, "no_ppi_value"

        avg_trend = sum(trend_vals) / len(trend_vals)
        if avg_trend > 0:
            return True, f"PPI_{trend_label}={avg_trend:+.2f}"
        return False, f"PPI_{trend_label}={avg_trend:+.2f}<0"
