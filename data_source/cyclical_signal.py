"""产业周期信号抽象层。

定义统一的 IndustryCyclicalSignal Protocol，并提供：
  - NbsCapacitySignal  — 包装现有 NBS 季度产能利用率
  - SignalCombiner     — 多信号 AND / OR / majority_vote 组合

所有子类都在 data_source/tushare_ppi.py、commodity_futures.py、mfg_pmi.py 中实现。
"""
from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import pandas as pd

logger = logging.getLogger(__name__)


# ── 信号协议 ───────────────────────────────────────────────────────────────────

@runtime_checkable
class IndustryCyclicalSignal(Protocol):
    """所有行业周期信号的统一接口。

    实现者返回 (pass_bool, reason_str)：
      - True  = 该行业本期信号向上，策略持有
      - False = 信号向下或无数据，策略跳过
      - str   = 简短说明（用于日志/报告）
    """

    @property
    def name(self) -> str:
        """信号名称，用于报告标签。"""
        ...

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        """
        Args:
            ind_name:  CITICS 行业名称（如 '有色金属'）
            date_int:  查询日期（YYYYMMDD 整数，PIT 严格）
        Returns:
            (True/False, reason)
        """
        ...


# ── NBS 产能利用率信号 ─────────────────────────────────────────────────────────

class NbsCapacitySignal:
    """包装 data_source.nbs_capacity，提供统一 get_pass 接口。

    Args:
        capacity_df:     nbs_capacity.load_capacity() 返回的宽表
        use_trend:       True = QoQ > 0 才通过（默认）
        use_level:       True = 绝对值 >= level_threshold 才通过
        level_threshold: 产能利用率绝对值门槛（%），默认 74.0
        use_yoy:         True = 用 YoY 同比代替 QoQ 环比（消除季节性）
    """

    def __init__(
        self,
        capacity_df: pd.DataFrame,
        *,
        use_trend: bool = True,
        use_level: bool = False,
        level_threshold: float = 74.0,
        use_yoy: bool = False,
    ) -> None:
        self._df = capacity_df
        self._use_trend = use_trend
        self._use_level = use_level
        self._level_threshold = level_threshold
        self._use_yoy = use_yoy

    @property
    def name(self) -> str:
        if self._use_yoy:
            return "NBS_YoY"
        return "NBS_QoQ"

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        from data_source.nbs_capacity import get_citic_capacity, get_citic_capacity_yoy

        level, qoq = get_citic_capacity(ind_name, date_int, self._df)

        if self._use_yoy:
            _, trend_val = get_citic_capacity_yoy(ind_name, date_int, self._df)
            trend_label = "YoY"
        else:
            trend_val = qoq
            trend_label = "QoQ"

        if level is None and trend_val is None:
            return False, "no_nbs_mapping"

        reasons: list[str] = []
        fail = False

        if self._use_level and level is not None:
            if level < self._level_threshold:
                fail = True
                reasons.append(f"level={level:.1f}<{self._level_threshold}")

        if self._use_trend and trend_val is not None:
            if trend_val < 0:
                fail = True
                reasons.append(f"{trend_label}={trend_val:+.2f}<0")
        elif self._use_trend and trend_val is None:
            # 有 level 但没有趋势数据（首期）→ 仅靠 level
            pass

        if fail:
            return False, ",".join(reasons)
        return True, f"{trend_label}={trend_val:+.2f}" if trend_val is not None else f"level={level:.1f}"


# ── 信号组合器 ─────────────────────────────────────────────────────────────────

class SignalCombiner:
    """将多个 IndustryCyclicalSignal 组合成单一决策。

    Args:
        signals:  信号列表，每项需满足 IndustryCyclicalSignal 协议
        mode:
          "AND"           — 全部通过才持有（严格，适合低噪声环境）
          "OR"            — 任一通过即持有（宽松，适合信号覆盖率低时）
          "majority_vote" — 超过半数通过才持有（≥ ceil(n/2)）
    """

    def __init__(self, signals: list, mode: str = "AND") -> None:
        if not signals:
            raise ValueError("signals 不能为空")
        valid_modes = {"AND", "OR", "majority_vote"}
        if mode not in valid_modes:
            raise ValueError(f"mode 必须是 {valid_modes}，得到 '{mode}'")
        self._signals = signals
        self._mode = mode

    @property
    def name(self) -> str:
        names = "+".join(
            s.name if hasattr(s, "name") else type(s).__name__
            for s in self._signals
        )
        return f"[{names}]_{self._mode}"

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        results: list[tuple[bool, str]] = [
            s.get_pass(ind_name, date_int) for s in self._signals
        ]
        passes = [r[0] for r in results]
        reasons = [r[1] for r in results]
        combined_reason = " | ".join(
            f"{s.name if hasattr(s, 'name') else type(s).__name__}:{r}"
            for s, (_, r) in zip(self._signals, results)
        )

        if self._mode == "AND":
            ok = all(passes)
        elif self._mode == "OR":
            ok = any(passes)
        else:  # majority_vote
            import math
            ok = sum(passes) >= math.ceil(len(passes) / 2)

        return ok, combined_reason


# ── 无信号（基准）─────────────────────────────────────────────────────────────

class NoFilterSignal:
    """全部放行，用于 V0 基准对照（无任何信号过滤）。"""

    @property
    def name(self) -> str:
        return "NoFilter"

    def get_pass(self, ind_name: str, date_int: int) -> tuple[bool, str]:
        return True, "no_filter"
