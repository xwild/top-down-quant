"""策略基类：定义所有策略必须实现的接口"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class BacktestConfig:
    """回测参数配置"""

    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003     # 佣金率（双向）
    stamp_tax_rate: float = 0.001       # 印花税率（仅卖出）
    slippage: float = 0.001             # 滑点（双向）
    min_commission: float = 5.0         # 最低佣金（元）
    # 动量策略参数
    lookback_days: int = 20             # 动量回看天数
    top_n: int = 10                     # 持仓数量
    rebalance_freq: str = "M"           # 调仓频率：D=每日, W=每周, M=每月
    limit_threshold: float | None = None  # None=按板块+ST；数值=全局统一阈值（覆盖板块规则）


class Strategy(ABC):
    """回测策略抽象基类"""

    def __init__(self, config: BacktestConfig):
        self.config = config

    @abstractmethod
    def generate_weights(
        self,
        price_matrix: pd.DataFrame,
        date: pd.Timestamp,
    ) -> dict[str, float]:
        """根据截止到 date 的价格矩阵，计算目标持仓权重。

        Args:
            price_matrix: 宽表，index=trade_date（升序），columns=ts_code，值=close 价格
            date: 当前调仓日

        Returns:
            dict {ts_code: weight}，权重之和 <= 1.0；未包含的股票权重视为 0
        """
        ...

    @abstractmethod
    def should_rebalance(self, date: pd.Timestamp, prev_date: pd.Timestamp | None) -> bool:
        """判断当前日期是否需要调仓"""
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__
