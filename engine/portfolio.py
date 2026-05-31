"""持仓管理：追踪每只股票的数量、成本和市值"""
from dataclasses import dataclass, field


@dataclass
class Position:
    """单只股票持仓"""

    ts_code: str
    shares: float = 0.0       # 持股数量（股）
    avg_cost: float = 0.0     # 均价成本（元/股）

    @property
    def cost_value(self) -> float:
        return self.shares * self.avg_cost

    def market_value(self, price: float) -> float:
        return self.shares * price

    def pnl(self, price: float) -> float:
        return self.market_value(price) - self.cost_value


class Portfolio:
    """组合持仓与资金管理"""

    def __init__(self, initial_capital: float):
        self.cash: float = initial_capital
        self.positions: dict[str, Position] = {}

    def total_value(self, prices: dict[str, float]) -> float:
        """当前组合总市值（现金 + 持仓市值）"""
        market_val = sum(
            pos.market_value(prices.get(code, pos.avg_cost))
            for code, pos in self.positions.items()
            if pos.shares > 0
        )
        return self.cash + market_val

    def get_weights(self, prices: dict[str, float]) -> dict[str, float]:
        """各股票当前持仓权重"""
        total = self.total_value(prices)
        if total <= 0:
            return {}
        return {
            code: pos.market_value(prices.get(code, pos.avg_cost)) / total
            for code, pos in self.positions.items()
            if pos.shares > 0
        }

    def buy(
        self,
        ts_code: str,
        price: float,
        amount: float,
        commission: float,
    ) -> float:
        """买入操作，返回实际花费（含手续费）"""
        shares = amount / price
        total_cost = amount + commission
        if total_cost > self.cash:
            shares = (self.cash - commission) / price
            if shares <= 0:
                return 0.0
            total_cost = shares * price + commission

        pos = self.positions.get(ts_code, Position(ts_code))
        old_cost = pos.shares * pos.avg_cost
        pos.shares += shares
        pos.avg_cost = (old_cost + shares * price) / pos.shares if pos.shares > 0 else 0
        self.positions[ts_code] = pos
        self.cash -= total_cost
        return total_cost

    def sell(
        self,
        ts_code: str,
        price: float,
        shares: float,
        commission: float,
        stamp_tax: float,
    ) -> float:
        """卖出操作，返回实际收到资金（扣除手续费和印花税）"""
        pos = self.positions.get(ts_code)
        if pos is None or pos.shares <= 0:
            return 0.0

        shares = min(shares, pos.shares)
        proceeds = shares * price
        fees = commission + stamp_tax
        net_proceeds = proceeds - fees

        pos.shares -= shares
        if pos.shares < 1e-6:
            pos.shares = 0.0
            pos.avg_cost = 0.0

        self.cash += net_proceeds
        return net_proceeds

    def sell_all(
        self,
        ts_code: str,
        price: float,
        commission_rate: float,
        stamp_tax_rate: float,
        min_commission: float,
    ) -> float:
        """清仓某只股票"""
        pos = self.positions.get(ts_code)
        if pos is None or pos.shares <= 0:
            return 0.0
        proceeds = pos.shares * price
        commission = max(proceeds * commission_rate, min_commission)
        stamp_tax = proceeds * stamp_tax_rate
        return self.sell(ts_code, price, pos.shares, commission, stamp_tax)

    @property
    def holdings(self) -> dict[str, float]:
        """持仓股票及股数"""
        return {code: pos.shares for code, pos in self.positions.items() if pos.shares > 0}
