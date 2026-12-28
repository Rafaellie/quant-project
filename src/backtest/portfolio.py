"""
Portfolio tracking selama backtest.
Menangani posisi, cash, realized/unrealized PnL, dan trade history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pandas as pd


@dataclass
class TradeRecord:
    symbol: str
    timestamp: pd.Timestamp
    direction: int       # 1 = buy, -1 = sell
    quantity: float
    price: float
    commission: float
    slippage: float
    notional: float


@dataclass
class Portfolio:
    initial_cash: float = 100_000.0
    cash: float = field(init=False)
    positions: dict[str, float] = field(default_factory=dict)  # symbol -> quantity (signed)
    avg_price: dict[str, float] = field(default_factory=dict)  # symbol -> average entry price
    total_commission: float = 0.0
    total_slippage: float = 0.0
    trade_history: List[TradeRecord] = field(default_factory=list)
    _last_price: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.cash = self.initial_cash

    def on_fill(self, fill) -> None:
        symbol = fill.symbol
        direction = fill.direction
        qty = fill.quantity
        price = fill.price
        commission = fill.commission
        slippage = fill.slippage
        notional = qty * price

        # Update cash
        if direction > 0:
            self.cash -= notional + commission
        else:
            self.cash += notional - commission

        self.total_commission += commission
        self.total_slippage += slippage

        # Update posisi & avg price
        cur_qty = self.positions.get(symbol, 0.0)
        cur_avg = self.avg_price.get(symbol, 0.0)

        new_qty = cur_qty + qty
        if new_qty == 0:
            # Posisi tertutup sepenuhnya
            self.positions.pop(symbol, None)
            self.avg_price.pop(symbol, None)
        elif (cur_qty > 0 and new_qty > 0) or (cur_qty < 0 and new_qty < 0):
            # Tambah posisi pada arah yang sama -> weighted avg
            total_cost = cur_avg * abs(cur_qty) + price * abs(qty)
            self.avg_price[symbol] = total_cost / abs(new_qty)
            self.positions[symbol] = new_qty
        else:
            # Posisi bertolak tambah / reverse
            self.positions[symbol] = new_qty
            self.avg_price[symbol] = price if new_qty != 0 else 0.0

        self._last_price[symbol] = price

        self.trade_history.append(TradeRecord(
            symbol=symbol,
            timestamp=fill.timestamp,
            direction=direction,
            quantity=qty,
            price=price,
            commission=commission,
            slippage=slippage,
            notional=notional,
        ))

    def get_equity(self, current_prices: dict[str, float]) -> float:
        """Total equity = cash + nilai mark-to-market posisi."""
        self._last_price.update(current_prices)
        equity = self.cash
        for symbol, qty in self.positions.items():
            px = self._last_price.get(symbol, self.avg_price.get(symbol, 0.0))
            equity += qty * px
        return equity

    def get_last_price(self, symbol: str) -> float | None:
        return self._last_price.get(symbol)