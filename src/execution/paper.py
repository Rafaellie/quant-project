"""
Paper trading executor - simulasi eksekusi tanpa order ke broker nyata.
Digunakan untuk validasi strategi sebelum live trading.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .broker import (
    Broker, Order, Fill, OrderSide, OrderType, OrderStatus,
)


@dataclass
class PaperPosition:
    symbol: str
    side: OrderSide
    quantity: float
    avg_price: float
    current_price: float = 0.0
    unrealized_pnl: float = 0.0


class PaperBroker(Broker):
    """
    Executor simulasi: order di-fill instan pada harga yang ditawarkan,
    dengan commission dan slippage yang dapat dikonfigurasi.
    """

    def __init__(self, initial_cash: float = 100_000.0,
                 commission_pct: float = 0.001,
                 slippage_pct: float = 0.0005):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.positions: dict[str, PaperPosition] = {}
        self.orders: dict[str, Order] = {}
        self.fills: list[Fill] = []
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def place_order(self, order: Order) -> Order:
        if not self._connected:
            order.status = OrderStatus.REJECTED
            return order

        order.client_order_id = order.client_order_id or str(uuid.uuid4())
        order.status = OrderStatus.FILLED

        # Harga fill dengan slippage
        base_price = order.price or 0.0
        if base_price <= 0:
            order.status = OrderStatus.REJECTED
            return order

        # Slippage bergerak terhadap trader
        slip = (1 if order.side == OrderSide.BUY else -1) * base_price * self.slippage_pct
        fill_price = base_price + slip

        notional = order.quantity * fill_price
        commission = notional * self.commission_pct

        # Cek cukup cash untuk BUY
        if order.side == OrderSide.BUY and self.cash < notional + commission:
            order.status = OrderStatus.REJECTED
            return order

        # Update cash
        if order.side == OrderSide.BUY:
            self.cash -= notional + commission
        else:
            self.cash += notional - commission

        # Update posisi
        self._update_position(order.symbol, order.side, order.quantity, fill_price)

        # Catat fill
        fill = Fill(
            order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=fill_price,
            commission=commission,
        )
        self.fills.append(fill)

        order.filled_quantity = order.quantity
        order.avg_fill_price = fill_price
        order.commission = commission
        order.updated_at = datetime.now()
        self.orders[order.client_order_id] = order
        return order

    def cancel_order(self, order_id: str) -> bool:
        if order_id in self.orders:
            self.orders[order_id].status = OrderStatus.CANCELLED
            return True
        return False

    def _update_position(self, symbol: str, side: OrderSide, qty: float, price: float) -> None:
        if symbol not in self.positions:
            self.positions[symbol] = PaperPosition(
                symbol=symbol, side=side, quantity=qty, avg_price=price,
                current_price=price,
            )
            return

        pos = self.positions[symbol]
        if pos.side == side:
            # Tambah posisi arah sama
            total_cost = pos.avg_price * pos.quantity + price * qty
            pos.quantity += qty
            pos.avg_price = total_cost / pos.quantity
        else:
            # Posisi berbalik
            if qty >= pos.quantity:
                # Tutup semua dan buka posisi baru di sisi lain
                remaining = qty - pos.quantity
                pos.side = side
                pos.quantity = remaining
                pos.avg_price = price if remaining > 0 else 0.0
                if remaining == 0:
                    del self.positions[symbol]
            else:
                # Kurangi posisi saja
                pos.quantity -= qty

    def get_positions(self) -> dict:
        return {
            s: {
                "side": p.side.value,
                "quantity": p.quantity,
                "avg_price": p.avg_price,
                "current_price": p.current_price,
                "unrealized_pnl": p.unrealized_pnl,
            }
            for s, p in self.positions.items()
        }

    def get_account_info(self) -> dict:
        equity = self.cash + sum(
            p.quantity * p.current_price for p in self.positions.values()
        )
        return {
            "cash": self.cash,
            "equity": equity,
            "initial_cash": self.initial_cash,
            "total_return": (equity / self.initial_cash - 1) if self.initial_cash else 0.0,
        }

    def get_last_price(self, symbol: str) -> Optional[float]:
        if symbol in self.positions:
            return self.positions[symbol].current_price
        return None

    def update_price(self, symbol: str, price: float) -> None:
        """Update harga terkini untuk mark-to-market (dipanggil oleh loop trading)."""
        if symbol in self.positions:
            self.positions[symbol].current_price = price
            p = self.positions[symbol]
            if p.side == OrderSide.BUY:
                p.unrealized_pnl = (price - p.avg_price) * p.quantity
            else:
                p.unrealized_pnl = (p.avg_price - price) * p.quantity