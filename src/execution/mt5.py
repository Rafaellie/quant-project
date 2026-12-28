"""
MetaTrader 5 execution adapter.
Mengimplementasi interface Broker untuk trading melalui MT5 terminal.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Optional

import MetaTrader5 as mt5

from .broker import (
    Broker, Order, Fill, OrderSide, OrderType, OrderStatus,
)


class MT5Broker(Broker):
    """
    Executor untuk MetaTrader 5.
    Mengirim order langsung ke server MT5 dengan SL/TP server-side.
    """

    def __init__(
        self,
        symbol: str = "XAUUSD",
        magic_number: int = 777999,
        path: Optional[str] = None,
        login: Optional[int] = None,
        password: Optional[str] = None,
        server: Optional[str] = None,
        deviation: int = 20,
    ):
        self.symbol = symbol
        self.magic_number = magic_number
        self.path = path
        self.login = login
        self.password = password
        self.server = server
        self.deviation = deviation
        self._connected = False

    def connect(self) -> bool:
        if self._connected:
            return True
        ok = mt5.initialize(path=self.path) if self.path else mt5.initialize()
        if not ok:
            return False
        if self.login and self.password and self.server:
            ok = mt5.login(login=self.login, password=self.password, server=self.server)
            if not ok:
                mt5.shutdown()
                return False
        self._connected = True
        return True

    def disconnect(self) -> None:
        if self._connected:
            mt5.shutdown()
            self._connected = False

    def is_connected(self) -> bool:
        return self._connected and mt5.terminal_info() is not None

    def place_order(self, order: Order) -> Order:
        if not self.is_connected():
            order.status = OrderStatus.REJECTED
            return order

        order.client_order_id = order.client_order_id or str(order.symbol)

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            order.status = OrderStatus.REJECTED
            return order

        # Determine price and order type
        if order.side == OrderSide.BUY:
            order_type = mt5.ORDER_TYPE_BUY
            price = tick.ask
            mt5_side = mt5.ORDER_TYPE_BUY
        else:
            order_type = mt5.ORDER_TYPE_SELL
            price = tick.bid
            mt5_side = mt5.ORDER_TYPE_SELL

        # Build request with server-side SL/TP if provided
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": round(order.quantity, 2),
            "type": order_type,
            "price": price,
            "deviation": self.deviation,
            "magic": self.magic_number,
            "comment": "QuantFramework",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        if order.stop_loss:
            request["sl"] = round(order.stop_loss, 2)
        if order.take_profit:
            request["tp"] = round(order.take_profit, 2)

        res = mt5.order_send(request)

        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            order.status = OrderStatus.REJECTED
            order.updated_at = datetime.now()
            return order

        order.status = OrderStatus.FILLED
        order.filled_quantity = float(res.volume)
        order.avg_fill_price = float(res.price)
        order.commission = 0.0  # MT5 commission not directly available from order_send
        order.updated_at = datetime.now()
        return order

    def cancel_order(self, order_id: str) -> bool:
        # MT5 IOC orders fill or reject immediately; no cancel needed.
        return True

    def get_positions(self) -> dict:
        if not self.is_connected():
            return {}
        positions = mt5.positions_get(symbol=self.symbol) or []
        out = {}
        for pos in positions:
            if pos.magic != self.magic_number:
                continue
            side = OrderSide.BUY if pos.type == mt5.ORDER_TYPE_BUY else OrderSide.SELL
            out[pos.symbol] = {
                "side": side.value,
                "quantity": float(pos.volume),
                "avg_price": float(pos.price_open),
                "current_price": 0.0,
                "unrealized_pnl": float(pos.profit),
            }
        return out

    def get_account_info(self) -> dict:
        if not self.is_connected():
            return {"cash": 0.0, "equity": 0.0}
        acc = mt5.account_info()
        if acc is None:
            return {"cash": 0.0, "equity": 0.0}
        return {
            "cash": float(acc.balance),
            "equity": float(acc.equity),
            "balance": float(acc.balance),
            "margin": float(acc.margin),
            "free_margin": float(acc.margin_free),
        }

    def get_last_price(self, symbol: str) -> Optional[float]:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return (tick.bid + tick.ask) / 2.0