"""
Antarmuka broker abstrak. Semua executor (paper, MT5, fix API) harus mengimplementasi ini.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"


class OrderStatus(str, Enum):
    PENDING = "pending"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    client_order_id: Optional[str] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    commission: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class Fill:
    order_id: str
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    commission: float
    timestamp: datetime = field(default_factory=datetime.now)


class Broker(ABC):
    """Interface abstrak untuk eksekusi order."""

    @abstractmethod
    def connect(self) -> bool:
        """Koneksikan ke broker. Return True jika sukses."""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Putuskan koneksi."""
        ...

    @abstractmethod
    def is_connected(self) -> bool:
        ...

    @abstractmethod
    def place_order(self, order: Order) -> Order:
        """Tempatkan order. Return Order dengan status terupdate."""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        ...

    @abstractmethod
    def get_positions(self) -> dict:
        """Return dict symbol -> position info."""
        ...

    @abstractmethod
    def get_account_info(self) -> dict:
        """Return info akun (balance, equity, margin, dll)."""
        ...

    @abstractmethod
    def get_last_price(self, symbol: str) -> Optional[float]:
        ...