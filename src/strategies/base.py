"""
Base class strategi dengan interface standar untuk backtest dan live trading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class Signal:
    """Sinal trading yang dihasilkan strategi."""
    direction: int    # 1 = buy, -1 = sell, 0 = flat / no signal
    strength: float = 1.0   # 0.0 - 1.0, keyakinan sinyal
    price: Optional[float] = None  # harga limit (jika order_type = limit)
    order_type: str = "market"     # market | limit
    reason: str = ""               # alasan sinyal untuk journal


class StrategyBase:
    """
    Setiap strategi trading mewarisi class ini.
    
    Metode utama:
      - on_bar(bar, context) -> list[Signal] atau None
      - on_fill(fill, context) -> None (opsional, untuk tracking eksekusi)
      - reset() -> None (reset state antara backtest walk-forward)
    """

    def __init__(self, name: str = "strategy", params: dict | None = None):
        self.name = name
        self.params = params or {}
        self.signals_emitted = 0

    def on_bar(self, bar, context: dict) -> list[Signal] | None:
        """
        Dipanggil setiap bar baru.
        Parameter
        ---------
        bar : BarEvent (atau dict dengan open/high/low/close)
        context : dict berisi portfolio, config, dan objek lain
        
        Return
        ------
        list[Signal] atau None
        """
        raise NotImplementedError

    def on_fill(self, fill, context: dict) -> None:
        """Dipanggil setelah order ter-isi (opsional)."""
        pass

    def reset(self) -> None:
        """Reset state strategi (digunakan antar walk-forward window)."""
        self.signals_emitted = 0

    def _emit(self, direction: int, strength: float = 1.0,
              price: float | None = None, order_type: str = "market",
              reason: str = "") -> list[Signal]:
        self.signals_emitted += 1
        return [Signal(
            direction=direction,
            strength=strength,
            price=price,
            order_type=order_type,
            reason=reason,
        )]