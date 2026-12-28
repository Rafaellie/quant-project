"""
Trade journal: catat setiap transaksi ke CSV untuk analisis post-trade dan audit.
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from typing import Optional


class TradeJournal:
    def __init__(self, path: str = "logs/trade_journal.csv"):
        self.path = path
        self._header_written = os.path.exists(path) and os.path.getsize(path) > 0

    def log(
        self,
        timestamp: datetime | None = None,
        symbol: str = "",
        side: str = "",
        quantity: float = 0.0,
        price: float = 0.0,
        commission: float = 0.0,
        pnl: float = 0.0,
        strategy: str = "",
        mode: str = "paper",
        tag: str = "",
    ) -> None:
        ts = timestamp or datetime.now()
        row = {
            "timestamp": ts.isoformat(),
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "commission": commission,
            "pnl": pnl,
            "strategy": strategy,
            "mode": mode,
            "tag": tag,
        }

        new = not self._header_written
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)

    def log_fill(
        self,
        fill,
        strategy: str = "",
        mode: str = "paper",
    ) -> None:
        """Log dari objek Fill (execution)."""
        self.log(
            timestamp=fill.timestamp,
            symbol=fill.symbol,
            side=fill.side.value if hasattr(fill.side, "value") else str(fill.side),
            quantity=fill.quantity,
            price=fill.price,
            commission=fill.commission,
            strategy=strategy,
            mode=mode,
        )