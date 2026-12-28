"""
Event-driven backtesting engine.

Alur peristiwa:
  BarEvent -> Strategi (menghasilkan SignalEvent) -> OrderManager (OrderEvent)
  -> ExecutionSimulator (FillEvent) -> Portfolio (update posisi & equity)

Biaya transaksi (commission + slippage) diterapkan pada setiap fill.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable
import queue

import pandas as pd


class EventType(str, Enum):
    BAR = "BAR"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"


@dataclass
class BarEvent:
    type: EventType = EventType.BAR
    symbol: str = ""
    timestamp: pd.Timestamp | None = None
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    volume: float = 0.0


@dataclass
class SignalEvent:
    type: EventType = EventType.SIGNAL
    symbol: str = ""
    timestamp: pd.Timestamp | None = None
    direction: int = 0   # 1 = buy, -1 = sell, 0 = flat
    strength: float = 1.0
    order_type: str = "market"   # market | limit
    price: float | None = None


@dataclass
class OrderEvent:
    type: EventType = EventType.ORDER
    symbol: str = ""
    timestamp: pd.Timestamp | None = None
    direction: int = 0
    quantity: float = 0.0
    order_type: str = "market"
    price: float | None = None


@dataclass
class FillEvent:
    type: EventType = EventType.FILL
    symbol: str = ""
    timestamp: pd.Timestamp | None = None
    direction: int = 0
    quantity: float = 0.0
    price: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_per_share: float = 0.0   # commission per unit (opsional)
    commission_pct: float = 0.001       # commission sebagai % dari nilai trade (0.1%)
    slippage_pct: float = 0.0005        # slippage sebagai % dari harga (0.05%)
    min_commission: float = 0.0
    allow_short: bool = True
    max_position_pct: float = 0.95      # Maks % cash yang boleh dipakai per posisi (sisakan untuk komisi)


class BacktestEngine:
    def __init__(
        self,
        bars: dict[str, pd.DataFrame],
        strategy: Callable,
        config: BacktestConfig | None = None,
        portfolio=None,
    ):
        """
        Parameter
        ----------
        bars : dict symbol -> DataFrame (index datetime, kolom OHLCV)
        strategy : callable(event_bar, context) -> list[SignalEvent] atau None
        config : BacktestConfig
        portfolio : Portfolio instance (dibuat otomatis jika None)
        """
        self.bars = bars
        self.strategy = strategy
        self.config = config or BacktestConfig()
        self.events: queue.Queue = queue.Queue()
        self.portfolio = portfolio
        self.signals_generated = 0
        self.orders_created = 0
        self.fills_executed = 0
        self._equity_curve: list[tuple] = []

    def _run(self) -> None:
        # Gabungkan semua timestamp dari semua simbol, urutkan
        all_timestamps: set[pd.Timestamp] = set()
        for df in self.bars.values():
            all_timestamps.update(df.index)
        timestamps = sorted(all_timestamps)

        # Pointer posisi tiap simbol
        pointers: dict[str, int] = {s: 0 for s in self.bars}

        context = {
            "portfolio": self.portfolio,
            "config": self.config,
            "signals": [],
        }

        for ts in timestamps:
            # Emit BAR event untuk setiap simbol yang memiliki bar pada timestamp ini
            for symbol, df in self.bars.items():
                if pointers[symbol] < len(df) and df.index[pointers[symbol]] == ts:
                    row = df.iloc[pointers[symbol]]
                    bar = BarEvent(
                        symbol=symbol,
                        timestamp=ts,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("tick_volume", row.get("volume", 0.0))),
                    )
                    self.events.put(bar)
                    pointers[symbol] += 1

            # Proses semua event yang dihasilkan pada timestamp ini
            while not self.events.empty():
                event = self.events.get()

                if event.type == EventType.BAR:
                    # Strategi menghasilkan sinyal
                    sigs = self.strategy.on_bar(event, context)
                    if sigs:
                        for sig in sigs:
                            # Konversi Signal (strategi) -> SignalEvent (engine)
                            # Untuk market order tanpa harga, gunakan close bar saat ini
                            sig_price = sig.price if sig.price is not None else event.close
                            se = SignalEvent(
                                symbol=event.symbol,
                                timestamp=event.timestamp,
                                direction=sig.direction,
                                strength=sig.strength,
                                price=sig_price,
                                order_type=sig.order_type,
                            )
                            self.events.put(se)
                            self.signals_generated += 1

                elif event.type == EventType.SIGNAL:
                    order = self._signal_to_order(event)
                    if order is not None:
                        self.events.put(order)
                        self.orders_created += 1

                elif event.type == EventType.ORDER:
                    fill = self._execute_order(event)
                    if fill is not None:
                        self.events.put(fill)
                        self.fills_executed += 1

                elif event.type == EventType.FILL:
                    self.portfolio.on_fill(fill)

            # Catat equity setelah semua event pada timestamp ini diproses
            prices = {
                s: self.bars[s].loc[ts, "close"]
                for s in self.bars if ts in self.bars[s].index
            }
            equity = self.portfolio.get_equity(prices)
            self._equity_curve.append((ts, equity))

    def _signal_to_order(self, signal: SignalEvent) -> OrderEvent | None:
        """Konversi sinyal strategi menjadi order berdasarkan aturan risiko."""
        port = self.portfolio
        cfg = self.config

        if signal.direction == 0:
            return None

        price = signal.price
        if price is None:
            price = 0.0

        # Hitung kuantitas berdasarkan max_position_pct dari cash tersedia
        cash = port.cash
        if cash <= 0:
            return None

        # Sisakan cash untuk commission dan slippage
        cash_for_position = cash * cfg.max_position_pct
        cost_buffer = 1.0 + cfg.commission_pct + cfg.slippage_pct
        max_notional = cash_for_position / cost_buffer
        if price > 0:
            qty = max_notional / price
        else:
            qty = 0.0

        if not cfg.allow_short and signal.direction < 0:
            return None

        if qty <= 0:
            return None

        return OrderEvent(
            symbol=signal.symbol,
            timestamp=signal.timestamp,
            direction=signal.direction,
            quantity=qty,
            order_type=signal.order_type,
            price=price,
        )

    def _execute_order(self, order: OrderEvent) -> FillEvent | None:
        """Simulasi eksekusi order dengan commission dan slippage."""
        cfg = self.config
        port = self.portfolio

        # Ambil harga dasar (gunakan close terkini jika price 0)
        price = order.price
        if price == 0.0:
            price = port.get_last_price(order.symbol)
        if price is None or price <= 0:
            return None

        # Aplikasi slippage (harga bergerak tidak menguntungkan trader)
        slip = order.direction * price * cfg.slippage_pct
        fill_price = price + slip

        # Commission
        notional = abs(order.quantity) * fill_price
        commission = max(
            cfg.min_commission,
            notional * cfg.commission_pct + abs(order.quantity) * cfg.commission_per_share,
        )

        # Cek cukup cash
        cost = notional + commission
        if order.direction > 0 and port.cash < cost:
            return None  # Tidak cukup dana

        return FillEvent(
            symbol=order.symbol,
            timestamp=order.timestamp,
            direction=order.direction,
            quantity=order.quantity,
            price=fill_price,
            commission=commission,
            slippage=abs(slip),
        )

    def run(self) -> dict:
        """Jalankan backtest dan kembalikan ringkasan hasil."""
        if self.portfolio is None:
            from .portfolio import Portfolio
            self.portfolio = Portfolio(initial_cash=self.config.initial_cash)

        self._run()
        return self.results()

    def results(self) -> dict:
        port = self.portfolio
        equity_series = pd.Series(
            [eq for _, eq in self._equity_curve],
            index=[ts for ts, _ in self._equity_curve],
        )
        returns = equity_series.pct_change().dropna()

        from .metrics import PerformanceMetrics
        metrics = PerformanceMetrics(returns, equity_series, self.config.initial_cash)

        return {
            "initial_cash": self.config.initial_cash,
            "final_equity": float(equity_series.iloc[-1]) if len(equity_series) else self.config.initial_cash,
            "total_return": float((equity_series.iloc[-1] / equity_series.iloc[0] - 1)) if len(equity_series) > 1 else 0.0,
            "signals_generated": self.signals_generated,
            "orders_created": self.orders_created,
            "fills_executed": self.fills_executed,
            "total_commission": float(port.total_commission),
            "total_slippage": float(port.total_slippage),
            "n_trades": len(port.trade_history),
            "metrics": metrics.to_dict(),
            "equity_curve": equity_series,
            "trade_history": port.trade_history,
        }