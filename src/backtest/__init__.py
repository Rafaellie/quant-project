"""
Backtesting engine event-driven untuk validasi strategi sebelum live.
Terinspirasi dari QuantConnect LEAN dan Backtrader.
"""
from .engine import BacktestEngine, BacktestConfig, BarEvent, SignalEvent, OrderEvent, FillEvent
from .portfolio import Portfolio
from .metrics import PerformanceMetrics, compute_metrics

__all__ = [
    "BacktestEngine",
    "BacktestConfig",
    "BarEvent",
    "SignalEvent",
    "OrderEvent",
    "FillEvent",
    "Portfolio",
    "PerformanceMetrics",
    "compute_metrics",
]