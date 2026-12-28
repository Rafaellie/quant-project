"""
Base class untuk semua strategi trading.
Setiap strategi harus mengimplementasi on_bar() yang menghasilkan sinyal.
"""
from .base import StrategyBase, Signal

__all__ = [
    "StrategyBase",
    "Signal",
]