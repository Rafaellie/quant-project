"""Unit tests untuk backtesting engine."""

import pandas as pd
import pytest

from src.backtest.engine import BacktestEngine, BacktestConfig, SignalEvent
from src.backtest.portfolio import Portfolio
from src.strategies.base import StrategyBase, Signal


class AlwaysBuyStrategy(StrategyBase):
    def on_bar(self, bar, context):
        return self._emit(direction=1, reason="always buy")


def _make_bars():
    idx = pd.date_range("2024-01-01", periods=10, freq="5min")
    df = pd.DataFrame({
        "open": [100 + i for i in range(10)],
        "high": [101 + i for i in range(10)],
        "low": [99 + i for i in range(10)],
        "close": [100 + i for i in range(10)],
        "tick_volume": [100] * 10,
    }, index=idx)
    return df


def test_backtest_runs():
    df = _make_bars()
    bars = {"TEST": df}
    strategy = AlwaysBuyStrategy()
    config = BacktestConfig(initial_cash=10_000, commission_pct=0.001, slippage_pct=0.0005)
    portfolio = Portfolio(initial_cash=10_000)

    engine = BacktestEngine(bars=bars, strategy=strategy, config=config, portfolio=portfolio)
    results = engine.run()

    assert results["final_equity"] > 0
    assert results["n_trades"] >= 1
    assert "metrics" in results
    assert "sharpe" in results["metrics"]
    assert "max_drawdown" in results["metrics"]


def test_portfolio_equity():
    port = Portfolio(initial_cash=10_000)
    equity = port.get_equity({})
    assert equity == 10_000