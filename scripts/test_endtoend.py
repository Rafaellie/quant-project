"""End-to-end test backtest dengan data aktual XAUUSD (subset untuk kecepatan)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_ohlcv
from src.data.validator import quick_validate
from src.data.resample import resample_ohlcv
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.backtest.portfolio import Portfolio
from src.strategies.base import StrategyBase, Signal
import pandas as pd


class BuyAndHold(StrategyBase):
    def __init__(self):
        super().__init__(name="buy_and_hold")
        self.invested = False

    def on_bar(self, bar, context):
        if not self.invested:
            self.invested = True
            return self._emit(direction=1, reason="buy_and_hold_entry")
        return None


def main():
    # Load data (subset untuk kecepatan)
    frame = load_ohlcv(
        "data/XAU_1m_data.csv",
        symbol="XAUUSD",
        timeframe="M5",
        start="2023-01-01",
        end="2023-06-01",
    )
    result = quick_validate(frame.df)
    print(f"Valid: {result.is_valid} | Errors: {len(result.errors)} | Warnings: {len(result.warnings)}")

    df = resample_ohlcv(frame.df, freq="5min")
    print(f"Resampled bars: {len(df)} | {df.index.min()} to {df.index.max()}")

    bars = {"XAUUSD": df}
    config = BacktestConfig(initial_cash=100_000, commission_pct=0.001, slippage_pct=0.0005)
    portfolio = Portfolio(initial_cash=100_000)
    engine = BacktestEngine(bars=bars, strategy=BuyAndHold(), config=config, portfolio=portfolio)
    results = engine.run()
    m = results["metrics"]

    print()
    print("=== BACKTEST HASIL (XAUUSD M5, 2023 Q1-Q2) ===")
    print(f"Final Equity : ${results['final_equity']:,.2f}")
    print(f"Total Return : {results['total_return']:.2%}")
    print(f"Sharpe       : {m['sharpe']:.2f}")
    print(f"Sortino      : {m['sortino']:.2f}")
    print(f"Max Drawdown : {m['max_drawdown']:.2%}")
    print(f"Calmar       : {m['calmar']:.2f}")
    print(f"Win Rate     : {m['win_rate']:.2%}")
    print(f"Profit Factor: {m['profit_factor']:.2f}")
    print(f"N Trades     : {results['n_trades']}")


if __name__ == "__main__":
    main()