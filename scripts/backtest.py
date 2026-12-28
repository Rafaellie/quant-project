"""
CLI: jalankan backtest event-driven pada strategi.
Contoh:
    python scripts/backtest.py --data data/XAU_1m_data.csv --symbol XAUUSD --freq 5min --initial-cash 100000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_ohlcv
from src.data.resample import resample_ohlcv
from src.data.validator import quick_validate
from src.backtest.engine import BacktestEngine, BacktestConfig
from src.strategies.base import StrategyBase, Signal


class BuyAndHold(StrategyBase):
    """Contoh strategi sederhana: beli pada bar pertama, tahan hingga akhir."""
    def __init__(self):
        super().__init__(name="buy_and_hold")
        self.invested = False

    def on_bar(self, bar, context):
        if not self.invested:
            self.invested = True
            return self._emit(direction=1, reason="buy and hold entry")
        return None


def main():
    ap = argparse.ArgumentParser(description="Event-driven backtester")
    ap.add_argument("--data", required=True, help="Path ke CSV OHLCV")
    ap.add_argument("--symbol", default="XAUUSD", help="Simbol")
    ap.add_argument("--freq", default="5min", help="Frekuensi resample (mis. 5min)")
    ap.add_argument("--initial-cash", type=float, default=100_000.0)
    ap.add_argument("--commission-pct", type=float, default=0.001)
    ap.add_argument("--slippage-pct", type=float, default=0.0005)
    ap.add_argument("--strategy", choices=["buy_and_hold"], default="buy_and_hold")
    args = ap.parse_args()

    # 1. Load data
    frame = load_ohlcv(args.data, symbol=args.symbol, timeframe=args.freq)

    # 2. Validasi kualitas data
    result = quick_validate(frame.df)
    if not result.is_valid:
        print("DATA VALIDATION FAILED:")
        for e in result.errors:
            print(f"  ERROR: {e}")
        sys.exit(1)
    for w in result.warnings:
        print(f"  WARN: {w}")

    # 3. Resample ke timeframe target
    df = resample_ohlcv(frame.df, freq=args.freq)
    print(f"Data: {len(df)} bar dari {df.index.min()} sampai {df.index.max()}")

    # 4. Setup backtest
    bars = {args.symbol: df}
    strategy = BuyAndHold()
    config = BacktestConfig(
        initial_cash=args.initial_cash,
        commission_pct=args.commission_pct,
        slippage_pct=args.slippage_pct,
    )

    engine = BacktestEngine(bars=bars, strategy=strategy, config=config)
    results = engine.run()

    # 5. Cetak ringkasan
    m = results["metrics"]
    print("\n=== BACKTEST RESULT ===")
    print(f"Initial Cash : ${results['initial_cash']:,.2f}")
    print(f"Final Equity : ${results['final_equity']:,.2f}")
    print(f"Total Return : {results['total_return']:.2%}")
    print(f"CAGR         : {m['annualized_return']:.2%}")
    print(f"Sharpe       : {m['sharpe']:.2f}")
    print(f"Sortino      : {m['sortino']:.2f}")
    print(f"Max Drawdown : {m['max_drawdown']:.2%}")
    print(f"Calmar       : {m['calmar']:.2f}")
    print(f"Win Rate     : {m['win_rate']:.2%}")
    print(f"Profit Factor: {m['profit_factor']:.2f}")
    print(f"VaR 95%      : {m['var_95']:.4%}")
    print(f"CVaR 95%     : {m['cvar_95']:.4%}")
    print(f"N Trades     : {results['n_trades']}")
    print(f"Commission   : ${results['total_commission']:.2f}")
    print(f"Slippage     : ${results['total_slippage']:.2f}")


if __name__ == "__main__":
    main()