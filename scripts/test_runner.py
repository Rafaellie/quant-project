"""Test TradingRunner dengan PaperBroker (mode simulasi)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.trading.runner import TradingRunner, RunnerConfig


def main():
    # Buat runner dengan PaperBroker dan strategi sederhana
    # Untuk strategi kalshi_diffusion, butuh spot_feed yang tidak tersedia tanpa MT5
    # Jadi gunakan PaperBroker dengan strategi default (akan error karena strategi tidak dikenal)
    # Untuk demo, kita coba inisialisasi runner dengan kalshi_diffusion
    # (akan gagal saat on_bar karena spot_feed None, tapi inisialisasi berhasil)

    print("Membuat TradingRunner (mode paper, strategi kalshi_diffusion)...")
    runner_cfg = RunnerConfig(
        mode="paper",
        env="demo",
        strategy_name="kalshi_diffusion",
        bankroll=500.0,
        poll_sec=3.0,
    )
    runner = TradingRunner(runner_cfg)
    print(f"Broker: {type(runner.broker).__name__}")
    print(f"Strategi: {type(runner.strategy).__name__}")
    print(f"Risk limits: bankroll={runner.risk_limits.bankroll}, daily_loss={runner.risk_limits.daily_loss_limit_pct}")
    print("Runner berhasil dibuat! (tidak di-run karena butuh spot feed untuk Kalshi)")
    runner.broker.disconnect()


if __name__ == "__main__":
    main()