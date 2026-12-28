"""
Unified trading runner.

Mengatur seluruh alur trading:
  1. Load konfigurasi dari config/default.yaml + env vars
  2. Inisialisasi broker (PaperBroker / KalshiBroker / MT5Broker)
  3. Inisialisasi strategi (KalshiDiffusionStrategy / MT5NeuralStrategy)
  4. Loop utama: ambil data -> strategi on_bar -> eksekusi order -> manajemen risiko -> monitoring
  5. Dukung mode backtest, paper, dan live
"""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass
from typing import Optional

from src.config import config
from src.execution.paper import PaperBroker
from src.execution.kalshi import KalshiBroker
from src.execution.mt5 import MT5Broker
from src.strategies.kalshi_diffusion import KalshiDiffusionStrategy
from src.strategies.mt5_neural import MT5NeuralStrategy
from src.risk.limits import RiskLimits
from src.monitoring.logger import setup_logging, get_logger
from src.monitoring.journal import TradeJournal

logger = get_logger("runner")


@dataclass
class RunnerConfig:
    mode: str = "paper"
    env: str = "demo"
    symbol: str = "XAUUSD"
    strategy_name: str = "kalshi_diffusion"
    poll_sec: float = 3.0
    bankroll: float = 500.0
    log_level: str = "INFO"
    log_file: str = "logs/runner.log"


class TradingRunner:
    def __init__(self, runner_cfg: RunnerConfig | None = None):
        self.cfg = runner_cfg or RunnerConfig()
        setup_logging(level=self.cfg.log_level, log_file=self.cfg.log_file)

        self.broker = self._create_broker()
        self.strategy = self._create_strategy()
        self._link_broker_to_strategy()

        risk_raw = config.risk
        self.risk_limits = RiskLimits(
            bankroll=risk_raw.get("bankroll", self.cfg.bankroll),
            daily_loss_limit_pct=risk_raw.get("daily_loss_limit_pct", 0.05),
            daily_profit_lock_pct=risk_raw.get("daily_profit_lock_pct", 0.0),
            max_equity_drawdown_pct=risk_raw.get("max_equity_drawdown_pct", 0.05),
            max_open_positions=risk_raw.get("max_open_positions", 2),
            max_exposure_pct=risk_raw.get("max_exposure_pct", 0.20),
        )

        self.stop = False
        self.equity = self.cfg.bankroll
        self.journal = TradeJournal(path="logs/trade_journal.csv")

        logger.info(f"TradingRunner diinisialisasi | mode={self.cfg.mode} | strategi={self.cfg.strategy_name}")

    def _create_broker(self):
        if self.cfg.strategy_name == "kalshi_diffusion":
            kcfg = config.kalshi
            env = self.cfg.env
            key_id = kcfg.get("api_key_id") or os.getenv("KALSHI_API_KEY_ID")
            key_path = kcfg.get("private_key_path") or os.getenv("KALSHI_PRIVATE_KEY_PATH")
            return KalshiBroker(env=env, key_id=key_id, key_path=key_path)
        elif self.cfg.strategy_name == "mt5_neural":
            mtcfg = config.strategies.get("mt5_neural", {})
            return MT5Broker(
                symbol=self.cfg.symbol,
                magic_number=int(mtcfg.get("magic_number", 777999)),
                path=os.getenv("MT5_PATH"),
                login=int(os.getenv("MT5_LOGIN")) if os.getenv("MT5_LOGIN") else None,
                password=os.getenv("MT5_PASSWORD"),
                server=os.getenv("MT5_SERVER"),
            )
        else:
            return PaperBroker(initial_cash=self.cfg.bankroll)

    def _create_strategy(self):
        p = config.strategies.get(self.cfg.strategy_name, {})
        if self.cfg.strategy_name == "kalshi_diffusion":
            return KalshiDiffusionStrategy(params=p)
        elif self.cfg.strategy_name == "mt5_neural":
            return MT5NeuralStrategy(params=p)
        else:
            raise ValueError(f"Strategi tidak dikenal: {self.cfg.strategy_name}")

    def _link_broker_to_strategy(self):
        if isinstance(self.strategy, KalshiDiffusionStrategy):
            self.strategy.kalshi_client = self.broker
        elif isinstance(self.strategy, MT5NeuralStrategy):
            self.strategy.mt5_broker = self.broker

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        if not self.broker.connect():
            logger.error("Gagal terhubung ke broker.")
            return

        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))

        logger.info(f"Runner dimulai | mode={self.cfg.mode}")

        try:
            while not self.stop:
                self._cycle()
                time.sleep(max(0.2, self.cfg.poll_sec))
        except Exception as e:
            logger.exception(f"Error fatal di runner: {e}")
        finally:
            self.broker.disconnect()
            logger.info("Runner berhenti.")

    def _cycle(self) -> None:
        now = time.time()

        acc_info = self.broker.get_account_info()
        self.equity = float(acc_info.get("equity", self.cfg.bankroll))

        positions = self.broker.get_positions()
        exposure = sum(
            p.get("quantity", 0) * p.get("avg_price", 0) for p in positions.values()
        )

        context = {
            "now": now,
            "equity": self.equity,
            "exposure": exposure,
            "positions": positions,
            "mode": self.cfg.mode,
            "poll_sec": self.cfg.poll_sec,
            "risk_limits": self.risk_limits,
        }

        if isinstance(self.strategy, MT5NeuralStrategy):
            context["df"] = self._get_mt5_df()

        try:
            signals = self.strategy.on_bar(None, context)
        except Exception as e:
            logger.exception(f"Strategi error: {e}")
            return

        if not signals:
            return

        for sig in signals:
            self._execute_signal(sig, context)

    def _get_mt5_df(self):
        """Ambil data OHLCV terbaru dari MT5 untuk strategi neural."""
        try:
            import MetaTrader5 as mt5
            import pandas as pd
            rates = mt5.copy_rates_from_pos(self.cfg.symbol, mt5.TIMEFRAME_M5, 0, 200)
            if rates is None or len(rates) < 100:
                return None
            df = pd.DataFrame(rates)
            if "tick_volume" not in df.columns and "volume" in df.columns:
                df["tick_volume"] = df["volume"]
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            return df
        except Exception as e:
            logger.debug(f"Gagal ambil data MT5: {e}")
            return None

    def _execute_signal(self, sig, context: dict) -> None:
        mode = context.get("mode", "paper")
        positions = context.get("positions", {})

        buy_count = len([p for p in positions.values() if p.get("side") == "buy"])
        sell_count = len([p for p in positions.values() if p.get("side") == "sell"])

        if isinstance(self.strategy, MT5NeuralStrategy):
            if not self._mt5_active_hour():
                return
            spread = self._mt5_spread()
            if spread is not None and spread > self.strategy.max_spread_points:
                return

            if sig.direction > 0 and sell_count > 0:
                self._close_side("sell")
                return
            if sig.direction < 0 and buy_count > 0:
                self._close_side("buy")
                return

        qty = self._calculate_qty(sig, context)
        if qty < 1:
            return

        from src.execution.broker import Order, OrderSide, OrderType
        side = OrderSide.BUY if sig.direction > 0 else OrderSide.SELL
        order = Order(
            symbol=self.cfg.symbol,
            side=side,
            quantity=qty,
            order_type=OrderType.MARKET if sig.order_type == "market" else OrderType.LIMIT,
            price=sig.price,
        )

        try:
            filled_order = self.broker.place_order(order)
            if filled_order.status.value == "filled":
                logger.info(f"Order terisi | {side.value} {qty} {self.cfg.symbol} @ {filled_order.avg_fill_price}")
                from datetime import datetime
                self.journal.log(
                    timestamp=datetime.now(),
                    symbol=self.cfg.symbol,
                    side=side.value,
                    quantity=qty,
                    price=filled_order.avg_fill_price,
                    commission=filled_order.commission,
                    strategy=self.cfg.strategy_name,
                    mode=mode,
                    tag=sig.reason,
                )
        except Exception as e:
            logger.error(f"Gagal eksekusi order: {e}")

    def _calculate_qty(self, sig, context: dict) -> float:
        equity = context.get("equity", self.cfg.bankroll)
        exposure = context.get("exposure", 0.0)
        price = sig.price or self.broker.get_last_price(self.cfg.symbol) or 0.0

        if isinstance(self.strategy, KalshiDiffusionStrategy):
            return float(self.strategy.size(sig, equity, exposure, 0))
        else:
            return self.strategy.base_lots

    def _mt5_active_hour(self) -> bool:
        import datetime
        now_h = datetime.datetime.now().hour
        active_hours = self.strategy.params.get("active_hours", list(range(8, 24)) + [0, 1])
        return now_h in active_hours

    def _mt5_spread(self) -> Optional[float]:
        try:
            import MetaTrader5 as mt5
            tick = mt5.symbol_info_tick(self.cfg.symbol)
            if tick is None:
                return None
            info = mt5.symbol_info(self.cfg.symbol)
            point = info.point if info else 0.0001
            return (tick.ask - tick.bid) / point
        except Exception:
            return None

    def _close_side(self, side: str) -> None:
        try:
            positions = self.broker.get_positions()
            from src.execution.broker import Order, OrderSide, OrderType
            for sym, pos in positions.items():
                if pos.get("side") == side:
                    qty = pos.get("quantity", 0)
                    if qty <= 0:
                        continue
                    close_side = OrderSide.SELL if side == "buy" else OrderSide.BUY
                    order = Order(
                        symbol=sym,
                        side=close_side,
                        quantity=qty,
                        order_type=OrderType.MARKET,
                    )
                    self.broker.place_order(order)
                    logger.info(f"Reverse close | {close_side.value} {qty} {sym}")
        except Exception as e:
            logger.error(f"Gagal close posisi: {e}")

    def stop_runner(self) -> None:
        self.stop = True