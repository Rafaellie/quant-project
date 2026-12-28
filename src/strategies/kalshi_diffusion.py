"""
Kalshi Information Diffusion Strategy.

Port dari logika kalshi_gold_bot.py ke dalam framework StrategyBase.
Core logic:
  1. Fair value dari model difusi harga
  2. Information diffusion: dm_{t+1} = kappa * (f_t - m_t) + eps (RLS dengan forgetting)
  3. Entry hanya jika shock informasi baru + diffusion aktif + edge bersih setelah fee
  4. Manajemen risiko: fractional Kelly, batas per trade, batas eksposur, daily loss limit
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from src.strategies.base import StrategyBase, Signal
from src.risk.sizing import PositionSizer
from src.risk.limits import RiskLimits, check_daily_loss, check_daily_profit_lock
from src.monitoring.journal import TradeJournal


@dataclass
class Quote:
    """Ringkasan quote pasar Kalshi untuk satu strike."""
    ticker: str
    series: str
    strike_type: str
    floor: Optional[float]
    cap: Optional[float]
    yes_bid: float
    yes_ask: float
    no_bid: float
    no_ask: float
    yes_bid_size: float
    yes_ask_size: float
    close_ts: float

    @property
    def mid(self) -> float:
        return (self.yes_bid + self.yes_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.yes_ask - self.yes_bid

    def tradable(self, max_spread: float) -> bool:
        return 0.0 < self.yes_bid < self.yes_ask < 1.0 and self.spread <= max_spread


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def fee_pc(price: float, coef: float = 0.07) -> float:
    return coef * price * (1.0 - price)


def order_fee(count: int, price: float, coef: float = 0.07) -> float:
    return math.ceil(coef * count * price * (1.0 - price) * 100.0 - 1e-9) / 100.0


def ewma_sigma(closes: list[float], lam: float = 0.94) -> float | None:
    rets = [math.log(b / a) for a, b in zip(closes[:-1], closes[1:]) if a > 0 and b > 0]
    if len(rets) < 30:
        return None
    var = sum(r * r for r in rets) / len(rets)
    ew = var
    for r in rets:
        ew = lam * ew + (1.0 - lam) * r * r
    return max(math.sqrt(0.5 * ew + 0.5 * var), 5e-5)


VOL_MIX = ((0.80, 0.25), (1.00, 0.50), (1.35, 0.25))


def p_above(spot: float, strike: float, minutes: float, sigma_1m: float) -> float:
    if strike <= 0 or spot <= 0:
        return 0.5
    if minutes <= 0:
        return 1.0 if spot > strike else 0.0
    p = 0.0
    for mult, w in VOL_MIX:
        s = sigma_1m * mult * math.sqrt(minutes)
        d = (math.log(spot / strike) - 0.5 * s * s) / s
        p += w * norm_cdf(d)
    return min(max(p, 0.001), 0.999)


def fair_yes(q: Quote, spot_eff: float, sigma_1m: float, tau_min: float) -> float | None:
    st = q.strike_type
    if st in ("greater", "greater_or_equal") and q.floor is not None:
        return p_above(spot_eff, q.floor, tau_min, sigma_1m)
    if st in ("less", "less_or_equal") and q.cap is not None:
        return 1.0 - p_above(spot_eff, q.cap, tau_min, sigma_1m)
    if st == "between" and q.floor is not None and q.cap is not None:
        return min(
            max(
                p_above(spot_eff, q.floor, tau_min, sigma_1m)
                - p_above(spot_eff, q.cap, tau_min, sigma_1m),
                0.001,
            ),
            0.999,
        )
    return None


class DiffusionModel:
    """Information diffusion model: dm_{t+1} = kappa * (f_t - m_t) + eps  (RLS dengan forgetting)."""

    def __init__(self, rho: float = 0.999):
        self.rho = rho
        self.sxx = self.sxy = self.syy = self.n = 0.0

    def update_cycle(self, obs: list[tuple[float, float]]) -> None:
        k = len(obs)
        if not k:
            return
        w, r = 1.0 / k, self.rho
        self.sxx = r * self.sxx + w * sum(g * g for g, _ in obs)
        self.sxy = r * self.sxy + w * sum(g * d for g, d in obs)
        self.syy = r * self.syy + w * sum(d * d for _, d in obs)
        self.n = r * self.n + 1.0

    @property
    def kappa(self) -> float:
        return min(max(self.sxy / self.sxx, 0.0), 1.0) if self.sxx > 1e-9 else 0.0

    @property
    def tstat(self) -> float:
        if self.sxx <= 1e-9 or self.n < 5:
            return 0.0
        k = self.sxy / self.sxx
        sse = max(self.syy - k * self.sxy, 0.0)
        se = math.sqrt(sse / max(self.n - 1.0, 1.0) / self.sxx)
        return k / se if se > 0 else 0.0

    def convergence(self, steps: float) -> float:
        k = self.kappa
        return 1.0 if k >= 1.0 else 1.0 - (1.0 - k) ** steps

    def active(self, n_eff_min: float, kappa_min: float, kappa_t_min: float) -> bool:
        return (
            self.n >= n_eff_min
            and self.kappa >= kappa_min
            and self.tstat >= kappa_t_min
        )


class KalshiDiffusionStrategy(StrategyBase):
    """
    Strategi Information Diffusion untuk pasar Kalshi (XAUUSD binary events).
    """

    def __init__(self, params: dict | None = None):
        super().__init__(name="kalshi_diffusion", params=params or {})
        p = self.params

        # Sinyal
        self.min_edge = float(p.get("min_edge", 0.05))
        self.min_move = float(p.get("min_move", 0.01))
        self.model_weight = float(p.get("model_weight", 0.7))
        self.hold_margin = float(p.get("hold_margin", 0.01))
        self.max_spread = float(p.get("max_spread", 0.06))
        self.min_price = float(p.get("min_price", 0.05))
        self.max_price = float(p.get("max_price", 0.95))
        self.min_seconds_to_close = int(p.get("min_seconds_to_close", 60))
        self.max_minutes_to_close = int(p.get("max_minutes_to_close", 1440))
        self.z_min = float(p.get("z_min", 0.75))
        self.shock_lookback_min = int(p.get("shock_lookback_min", 3))
        self.kappa_min = float(p.get("kappa_min", 0.05))
        self.kappa_t_min = float(p.get("kappa_t_min", 2.0))
        self.n_eff_min = float(p.get("n_eff_min", 200.0))
        self.horizon_sec = int(p.get("horizon_sec", 60))
        self.fee_coef = float(p.get("fee_coef", 0.07))
        self.cooldown_sec = int(p.get("cooldown_sec", 30))
        self.max_new_per_cycle = int(p.get("max_new_per_cycle", 2))

        # Risiko
        self.bankroll = float(p.get("bankroll", 500.0))
        self.kelly_frac = float(p.get("kelly_frac", 0.25))
        self.max_trade_pct = float(p.get("max_trade_pct", 0.02))
        self.max_exposure_pct = float(p.get("max_exposure_pct", 0.20))
        self.max_open_positions = int(p.get("max_open_positions", 6))
        self.max_contracts_per_market = int(p.get("max_contracts_per_market", 200))
        self.daily_loss_limit_pct = float(p.get("daily_loss_limit_pct", 0.05))
        self.daily_profit_lock_pct = float(p.get("daily_profit_lock_pct", 0.0))
        self.max_entries_per_day = int(p.get("max_entries_per_day", 40))
        self.poll_sec = float(p.get("poll_sec", 3.0))

        # State internal
        self.series = list(p.get("series", ["KXGOLD15M", "KXGOLDD"]))
        self.spot_source = p.get("spot_source", "mt5")
        self.symbol = p.get("symbol", "XAUUSD")
        self.basis = float(p.get("basis", 0.0))

        self.diff_models: dict[str, DiffusionModel] = {
            s: DiffusionModel() for s in self.series
        }
        self.prev: dict[str, tuple[float, float, float]] = {}
        self.last_trade: dict[str, float] = {}
        self.sigma: Optional[float] = None
        self.day_start_equity: Optional[float] = None
        self.day_entries = 0
        self.day_key: Optional[str] = None

        self.position_sizer = PositionSizer(
            method="kelly",
            kelly_frac=self.kelly_frac,
            max_position_pct=self.max_trade_pct,
        )
        self.risk_limits = RiskLimits(
            bankroll=self.bankroll,
            daily_loss_limit_pct=self.daily_loss_limit_pct,
            daily_profit_lock_pct=self.daily_profit_lock_pct,
            max_open_positions=self.max_open_positions,
            max_exposure_pct=self.max_exposure_pct,
        )
        self.journal = TradeJournal(path=p.get("journal_file", "logs/kalshi_journal.csv"))

        self.spot_feed = None
        self.kalshi_client = None

    # ------------------------------------------------------------------
    # Spot / vol helpers
    # ------------------------------------------------------------------
    def _spot_price(self) -> Optional[float]:
        if self.spot_feed is None:
            return None
        try:
            return self.spot_feed.price()
        except Exception:
            return None

    def _spot_closes(self, n: int = 300) -> list[float]:
        if self.spot_feed is None:
            return []
        try:
            return self.spot_feed.minute_closes(n)
        except Exception:
            return []

    def _shock_z(self, lookback_min: int) -> float:
        if self.spot_feed is None or self.sigma is None:
            return 0.0
        try:
            return self.spot_feed.shock_z(lookback_min, self.sigma)
        except Exception:
            return 0.0

    def _refresh_vol(self, now: float) -> None:
        last_ts = getattr(self, "_vol_ts", 0.0)
        if self.sigma is not None and now - last_ts < 60:
            return
        self._vol_ts = now
        closes = self._spot_closes(300)
        sg = ewma_sigma(closes)
        if sg:
            self.sigma = sg

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------
    def _p_hat(self, f: float, mid: float) -> float:
        return min(max(mid + self.model_weight * (f - mid), 0.01), 0.99)

    def _aligned(self, q: Quote, z: float, gap: float) -> bool:
        if q.strike_type in ("greater", "greater_or_equal"):
            return gap * z > 0
        if q.strike_type in ("less", "less_or_equal"):
            return gap * z < 0
        return True

    def entry_signal(self, q: Quote, f: float, z: float) -> Optional[Signal]:
        if not q.tradable(self.max_spread):
            return None
        dm = self.diff_models.get(q.series)
        if dm is None or not dm.active(self.n_eff_min, self.kappa_min, self.kappa_t_min):
            return None
        if abs(z) < self.z_min:
            return None
        last = self.last_trade.get(q.ticker, 0)
        if time.time() - last < self.cooldown_sec:
            return None

        mid = q.mid
        p_hat = self._p_hat(f, mid)
        conv = dm.convergence(self.horizon_sec / max(self.poll_sec, 0.5))

        best: Optional[Signal] = None
        for side, price, p_win, size, gap in (
            ("buy", q.yes_ask, p_hat, q.yes_ask_size, f - mid),
            ("sell", q.no_ask, 1.0 - p_hat, q.no_ask_size, mid - f),
        ):
            if not (self.min_price <= price <= self.max_price) or size < 1:
                continue
            edge = p_win - price - fee_pc(price, self.fee_coef)
            exp_move = conv * gap
            if edge >= self.min_edge and exp_move >= self.min_move and self._aligned(q, z, f - mid):
                if best is None or edge > best.strength:
                    best = Signal(
                        direction=1 if side == "buy" else -1,
                        strength=edge,
                        price=price,
                        order_type="limit",
                        reason=f"kalshi_diffusion edge={edge:.3f} move={exp_move:.3f} kappa={dm.kappa:.2f}",
                    )
        return best

    def size(self, sig: Signal, equity: float, exposure: float, held: int) -> int:
        c = sig.price + fee_pc(sig.price, self.fee_coef)
        p_win = min(max(0.5 + sig.strength, 0.01), 0.99)
        if p_win <= c or equity <= 0:
            return 0
        kelly = (p_win - c) / (1.0 - c)
        stake = min(
            kelly * self.kelly_frac * equity,
            self.max_trade_pct * equity,
            self.max_exposure_pct * equity - exposure,
        )
        n = int(stake // c)
        return max(0, min(n, 100, self.max_contracts_per_market - held))

    # ------------------------------------------------------------------
    # StrategyBase interface
    # ------------------------------------------------------------------
    def on_bar(self, bar, context: dict) -> list[Signal] | None:
        quotes = context.get("quotes", {})
        now = context.get("now", 0.0)
        equity = context.get("equity", 0.0)
        exposure = context.get("exposure", 0.0)
        positions = context.get("positions", {})

        self._refresh_vol(now)
        if self.sigma is None:
            return None

        # Daily reset
        day_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self.day_key != day_key:
            self.day_key = day_key
            self.day_start_equity = equity
            self.day_entries = 0

        # Daily loss / profit lock check
        if self.day_start_equity is not None:
            pnl = equity - self.day_start_equity
            if check_daily_loss(pnl, self.day_start_equity, self.risk_limits):
                return None
            if check_daily_profit_lock(pnl, self.day_start_equity, self.risk_limits):
                return None
            if self.day_entries >= self.max_entries_per_day:
                return None

        spot = self._spot_price()
        if spot is None:
            return None
        spot_eff = spot + self.basis
        z = self._shock_z(self.shock_lookback_min)

        fairs: dict[str, float] = {}
        obs: dict[str, list[tuple[float, float]]] = {s: [] for s in self.series}

        for tk, q in quotes.items():
            tau = (q.close_ts - now) / 60.0
            if tau * 60 < self.min_seconds_to_close or tau > self.max_minutes_to_close:
                continue
            f = fair_yes(q, spot_eff, self.sigma, tau)
            if f is None:
                continue
            fairs[tk] = f
            if q.tradable(self.max_spread) and 0.05 < q.mid < 0.95:
                pv = self.prev.get(tk)
                poll = max(self.poll_sec, 0.5)
                if pv and 0.5 * poll <= now - pv[2] <= 3 * poll and 0.05 < pv[1] < 0.95:
                    obs[q.series].append((pv[0] - pv[1], q.mid - pv[1]))
                self.prev[tk] = (f, q.mid, now)

        for tk in [k for k in self.prev if k not in quotes]:
            del self.prev[tk]
        for s, o in obs.items():
            if s in self.diff_models:
                self.diff_models[s].update_cycle(o)

        # Generate entry signals
        sigs: list[Signal] = []
        for tk, f in fairs.items():
            q = quotes[tk]
            sig = self.entry_signal(q, f, z)
            if sig:
                sigs.append(sig)
        sigs.sort(key=lambda s: s.strength, reverse=True)

        results: list[Signal] = []
        placed = 0
        for sig in sigs:
            if placed >= self.max_new_per_cycle or len(positions) >= self.max_open_positions:
                break
            # Cari quote yang menghasilkan sinyal ini (cocokkan fair value)
            q = None
            for tk, f_val in fairs.items():
                # Recompute to match: the signal was generated from this quote
                qq = quotes[tk]
                # Check if this quote could produce this signal (same price)
                if sig.price is not None:
                    if sig.direction > 0 and abs(qq.yes_ask - sig.price) < 1e-9:
                        q = qq
                        break
                    if sig.direction < 0 and abs(qq.no_ask - sig.price) < 1e-9:
                        q = qq
                        break
            if q is None:
                continue
            held_count = 0
            pos = positions.get(q.ticker)
            if isinstance(pos, dict):
                held_count = pos.get("count", 0)
            n = self.size(sig, equity, exposure, held_count)
            if n < 1:
                continue
            placed += 1
            self.day_entries += 1
            self.last_trade[q.ticker] = now
            sig.reason += f" | size={n}"
            self.journal.log(
                timestamp=datetime.now(),
                symbol=q.ticker,
                side="buy" if sig.direction > 0 else "sell",
                quantity=n,
                price=sig.price or 0.0,
                commission=order_fee(n, sig.price or 0.0, self.fee_coef),
                strategy=self.name,
                mode=context.get("mode", "paper"),
                tag=sig.reason,
            )
            results.append(sig)

        return results if results else None

    def on_fill(self, fill, context: dict) -> None:
        self.journal.log_fill(fill, strategy=self.name, mode=context.get("mode", "paper"))