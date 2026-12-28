"""
Position sizing methods standar quantitative trading:
  - Kelly Criterion (fraksi optimal berdasarkan edge)
  - Fixed Fractional (persentase tetap dari equity)
  - Volatility Targeting (sesuaikan ukuran dengan volatilitas)
"""

from __future__ import annotations

import math


def kelly_fraction(win_prob: float, win_loss_ratio: float) -> float:
    """
    Kelly fraction: f = p - (1-p) / (b)  di mana b = win/loss ratio.
    Hasil dapat negatif -> jangan trade.
    """
    if win_loss_ratio <= 0:
        return 0.0
    f = win_prob - (1.0 - win_prob) / win_loss_ratio
    return max(0.0, f)


def fixed_fractional(equity: float, risk_pct: float, stop_distance: float, entry_price: float) -> float:
    """
    Ukuran posisi berdasarkan risiko tetap per trade (mis. 1% equity).
    quantity = (equity * risk_pct) / stop_distance_per_unit
    """
    if stop_distance <= 0 or equity <= 0:
        return 0.0
    risk_amount = equity * risk_pct
    qty = risk_amount / stop_distance
    return max(0.0, qty)


def volatility_target(equity: float, target_vol: float, current_vol: float,
                      price: float, max_leverage: float = 3.0) -> float:
    """
    Volatility targeting: sesuaikan notional agar volatilitas portfolio = target.
    notional = equity * (target_vol / current_vol) * leverage_cap
    qty = notional / price
    """
    if current_vol <= 0 or price <= 0 or equity <= 0:
        return 0.0
    leverage = min(target_vol / current_vol, max_leverage)
    notional = equity * leverage
    return notional / price


class PositionSizer:
    """
    Wrapper untuk memilih metode sizing dan menerapkan batas (max_position_pct).
    """

    def __init__(
        self,
        method: str = "fixed_fractional",
        risk_pct: float = 0.01,
        kelly_frac: float = 0.25,
        max_position_pct: float = 1.0,
        target_vol: float = 0.002,
    ):
        self.method = method
        self.risk_pct = risk_pct
        self.kelly_frac = kelly_frac
        self.max_position_pct = max_position_pct
        self.target_vol = target_vol

    def size(
        self,
        equity: float,
        price: float,
        stop_distance: float | None = None,
        win_prob: float | None = None,
        win_loss_ratio: float | None = None,
        current_vol: float | None = None,
    ) -> float:
        if self.method == "kelly":
            if win_prob is None or win_loss_ratio is None:
                return 0.0
            f = kelly_fraction(win_prob, win_loss_ratio) * self.kelly_frac
            notional = equity * f
        elif self.method == "volatility_target":
            if current_vol is None:
                return 0.0
            notional = equity * min(self.target_vol / current_vol, 3.0)
        else:  # fixed_fractional
            if stop_distance is None:
                return 0.0
            notional = equity * self.risk_pct * (price / stop_distance) if stop_distance > 0 else 0.0

        # Batasi oleh max_position_pct dari equity
        max_notional = equity * self.max_position_pct
        notional = min(notional, max_notional)

        if price <= 0 or notional <= 0:
            return 0.0
        return notional / price