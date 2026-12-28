"""
Stop-loss, take-profit, dan trailing stop untuk eksekusi.
"""

from __future__ import annotations


class StopLoss:
    def __init__(self, sl_price: float, direction: int):  # 1 = long, -1 = short
        self.sl_price = sl_price
        self.direction = direction

    def hit(self, price: float) -> bool:
        if self.direction > 0:   # Long: SL di bawah entry
            return price <= self.sl_price
        else:                    # Short: SL di atas entry
            return price >= self.sl_price


class TakeProfit:
    def __init__(self, tp_price: float, direction: int):
        self.tp_price = tp_price
        self.direction = direction

    def hit(self, price: float) -> bool:
        if self.direction > 0:   # Long: TP di atas entry
            return price >= self.tp_price
        else:                    # Short: TP di bawah entry
            return price <= self.tp_price


class TrailingStop:
    """
    Trailing stop dengan dollar-based activation dan progressive tightening.
    """

    def __init__(
        self,
        activation_usd: float = 2.0,
        trail_tiers: list[tuple[float, float]] | None = None,
        breakeven_lock_usd: float = 0.40,
    ):
        """
        trail_tiers: list of (min_profit_usd, trail_distance_usd), sorted ascending.
        """
        self.activation_usd = activation_usd
        self.trail_tiers = trail_tiers or [(2.0, 1.2), (3.5, 0.9), (5.0, 0.6), (7.0, 0.4)]
        self.breakeven_lock_usd = breakeven_lock_usd
        self.peak_profit = 0.0
        self.floor = 0.0
        self.active = False
        self.breakeven_set = False

    def update(self, profit_usd: float) -> tuple[float, bool]:
        """
        Update trailing state.
        Return (new_floor, should_close).
        """
        if profit_usd > self.peak_profit:
            self.peak_profit = profit_usd

        # Aktifkan trailing jika profit >= activation
        if not self.active and self.peak_profit >= self.activation_usd:
            self.active = True

        if not self.active:
            return self.floor, False

        # Tentukan trail distance berdasarkan tier
        dist = self.trail_tiers[-1][1]
        for min_prof, trail_dist in self.trail_tiers:
            if self.peak_profit >= min_prof:
                dist = trail_dist
            else:
                break

        new_floor = self.peak_profit - dist

        # Floor tidak boleh turun dari break-even jika sudah di-set
        if self.breakeven_set:
            new_floor = max(new_floor, 0.0)

        should_close = profit_usd <= new_floor
        if new_floor > self.floor:
            self.floor = new_floor

        return self.floor, should_close

    def set_breakeven(self) -> None:
        self.breakeven_set = True