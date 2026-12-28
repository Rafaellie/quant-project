"""Unit tests untuk modul manajemen risiko."""

import pytest

from src.risk.sizing import kelly_fraction, fixed_fractional, PositionSizer
from src.risk.limits import RiskLimits, check_daily_loss, check_max_drawdown
from src.risk.stops import TrailingStop, StopLoss, TakeProfit


def test_kelly_fraction():
    # p=0.6, b=2 -> f = 0.6 - 0.4/2 = 0.4
    f = kelly_fraction(0.6, 2.0)
    assert abs(f - 0.4) < 1e-9

    # p=0.4, b=2 -> f = 0.4 - 0.6/2 = 0.1 -> max(0, 0.1) = 0.1
    f = kelly_fraction(0.4, 2.0)
    assert abs(f - 0.1) < 1e-9

    # Edge negatif -> 0
    f = kelly_fraction(0.3, 2.0)
    assert f == 0.0


def test_fixed_fractional():
    qty = fixed_fractional(equity=10000, risk_pct=0.01, stop_distance=10, entry_price=100)
    # risk_amount = 100, qty = 100/10 = 10
    assert abs(qty - 10.0) < 1e-9


def test_position_sizer_max_cap():
    sizer = PositionSizer(method="fixed_fractional", risk_pct=0.5, max_position_pct=0.1)
    # Notional dari risk_pct = 0.5 * equity, tetapi dikap oleh max_position_pct = 0.1 * equity
    qty = sizer.size(equity=1000, price=100, stop_distance=1)
    # max_notional = 1000 * 0.1 = 100, qty = 100/100 = 1
    assert abs(qty - 1.0) < 1e-9


def test_daily_loss_limit():
    limits = RiskLimits(bankroll=1000, daily_loss_limit_pct=0.05)
    # Loss 40 = 4% -> aman
    assert check_daily_loss(-40, 1000, limits) is None
    # Loss 60 = 6% -> melebihi limit 5%
    msg = check_daily_loss(-60, 1000, limits)
    assert msg is not None and "Daily loss limit" in msg


def test_max_drawdown():
    limits = RiskLimits(max_equity_drawdown_pct=0.1)
    assert check_max_drawdown(current_equity=950, peak_equity=1000, limits=limits) is None
    msg = check_max_drawdown(current_equity=850, peak_equity=1000, limits=limits)
    assert msg is not None and "Max drawdown" in msg


def test_trailing_stop_activation():
    ts = TrailingStop(activation_usd=2.0, trail_tiers=[(2.0, 1.0)])
    # Belum aktif
    floor, should_close = ts.update(1.0)
    assert ts.active is False
    assert should_close is False

    # Aktif setelah profit >= 2
    floor, should_close = ts.update(3.0)
    assert ts.active is True
    assert floor == 2.0  # peak 3.0 - trail 1.0


def test_stop_loss_hit():
    sl = StopLoss(sl_price=100, direction=1)  # Long
    assert sl.hit(99) is True
    assert sl.hit(101) is False

    sl_short = StopLoss(sl_price=100, direction=-1)  # Short
    assert sl_short.hit(101) is True
    assert sl_short.hit(99) is False


def test_take_profit_hit():
    tp = TakeProfit(tp_price=110, direction=1)  # Long
    assert tp.hit(111) is True
    assert tp.hit(109) is False