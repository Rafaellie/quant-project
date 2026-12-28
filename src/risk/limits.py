"""
Risk limits: daily loss, max drawdown, exposure limits.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RiskLimits:
    bankroll: float = 500.0
    daily_loss_limit_pct: float = 0.05      # 5% bankroll
    daily_profit_lock_pct: float = 0.0       # 0 = nonaktif
    max_equity_drawdown_pct: float = 0.05    # 5% dari peak
    max_open_positions: int = 2
    max_exposure_pct: float = 0.20           # 20% bankroll


def check_daily_loss(session_pnl: float, start_equity: float, limits: RiskLimits) -> str | None:
    """Kembalikan alasan berhenti jika daily loss limit tercapai, None jika aman."""
    if start_equity <= 0:
        return None
    loss_pct = -session_pnl / start_equity
    if loss_pct >= limits.daily_loss_limit_pct:
        return f"Daily loss limit tercapai: {loss_pct:.2%} >= {limits.daily_loss_limit_pct:.2%}"
    return None


def check_daily_profit_lock(session_pnl: float, start_equity: float, limits: RiskLimits) -> str | None:
    """Kembalikan alasan berhenti jika daily profit lock tercapai."""
    if limits.daily_profit_lock_pct <= 0 or start_equity <= 0:
        return None
    if session_pnl / start_equity >= limits.daily_profit_lock_pct:
        return f"Daily profit lock tercapai: {session_pnl / start_equity:.2%}"
    return None


def check_max_drawdown(current_equity: float, peak_equity: float, limits: RiskLimits) -> str | None:
    """Kembalikan alasan berhenti jika max drawdown tercapai."""
    if peak_equity <= 0:
        return None
    dd = (peak_equity - current_equity) / peak_equity
    if dd >= limits.max_equity_drawdown_pct:
        return f"Max drawdown tercapai: {dd:.2%} >= {limits.max_equity_drawdown_pct:.2%}"
    return None