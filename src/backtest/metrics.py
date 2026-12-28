"""
Performance metrics standar industry untuk quantitative trading:
  - Total Return, CAGR
  - Sharpe Ratio (annualized)
  - Sortino Ratio (downside deviation)
  - Max Drawdown
  - Calmar Ratio (CAGR / MaxDD)
  - Win Rate, Profit Factor
  - Avg Win / Avg Loss
  - VaR & CVaR (historical)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class PerformanceMetrics:
    def __init__(
        self,
        returns: pd.Series,
        equity: pd.Series | None = None,
        initial_cash: float = 100_000.0,
        trading_periods: int = 252 * 6 * 24,  # perkiraan bar per tahun untuk M5
        risk_free: float = 0.0,
    ):
        self.returns = returns.dropna()
        self.equity = equity
        self.initial_cash = initial_cash
        self.trading_periods = trading_periods
        self.risk_free = risk_free

    def _annualized_return(self) -> float:
        if self.equity is None or len(self.equity) < 2:
            return 0.0
        total_days = (self.equity.index[-1] - self.equity.index[0]).days or 1
        years = total_days / 365.25
        total_ret = float(self.equity.iloc[-1] / self.equity.iloc[0] - 1.0)
        if years <= 0:
            return 0.0
        return (1.0 + total_ret) ** (1.0 / years) - 1.0

    def sharpe(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        excess = self.returns - self.risk_free / self.trading_periods
        std = excess.std()
        if std == 0 or np.isnan(std):
            return 0.0
        return float(np.sqrt(self.trading_periods) * excess.mean() / std)

    def sortino(self) -> float:
        if len(self.returns) < 2:
            return 0.0
        excess = self.returns - self.risk_free / self.trading_periods
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf") if excess.mean() > 0 else 0.0
        dd_std = downside.std()
        if dd_std == 0 or np.isnan(dd_std):
            return 0.0
        return float(np.sqrt(self.trading_periods) * excess.mean() / dd_std)

    def max_drawdown(self) -> float:
        if self.equity is None or len(self.equity) == 0:
            return 0.0
        running_max = np.maximum.accumulate(self.equity.values)
        dd = (self.equity.values - running_max) / running_max
        return float(dd.min())

    def calmar(self) -> float:
        mdd = self.max_drawdown()
        if mdd == 0:
            return float("inf") if self._annualized_return() > 0 else 0.0
        return float(self._annualized_return() / abs(mdd))

    def win_rate(self) -> float:
        if len(self.returns) == 0:
            return 0.0
        return float((self.returns > 0).mean())

    def profit_factor(self) -> float:
        gains = self.returns[self.returns > 0].sum()
        losses = -self.returns[self.returns < 0].sum()
        if losses == 0:
            return float("inf") if gains > 0 else 0.0
        return float(gains / losses)

    def avg_win(self) -> float:
        wins = self.returns[self.returns > 0]
        return float(wins.mean()) if len(wins) else 0.0

    def avg_loss(self) -> float:
        losses = self.returns[self.returns < 0]
        return float(losses.mean()) if len(losses) else 0.0

    def var_95(self) -> float:
        if len(self.returns) == 0:
            return 0.0
        return float(np.percentile(self.returns, 5))

    def cvar_95(self) -> float:
        if len(self.returns) == 0:
            return 0.0
        v = self.var_95()
        tail = self.returns[self.returns <= v]
        return float(tail.mean()) if len(tail) else v

    def to_dict(self) -> dict:
        return {
            "annualized_return": self._annualized_return(),
            "sharpe": self.sharpe(),
            "sortino": self.sortino(),
            "max_drawdown": self.max_drawdown(),
            "calmar": self.calmar(),
            "win_rate": self.win_rate(),
            "profit_factor": self.profit_factor(),
            "avg_win": self.avg_win(),
            "avg_loss": self.avg_loss(),
            "var_95": self.var_95(),
            "cvar_95": self.cvar_95(),
            "n_periods": int(len(self.returns)),
        }


def compute_metrics(
    returns: pd.Series,
    equity: pd.Series | None = None,
    initial_cash: float = 100_000.0,
) -> dict:
    m = PerformanceMetrics(returns, equity, initial_cash)
    return m.to_dict()