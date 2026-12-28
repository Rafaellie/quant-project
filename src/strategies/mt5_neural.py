"""
MT5 Neural TCN-Attention-LSTM Strategy.

Port dari logika neural_v3_optimized.py ke dalam framework StrategyBase.
Core logic:
  1. Feature engineering (21 fitur, sinkron dengan training)
  2. Inference model TCN_Attention_LSTM dengan normalisasi feature_stats.npz
  3. Signal generation dengan threshold adaptif (ADX, regime, RSI filter)
  4. Manajemen posisi: trailing stop dollar-based, partial close, breakeven, server SL/TP
  5. Volatility-scaled lot sizing
"""

from __future__ import annotations

import math
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.strategies.base import StrategyBase, Signal
from src.risk.sizing import PositionSizer, volatility_target
from src.risk.limits import RiskLimits, check_daily_loss, check_max_drawdown
from src.risk.stops import TrailingStop, StopLoss, TakeProfit
from src.monitoring.journal import TradeJournal

# ==============================================================================
# NEURAL NETWORK (identik dengan training)
# ==============================================================================


class Chomp1d(nn.Module):
    def __init__(self, s):
        super().__init__()
        self.s = s

    def forward(self, x):
        return x[:, :, :-self.s].contiguous()


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ks, dilation, dropout=0.25):
        super().__init__()
        pad = (ks - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, ks, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, ks, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.norm = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        return F.gelu(self.norm(self.net(x) + self.skip(x)))


class MultiHeadTemporalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)


class TCN_Attention_LSTM(nn.Module):
    def __init__(self, input_size=21, tcn_channels=None, kernel_size=3,
                 dropout=0.25, lstm_hidden=128, attn_heads=4, temperature=1.5):
        super().__init__()
        if tcn_channels is None:
            tcn_channels = [32, 64, 128]
        tcn_layers, in_ch = [], input_size
        for i, out_ch in enumerate(tcn_channels):
            tcn_layers.append(TCNBlock(in_ch, out_ch, kernel_size, dilation=2**i, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*tcn_layers)
        self.attention = MultiHeadTemporalAttention(tcn_channels[-1], n_heads=attn_heads, dropout=dropout)
        self.lstm = nn.LSTM(tcn_channels[-1], lstm_hidden, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.ln_head = nn.LayerNorm(lstm_hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 32), nn.GELU(), nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
        )
        self.temperature = nn.Parameter(torch.ones(1) * temperature)

    def forward(self, x):
        y = self.tcn(x)
        y = y.permute(0, 2, 1)
        y = self.attention(y)
        y, _ = self.lstm(y)
        y = y.mean(dim=1)
        y = self.ln_head(y)
        return self.head(y) / self.temperature


# ==============================================================================
# FEATURE ENGINEERING (21 fitur - sinkron dengan training)
# ==============================================================================

MAIN_COLS = [
    'returns', 'vol_5', 'vol_20', 'ema8_dist', 'ema21_dist', 'ema55_dist',
    'macd_hist_norm', 'rsi', 'bb_pos', 'body_norm', 'upper_wick', 'lower_wick',
    'vol_ratio', 'adx_proxy', 'di_diff', 'hurst_proxy', 'mom5', 'mom20',
    'vol_60', 'mom60', 'spread_norm',
]


def build_features(df: pd.DataFrame):
    c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['tick_volume']
    feat = pd.DataFrame(index=df.index)

    feat['returns'] = np.log(c / (c.shift(1) + 1e-8))
    feat['vol_5'] = feat['returns'].rolling(5).std()
    feat['vol_20'] = feat['returns'].rolling(20).std()

    feat['ema8_dist'] = (c - c.ewm(span=8).mean()) / (c.ewm(span=8).std() + 1e-8)
    feat['ema21_dist'] = (c - c.ewm(span=21).mean()) / (c.ewm(span=21).std() + 1e-8)
    feat['ema55_dist'] = (c - c.ewm(span=55).mean()) / (c.ewm(span=55).std() + 1e-8)

    macd_line = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    feat['macd_hist_norm'] = (macd_line - signal_line) / (c.rolling(20).std() + 1e-8)

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(com=13, min_periods=14).mean()
    feat['rsi'] = (100 - (100 / (1 + gain / (loss + 1e-8) + 1e-8))) / 100.0

    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(com=13, min_periods=14).mean()
    bb_mid = c.rolling(20).mean()
    feat['bb_pos'] = (c - bb_mid) / (c.rolling(20).std() * 2 + 1e-8)

    feat['body_norm'] = (c - o) / (atr14 + 1e-8)
    feat['upper_wick'] = (h - c.clip(lower=o)) / (atr14 + 1e-8)
    feat['lower_wick'] = (c.clip(upper=o) - l) / (atr14 + 1e-8)
    feat['vol_ratio'] = v / (v.rolling(20).mean() + 1e-8)

    plus_dm = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    tr_s = tr.ewm(span=14).mean()
    plus_di = 100 * plus_dm.ewm(span=14).mean() / (tr_s + 1e-8)
    minus_di = 100 * minus_dm.ewm(span=14).mean() / (tr_s + 1e-8)
    feat['adx_proxy'] = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    feat['di_diff'] = (plus_di - minus_di) / 100.0

    lag1 = c.shift(1)
    feat['hurst_proxy'] = (c - lag1).rolling(20).std() / (c.rolling(20).std() + 1e-8)

    feat['mom5'] = c.pct_change(5)
    feat['mom20'] = c.pct_change(20)

    feat['vol_60'] = feat['returns'].rolling(60).std()
    feat['mom60'] = c.pct_change(60)
    feat['spread_norm'] = (h - l) / (atr14 + 1e-8)

    feat[MAIN_COLS] = feat[MAIN_COLS].replace([np.inf, -np.inf], 0).fillna(0)
    return feat[MAIN_COLS], atr14


def prepare_tensor(df: pd.DataFrame, feat_mean: np.ndarray, feat_std: np.ndarray, seq_len: int = 60):
    feat_nn, _ = build_features(df)
    if len(feat_nn) < seq_len:
        return None
    window = feat_nn.iloc[-seq_len:].values
    window = (window - feat_mean) / (feat_std + 1e-8)
    window = window.T
    if not np.isfinite(window).all():
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.tensor(window, dtype=torch.float32).unsqueeze(0)


def get_atr(df: pd.DataFrame, period: int = 14) -> float:
    h, l, c = df['high'], df['low'], df['close']
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(com=period - 1, min_periods=period).mean().iloc[-1]
    return float(atr) if pd.notna(atr) else 0.0


# ==============================================================================
# STRATEGY
# ==============================================================================


class MT5NeuralStrategy(StrategyBase):
    """
    Strategi Neural TCN-Attention-LSTM untuk XAUUSD di MetaTrader 5.

    Parameter dari config:
      - symbol: simbol trading
      - base_lots: lot dasar
      - buy_threshold / sell_threshold: ambang probabilitas
      - adx_min, rsi_overbought, rsi_oversold: filter
      - tp_atr_mult, sl_atr_mult: pengali ATR untuk TP/SL
      - tp_usd_min/max, sl_usd_min/max: batas USD
      - use_trailing_stop, trail_dollar_activation, trail_tiers
      - partial_close_enabled, partial_close_usd, partial_close_pct
      - breakeven_enabled, be_trigger_atr, be_lock_usd
      - max_spread_points, max_open_positions
      - cooldown_seconds, cooldown_after_loss
      - target_volatility, vol_lookback: volatility targeting
      - model_path, stats_path: path ke weights dan feature stats
    """

    def __init__(self, params: dict | None = None):
        super().__init__(name="mt5_neural", params=params or {})
        p = self.params

        # Symbol & lot
        self.symbol = p.get("symbol", "XAUUSD")
        self.base_lots = float(p.get("base_lots", 0.01))
        self.magic_number = int(p.get("magic_number", 777999))

        # Threshold
        self.buy_threshold = float(p.get("buy_threshold", 0.58))
        self.sell_threshold = float(p.get("sell_threshold", 0.42))

        # Filter
        self.adx_min = float(p.get("adx_min", 20.0))
        self.rsi_overbought = float(p.get("rsi_overbought", 75.0))
        self.rsi_oversold = float(p.get("rsi_oversold", 25.0))

        # TP/SL
        self.tp_atr_mult = float(p.get("tp_atr_mult", 2.5))
        self.sl_atr_mult = float(p.get("sl_atr_mult", 1.0))
        self.tp_usd_min = float(p.get("tp_usd_min", 1.5))
        self.tp_usd_max = float(p.get("tp_usd_max", 6.0))
        self.sl_usd_min = float(p.get("sl_usd_min", 0.6))
        self.sl_usd_max = float(p.get("sl_usd_max", 2.5))

        # Trailing
        self.use_trailing_stop = bool(p.get("use_trailing_stop", True))
        self.trail_dollar_activation = float(p.get("trail_dollar_activation", 2.0))
        self.trail_atr_activation = float(p.get("trail_atr_activation", 1.2))
        trail_tiers_raw = p.get("trail_tiers", [[2.0, 1.20], [3.5, 0.90], [5.0, 0.60], [7.0, 0.40]])
        self.trail_tiers = [(float(a), float(b)) for a, b in trail_tiers_raw]

        # Partial close
        self.partial_close_enabled = bool(p.get("partial_close_enabled", True))
        self.partial_close_usd = float(p.get("partial_close_usd", 2.5))
        self.partial_close_pct = float(p.get("partial_close_pct", 0.50))

        # Breakeven
        self.breakeven_enabled = bool(p.get("breakeven_enabled", True))
        self.be_trigger_atr = float(p.get("be_trigger_atr", 0.7))
        self.be_lock_usd = float(p.get("be_lock_usd", 0.40))

        # Risk / execution
        self.max_spread_points = float(p.get("max_spread_points", 22))
        self.max_open_positions = int(p.get("max_open_positions", 2))
        self.require_profit_to_pyramid = bool(p.get("require_profit_to_pyramid", True))
        self.cooldown_seconds = int(p.get("cooldown_seconds", 30))
        self.cooldown_after_loss = int(p.get("cooldown_after_loss", 90))

        # Vol targeting
        self.target_volatility = float(p.get("target_volatility", 0.002))
        self.vol_lookback = int(p.get("vol_lookback", 20))
        self.lot_deadband = float(p.get("lot_deadband", 0.01))
        self.alpha_ema = float(p.get("alpha_ema", 0.3))

        # Paths
        self.model_path = p.get("model_path", "neural_advanced_weights.pth")
        self.stats_path = p.get("stats_path", "feature_stats.npz")

        # Model & stats
        self.model: Optional[TCN_Attention_LSTM] = None
        self.feat_mean: Optional[np.ndarray] = None
        self.feat_std: Optional[np.ndarray] = None
        self._load_model_and_stats()

        # State
        self.last_cvar = 0.02
        self.peak_equity: Optional[float] = None
        self.last_trade_result: Optional[str] = None
        self.last_buy_time = 0.0
        self.last_sell_time = 0.0

        # Trailing state per ticket
        self.trailing_db: dict[int, TrailingStop] = {}
        self.peak_profit_db: dict[int, float] = {}
        self.breakeven_set: set[int] = set()
        self.partial_done: set[int] = set()

        # Journal
        self.journal = TradeJournal(path=p.get("journal_file", "logs/mt5_neural_journal.csv"))

        # MT5 broker reference (di-set oleh runner)
        self.mt5_broker = None

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def _load_model_and_stats(self) -> None:
        if os.path.exists(self.stats_path):
            data = np.load(self.stats_path)
            self.feat_mean = data['mean'].astype(np.float32)
            self.feat_std = data['std'].astype(np.float32)
        else:
            self.feat_mean = None
            self.feat_std = None

        self.model = TCN_Attention_LSTM(input_size=len(MAIN_COLS))
        self.model.eval()
        if os.path.exists(self.model_path):
            try:
                self.model.load_state_dict(torch.load(self.model_path, map_location='cpu', weights_only=True))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _usd_per_point(self, lot: float) -> float:
        if self.mt5_broker is None:
            return 1.0
        try:
            import MetaTrader5 as mt5
            info = mt5.symbol_info(self.symbol)
            if info is None:
                return 1.0
            usdpp = (info.trade_tick_value / info.trade_tick_size) * lot
            if not (0.001 <= usdpp <= 10000):
                usdpp = info.trade_contract_size * lot * info.point
            return float(usdpp) if usdpp > 0 else 1.0
        except Exception:
            return 1.0

    def _compute_tp_sl_usd(self, lot: float, atr_val: float) -> tuple[float, float]:
        usdpp = self._usd_per_point(lot)
        tp_usd = float(np.clip(atr_val * self.tp_atr_mult * usdpp, self.tp_usd_min, self.tp_usd_max))
        sl_usd = float(np.clip(atr_val * self.sl_atr_mult * usdpp, self.sl_usd_min, self.sl_usd_max))
        return tp_usd, sl_usd

    # ------------------------------------------------------------------
    # StrategyBase interface
    # ------------------------------------------------------------------
    def on_bar(self, bar, context: dict) -> list[Signal] | None:
        """
        Dipanggil setiap tick/bar MT5.
        Context harus berisi:
          - df: DataFrame OHLCV (M5)
          - now: float timestamp
          - equity: float
          - positions: dict from broker
          - mode: 'paper' | 'live'
          - risk_limits: RiskLimits instance
        """
        df = context.get("df")
        now = context.get("now", time.time())
        equity = context.get("equity", 0.0)
        positions = context.get("positions", {})
        mode = context.get("mode", "paper")

        if df is None or len(df) < 100:
            return None

        # Update peak equity
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity

        # Max drawdown check
        if self.peak_equity is not None:
            risk_limits = context.get("risk_limits", RiskLimits())
            dd_msg = check_max_drawdown(equity, self.peak_equity, risk_limits)
            if dd_msg:
                return None  # Emergency stop

        # Build features & signal
        feat_df, _ = build_features(df)
        atr_val = get_atr(df)
        last_feat = feat_df.iloc[-1]

        # Dynamic lot via volatility targeting
        current_vol = float(feat_df['vol_20'].iloc[-1]) if 'vol_20' in feat_df else 0.002
        price = float(df['close'].iloc[-1])
        dyn_lot = volatility_target(
            equity=equity,
            target_vol=self.target_volatility,
            current_vol=current_vol,
            price=price,
        )
        dyn_lot = max(0.01, min(dyn_lot, 0.10))

        # Model inference
        mean_arr = self.feat_mean if self.feat_mean is not None else np.zeros(21)
        std_arr = self.feat_std if self.feat_std is not None else np.ones(21)
        tensor = prepare_tensor(df, mean_arr, std_arr)
        if tensor is None:
            return None

        with torch.no_grad():
            logits = self.model(tensor)
            if torch.isnan(logits).any():
                return None
            raw_prob = float(torch.sigmoid(logits).item())

        # Indicator filters
        rsi_v = float(last_feat['rsi'] * 100.0)
        adx_v = float(last_feat['adx_proxy'] * 100.0)
        di_diff = float(last_feat['di_diff'] * 100.0)
        trend_up = bool(last_feat['ema8_dist'] > last_feat['ema21_dist'])
        macd_hist_pos = bool(last_feat['macd_hist_norm'] > 0)

        # EMA smoothing
        last_p = raw_prob
        smoothed = self.alpha_ema * raw_prob + (1 - self.alpha_ema) * last_p

        # Threshold adjustments
        buy_thr = self.buy_threshold
        sell_thr = self.sell_threshold
        if adx_v > 30:
            buy_thr -= 0.03
            sell_thr += 0.03
        elif adx_v < 15:
            buy_thr += 0.04
            sell_thr -= 0.04

        if adx_v > 40:  # High vol regime
            buy_thr += 0.05
            sell_thr -= 0.05

        # Signal decision
        buy_c = (1 if trend_up else 0) + (1 if rsi_v < 45 else 0) + (1 if macd_hist_pos else 0)
        sell_c = (1 if not trend_up else 0) + (1 if rsi_v > 55 else 0) + (1 if not macd_hist_pos else 0)
        boost = (buy_c - sell_c) * 0.02
        adj_prob = float(np.clip(smoothed + boost, 0.01, 0.99))

        def _check_buy() -> bool:
            if adx_v < self.adx_min:
                return False
            if rsi_v > self.rsi_overbought:
                return False
            return True

        def _check_sell() -> bool:
            if adx_v < self.adx_min:
                return False
            if rsi_v < self.rsi_oversold:
                return False
            return True

        signal = "NEUTRAL"
        if adj_prob > buy_thr:
            if _check_buy():
                signal = "BUY"
        elif adj_prob < sell_thr:
            if _check_sell():
                signal = "SELL"

        if signal == "NEUTRAL":
            return None

        # Build signal
        reason = (f"mt5_neural P={adj_prob:.3f} raw={raw_prob:.3f} "
                  f"ADX={adx_v:.1f} RSI={rsi_v:.1f} ATR={atr_val:.2f} "
                  f"lot={dyn_lot:.2f}")
        tp_usd, sl_usd = self._compute_tp_sl_usd(dyn_lot, atr_val)
        reason += f" | TP=${tp_usd:.2f} SL=${sl_usd:.2f}"

        return [Signal(
            direction=1 if signal == "BUY" else -1,
            strength=adj_prob,
            price=None,
            order_type="market",
            reason=reason,
        )]

    def on_fill(self, fill, context: dict) -> None:
        self.journal.log_fill(fill, strategy=self.name, mode=context.get("mode", "paper"))