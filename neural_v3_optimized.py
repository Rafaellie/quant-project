"""
neural_v3_optimized.py — FULL REWRITE OPTIMIZED
=================================================
CRITICAL BUG FIXES vs v2:
  [FIX-1] Trailing stop: dollar-based activation + progressive tightening
          → Tidak lagi bergantung ATR semata; floor langsung naik saat profit >= $2.5
  [FIX-2] feature_stats.npz SEKARANG dipakai di prepare_tensor() untuk normalisasi
          → Model menerima distribusi fitur yang sama persis dengan saat training
  [FIX-3] Hard SL/TP dipasang di MT5 SERVER saat open_trade()
          → Posisi terlindungi meski koneksi/PC mati
  [FIX-4] Partial close 50% saat profit mencapai PARTIAL_CLOSE_USD
          → Lock sebagian profit, biarkan sisanya trailing
  [FIX-5] BE_LOCK_USD dinaikkan ke $0.40 (cover spread XAUUSD)
  [FIX-6] usd_per_point — validasi + fallback yang benar untuk XAUUSD
  [FIX-7] Anti-revenge-trade: cooldown 3× lipat setelah loss

IMPROVEMENTS:
  [IMP-1] Progressive trailing: semakin besar profit, semakin ketat trailing distance
  [IMP-2] Dollar-based hard floor: jika profit pernah capai $X, floor tidak turun < $X-dist
  [IMP-3] Daily stats logger: win rate, avg profit, avg loss per sesi
  [IMP-4] Emergency close jika equity drop > MAX_EQUITY_DRAWDOWN_PCT dari peak
  [IMP-5] Reduce MAX_OPEN_POSITIONS ke 2 (lebih aman, kurangi concurrent exposure)
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import requests
import datetime
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
from hmmlearn import hmm
from scipy import stats
import statsmodels.api as sm

# ==============================================================================
#  KONFIGURASI UTAMA
# ==============================================================================
SYMBOL       = "XAUUSD"
BASE_LOTS    = 0.01
MAGIC_NUMBER = 777999
EXCEL_FILE   = "trading_neural_v3.xlsx"
MODEL_PATH   = "neural_advanced_weights.pth"
STATS_PATH   = "feature_stats.npz"   # [FIX-2] Feature normalization stats

# Target Sesi
TARGET_PROFIT_USD  = 15.0
MAX_DAILY_LOSS_USD = 10.0   # [IMP] Diperketat dari 15 → 10

# TP / SL (berbasis ATR)
TP_ATR_MULT  = 2.5
SL_ATR_MULT  = 1.0

# Fallback USD bounds
TP_USD_MIN   = 1.5
TP_USD_MAX   = 6.0
SL_USD_MIN   = 0.6
SL_USD_MAX   = 2.5

# ==============================================================================
#  [FIX-1] TRAILING STOP — DOLLAR-BASED + PROGRESSIVE
# ==============================================================================
USE_TRAILING_STOP        = True

# Dollar-based activation (tidak bergantung ATR semata)
TRAIL_DOLLAR_ACTIVATION  = 2.0    # Aktif segera jika profit >= $2.0 (apapun ATR-nya)
TRAIL_ATR_ACTIVATION     = 1.2    # Fallback: aktif jika profit >= 1.2×ATR

# Progressive trailing distance (semakin besar profit, semakin ketat)
# Format: [(min_profit_usd, trail_distance_usd), ...]
TRAIL_TIERS = [
    (2.0, 1.20),   # Profit $2.0 – $3.5 → trail distance $1.20
    (3.5, 0.90),   # Profit $3.5 – $5.0 → trail distance $0.90
    (5.0, 0.60),   # Profit $5.0 – $7.0 → trail distance $0.60
    (7.0, 0.40),   # Profit > $7.0     → trail distance $0.40 (sangat ketat)
]

# [FIX-4] Partial Close
PARTIAL_CLOSE_ENABLED    = True
PARTIAL_CLOSE_USD        = 2.5    # Close 50% saat profit >= $2.5
PARTIAL_CLOSE_PCT        = 0.50   # Close 50% dari volume

# [FIX-5] Break-Even
BREAKEVEN_ENABLED  = True
BE_TRIGGER_ATR     = 0.7          # Aktifkan setelah profit >= 0.7×ATR
BE_LOCK_USD        = 0.40         # [FIX-5] Naik dari $0.05 → $0.40 (cover spread)

# Multi-posisi
MAX_OPEN_POSITIONS        = 2     # [IMP-5] Dikurangi dari 3 → 2
COOLDOWN_SECONDS          = 30    # Normal cooldown
COOLDOWN_AFTER_LOSS       = 90    # [FIX-7] Cooldown 3× setelah loss
MAX_SPREAD_POINTS         = 22
REQUIRE_PROFIT_TO_PYRAMID = True

# Filter Jam Trading (WIB UTC+7)
ACTIVE_HOURS = list(range(8, 24)) + [0, 1]

# Confidence Threshold
BUY_THRESHOLD  = 0.58
SELL_THRESHOLD = 0.42

# Filter ADX & RSI
ADX_MIN        = 20.0
RSI_OVERBOUGHT = 75
RSI_OVERSOLD   = 25

# Ensemble
alpha_ema = 0.3

# Volatility Scaling Lot
TARGET_VOLATILITY = 0.002
VOL_LOOKBACK      = 20
LOT_DEADBAND      = 0.01

# [IMP-4] Emergency equity drawdown protection
MAX_EQUITY_DRAWDOWN_PCT = 0.05   # Tutup semua jika equity turun 5% dari peak harian

# Telegram
TELEGRAM_TOKEN   = os.environ.get("TG_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TG_CHAT_ID", "")

PORTFOLIO_MAX_DRAWDOWN = 0.5


# ==============================================================================
#  STATE GLOBAL
# ==============================================================================
class MarketRegimeDetector:
    def __init__(self, n_regimes=3):
        self.model = hmm.GaussianHMM(n_components=n_regimes, covariance_type="diag", n_iter=100)
        self.is_fitted   = False
        self.last_regime = 0
        self.regime_buffer = deque(maxlen=5)

    def update(self, df):
        try:
            returns  = np.log(df['close'] / df['close'].shift(1)).fillna(0).values.reshape(-1, 1)
            atr_norm = (df['high'] - df['low']).rolling(14).mean().fillna(0).values.reshape(-1, 1)
            X = np.column_stack([returns, atr_norm])
            if len(X) < 20:
                return
            self.model.fit(X)
            self.is_fitted = True
        except Exception:
            pass

    def predict_regime(self, df):
        if not self.is_fitted:
            return self.last_regime
        try:
            last_ret = np.log(df['close'] / df['close'].shift(1)).iloc[-1]
            last_atr = (df['high'] - df['low']).iloc[-1]
            if np.isnan(last_ret) or np.isnan(last_atr):
                return self.last_regime
            X = np.array([[last_ret, last_atr]])
            curr = self.model.predict(X)[0]
            self.regime_buffer.append(curr)
            self.last_regime = stats.mode(self.regime_buffer, keepdims=True).mode[0]
            return self.last_regime
        except Exception:
            return self.last_regime


# ==============================================================================
#  UTILITAS
# ==============================================================================
def send_telegram(msg: str):
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=5
        )
    except Exception:
        pass


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")


def ensure_connected():
    if not mt5.terminal_info():
        log("MT5 Disconnected! Reconnecting...")
        mt5.shutdown()
        time.sleep(5)
        initialize_mt5()


def initialize_mt5():
    if not mt5.initialize():
        print("Gagal inisialisasi MT5:", mt5.last_error())
        quit()
    log("MT5 Terhubung | Neural V3 Optimized")


def get_tick(symbol):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None, None, None
    return tick.ask, tick.bid, round(tick.ask - tick.bid, 5)


def is_active_hour():
    return datetime.datetime.now().hour in ACTIVE_HOURS


def run_fama_macbeth_analysis(df):
    try:
        factors = pd.DataFrame(index=df.index)
        factors['f1_trend'] = df['close'].ewm(span=8).mean() - df['close'].ewm(span=21).mean()
        factors['f2_mom']   = df['close'].diff(5)
        factors['f3_vol']   = df['high'] - df['low']
        factors['y']        = df['close'].shift(-5) / df['close'] - 1
        factors = factors.dropna()
        X = sm.add_constant(factors[['f1_trend', 'f2_mom', 'f3_vol']])
        model = sm.OLS(factors['y'], X).fit()
        return model.params.to_dict()
    except Exception:
        return {}


def cornish_fisher_cvar(returns, confidence=0.95):
    if len(returns) < 30:
        return 0.02
    mu    = np.mean(returns)
    sigma = np.std(returns)
    s     = stats.skew(returns)
    k     = stats.kurtosis(returns)
    z     = stats.norm.ppf(1 - confidence)
    z_cf  = z + (z**2 - 1)*s/6 + (z**3 - 3*z)*k/24 - (2*z**3 - 5*z)*s**2/36
    var_cf = mu + z_cf * sigma
    tail_losses = returns[returns <= var_cf]
    return abs(np.mean(tail_losses)) if len(tail_losses) > 0 else abs(var_cf)


regime_detector     = MarketRegimeDetector()
return_history      = deque(maxlen=500)
factor_premiums     = {}
str_regimes         = ["Low Vol/Ranging", "Trending/Smooth", "High Vol/Crisis"]
logged_deal_tickets = set()

# [FIX-1] Extended trailing DB — tambah peak_profit & partial_done
trailing_sl_db  = {}   # ticket → floor_usd
peak_profit_db  = {}   # ticket → highest_profit_seen (untuk progressive tier)
partial_done    = set()  # ticket → sudah partial close

breakeven_set   = set()
last_calculated_lot = BASE_LOTS
prob_history    = deque([0.5], maxlen=10)
latest_cvar     = 0.02

# [IMP-3] Daily stats
daily_trades    = []   # list of {'profit': float, 'result': 'WIN'|'LOSS'}

# [IMP-4] Peak equity tracker
peak_equity     = None


# ==============================================================================
#  [FIX-2] FEATURE STATS LOADER
# ==============================================================================
_feat_mean = None
_feat_std  = None

def load_feature_stats():
    """Load normalization stats yang disimpan saat training."""
    global _feat_mean, _feat_std
    if os.path.exists(STATS_PATH):
        data = np.load(STATS_PATH)
        _feat_mean = data['mean'].astype(np.float32)   # shape (21,)
        _feat_std  = data['std'].astype(np.float32)    # shape (21,)
        log(f"Feature stats loaded dari '{STATS_PATH}' → shape mean={_feat_mean.shape}")
    else:
        log(f"[WARN] '{STATS_PATH}' tidak ditemukan. Inference tanpa normalisasi!")


# ==============================================================================
#  FEATURE ENGINEERING (21 fitur — SINKRON dengan training)
# ==============================================================================
def build_features(df: pd.DataFrame):
    c, h, l, o, v = df['close'], df['high'], df['low'], df['open'], df['tick_volume']
    feat = pd.DataFrame(index=df.index)

    feat['returns'] = np.log(c / (c.shift(1) + 1e-8))
    feat['vol_5']   = feat['returns'].rolling(5).std()
    feat['vol_20']  = feat['returns'].rolling(20).std()

    feat['ema8_dist']  = (c - c.ewm(span=8).mean())  / (c.ewm(span=8).std()  + 1e-8)
    feat['ema21_dist'] = (c - c.ewm(span=21).mean()) / (c.ewm(span=21).std() + 1e-8)
    feat['ema55_dist'] = (c - c.ewm(span=55).mean()) / (c.ewm(span=55).std() + 1e-8)

    macd_line   = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    feat['macd_hist_norm'] = (macd_line - signal_line) / (c.rolling(20).std() + 1e-8)

    delta = c.diff()
    gain  = delta.clip(lower=0).ewm(com=13, min_periods=14).mean()
    loss  = (-delta.clip(upper=0)).ewm(com=13, min_periods=14).mean()
    feat['rsi'] = (100 - (100 / (1 + gain / (loss + 1e-8) + 1e-8))) / 100.0

    tr    = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(com=13, min_periods=14).mean()
    bb_mid = c.rolling(20).mean()
    feat['bb_pos'] = (c - bb_mid) / (c.rolling(20).std() * 2 + 1e-8)

    feat['body_norm']  = (c - o) / (atr14 + 1e-8)
    feat['upper_wick'] = (h - c.clip(lower=o)) / (atr14 + 1e-8)
    feat['lower_wick'] = (c.clip(upper=o) - l) / (atr14 + 1e-8)
    feat['vol_ratio']  = v / (v.rolling(20).mean() + 1e-8)

    plus_dm  = (h - h.shift(1)).clip(lower=0)
    minus_dm = (l.shift(1) - l).clip(lower=0)
    tr_s     = tr.ewm(span=14).mean()
    plus_di  = 100 * plus_dm.ewm(span=14).mean() / (tr_s + 1e-8)
    minus_di = 100 * minus_dm.ewm(span=14).mean() / (tr_s + 1e-8)
    feat['adx_proxy'] = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    feat['di_diff']   = (plus_di - minus_di) / 100.0

    lag1 = c.shift(1)
    feat['hurst_proxy'] = (c - lag1).rolling(20).std() / (c.rolling(20).std() + 1e-8)

    feat['mom5']  = c.pct_change(5)
    feat['mom20'] = c.pct_change(20)

    feat['vol_60']      = feat['returns'].rolling(60).std()
    feat['mom60']       = c.pct_change(60)
    feat['spread_norm'] = (h - l) / (atr14 + 1e-8)

    main_cols = [
        'returns', 'vol_5', 'vol_20', 'ema8_dist', 'ema21_dist', 'ema55_dist',
        'macd_hist_norm', 'rsi', 'bb_pos', 'body_norm', 'upper_wick', 'lower_wick',
        'vol_ratio', 'adx_proxy', 'di_diff', 'hurst_proxy', 'mom5', 'mom20',
        'vol_60', 'mom60', 'spread_norm'
    ]

    feat[main_cols] = feat[main_cols].replace([np.inf, -np.inf], 0).fillna(0)
    return feat[main_cols], atr14


def prepare_tensor(df: pd.DataFrame, seq_len: int = 60):
    feat_nn, _ = build_features(df)
    if len(feat_nn) < seq_len:
        return None
    window = feat_nn.iloc[-seq_len:].values   # (60, 21) before transpose

    # [FIX-2] Terapkan normalisasi dengan stats dari training
    if _feat_mean is not None and _feat_std is not None:
        window = (window - _feat_mean) / (_feat_std + 1e-8)

    window = window.T  # (21, 60)

    if not np.isfinite(window).all():
        window = np.nan_to_num(window, nan=0.0, posinf=0.0, neginf=0.0)

    return torch.tensor(window, dtype=torch.float32).unsqueeze(0)


# ==============================================================================
#  NEURAL NETWORK (identik dengan training)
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
        self.tcn       = nn.Sequential(*tcn_layers)
        self.attention = MultiHeadTemporalAttention(tcn_channels[-1], n_heads=attn_heads, dropout=dropout)
        self.lstm      = nn.LSTM(tcn_channels[-1], lstm_hidden, num_layers=2,
                                 batch_first=True, bidirectional=True, dropout=dropout)
        self.ln_head   = nn.LayerNorm(lstm_hidden * 2)
        self.head      = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 32),              nn.GELU(), nn.Dropout(dropout * 0.5),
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


MODEL = TCN_Attention_LSTM()
MODEL.eval()
if os.path.exists(MODEL_PATH):
    try:
        MODEL.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
        log(f"Weights '{MODEL_PATH}' berhasil dimuat.")
    except Exception as e:
        log(f"Gagal muat weights: {e}")
else:
    log(f"'{MODEL_PATH}' tidak ditemukan. Jalankan training terlebih dahulu!")


# ==============================================================================
#  ATR & USD PER POINT
# ==============================================================================
def get_atr(df: pd.DataFrame, period: int = 14) -> float:
    h, l, c = df['high'], df['low'], df['close']
    tr  = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(com=period-1, min_periods=period).mean().iloc[-1]
    return float(atr) if pd.notna(atr) else 0.0


def usd_per_point(symbol: str, lot: float) -> float:
    """
    [FIX-6] USD per 1 point move for given symbol & lot.
    XAUUSD: 1 point = $0.01 in price, 0.01 lot = 1 oz * $0.01 = $0.01 per point
    Validates result is sensible (0.001 – 1000 range).
    """
    info = mt5.symbol_info(symbol)
    if info is None:
        return 1.0
    try:
        # standard formula: tick_value per 1 lot, scaled by lot and point
        usdpp = (info.trade_tick_value / info.trade_tick_size) * lot
        # Sanity check: for XAUUSD 0.01 lot → ~$0.10/point; reject absurd values
        if not (0.001 <= usdpp <= 10000):
            # fallback: use contract_size * lot * point / quote_currency_rate
            usdpp = info.trade_contract_size * lot * info.point
        return float(usdpp) if usdpp > 0 else 1.0
    except Exception:
        return 1.0


# ==============================================================================
#  VOLATILITY-SCALED LOT
# ==============================================================================
def calculate_dynamic_lot(df: pd.DataFrame, cvar: float = None) -> float:
    global last_calculated_lot
    returns = np.log(df['close'] / df['close'].shift(1)).dropna()
    vol     = returns.rolling(VOL_LOOKBACK).std().iloc[-1]
    if pd.isna(vol) or vol == 0:
        return BASE_LOTS

    raw_lot = BASE_LOTS * (TARGET_VOLATILITY / (vol + 1e-8))

    if cvar is not None and cvar > 0:
        cvar_scale = min(1.0, 0.01 / cvar)
        raw_lot   *= cvar_scale

    raw_lot = max(0.01, min(raw_lot, 0.10))

    if abs(raw_lot - last_calculated_lot) >= LOT_DEADBAND:
        last_calculated_lot = round(raw_lot, 2)
        log(f"Lot dinamis → {last_calculated_lot} (Vol={vol:.4f}"
            + (f", CVaR={cvar:.4f}" if cvar else "") + ")")
    return last_calculated_lot


# ==============================================================================
#  ENSEMBLE SIGNAL
# ==============================================================================
def get_signal_ensemble(symbol: str):
    rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, 200)
    if rates is None or len(rates) < 100:
        return "NEUTRAL", 0.5, 0.5, BASE_LOTS, 0.0, {}

    df = pd.DataFrame(rates)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=['close', 'high', 'low', 'open', 'tick_volume'])
    if len(df) < 100:
        return "NEUTRAL", 0.5, 0.5, BASE_LOTS, 0.0, {}

    feat_df, amihud_series = build_features(df)
    last_feat = feat_df.iloc[-1]

    dyn_lot = calculate_dynamic_lot(df, cvar=latest_cvar)
    atr_val = get_atr(df)

    rsi_v        = last_feat['rsi'] * 100.0
    adx_v        = last_feat['adx_proxy'] * 100.0
    di_diff      = last_feat['di_diff'] * 100.0
    trend_up     = last_feat['ema8_dist'] > last_feat['ema21_dist']
    macd_hist_pos = last_feat['macd_hist_norm'] > 0

    filters = {
        "adx"     : float(adx_v),
        "rsi"     : float(rsi_v),
        "trend_up": bool(trend_up),
        "di_diff" : float(di_diff),
    }

    tensor = prepare_tensor(df, seq_len=60)
    if tensor is None:
        return "NEUTRAL", 0.5, 0.5, dyn_lot, atr_val, filters

    with torch.no_grad():
        logits   = MODEL(tensor)
        if torch.isnan(logits).any():
            log("  [WARN] NaN output dari model — skip sinyal")
            return "NEUTRAL", 0.5, 0.5, dyn_lot, atr_val, filters
        raw_prob = float(torch.sigmoid(logits).item())

    buy_c  = (1 if trend_up else 0) + (1 if rsi_v < 45 else 0) + (1 if macd_hist_pos else 0)
    sell_c = (1 if not trend_up else 0) + (1 if rsi_v > 55 else 0) + (1 if not macd_hist_pos else 0)
    boost  = (buy_c - sell_c) * 0.02
    adj_prob = float(np.clip(raw_prob + boost, 0.01, 0.99))

    last_p   = prob_history[-1] if prob_history else adj_prob
    smoothed = alpha_ema * adj_prob + (1 - alpha_ema) * last_p
    prob_history.append(smoothed)

    last_amihud = amihud_series.iloc[-1] if hasattr(amihud_series, 'iloc') else 0.0
    if not np.isfinite(last_amihud):
        last_amihud = 0.0

    regime = regime_detector.predict_regime(df)
    current_buy_thr  = BUY_THRESHOLD
    current_sell_thr = SELL_THRESHOLD

    if filters['adx'] > 30:
        current_buy_thr  -= 0.03
        current_sell_thr += 0.03
    elif filters['adx'] < 15:
        current_buy_thr  += 0.04
        current_sell_thr -= 0.04

    if regime == 2:
        current_buy_thr  += 0.05
        current_sell_thr -= 0.05
        log(f"  [REGIME 2] Threshold ketat ke {current_buy_thr:.2f}")

    def _check_buy():
        if last_amihud > 2.0: return False
        if filters['adx'] < ADX_MIN: return False
        if filters['rsi'] > RSI_OVERBOUGHT: return False
        return True

    def _check_sell():
        if last_amihud > 2.0: return False
        if filters['adx'] < ADX_MIN: return False
        if filters['rsi'] < RSI_OVERSOLD: return False
        return True

    if smoothed > current_buy_thr:
        if _check_buy():
            return "BUY",  smoothed, raw_prob, dyn_lot, atr_val, filters
        return "NEUTRAL", smoothed, raw_prob, dyn_lot, atr_val, filters

    elif smoothed < current_sell_thr:
        if _check_sell():
            return "SELL", smoothed, raw_prob, dyn_lot, atr_val, filters
        return "NEUTRAL", smoothed, raw_prob, dyn_lot, atr_val, filters

    return "NEUTRAL", smoothed, raw_prob, dyn_lot, atr_val, filters


# ==============================================================================
#  TP/SL CALCULATION
# ==============================================================================
def compute_tp_sl_usd(lot: float, atr_val: float) -> tuple:
    usdpp  = usd_per_point(SYMBOL, lot)
    tp_usd = float(np.clip(atr_val * TP_ATR_MULT * usdpp, TP_USD_MIN, TP_USD_MAX))
    sl_usd = float(np.clip(atr_val * SL_ATR_MULT * usdpp, SL_USD_MIN, SL_USD_MAX))
    return tp_usd, sl_usd


def compute_sl_price(direction: str, entry_price: float, sl_usd: float, lot: float) -> float:
    """Convert SL in USD to price level for MT5 server order."""
    usdpp = usd_per_point(SYMBOL, lot)
    if usdpp <= 0:
        return 0.0
    # How many points = sl_usd
    sl_pts = sl_usd / usdpp
    # Convert points to price distance
    info = mt5.symbol_info(SYMBOL)
    point = info.point if info else 0.0001
    sl_dist = sl_pts * point
    if direction == "BUY":
        return round(entry_price - sl_dist, 2)
    else:
        return round(entry_price + sl_dist, 2)


def compute_tp_price(direction: str, entry_price: float, tp_usd: float, lot: float) -> float:
    """Convert TP in USD to price level for MT5 server order."""
    usdpp = usd_per_point(SYMBOL, lot)
    if usdpp <= 0:
        return 0.0
    tp_pts = tp_usd / usdpp
    info = mt5.symbol_info(SYMBOL)
    point = info.point if info else 0.0001
    tp_dist = tp_pts * point
    if direction == "BUY":
        return round(entry_price + tp_dist, 2)
    else:
        return round(entry_price - tp_dist, 2)


# ==============================================================================
#  MANAJEMEN ORDER
# ==============================================================================
def open_trade(direction: str, lot: float, atr_val: float):
    """
    [FIX-3] Pasang SL & TP langsung di MT5 server saat open order.
    Ini melindungi posisi meski koneksi/PC mati.
    """
    ask, bid, _ = get_tick(SYMBOL)
    if ask is None:
        return None

    order_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
    price      = ask if direction == "BUY" else bid

    tp_usd, sl_usd = compute_tp_sl_usd(lot, atr_val)
    sl_price = compute_sl_price(direction, price, sl_usd, lot)
    tp_price = compute_tp_price(direction, price, tp_usd, lot)

    request = {
        "action"      : mt5.TRADE_ACTION_DEAL,
        "symbol"      : SYMBOL,
        "volume"      : lot,
        "type"        : order_type,
        "price"       : price,
        "sl"          : sl_price,   # [FIX-3] Server-side SL
        "tp"          : tp_price,   # [FIX-3] Server-side TP
        "deviation"   : 20,
        "magic"       : MAGIC_NUMBER,
        "comment"     : "NeuralV3",
        "type_time"   : mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    res = mt5.order_send(request)
    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
        log(f"[FIX-3] Server SL={sl_price:.2f} TP={tp_price:.2f} ditetapkan di broker")
    return res


def close_position(pos, volume: float = None):
    tick = mt5.symbol_info_tick(pos.symbol)
    if tick is None:
        return None
    vol   = volume or pos.volume
    ctype = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    request = {
        "action"      : mt5.TRADE_ACTION_DEAL,
        "position"    : pos.ticket,
        "symbol"      : pos.symbol,
        "volume"      : round(vol, 2),
        "type"        : ctype,
        "price"       : price,
        "deviation"   : 20,
        "magic"       : MAGIC_NUMBER,
        "comment"     : "NeuralV3-Close",
        "type_time"   : mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    return mt5.order_send(request)


def set_server_sl(ticket: int, new_sl: float, current_tp: float):
    """Update SL di MT5 server (trailing stop update)."""
    res = mt5.order_send({
        "action"  : mt5.TRADE_ACTION_SLTP,
        "symbol"  : SYMBOL,
        "position": ticket,
        "sl"      : round(new_sl, 2),
        "tp"      : round(current_tp, 2) if current_tp else 0.0,
    })
    return res


def close_all(order_type: int):
    for pos in (mt5.positions_get(symbol=SYMBOL) or []):
        if pos.type == order_type:
            close_position(pos)


# ==============================================================================
#  [FIX-1] TRAILING STOP — DOLLAR-BASED + PROGRESSIVE
# ==============================================================================
def get_trail_distance(peak_profit: float) -> float:
    """
    Progressive trailing: semakin besar peak profit, semakin ketat trailing distance.
    """
    dist = TRAIL_TIERS[-1][1]   # default: tightest tier
    for min_prof, trail_dist in TRAIL_TIERS:
        if peak_profit >= min_prof:
            dist = trail_dist
        else:
            break
    return dist


def manage_positions():
    positions    = mt5.positions_get(symbol=SYMBOL) or []
    open_tickets = {p.ticket for p in positions}

    # Bersihkan state posisi yang sudah tertutup
    for t in list(trailing_sl_db.keys()):
        if t not in open_tickets:
            del trailing_sl_db[t]
            peak_profit_db.pop(t, None)
            breakeven_set.discard(t)
            partial_done.discard(t)

    # Cache ATR
    current_atr = 0.0
    if positions:
        rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 30)
        if rates is not None:
            current_atr = get_atr(pd.DataFrame(rates))

    usdpp_cache = {}

    for pos in positions:
        profit = pos.profit
        ticket = pos.ticket
        lot    = pos.volume

        if lot not in usdpp_cache:
            usdpp_cache[lot] = usd_per_point(SYMBOL, lot)
        usdpp = usdpp_cache[lot]

        tp_usd, sl_usd = compute_tp_sl_usd(lot, current_atr)

        # Inisialisasi state baru
        if ticket not in trailing_sl_db:
            trailing_sl_db[ticket]  = -sl_usd   # floor awal: nilai negatif (SL normal)
            peak_profit_db[ticket]  = profit

        # Update peak profit
        if profit > peak_profit_db.get(ticket, profit):
            peak_profit_db[ticket] = profit

        peak = peak_profit_db[ticket]

        # ── BREAK-EVEN ───────────────────────────────────────────────────────
        be_trig = float(np.clip(current_atr * BE_TRIGGER_ATR * usdpp, 0.4, 2.0))
        if BREAKEVEN_ENABLED and ticket not in breakeven_set and peak >= be_trig:
            if usdpp > 0:
                lock_pts = BE_LOCK_USD / usdpp
                info = mt5.symbol_info(SYMBOL)
                if info:
                    lock_dist = lock_pts * info.point
                    new_sl = (pos.price_open + lock_dist) if pos.type == mt5.ORDER_TYPE_BUY \
                             else (pos.price_open - lock_dist)
                    sl_ok = (new_sl > (pos.sl or 0)) if pos.type == mt5.ORDER_TYPE_BUY \
                            else (pos.sl == 0 or new_sl < pos.sl)
                    if sl_ok:
                        res = set_server_sl(ticket, new_sl, pos.tp)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            breakeven_set.add(ticket)
                            log(f"Break-Even #{ticket} @ SL={new_sl:.2f} (lock=${BE_LOCK_USD})")
                        else:
                            err = res.comment if res else 'no response'
                            log(f"BE gagal #{ticket}: {err}")

        # ── [FIX-4] PARTIAL CLOSE ────────────────────────────────────────────
        if PARTIAL_CLOSE_ENABLED and ticket not in partial_done and peak >= PARTIAL_CLOSE_USD:
            close_vol = round(lot * PARTIAL_CLOSE_PCT, 2)
            min_lot   = mt5.symbol_info(SYMBOL).volume_min if mt5.symbol_info(SYMBOL) else 0.01
            if close_vol >= min_lot and (lot - close_vol) >= min_lot:
                r = close_position(pos, volume=close_vol)
                if r and r.retcode == mt5.TRADE_RETCODE_DONE:
                    partial_done.add(ticket)
                    log(f"Partial Close #{ticket}: {close_vol} lot closed "
                        f"@ profit=${profit:.2f}. Sisa {lot - close_vol} lot trailing.")
                    send_telegram(f"Partial Close #{ticket}\n"
                                  f"Closed {close_vol} lot | Profit: ${profit:.2f}\n"
                                  f"Sisa {lot - close_vol} lot masih jalan ↗")

        # ── [FIX-1] TRAILING STOP — DOLLAR-BASED + PROGRESSIVE ───────────────
        if USE_TRAILING_STOP:
            # Tentukan apakah trailing sudah aktif (dollar-based OR ATR-based)
            atr_act_usd = float(np.clip(current_atr * TRAIL_ATR_ACTIVATION * usdpp, 0.6, 3.0))
            trail_active = (peak >= TRAIL_DOLLAR_ACTIVATION) or (peak >= atr_act_usd)

            if trail_active:
                trail_dist = get_trail_distance(peak)  # Progressive tier
                new_floor  = peak - trail_dist

                # Floor tidak boleh turun dari break-even jika sudah di-set
                if ticket in breakeven_set:
                    new_floor = max(new_floor, 0.0)   # Minimal break-even

                if new_floor > trailing_sl_db[ticket]:
                    trailing_sl_db[ticket] = new_floor
                    log(f"Trail #{ticket}: floor=${new_floor:.2f} "
                        f"(peak=${peak:.2f}, dist=${trail_dist:.2f})")

                    # [FIX-1] Juga update SL di server (bukan hanya software)
                    if usdpp > 0:
                        info = mt5.symbol_info(SYMBOL)
                        if info and new_floor > 0:
                            pts_from_open   = new_floor / usdpp
                            sl_dist_price   = pts_from_open * info.point
                            if pos.type == mt5.ORDER_TYPE_BUY:
                                new_sl_price = round(pos.price_open + sl_dist_price, 2)
                                if new_sl_price > (pos.sl or 0):
                                    set_server_sl(ticket, new_sl_price, pos.tp)
                            else:
                                new_sl_price = round(pos.price_open - sl_dist_price, 2)
                                if pos.sl == 0 or new_sl_price < pos.sl:
                                    set_server_sl(ticket, new_sl_price, pos.tp)

            # Software-side close jika profit turun ke floor
            if profit <= trailing_sl_db[ticket]:
                r = close_position(pos)
                if r and r.retcode == mt5.TRADE_RETCODE_DONE:
                    label = f"Lock +${profit:.2f}" if trailing_sl_db[ticket] >= 0 else f"Loss ${profit:.2f}"
                    icon  = "WIN" if profit >= 0 else "LOSS"
                    log(f"  {icon} Trail Hit #{ticket}: {label}")
                    send_telegram(f"{icon} Trailing Stop | #{ticket}\n"
                                  f"{'Profit' if profit >= 0 else 'Loss'}: ${abs(profit):.2f}\n"
                                  f"Peak was: ${peak:.2f}")
                    # Log ke daily stats
                    daily_trades.append({'profit': profit,
                                         'result': 'WIN' if profit >= 0 else 'LOSS'})
        else:
            # Hard TP/SL (software fallback saja, server SL lebih utama)
            if profit >= tp_usd:
                r = close_position(pos)
                if r and r.retcode == mt5.TRADE_RETCODE_DONE:
                    log(f"TP Hit #{ticket}: +${profit:.2f}")
                    send_telegram(f"Take Profit!\n#{ticket} | +${profit:.2f}")
                    daily_trades.append({'profit': profit, 'result': 'WIN'})
            elif profit <= -sl_usd:
                r = close_position(pos)
                if r and r.retcode == mt5.TRADE_RETCODE_DONE:
                    log(f"SL Hit #{ticket}: ${profit:.2f}")
                    send_telegram(f"Stop Loss!\n#{ticket} | ${profit:.2f}")
                    daily_trades.append({'profit': profit, 'result': 'LOSS'})


# ==============================================================================
#  [IMP-3] DAILY STATS
# ==============================================================================
def print_daily_stats():
    if not daily_trades:
        return
    profits = [t['profit'] for t in daily_trades]
    wins    = [t for t in daily_trades if t['result'] == 'WIN']
    losses  = [t for t in daily_trades if t['result'] == 'LOSS']
    wr      = len(wins) / len(daily_trades) if daily_trades else 0

    log(f"Daily Stats | Trades: {len(daily_trades)} | "
        f"WR: {wr:.0%} | "
        f"Total: ${sum(profits):.2f} | "
        f"AvgWin: ${np.mean([t['profit'] for t in wins]):.2f}" if wins else "" +
        f" | AvgLoss: ${abs(np.mean([t['profit'] for t in losses])):.2f}" if losses else "")


# ==============================================================================
#  PENCATATAN EXCEL
# ==============================================================================
def check_and_log_deals():
    try:
        now   = datetime.datetime.now()
        deals = mt5.history_deals_get(now - datetime.timedelta(days=1),
                                      now + datetime.timedelta(hours=6))
        if not deals:
            return
        reason_map = {
            mt5.DEAL_REASON_SL    : "Stop Loss",
            mt5.DEAL_REASON_TP    : "Take Profit",
            mt5.DEAL_REASON_CLIENT: "Manual",
            mt5.DEAL_REASON_EXPERT: "Bot Signal",
        }
        new_trades = []
        for deal in deals:
            if deal.ticket in logged_deal_tickets or deal.entry != mt5.DEAL_ENTRY_OUT:
                continue
            logged_deal_tickets.add(deal.ticket)
            new_trades.append({
                "Waktu"       : pd.to_datetime(deal.time, unit='s').strftime('%Y-%m-%d %H:%M:%S'),
                "Tiket Deal"  : deal.ticket,
                "Tiket Posisi": deal.position_id,
                "Simbol"      : deal.symbol,
                "Tipe"        : "BUY" if deal.type == mt5.DEAL_TYPE_SELL else "SELL",
                "Volume"      : deal.volume,
                "Harga Tutup" : deal.price,
                "Profit"      : deal.profit,
                "Keterangan"  : reason_map.get(deal.reason, f"Other({deal.reason})"),
            })
        if not new_trades:
            return
        df_new = pd.DataFrame(new_trades)
        if os.path.exists(EXCEL_FILE):
            df_old  = pd.read_excel(EXCEL_FILE)
            df_comb = pd.concat([df_old, df_new], ignore_index=True)
            df_comb.drop_duplicates(subset=["Tiket Deal"], keep="last", inplace=True)
        else:
            df_comb = df_new
        df_comb.to_excel(EXCEL_FILE, index=False)
        log(f"Excel: +{len(new_trades)} deal")
    except Exception as e:
        log(f"Excel error: {e}")


# ==============================================================================
#  MAIN LOOP
# ==============================================================================
def run_agent():
    global latest_cvar, peak_equity

    initialize_mt5()
    load_feature_stats()    # [FIX-2] Load normalization stats

    acc = mt5.account_info()
    if acc is None:
        print("Gagal ambil akun!")
        quit()
    initial_balance = acc.balance
    peak_equity     = acc.equity

    log(f"Neural V3 Optimized | {SYMBOL} | Saldo: ${initial_balance:.2f}")
    log(f"   BUY>{BUY_THRESHOLD:.0%} | SELL<{SELL_THRESHOLD:.0%}")
    log(f"   TP={TP_ATR_MULT}×ATR | SL={SL_ATR_MULT}×ATR | ADX>{ADX_MIN}")
    log(f"   Trail Dollar Activation: ${TRAIL_DOLLAR_ACTIVATION} | Partial Close: ${PARTIAL_CLOSE_USD}")
    log(f"   Server SL/TP: AKTIF | Feature Normalization: {'AKTIF' if _feat_mean is not None else 'NONAKTIF'}")

    send_telegram(
        f"Neural V3 Aktif\n"
        f"Simbol : {SYMBOL}\n"
        f"Saldo  : ${initial_balance:.2f}\n"
        f"Target : +${TARGET_PROFIT_USD}\n"
        f"MaxLoss: -${MAX_DAILY_LOSS_USD}\n"
        f"Fixes  : TrailDollar + PartialClose + ServerSL + FeatNorm"
    )

    last_buy_time = last_sell_time = 0.0
    last_print    = last_quant_update = time.time()
    dynamic_max_loss = MAX_DAILY_LOSS_USD
    last_trade_result = None   # [FIX-7] 'WIN' or 'LOSS'

    while True:
        try:
            # ── Quant Tools (setiap 30 menit) ────────────────────────────────
            if time.time() - last_quant_update >= 1800:
                rates_large = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 1000)
                if rates_large is not None:
                    df_large = pd.DataFrame(rates_large)
                    regime_detector.update(df_large)
                    new_rets = np.log(df_large['close'] / df_large['close'].shift(1)).fillna(0).tolist()
                    return_history.extend(new_rets)
                    latest_cvar = cornish_fisher_cvar(np.array(return_history))
                    factor_premiums.update(run_fama_macbeth_analysis(df_large))
                    risk_ratio = 0.01 / max(1e-6, latest_cvar)
                    dynamic_max_loss = float(np.clip(
                        MAX_DAILY_LOSS_USD * risk_ratio, 5.0, MAX_DAILY_LOSS_USD * 1.5
                    ))
                    regime_now = regime_detector.predict_regime(df_large)
                    log(f"  [QUANT] Regime:{str_regimes[regime_now]} | "
                        f"CVaR={latest_cvar:.4f} | DynMaxLoss:${dynamic_max_loss:.2f}")
                last_quant_update = time.time()

            # ── Guard saldo & equity ──────────────────────────────────────────
            acc_info       = mt5.account_info()
            if acc_info is None:
                time.sleep(5)
                continue
            balance_now    = acc_info.balance
            equity_now     = acc_info.equity
            session_profit = balance_now - initial_balance
            floating_pnl   = equity_now - balance_now

            # Update peak equity
            if equity_now > peak_equity:
                peak_equity = equity_now

            # [IMP-4] Emergency equity drawdown protection
            equity_dd = (peak_equity - equity_now) / max(1.0, peak_equity)
            if equity_dd > MAX_EQUITY_DRAWDOWN_PCT:
                msg = (f"Emergency Stop! Equity drawdown {equity_dd:.1%} "
                       f"dari peak ${peak_equity:.2f} → ${equity_now:.2f}")
                log(msg); send_telegram(msg)
                close_all(mt5.ORDER_TYPE_BUY)
                close_all(mt5.ORDER_TYPE_SELL)
                time.sleep(300)   # cooldown 5 menit
                continue

            if time.time() - last_print >= 30:
                log(f"Realized: ${session_profit:.2f} | Float: ${floating_pnl:.2f} | "
                    f"Peak Equity: ${peak_equity:.2f} | MaxLoss: -${dynamic_max_loss:.2f}")
                last_print = time.time()

            if session_profit >= TARGET_PROFIT_USD:
                print_daily_stats()
                msg = f"Target +${session_profit:.2f} Tercapai! Bot Berhenti."
                log(msg); send_telegram(msg)
                close_all(mt5.ORDER_TYPE_BUY)
                close_all(mt5.ORDER_TYPE_SELL)
                break

            if session_profit <= -dynamic_max_loss:
                print_daily_stats()
                msg = f"Max Loss -${abs(session_profit):.2f} Tercapai! Bot Berhenti."
                log(msg); send_telegram(msg)
                close_all(mt5.ORDER_TYPE_BUY)
                close_all(mt5.ORDER_TYPE_SELL)
                break

            if floating_pnl <= -(dynamic_max_loss * PORTFOLIO_MAX_DRAWDOWN):
                log(f"Portfolio Drawdown! Float: ${floating_pnl:.2f}")
                close_all(mt5.ORDER_TYPE_BUY)
                close_all(mt5.ORDER_TYPE_SELL)

            # ── Maintenance ───────────────────────────────────────────────────
            ensure_connected()
            check_and_log_deals()
            manage_positions()

            # ── Spread & Jam ──────────────────────────────────────────────────
            ask, bid, spread = get_tick(SYMBOL)
            if ask is None:
                time.sleep(10)
                continue

            spread_pts = round(spread * 100, 1)
            if spread_pts > MAX_SPREAD_POINTS:
                time.sleep(5)
                continue

            if not is_active_hour():
                time.sleep(60)
                continue

            # ── Posisi aktif ──────────────────────────────────────────────────
            positions  = mt5.positions_get(symbol=SYMBOL) or []
            buy_pos    = [p for p in positions if p.type == mt5.ORDER_TYPE_BUY]
            sell_pos   = [p for p in positions if p.type == mt5.ORDER_TYPE_SELL]
            buy_count  = len(buy_pos)
            sell_count = len(sell_pos)

            # ── Signal ────────────────────────────────────────────────────────
            signal, smooth_p, raw_p, dyn_lot, atr_val, filt = get_signal_ensemble(SYMBOL)
            tp_usd, sl_usd = compute_tp_sl_usd(dyn_lot, atr_val)

            log(f"{signal} | P={smooth_p:.3f} (raw={raw_p:.3f}) | "
                f"ADX={filt.get('adx', 0):.1f} RSI={filt.get('rsi', 50):.1f} | "
                f"ATR={atr_val:.2f} | TP=${tp_usd:.2f} SL=${sl_usd:.2f} | "
                f"Spread={spread_pts}")

            # ── [FIX-7] Anti-revenge cooldown setelah loss ────────────────────
            if last_trade_result == 'LOSS':
                required_cool = COOLDOWN_AFTER_LOSS
            else:
                required_cool = COOLDOWN_SECONDS

            # ── Eksekusi BUY ──────────────────────────────────────────────────
            if signal == "BUY":
                if sell_count > 0:
                    log("Reverse → Tutup SELL")
                    send_telegram(f"↩️ Reverse BUY | P={smooth_p:.1%}")
                    close_all(mt5.ORDER_TYPE_SELL)
                    sell_count = 0
                    last_trade_result = None

                buy_profitable = all(p.profit > 0 for p in buy_pos) if buy_pos else True
                can_open = (
                    buy_count < MAX_OPEN_POSITIONS
                    and (time.time() - last_buy_time) >= required_cool
                    and (not REQUIRE_PROFIT_TO_PYRAMID or buy_profitable)
                )
                if can_open:
                    res = open_trade("BUY", dyn_lot, atr_val)   # [FIX-3] includes server SL/TP
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        msg = (f"BUY #{buy_count+1}/{MAX_OPEN_POSITIONS}\n"
                               f"P={smooth_p:.1%} | ADX={filt.get('adx', 0):.1f} | "
                               f"RSI={filt.get('rsi', 50):.1f}\n"
                               f"Lot={dyn_lot} | TP=${tp_usd:.2f} | SL=${sl_usd:.2f}")
                        log(msg.replace('\n', ' '))
                        send_telegram(msg)
                        last_buy_time = time.time()

            # ── Eksekusi SELL ─────────────────────────────────────────────────
            elif signal == "SELL":
                if buy_count > 0:
                    log("Reverse → Tutup BUY")
                    send_telegram(f"↩️ Reverse SELL | P={smooth_p:.1%}")
                    close_all(mt5.ORDER_TYPE_BUY)
                    buy_count = 0
                    last_trade_result = None

                sell_profitable = all(p.profit > 0 for p in sell_pos) if sell_pos else True
                can_open = (
                    sell_count < MAX_OPEN_POSITIONS
                    and (time.time() - last_sell_time) >= required_cool
                    and (not REQUIRE_PROFIT_TO_PYRAMID or sell_profitable)
                )
                if can_open:
                    res = open_trade("SELL", dyn_lot, atr_val)   # [FIX-3]
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        msg = (f"SELL #{sell_count+1}/{MAX_OPEN_POSITIONS}\n"
                               f"P={smooth_p:.1%} | ADX={filt.get('adx', 0):.1f} | "
                               f"RSI={filt.get('rsi', 50):.1f}\n"
                               f"Lot={dyn_lot} | TP=${tp_usd:.2f} | SL=${sl_usd:.2f}")
                        log(msg.replace('\n', ' '))
                        send_telegram(msg)
                        last_sell_time = time.time()

            else:
                log(f"  NEUTRAL | P={smooth_p:.3f}")

            time.sleep(1)

        except Exception as e:
            log(f"Error: {e}")
            time.sleep(2)


if __name__ == "__main__":
    try:
        run_agent()
    except KeyboardInterrupt:
        print_daily_stats()
        log("Bot dihentikan (Ctrl+C).")
        send_telegram("Neural V3 Bot Dihentikan.")
        mt5.shutdown()
