"""
train_neural_v3.py — TRAINING PIPELINE untuk neural_v3_optimized.py
===================================================================
Script ini melatih model TCN + Attention + LSTM yang dipakai oleh bot live
(`neural_v3_optimized.py`) dari data historis mentah XAUUSD 1-menit.

Input  : data/XAU_1m_data.csv  (Date,Open,High,Low,Close,Volume)  — 1 menit
Output :
    neural_advanced_weights.pth   -> state_dict model (dibaca bot saat inference)
    feature_stats.npz             -> {'mean': (21,), 'std': (21,)} untuk normalisasi
    training_report.json          -> ringkasan metrik training

ALUR:
    1. Baca CSV 1m  ->  resample ke M5 (SAMA dengan TIMEFRAME_M5 di bot).
    2. Bangun 21 fitur  (build_features) — dibuat IDENTIK dengan bot.
    3. Buat label binary dari forward return N bar ke depan.
    4. Hitung mean/std fitur (dari periode training saja) -> simpan ke .npz.
    5. Latih TCN_Attention_LSTM dengan input (batch, 21, 60) — SAMA dengan
       prepare_tensor() di bot.
    6. Simpan bobot terbaik -> neural_advanced_weights.pth.

PENTING: build_features() di sini HARUS selalu sinkron dengan yang ada di
neural_v3_optimized.py. Jika bot diubah, ubah fungsi ini juga.

Cara pakai (lihat --help untuk semua opsi):
    python train_neural_v3.py                 # training default
    python train_neural_v3.py --epochs 40 --stride 5
    python train_neural_v3.py --prep-only     # hanya siapkan data + stats (tanpa torch)
"""

import os
import sys
import json
import time
import argparse
from collections import OrderedDict

import numpy as np
import pandas as pd

# ==============================================================================
#  TORCH — diimpor secara opsional agar tahap persiapan data bisa jalan tanpa torch
# ==============================================================================
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    _TORCH_OK = True
    _TORCH_ERR = ""
except Exception as _e:          # noqa: BLE001
    torch = None
    nn = None
    F = None
    Dataset = object
    DataLoader = None
    _TORCH_OK = False
    _TORCH_ERR = str(_e)


# ==============================================================================
#  KONFIGURASI DEFAULT
# ==============================================================================
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))

DATA_PATH   = os.path.join(BASE_DIR, "data", "XAU_1m_data.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "neural_advanced_weights.pth")
STATS_PATH  = os.path.join(BASE_DIR, "feature_stats.npz")
REPORT_PATH = os.path.join(BASE_DIR, "training_report.json")

RESAMPLE_FREQ = "5min"     # M5 — harus sama dengan TIMEFRAME_M5 di bot
SEQ_LEN       = 60         # panjang sequence (harus 60, sama dengan bot)
HORIZON       = 5          # label: return N bar M5 ke depan (5 x 5m = 25 menit)

# Label binary: 1 jika forward-return > LABEL_MIN_RETURN, 0 jika < -LABEL_MIN_RETURN.
# Bila DROP_NEUTRAL=True, sampel dengan |return| <= LABEL_MIN_RETURN dibuang.
LABEL_MIN_RETURN = 0.0
DROP_NEUTRAL     = False

# Split time-series (tanpa shuffle): VAL_FRACTION terakhir dipakai validasi
VAL_FRACTION = 0.15
# Ambil 1 sampel setiap SAMPLE_STRIDE bar (mengurangi jumlah data & waktu training).
# Window tetap 60 bar sehingga overlap tetap besar. Set 1 untuk pakai semua bar.
SAMPLE_STRIDE = 10

# Hyperparameter training
BATCH_SIZE   = 512
EPOCHS       = 30
LR           = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE     = 6           # early stopping
SEED         = 42
NUM_WORKERS  = 0           # Windows: biarkan 0 agar aman
GRAD_CLIP    = 1.0

# Feature yang dipakai model (URUTAN HARUS SAMA dengan bot)
MAIN_COLS = [
    'returns', 'vol_5', 'vol_20', 'ema8_dist', 'ema21_dist', 'ema55_dist',
    'macd_hist_norm', 'rsi', 'bb_pos', 'body_norm', 'upper_wick', 'lower_wick',
    'vol_ratio', 'adx_proxy', 'di_diff', 'hurst_proxy', 'mom5', 'mom20',
    'vol_60', 'mom60', 'spread_norm',
]
N_FEATURES = len(MAIN_COLS)   # 21


def log(msg):
    try:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    except UnicodeEncodeError:
        # console non-UTF8 (mis. Windows cp1252) -> turunkan aman ke ASCII
        safe = msg.encode("ascii", "replace").decode("ascii")
        print(f"[{time.strftime('%H:%M:%S')}] {safe}", flush=True)


# ==============================================================================
#  1) LOAD DATA + RESAMPLE ke M5  (SAMA dengan timeframe bot)
# ==============================================================================
def load_ohlc_m5(path: str,
                 nrows: int = None,
                 start: str = None,
                 end: str = None) -> pd.DataFrame:
    """
    Baca CSV 1-menit lalu resample ke M5.
    Mengembalikan DataFrame dengan kolom: open, high, low, close, tick_volume
    (nama kolom sama dengan yang dikembalikan mt5.copy_rates_*).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data tidak ditemukan: {path}")

    log(f"Membaca data 1m: {path}" + (f" (nrows={nrows})" if nrows else ""))
    df = pd.read_csv(
        path,
        nrows=nrows,
        parse_dates=["Date"],
        index_col="Date",
    )
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"volume": "tick_volume"})
    df = df[["open", "high", "low", "close", "tick_volume"]].astype("float64")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    log(f"  -> {len(df):,} bar 1m | {df.index.min()} .. {df.index.max()}")

    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index < pd.Timestamp(end)]

    # ---- Resample 1m -> 5m ----
    agg = OrderedDict([
        ("open", "first"),
        ("high", "max"),
        ("low", "min"),
        ("close", "last"),
        ("tick_volume", "sum"),
    ])
    m5 = df.resample(RESAMPLE_FREQ, label="left", closed="left").agg(agg)
    m5 = m5.dropna(subset=["open", "high", "low", "close"])
    log(f"Resample {RESAMPLE_FREQ}: {len(m5):,} bar M5")
    return m5


# ==============================================================================
#  2) FEATURE ENGINEERING — 21 fitur (IDENTIK dengan neural_v3_optimized.py)
# ==============================================================================
def build_features(df: pd.DataFrame):
    """Salinan persis dari neural_v3_optimized.build_features()."""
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

    feat[MAIN_COLS] = feat[MAIN_COLS].replace([np.inf, -np.inf], 0).fillna(0)
    return feat[MAIN_COLS], atr14


# ==============================================================================
#  3) LABEL — forward return N bar
# ==============================================================================
def make_forward_return(close: pd.Series, horizon: int) -> pd.Series:
    """ret[t] = close[t+H] / close[t] - 1  (NaN di ekor)."""
    return close.shift(-horizon) / close - 1.0


def make_labels(fwd_ret: pd.Series, min_return: float, drop_neutral: bool):
    """
    Binary label:
        1  jika fwd_ret >  min_return
        0  jika fwd_ret < -min_return
        NaN (dibuang) jika drop_neutral dan |fwd_ret| <= min_return
    """
    y = pd.Series(np.nan, index=fwd_ret.index, dtype="float64")
    y[fwd_ret > min_return] = 1.0
    if drop_neutral:
        y[fwd_ret < -min_return] = 0.0
    else:
        y[fwd_ret <= min_return] = 0.0
    return y


# ==============================================================================
#  4) SUSUN DATASET (fitur ternormalisasi + index target + label)
# ==============================================================================
def build_arrays(m5: pd.DataFrame, horizon: int, min_return: float,
                 drop_neutral: bool, val_fraction: float, stride: int):
    """
    Mengembalikan dict berisi:
        X      : (T, 21) float32  — fitur MENTAH (belum dinormalisasi)
        tvals  : (N,)   int64     — index target (bar terakhir window) tiap sampel
        y      : (N,)   float32   — label
        mean, std : (21,)         — statistik normalisasi dari periode training
        split  : int              — batas index untuk train/val
    """
    log("Membangun 21 fitur...")
    feat_df, _ = build_features(m5)
    X = feat_df[MAIN_COLS].to_numpy(dtype=np.float32)
    T = len(X)

    fwd_ret = make_forward_return(m5["close"], horizon)
    y_all = make_labels(fwd_ret, min_return, drop_neutral).to_numpy()

    # window 60 bar berakhir di index t  ->  butuh t >= SEQ_LEN-1
    t_start = SEQ_LEN - 1
    t_end   = T - 1                                    # label butuh t+horizon <= T-1
    all_t   = np.arange(t_start, t_end + 1, dtype=np.int64)

    # buang t yang labelnya NaN (mis. akibat drop_neutral atau fwd_ret NaN di ekor)
    mask = np.isfinite(y_all[all_t])
    all_t = all_t[mask]

    # validitas window: fitur tidak NaN
    finite = np.isfinite(X).all(axis=1)
    all_t = all_t[finite[all_t]]

    # split time-series: bar <= split_idx = train
    split_idx = int(T * (1.0 - val_fraction))

    # hitung mean/std HANYA dari fitur pada periode training (hindari kebocoran)
    train_rows = X[:split_idx]
    mean = train_rows.mean(axis=0).astype(np.float32)
    std  = train_rows.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1e-8

    # subsample dengan stride
    if stride > 1:
        sel = np.arange(len(all_t))
        sel = sel[sel % stride == 0]
        all_t = all_t[sel]

    y = y_all[all_t].astype(np.float32)

    n_train = int((all_t < split_idx).sum())
    log(f"  X={X.shape} | sampel={len(all_t):,} | "
        f"train={n_train:,} | val={len(all_t) - n_train:,}")
    if len(y):
        pos = float((y > 0.5).mean())
        log(f"  Balance: {pos:.1%} positif / {1-pos:.1%} negatif")

    return {
        "X": X, "tvals": all_t, "y": y,
        "mean": mean, "std": std, "split_idx": split_idx,
    }


# ==============================================================================
#  MODEL — harus identik dengan neural_v3_optimized.py
# ==============================================================================
if _TORCH_OK:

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


# ==============================================================================
#  DATASET — potong window on-the-fly (hemat memori)
# ==============================================================================
if _TORCH_OK:

    class SequenceDataset(Dataset):
        """
        Menyimpan matriks fitur ternormalisasi (T, 21) + daftar index target.
        __getitem__ mengembalikan window (21, 60) dan label.
        """
        def __init__(self, X_norm, tvals, y, seq_len):
            self.X = X_norm                 # float32 (T, 21) sudah dinormalisasi
            self.t = tvals
            self.y = y
            self.seq_len = seq_len

        def __len__(self):
            return len(self.t)

        def __getitem__(self, i):
            t = int(self.t[i])
            window = self.X[t - self.seq_len + 1: t + 1]      # (60, 21)
            window = np.ascontiguousarray(window.T)           # (21, 60)
            return (torch.from_numpy(window),
                    torch.tensor(self.y[i], dtype=torch.float32))


# ==============================================================================
#  METRIK (numpy saja — tanpa sklearn)
# ==============================================================================
def _trapezoid(y, x):
    fn = getattr(np, "trapezoid", None) or np.trapz
    return fn(y, x)


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return float(_trapezoid(tpr, fpr))


def binary_metrics(y_true: np.ndarray, prob: np.ndarray, thr=0.5):
    pred = (prob > thr).astype(np.int64)
    acc = float((pred == y_true).mean()) if len(y_true) else float("nan")
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return acc, prec, rec


# ==============================================================================
#  TRAINING
# ==============================================================================
def train_model(data, args, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, tvals, y = data["X"], data["tvals"], data["y"]
    mean, std, split_idx = data["mean"], data["std"], data["split_idx"]

    # normalisasi persis seperti prepare_tensor(): (x - mean) / (std + 1e-8)
    X_norm = (X - mean) / (std + 1e-8)
    X_norm = X_norm.astype(np.float32)
    X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)

    is_train = tvals < split_idx
    tr_t, tr_y = tvals[is_train], y[is_train]
    va_t, va_y = tvals[~is_train], y[~is_train]
    log(f"Train sampel={len(tr_t):,} | Val sampel={len(va_t):,}")

    ds_tr = SequenceDataset(X_norm, tr_t, tr_y, SEQ_LEN)
    ds_va = SequenceDataset(X_norm, va_t, va_y, SEQ_LEN)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True,
                       num_workers=NUM_WORKERS, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.batch_size * 2, shuffle=False,
                       num_workers=NUM_WORKERS)

    model = TCN_Attention_LSTM(input_size=N_FEATURES).to(device)

    # tangani ketidakseimbangan kelas
    n_pos = float((tr_y > 0.5).sum())
    n_neg = float(len(tr_y) - n_pos)
    pos_weight = None
    if n_pos > 0 and n_neg > 0:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
        log(f"pos_weight={n_neg/n_pos:.3f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    ckpt_path = args.out_model + ".ckpt"
    best_auc = -1.0
    best_state = None
    bad = 0
    history = []
    start_epoch = 1

    # -------- resume dari checkpoint (tahan restart) --------
    if getattr(args, "resume", False) and os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            optim.load_state_dict(ck["optim"])
            sched.load_state_dict(ck["sched"])
            best_auc = ck.get("best_auc", -1.0)
            bad = ck.get("bad", 0)
            history = ck.get("history", [])
            start_epoch = ck.get("epoch", 0) + 1
            log(f"[RESUME] lanjut dari epoch {start_epoch} (best_auc={best_auc:.4f})")
        except Exception as e:      # noqa: BLE001
            log(f"[WARN] gagal resume checkpoint: {e} -> mulai dari awal")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running = 0.0
        nb = 0
        t0 = time.time()
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            optim.zero_grad(set_to_none=True)
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            if GRAD_CLIP:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optim.step()
            running += float(loss.item())
            nb += 1
        sched.step()
        tr_loss = running / max(1, nb)

        # ---- validasi ----
        model.eval()
        probs, ys = [], []
        val_loss = 0.0
        vnb = 0
        with torch.no_grad():
            for xb, yb in dl_va:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb).squeeze(-1)
                val_loss += float(criterion(logits, yb).item())
                probs.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(yb.cpu().numpy())
                vnb += 1
        probs = np.concatenate(probs) if probs else np.array([])
        ys = np.concatenate(ys) if ys else np.array([])
        val_loss /= max(1, vnb)
        auc = roc_auc_np(ys, probs) if len(ys) else float("nan")
        acc, prec, rec = binary_metrics(ys, probs, 0.5)

        dt = time.time() - t0
        log(f"Epoch {epoch:3d}/{args.epochs} | train_loss={tr_loss:.4f} "
            f"| val_loss={val_loss:.4f} | acc={acc:.4f} | AUC={auc:.4f} "
            f"| P={prec:.3f} R={rec:.3f} | {dt:.0f}s")
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
                        "acc": acc, "auc": auc, "precision": prec, "recall": rec})

        score = auc if not np.isnan(auc) else -val_loss
        if score > best_auc:
            best_auc = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            # Simpan model terbaik SEGERA -> tahan terhadap interupsi/restart
            torch.save(best_state, args.out_model)
            log(f"  model terbaik disimpan (AUC={auc:.4f}) -> {args.out_model}")
        else:
            bad += 1
            if bad >= PATIENCE:
                log(f"Early stopping di epoch {epoch} (patience={PATIENCE})")

        # Simpan checkpoint lengkap tiap epoch (untuk --resume)
        try:
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optim": optim.state_dict(), "sched": sched.state_dict(),
                "best_auc": best_auc, "bad": bad, "history": history,
            }, ckpt_path)
        except Exception as e:      # noqa: BLE001
            log(f"[WARN] gagal simpan checkpoint: {e}")

        if bad >= PATIENCE:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # metrik akhir pada threshold bot (0.58 / 0.42)
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for xb, yb in dl_va:
            logits = model(xb.to(device)).squeeze(-1)
            probs.append(torch.sigmoid(logits).cpu().numpy())
            ys.append(yb.numpy())
    probs = np.concatenate(probs) if probs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])
    report = {
        "best_val_score": best_auc,
        "val_auc": roc_auc_np(ys, probs),
        "val_acc@0.50": binary_metrics(ys, probs, 0.50)[0],
        "val_acc@0.58": binary_metrics(ys, probs, 0.58)[0],
        "val_acc@0.42": binary_metrics(ys, probs, 0.42)[0],
        "n_train": int(len(tr_t)),
        "n_val": int(len(va_t)),
        "history": history,
    }
    return model, report


# ==============================================================================
#  MAIN
# ==============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Training pipeline Neural V3 (XAUUSD M5)")
    p.add_argument("--data", default=DATA_PATH, help="Path CSV 1m")
    p.add_argument("--out-model", default=MODEL_PATH)
    p.add_argument("--out-stats", default=STATS_PATH)
    p.add_argument("--out-report", default=REPORT_PATH)
    p.add_argument("--freq", default=RESAMPLE_FREQ, help="Frekuensi resample (default 5min)")
    p.add_argument("--horizon", type=int, default=HORIZON, help="Forward return N bar M5")
    p.add_argument("--min-return", type=float, default=LABEL_MIN_RETURN)
    p.add_argument("--drop-neutral", action="store_true", default=DROP_NEUTRAL)
    p.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    p.add_argument("--stride", type=int, default=SAMPLE_STRIDE)
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--nrows", type=int, default=None, help="Batasi baris CSV (debug)")
    p.add_argument("--start", default=None, help="Filter tanggal mulai (YYYY-MM-DD)")
    p.add_argument("--end", default=None, help="Filter tanggal akhir (YYYY-MM-DD)")
    p.add_argument("--prep-only", action="store_true",
                   help="Hanya siapkan data + feature_stats.npz (tanpa training/torch)")
    p.add_argument("--save-dataset", default=None,
                   help="Simpan dataset (X,norm,y,mean,std) ke file .npz ini")
    p.add_argument("--resume", action="store_true",
                   help="Lanjutkan training dari checkpoint <out-model>.ckpt bila ada")
    return p.parse_args()


def main():
    args = parse_args()
    global RESAMPLE_FREQ
    RESAMPLE_FREQ = args.freq

    # pastikan output UTF-8 (Windows console default bisa cp1252)
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:       # noqa: BLE001
            pass

    log("=" * 70)
    log("TRAINING NEURAL V3 — XAUUSD")
    log(f"  Torch tersedia: {_TORCH_OK}" + (f" ({_TORCH_ERR})" if not _TORCH_OK else ""))
    log("=" * 70)

    # ---- 1) Data ----
    m5 = load_ohlc_m5(args.data, nrows=args.nrows, start=args.start, end=args.end)

    # ---- 2) Fitur + label ----
    data = build_arrays(m5, args.horizon, args.min_return, args.drop_neutral,
                        args.val_fraction, args.stride)

    # ---- 3) Simpan feature stats (SELALU, walau prep-only) ----
    np.savez(args.out_stats, mean=data["mean"], std=data["std"])
    log(f"Feature stats disimpan -> {args.out_stats} "
        f"(mean/std shape={data['mean'].shape})")

    if args.save_dataset:
        np.savez_compressed(
            args.save_dataset,
            X=data["X"], tvals=data["tvals"], y=data["y"],
            mean=data["mean"], std=data["std"],
        )
        log(f"Dataset disimpan -> {args.save_dataset}")

    if args.prep_only:
        log("Mode --prep-only: selesai tanpa training.")
        return

    if not _TORCH_OK:
        log("[ERROR] torch tidak tersedia — tidak bisa training.")
        log("        Install: pip install torch")
        sys.exit(1)

    # ---- 4) Training ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")
    model, report = train_model(data, args, device)

    # ---- 5) Simpan bobot ----
    # Model terbaik sudah disimpan bertahap di dalam train_model(); simpan di sini
    # hanya bila belum ada (mis. loop tidak sempat menyimpan karena listrik/restart).
    if not os.path.exists(args.out_model):
        torch.save(model.state_dict(), args.out_model)
    log(f"Bobot model -> {args.out_model}")

    report.update({
        "data_path": args.data,
        "freq": args.freq,
        "seq_len": SEQ_LEN,
        "horizon": args.horizon,
        "features": MAIN_COLS,
        "device": device,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    with open(args.out_report, "w") as f:
        json.dump(report, f, indent=2)
    log(f"Laporan training disimpan -> {args.out_report}")
    log(f"SELESAI. Val AUC={report['val_auc']:.4f} | "
        f"acc@0.58={report['val_acc@0.58']:.4f} | acc@0.42={report['val_acc@0.42']:.4f}")


if __name__ == "__main__":
    main()
