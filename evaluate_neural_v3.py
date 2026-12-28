"""
evaluate_neural_v3.py — EVALUASI + KALIBRASI + OPTIMASI THRESHOLD (XAUUSD M5)
============================================================================
Mengukur kualitas model SETELAH training pada validation split (tanpa MT5),
lalu MENGHITUNG threshold BUY/SELL optimal supaya bot benar-benar menghasilkan
sinyal (threshold default bot 0.58/0.42 sering tidak pernah tercapai).

Yang dilakukan:
  1. Forward pass model -> kumpulkan logits & probabilitas.
  2. Temperature calibration (grid search) agar probabilitas lebih terkalibrasi.
  3. Sweep threshold probabilitas (simetris) + sweep kuantil -> cari titik dengan
     net edge terbaik pada coverage minimum tertentu.
  4. Simpan rekomendasi ke eval_report.json (BUY_THRESHOLD / SELL_THRESHOLD).

Pemakaian:
    python evaluate_neural_v3.py --stride 15            # samakan dgn training
    python evaluate_neural_v3.py --stride 15 --min-coverage 0.02
"""

import os
import sys
import json
import time
import argparse

import numpy as np

import train_neural_v3 as T


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def bce(prob, y, eps=1e-7):
    p = np.clip(prob, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ==============================================================================
#  TEMPERATURE CALIBRATION:  prob = sigmoid(logit / T)
# ==============================================================================
def fit_temperature(logits, y):
    grid = np.arange(0.25, 6.01, 0.05)
    best_T, best_bce = 1.0, float("inf")
    for Tval in grid:
        p = sigmoid(logits / Tval)
        c = bce(p, y)
        if c < best_bce:
            best_bce, best_T = c, float(Tval)
    return best_T, best_bce


# ==============================================================================
#  RINGKASAN PERFORMA UNTUK SATU SET SINYAL
# ==============================================================================
def summarize_mask(y, fwd, buy, sell):
    y = np.asarray(y); fwd = np.asarray(fwd)
    active = buy | sell
    n = len(y)
    out = {
        "buy_rate": float(buy.mean()),
        "sell_rate": float(sell.mean()),
        "coverage": float(active.mean()),
        "n_active": int(active.sum()),
    }
    if buy.any():
        out["buy_acc"] = float((y[buy] > 0.5).mean())
        out["buy_edge"] = float(fwd[buy].mean())
    if sell.any():
        out["sell_acc"] = float((y[sell] < 0.5).mean())
        out["sell_edge"] = float(-fwd[sell].mean())
    if active.any():
        pnl = np.zeros(n)
        pnl[buy] = fwd[buy]
        pnl[sell] = -fwd[sell]
        out["net_edge_mean"] = float(pnl[active].mean())
        out["net_edge_total"] = float(pnl[active].sum())
    return out


# ==============================================================================
#  OPTIMASI THRESHOLD PROBABILITAS (simetris: BUY >= t, SELL <= 1-t)
# ==============================================================================
def sweep_prob(prob, y, fwd, min_cov):
    grid = np.round(np.arange(0.500, 0.901, 0.005), 3)
    rows = []
    for t in grid:
        buy, sell = prob >= t, prob <= (1 - t)
        s = summarize_mask(y, fwd, buy, sell)
        s["t"] = float(t)
        rows.append(s)
    return rows


# ==============================================================================
#  OPTIMASI KUANTIL (robust terhadap kalibrasi)
# ==============================================================================
def sweep_quantile(prob, y, fwd):
    grid = np.round(np.arange(0.50, 0.96, 0.01), 2)
    rows = []
    for q in grid:
        hi = np.quantile(prob, q)
        lo = np.quantile(prob, 1 - q)
        buy, sell = prob >= hi, prob <= lo
        s = summarize_mask(y, fwd, buy, sell)
        s.update({"q": float(q), "thr_hi": float(hi), "thr_lo": float(lo)})
        rows.append(s)
    return rows


def pick_best(rows, min_cov):
    ok = [r for r in rows if r.get("coverage", 0) >= min_cov
          and np.isfinite(r.get("net_edge_mean", np.nan))]
    if not ok:
        return None
    return max(ok, key=lambda r: r["net_edge_mean"])


def main():
    ap = argparse.ArgumentParser(description="Evaluasi + optimasi threshold Neural V3")
    ap.add_argument("--data", default=T.DATA_PATH)
    ap.add_argument("--model", default=T.MODEL_PATH)
    ap.add_argument("--stats", default=T.STATS_PATH)
    ap.add_argument("--out-report", default=os.path.join(T.BASE_DIR, "eval_report.json"))
    ap.add_argument("--freq", default=T.RESAMPLE_FREQ)
    ap.add_argument("--horizon", type=int, default=T.HORIZON)
    ap.add_argument("--val-fraction", type=float, default=T.VAL_FRACTION)
    ap.add_argument("--stride", type=int, default=T.SAMPLE_STRIDE)
    ap.add_argument("--min-coverage", type=float, default=0.01,
                    help="Coverage minimal untuk threshold yang dicari (default 1%%)")
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not T._TORCH_OK:
        log("[ERROR] torch tidak tersedia.")
        sys.exit(1)
    if not os.path.exists(args.model):
        log(f"[ERROR] model tidak ditemukan: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.stats):
        log(f"[ERROR] feature stats tidak ditemukan: {args.stats}")
        sys.exit(1)

    import torch
    from torch.utils.data import DataLoader

    T.RESAMPLE_FREQ = args.freq
    m5 = T.load_ohlc_m5(args.data, nrows=args.nrows, start=args.start, end=args.end)
    data = T.build_arrays(m5, args.horizon, T.LABEL_MIN_RETURN, T.DROP_NEUTRAL,
                          args.val_fraction, args.stride)

    st = np.load(args.stats)
    mean, std = st["mean"].astype(np.float32), st["std"].astype(np.float32)

    X = data["X"]
    tvals, y_all = data["tvals"], data["y"]
    Xn = np.nan_to_num((X - mean) / (std + 1e-8), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    split_idx = data["split_idx"]
    val = tvals >= split_idx
    va_t, va_y = tvals[val], y_all[val]
    log(f"Val sampel={len(va_t):,} | split_idx={split_idx}")

    model = T.TCN_Attention_LSTM(input_size=T.N_FEATURES)
    model.load_state_dict(torch.load(args.model, map_location="cpu", weights_only=True))
    model.eval()
    log(f"Model dimuat: {args.model}")

    ds = T.SequenceDataset(Xn, va_t, va_y, T.SEQ_LEN)
    dl = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=0)

    logits_all = []
    with torch.no_grad():
        for xb, _ in dl:
            logits_all.append(model(xb).squeeze(-1).numpy())
    logits = np.concatenate(logits_all).astype(np.float64) if logits_all else np.array([])
    prob = sigmoid(logits)

    # forward return ASLI
    close = m5["close"].to_numpy(dtype=np.float64)
    H = args.horizon
    fwd = np.full(len(close), np.nan)
    fwd[:-H] = close[H:] / close[:-H] - 1.0
    fwd_va = fwd[va_t]

    # ---- distribusi probabilitas (diagnosa rentang) ----
    log("=" * 68)
    log("DISTRIBUSI PROBABILITAS MODEL (val)")
    log(f"  min={prob.min():.4f} p10={np.quantile(prob,.1):.4f} "
        f"p25={np.quantile(prob,.25):.4f} med={np.median(prob):.4f} "
        f"p75={np.quantile(prob,.75):.4f} p90={np.quantile(prob,.9):.4f} max={prob.max():.4f}")
    log(f"  jumlah prob>=0.58: {(prob>=0.58).sum():,} | prob<=0.42: {(prob<=0.42).sum():,}")

    # ---- kalibrasi ----
    Tcal, cal_bce = fit_temperature(logits, va_y)
    prob_cal = sigmoid(logits / Tcal)
    log(f"Temperature optimal: T={Tcal:.2f} | BCE raw={bce(prob, va_y):.4f} "
        f"-> cal={cal_bce:.4f}")
    log(f"  rentang pasca-kalibrasi: min={prob_cal.min():.4f} max={prob_cal.max():.4f}")

    # ---- baseline: threshold bot ----
    base = summarize_mask(va_y, fwd_va, prob_cal >= 0.58, prob_cal <= 0.42)
    auc = T.roc_auc_np((va_y > 0.5).astype(int), prob)
    log("-" * 68)
    log(f"AUC = {auc:.4f} | base rate positif = {va_y.mean():.2%}")
    log(f"Threshold BOT (0.58/0.42) [pasca-kalibrasi]: "
        f"coverage={base['coverage']:.2%} | net_edge={base.get('net_edge_mean', float('nan')):.7f}")

    # ---- optimasi ----
    rows_p = sweep_prob(prob_cal, va_y, fwd_va, args.min_coverage)
    rows_q = sweep_quantile(prob_cal, va_y, fwd_va)
    best_p = pick_best(rows_p, args.min_coverage)
    best_q = pick_best(rows_q, args.min_coverage)

    log("=" * 68)
    log(f"OPTIMASI THRESHOLD PROB (coverage>={args.min_coverage:.1%})")
    log("   thr    coverage   buy%    sell%   buy_acc  sell_acc  net_edge/trade  total")
    for r in rows_p:
        if r["t"] * 1000 % 50:      # tampilkan tiap 0.05
            continue
        log(f"  {r['t']:.3f}  {r['coverage']:8.2%}  {r['buy_rate']:6.2%}  {r['sell_rate']:6.2%}   "
            f"{r.get('buy_acc', float('nan')):6.3f}   {r.get('sell_acc', float('nan')):6.3f}   "
            f"{r.get('net_edge_mean', float('nan')):+.7f}   {r.get('net_edge_total', 0):+.3f}")

    log("-" * 68)
    log(f"OPTIMASI KUANTIL (coverage>={args.min_coverage:.1%})")
    log("  top%   thr_hi   thr_lo  coverage  buy_acc  sell_acc  net_edge/trade  total")
    for r in rows_q:
        if int(r["q"] * 100) % 5:
            continue
        log(f"  {r['q']:5.0%}  {r['thr_hi']:.4f}  {r['thr_lo']:.4f}  {r['coverage']:7.2%}   "
            f"{r.get('buy_acc', float('nan')):6.3f}   {r.get('sell_acc', float('nan')):6.3f}   "
            f"{r.get('net_edge_mean', float('nan')):+.7f}   {r.get('net_edge_total', 0):+.3f}")

    log("=" * 68)
    if best_p:
        log(f"BEST PROB   : thr={best_p['t']:.3f} | coverage={best_p['coverage']:.2%} "
            f"| net_edge={best_p['net_edge_mean']:+.7f} | total={best_p['net_edge_total']:+.3f}")
    if best_q:
        log(f"BEST KUANTIL: top={best_q['q']:.0%} (thr_hi={best_q['thr_hi']:.4f}, "
            f"thr_lo={best_q['thr_lo']:.4f}) | coverage={best_q['coverage']:.2%} "
            f"| net_edge={best_q['net_edge_mean']:+.7f} | total={best_q['net_edge_total']:+.3f}")

    verdict = ("BELUM PUNYA EDGE - jangan live"
               if auc < 0.52 or (best_p is None or best_p.get("net_edge_mean", -1) <= 0)
               else "ADA SINYAL TIPIS - wajib uji demo/backtest")
    log(f"VERDICT: {verdict}")

    # ---- simpan rekomendasi ----
    rec = {
        "auc": auc,
        "base_rate": float(va_y.mean()),
        "temperature": Tcal,
        "prob_range": [float(prob.min()), float(prob.max())],
        "bot_thresholds_coverage_after_cal": base.get("coverage", 0.0),
        "best_prob_threshold": best_p,
        "best_quantile": best_q,
        "recommended_BUY_THRESHOLD": (best_p["t"] if best_p else None),
        "recommended_SELL_THRESHOLD": ((1 - best_p["t"]) if best_p else None),
        "verdict": verdict,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(args.out_report, "w") as f:
        json.dump(rec, f, indent=2)
    log(f"Rekomendasi disimpan -> {args.out_report}")


if __name__ == "__main__":
    main()
