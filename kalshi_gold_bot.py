#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kalshi_gold_bot.py  -  Bot otomatis market emas Kalshi (XAUUSD) dengan Information Diffusion Model
=====================================================================================================

Market yang didukung (series Kalshi): KXGOLD15M (15 menit), KXGOLDD (harian, 17:00 EDT), KXGOLDW (mingguan).

IDE MODEL
---------
1. Fair value (model difusi harga).  Spot XAUUSD adalah sumber informasi tercepat. Dari spot, volatilitas
   realized (EWMA 1-menit) dan sisa waktu, hitung probabilitas "wajar" f_t bahwa kontrak YES settle Yes:
       P(S_T > K) = Phi( (ln(S/K) - 0.5 s^2) / s ),  s = sigma_1m * sqrt(menit_tersisa)
   (campuran 3 skala volatilitas untuk ekor gemuk / ketidakpastian sigma).

2. Information diffusion.  Harga kontrak (mid m_t) menyerap informasi dari spot secara bertahap, bukan seketika:
       dm_{t+1} = kappa * (f_t - m_t) + eps
   kappa = kecepatan difusi informasi per siklus polling, diestimasi online (least squares dengan
   exponential forgetting, per series, disimpan di state file).  Ekspektasi pergerakan market ke arah
   fair value dalam H detik = (1 - (1-kappa)^H) * (f - m).

3. Aturan trading.  Entry hanya jika SEMUA terpenuhi:
     - ada shock informasi baru di spot (|z| >= z_min dalam N menit terakhir) dan arah gap searah shock,
     - diffusion model aktif (kappa >= kappa_min dan t-stat >= t_min  ->  market memang mengikuti fair value),
     - edge bersih setelah fee >= min_edge, dan ekspektasi konvergensi >= min_move,
     - lolos filter spread/likuiditas/waktu dan batas risiko.
   Exit: jual bila hasil jual bersih (bid - fee) >= nilai tahan menurut model (p_hat) - hold_margin,
   selain itu tahan sampai settlement.

4. Manajemen risiko: fractional Kelly, batas per trade, batas eksposur total, daily loss limit,
   (opsional) daily profit lock, batas entry/hari, kill-switch (buat file bernama STOP).

PENTING
-------
* Tidak ada jaminan profit harian. Jalankan di mode paper dulu, lalu demo, baru uang asli dengan modal kecil.
* Kalshi me-settle ke "close price 1-minute candlestick gold" dari sumber mereka sendiri. Harga XAUUSD broker
  bisa berbeda beberapa dolar (basis). Bot menaksir basis otomatis dari market yang sudah settled (median),
  tetapi cek log "rules_primary" dan perilaku basis sebelum pakai uang asli.
* Fee dihitung dengan rumus umum 0.07 * P * (1-P) per kontrak. Cek https://kalshi.com/fee-schedule dan atur --fee-coef.

PENGGUNAAN
----------
    pip install requests cryptography MetaTrader5      # MetaTrader5 hanya Windows; alternatif: pip install yfinance
    export KALSHI_API_KEY_ID=...  KALSHI_PRIVATE_KEY_PATH=/path/kalshi_private_key.pem   # hanya untuk mode live

    python kalshi_gold_bot.py --scan                               # lihat market + fair value, tanpa trading
    python kalshi_gold_bot.py                                      # PAPER trading (data pasar prod, tanpa order asli)
    python kalshi_gold_bot.py --spot-source sim                    # uji pipeline tanpa MT5 / data asli
    python kalshi_gold_bot.py --mode live --env demo               # order di akun demo Kalshi
    python kalshi_gold_bot.py --mode live --env prod --confirm-real-money --bankroll 200
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import math
import os
import random
import signal
import sys
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

log = logging.getLogger("goldbot")

BASE_URLS = {
    "prod": "https://api.elections.kalshi.com/trade-api/v2",
    "demo": "https://demo-api.kalshi.co/trade-api/v2",
}


# ----------------------------------------------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Cfg:
    env: str = "prod"                 # prod | demo
    mode: str = "paper"               # paper | live
    series: list = field(default_factory=lambda: ["KXGOLD15M", "KXGOLDD"])
    symbol: str = "XAUUSD"            # nama simbol di MT5 (sesuaikan suffix broker, mis. XAUUSDm)
    spot_source: str = "mt5"          # mt5 | yahoo | sim
    basis: float = 0.0                # offset manual (USD) Kalshi - spot broker; dioverride median basis otomatis
    poll_sec: float = 3.0
    # risiko
    bankroll: float = 500.0           # modal USD yang dialokasikan ke bot
    kelly_frac: float = 0.25
    max_trade_pct: float = 0.02       # maks risiko per trade (% bankroll)
    max_exposure_pct: float = 0.20    # maks eksposur total (% bankroll)
    max_contracts_per_market: int = 200
    max_open_positions: int = 6
    daily_loss_limit_pct: float = 0.05
    daily_profit_lock_pct: float = 0.0   # 0 = nonaktif
    max_entries_per_day: int = 40
    # sinyal
    min_edge: float = 0.05            # edge bersih minimum (probabilitas, setelah fee)
    min_move: float = 0.01            # ekspektasi konvergensi minimum (probabilitas)
    model_weight: float = 0.7         # shrinkage: p_hat = mid + w * (f - mid)
    hold_margin: float = 0.01
    max_spread: float = 0.06
    min_price: float = 0.05
    max_price: float = 0.95
    min_seconds_to_close: int = 60
    max_minutes_to_close: int = 1440
    z_min: float = 0.75
    shock_lookback_min: int = 3
    kappa_min: float = 0.05
    kappa_t_min: float = 2.0
    n_eff_min: float = 200.0          # jumlah siklus efektif sebelum model dipercaya (warm-up)
    horizon_sec: int = 60
    fee_coef: float = 0.07
    cooldown_sec: int = 30
    max_new_per_cycle: int = 2
    state_file: str = "goldbot_state.json"
    journal_file: str = "goldbot_journal.csv"
    stop_file: str = "STOP"


# ----------------------------------------------------------------------------------------------------------------
# Util
# ----------------------------------------------------------------------------------------------------------------
def parse_ts(s: str) -> float:
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, rest = s.split(".", 1)
        tz = ""
        for sep in ("+", "-"):
            if sep in rest:
                i = rest.index(sep)
                tz, rest = rest[i:], rest[:i]
                break
        s = head + "." + rest[:6].ljust(6, "0") + tz
    return datetime.fromisoformat(s).timestamp()


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def fee_pc(price: float, coef: float = 0.07) -> float:
    """Fee per kontrak (perkiraan, tanpa pembulatan)."""
    return coef * price * (1.0 - price)


def order_fee(count: int, price: float, coef: float = 0.07) -> float:
    """Fee per order, dibulatkan ke atas ke sen."""
    return math.ceil(coef * count * price * (1.0 - price) * 100.0 - 1e-9) / 100.0


def clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def load_state(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------
# Kalshi REST client (auth RSA-PSS SHA256: timestamp_ms + METHOD + path tanpa query)
# ----------------------------------------------------------------------------------------------------------------
class KalshiError(Exception):
    def __init__(self, status: int, text: str):
        super().__init__(f"HTTP {status}: {text[:300]}")
        self.status = status


class KalshiClient:
    def __init__(self, base_url: str, key_id: str | None = None, key_path: str | None = None):
        self.base = base_url.rstrip("/")
        self.prefix = urlparse(self.base).path  # /trade-api/v2
        self.key_id = key_id
        self.pk = None
        if key_path:
            with open(key_path, "rb") as f:
                self.pk = serialization.load_pem_private_key(f.read(), password=None)
        self.s = requests.Session()

    def _headers(self, method: str, endpoint: str) -> dict:
        h = {"Content-Type": "application/json"}
        if self.pk and self.key_id:
            ts = str(int(time.time() * 1000))
            msg = (ts + method.upper() + self.prefix + endpoint).encode()
            sig = self.pk.sign(
                msg,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
            h.update({
                "KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            })
        return h

    def request(self, method: str, endpoint: str, params: dict | None = None, body: dict | None = None,
                retries: int = 4) -> dict:
        url = self.base + endpoint
        last = None
        for i in range(retries):
            try:
                r = self.s.request(method, url, params=params, json=body,
                                   headers=self._headers(method, endpoint), timeout=10)
            except requests.RequestException as e:   # order memakai client_order_id unik -> aman di-retry
                last = e
                time.sleep(1 + i)
                continue
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 1 + i)))
                continue
            if r.status_code >= 500:
                last = KalshiError(r.status_code, r.text)
                time.sleep(1 + i)
                continue
            if r.status_code >= 400:
                raise KalshiError(r.status_code, r.text)
            return r.json() if r.text else {}
        raise last or KalshiError(0, "retry habis")

    def get_markets(self, series: str, status: str = "open", limit: int = 200, **extra) -> list:
        out, cursor = [], None
        while True:
            p = {"series_ticker": series, "status": status, "limit": limit, **extra}
            if cursor:
                p["cursor"] = cursor
            d = self.request("GET", "/markets", params=p)
            out += d.get("markets", [])
            cursor = d.get("cursor")
            if not cursor or len(out) >= 2000:
                return out


# ----------------------------------------------------------------------------------------------------------------
# Data pasar Kalshi -> Quote
# ----------------------------------------------------------------------------------------------------------------
def _num(m: dict, key: str, default=None):
    v = m.get(key + "_dollars")
    if v not in (None, ""):
        return float(v)
    v = m.get(key)
    if v in (None, ""):
        return default
    return float(v) / 100.0      # format lama (sen)


def _cnt(m: dict, key: str, default: float = 0.0) -> float:
    v = m.get(key + "_fp")
    if v in (None, ""):
        v = m.get(key)
    return float(v) if v not in (None, "") else default


@dataclass
class Quote:
    ticker: str
    series: str
    strike_type: str
    floor: float | None
    cap: float | None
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

    @property
    def no_ask_size(self) -> float:
        return self.yes_bid_size

    @property
    def no_bid_size(self) -> float:
        return self.yes_ask_size

    def tradable(self, max_spread: float) -> bool:
        return 0.0 < self.yes_bid < self.yes_ask < 1.0 and self.spread <= max_spread


def parse_market(m: dict, series: str) -> Quote | None:
    try:
        if m.get("market_type", "binary") != "binary":
            return None
        yb, ya = _num(m, "yes_bid"), _num(m, "yes_ask")
        if yb is None or ya is None:
            return None
        nb = _num(m, "no_bid", 1.0 - ya)
        na = _num(m, "no_ask", 1.0 - yb)
        fl, cp = m.get("floor_strike"), m.get("cap_strike")
        return Quote(
            ticker=m["ticker"], series=series, strike_type=m.get("strike_type") or "",
            floor=float(fl) if fl is not None else None, cap=float(cp) if cp is not None else None,
            yes_bid=yb, yes_ask=ya, no_bid=nb, no_ask=na,
            yes_bid_size=_cnt(m, "yes_bid_size"), yes_ask_size=_cnt(m, "yes_ask_size"),
            close_ts=parse_ts(m["close_time"]),
        )
    except Exception as e:
        log.debug("parse_market gagal %s: %s", m.get("ticker"), e)
        return None


# ----------------------------------------------------------------------------------------------------------------
# Sumber harga spot XAUUSD
# ----------------------------------------------------------------------------------------------------------------
class SpotFeed:
    STALE_SEC = 120
    SIM_SIGMA_1M = 0.0004              # volatilitas 1-menit untuk --spot-source sim

    def __init__(self, source: str, symbol: str):
        self.source = source
        self.symbol = symbol
        self.hist: deque = deque(maxlen=7200)      # (ts, price) di-sampling tiap polling
        self.last_px: float | None = None
        self.last_change = time.time()
        self._sim = 4400.0
        if source == "mt5":
            import MetaTrader5 as mt5               # hanya Windows
            self.mt5 = mt5
            path = os.getenv("MT5_PATH")
            ok = mt5.initialize(path=path) if path else mt5.initialize()
            if not ok:
                raise RuntimeError(f"MT5 initialize gagal: {mt5.last_error()}")
            if not mt5.symbol_select(symbol, True):
                raise RuntimeError(f"Simbol {symbol} tidak ditemukan di MT5")
        elif source == "yahoo":
            import yfinance as yf
            self.yf = yf
            self.symbol = "GC=F" if symbol.upper().startswith("XAU") else symbol
            log.warning("Sumber Yahoo tertunda; tidak cocok untuk market 15 menit.")

    def price(self) -> float:
        if self.source == "mt5":
            t = self.mt5.symbol_info_tick(self.symbol)
            if t is None:
                raise RuntimeError("MT5: tick kosong")
            px = (t.bid + t.ask) / 2.0 if t.bid > 0 and t.ask > 0 else float(t.last)
        elif self.source == "yahoo":
            px = float(self.yf.Ticker(self.symbol).fast_info["last_price"])
        else:
            dt = max(time.time() - (self.hist[-1][0] if self.hist else time.time() - 3.0), 0.1)
            self._sim *= math.exp(random.gauss(0.0, self.SIM_SIGMA_1M * math.sqrt(dt / 60.0)))
            px = self._sim
        now = time.time()
        if self.last_px is None or abs(px - self.last_px) > 1e-9:
            self.last_change = now
        self.last_px = px
        self.hist.append((now, px))
        return px

    def stale(self) -> bool:
        return time.time() - self.last_change > self.STALE_SEC

    def minute_closes(self, n: int = 300) -> list[float]:
        if self.source == "mt5":
            rates = self.mt5.copy_rates_from_pos(self.symbol, self.mt5.TIMEFRAME_M1, 0, n)
            if rates is None or len(rates) < 30:
                return []
            return [float(r["close"]) for r in rates][:-1]      # buang bar yang masih berjalan
        if self.source == "yahoo":
            df = self.yf.Ticker(self.symbol).history(period="1d", interval="1m")
            return [float(x) for x in df["Close"].dropna().tolist()][-n:]
        out, p = [], self._sim                                   # sim
        for _ in range(n):
            out.append(p)
            p *= math.exp(-random.gauss(0.0, self.SIM_SIGMA_1M))
        return out[::-1]

    def shock_z(self, lookback_min: int, sigma_1m: float) -> float:
        """z-score pergerakan spot dalam N menit terakhir (informasi baru). 0 jika riwayat belum cukup."""
        if len(self.hist) < 2 or not sigma_1m:
            return 0.0
        now, px = self.hist[-1]
        target = now - lookback_min * 60
        ref = None
        for ts, p in self.hist:
            if ts > target:
                break
            ref = p
        if ref is None or ref <= 0:
            return 0.0
        return math.log(px / ref) / (sigma_1m * math.sqrt(lookback_min))


# ----------------------------------------------------------------------------------------------------------------
# Model 1: fair value dari model difusi harga
# ----------------------------------------------------------------------------------------------------------------
def ewma_sigma(closes: list[float], lam: float = 0.94) -> float | None:
    """Sigma log-return per-sqrt(menit): campuran EWMA (RiskMetrics) dan varians jangka panjang."""
    rets = [math.log(b / a) for a, b in zip(closes[:-1], closes[1:]) if a > 0 and b > 0]
    if len(rets) < 30:
        return None
    var = sum(r * r for r in rets) / len(rets)
    ew = var
    for r in rets:
        ew = lam * ew + (1.0 - lam) * r * r
    return max(math.sqrt(0.5 * ew + 0.5 * var), 5e-5)


VOL_MIX = ((0.80, 0.25), (1.00, 0.50), (1.35, 0.25))     # (pengali sigma, bobot): ekor gemuk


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
    return clip(p, 0.001, 0.999)


def fair_yes(q: Quote, spot_eff: float, sigma_1m: float, tau_min: float) -> float | None:
    st = q.strike_type
    if st in ("greater", "greater_or_equal") and q.floor is not None:
        return p_above(spot_eff, q.floor, tau_min, sigma_1m)
    if st in ("less", "less_or_equal") and q.cap is not None:
        return 1.0 - p_above(spot_eff, q.cap, tau_min, sigma_1m)
    if st == "between" and q.floor is not None and q.cap is not None:
        return clip(p_above(spot_eff, q.floor, tau_min, sigma_1m) - p_above(spot_eff, q.cap, tau_min, sigma_1m),
                    0.001, 0.999)
    return None


# ----------------------------------------------------------------------------------------------------------------
# Model 2: information diffusion  dm_{t+1} = kappa * (f_t - m_t) + eps   (RLS dengan forgetting)
# ----------------------------------------------------------------------------------------------------------------
class DiffusionModel:
    def __init__(self, rho: float = 0.999):
        self.rho = rho
        self.sxx = self.sxy = self.syy = self.n = 0.0

    def update_cycle(self, obs: list[tuple[float, float]]) -> None:
        """obs: daftar (gap_t, dm_{t+1}) dari semua strike di satu series pada satu siklus.
        Satu siklus dihitung sebagai satu observasi (strike saling berkorelasi) agar t-stat tidak menggembung."""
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
        return clip(self.sxy / self.sxx, 0.0, 1.0) if self.sxx > 1e-9 else 0.0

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

    def active(self, cfg: Cfg) -> bool:
        return self.n >= cfg.n_eff_min and self.kappa >= cfg.kappa_min and self.tstat >= cfg.kappa_t_min

    def to_state(self, poll: float) -> dict:
        return {"sxx": self.sxx, "sxy": self.sxy, "syy": self.syy, "n": self.n, "poll": poll}

    @classmethod
    def from_state(cls, st: dict | None, poll: float) -> "DiffusionModel":
        m = cls()
        if st and abs(st.get("poll", 0) - poll) < 1e-9:       # kappa per-siklus: valid hanya untuk poll yang sama
            m.sxx, m.sxy, m.syy, m.n = st["sxx"], st["sxy"], st["syy"], st["n"]
        return m


# ----------------------------------------------------------------------------------------------------------------
# Basis Kalshi vs spot broker (median dari market yang sudah settled)
# ----------------------------------------------------------------------------------------------------------------
class BasisTracker:
    def __init__(self, manual: float):
        self.manual = manual
        self.obs: deque = deque(maxlen=20)
        self.seen: set = set()

    @property
    def value(self) -> float:
        if len(self.obs) >= 3:
            s = sorted(self.obs)
            return s[len(s) // 2]
        return self.manual

    def update(self, client: KalshiClient, series: list[str], hist: deque) -> None:
        now = int(time.time())
        for s in series:
            try:
                ms = client.get_markets(s, status="settled", limit=50, min_settled_ts=now - 3600)
            except Exception as e:
                log.debug("basis: gagal ambil settled %s: %s", s, e)
                continue
            for m in ms:
                ev_t = m.get("event_ticker") or m.get("ticker")
                if ev_t in self.seen:
                    continue
                try:
                    ev = float(m.get("expiration_value"))
                    ct = parse_ts(m["close_time"])
                except Exception:
                    continue
                best = min(hist, key=lambda x: abs(x[0] - ct), default=None)
                if best is None or abs(best[0] - ct) > 20:
                    continue
                self.seen.add(ev_t)
                diff = ev - best[1]
                if abs(diff) < 0.005 * best[1]:
                    self.obs.append(diff)
                    log.info("basis obs %s: expiration=%.2f spot=%.2f diff=%+.2f -> median %+.2f",
                             ev_t, ev, best[1], diff, self.value)


# ----------------------------------------------------------------------------------------------------------------
# Eksekusi: Paper dan Live
# ----------------------------------------------------------------------------------------------------------------
class PaperExecutor:
    """Simulasi: fill IOC di harga quote hingga ukuran yang ditampilkan, fee diterapkan."""

    def __init__(self, cfg: Cfg, state: dict, client: KalshiClient):
        self.cfg, self.c = cfg, client
        self.p = state.setdefault("paper", {"cash": cfg.bankroll, "positions": {}, "realized": 0.0, "fees": 0.0})

    def positions(self) -> dict:
        return {tk: {"side": v["side"], "count": v["count"], "avg": v["cost"] / v["count"]}
                for tk, v in self.p["positions"].items() if v["count"] > 0}

    def equity(self, quotes: dict) -> float:
        eq = self.p["cash"]
        for tk, v in self.p["positions"].items():
            q = quotes.get(tk)
            mark = (q.yes_bid if v["side"] == "yes" else q.no_bid) if q else v["cost"] / v["count"]
            eq += v["count"] * mark
        return eq

    def buy(self, q: Quote, side: str, count: int, price: float):
        n = min(count, int(q.yes_ask_size if side == "yes" else q.no_ask_size))
        while n > 0 and n * price + order_fee(n, price, self.cfg.fee_coef) > self.p["cash"]:
            n -= 1
        if n <= 0:
            return 0, price, 0.0
        fee = order_fee(n, price, self.cfg.fee_coef)
        self.p["cash"] -= n * price + fee
        self.p["fees"] += fee
        pos = self.p["positions"].setdefault(q.ticker, {"side": side, "count": 0, "cost": 0.0, "close_ts": q.close_ts})
        pos["count"] += n
        pos["cost"] += n * price + fee
        return n, price, fee

    def sell(self, q: Quote, side: str, count: int, price: float):
        pos = self.p["positions"].get(q.ticker)
        if not pos:
            return 0, price, 0.0
        n = min(count, pos["count"], int(q.yes_bid_size if side == "yes" else q.no_bid_size))
        if n <= 0:
            return 0, price, 0.0
        fee = order_fee(n, price, self.cfg.fee_coef)
        proceeds = n * price - fee
        basis = pos["cost"] * n / pos["count"]
        self.p["cash"] += proceeds
        self.p["realized"] += proceeds - basis
        self.p["fees"] += fee
        pos["count"] -= n
        pos["cost"] -= basis
        if pos["count"] <= 0:
            del self.p["positions"][q.ticker]
        return n, price, fee

    def settle(self) -> None:
        now = time.time()
        for tk, pos in list(self.p["positions"].items()):
            if now < pos["close_ts"] + 10:
                continue
            try:
                m = self.c.request("GET", f"/markets/{tk}").get("market", {})
            except Exception as e:
                log.debug("settle paper %s gagal: %s", tk, e)
                continue
            res = m.get("result")
            if res not in ("yes", "no"):
                continue
            payout = float(pos["count"]) if pos["side"] == res else 0.0
            self.p["cash"] += payout
            self.p["realized"] += payout - pos["cost"]
            log.info("PAPER SETTLE %s side=%s hasil=%s payout=%.2f pnl=%+.2f", tk, pos["side"], res, payout,
                     payout - pos["cost"])
            del self.p["positions"][tk]


class LiveExecutor:
    def __init__(self, cfg: Cfg, client: KalshiClient):
        self.cfg, self.c = cfg, client
        self.prefixes = tuple(s + "-" for s in cfg.series)

    def positions(self) -> dict:
        out = {}
        d = self.c.request("GET", "/portfolio/positions", params={"count_filter": "position", "limit": 1000})
        for p in d.get("market_positions", []):
            tk = p["ticker"]
            if not tk.startswith(self.prefixes):
                continue                    # jangan sentuh posisi lain milik akun
            n = float(p.get("position_fp") or p.get("position") or 0)
            if abs(n) < 0.5:
                continue
            exp = float(p.get("market_exposure_dollars") or 0)
            out[tk] = {"side": "yes" if n > 0 else "no", "count": int(abs(n)), "avg": exp / abs(n)}
        return out

    def equity(self, quotes: dict) -> float:
        d = self.c.request("GET", "/portfolio/balance")
        bal = float(d["balance_dollars"]) if d.get("balance_dollars") else d.get("balance", 0) / 100.0
        return bal + d.get("portfolio_value", 0) / 100.0

    @staticmethod
    def _fill(o: dict, price: float):
        filled = int(float(o.get("fill_count_fp") or o.get("fill_count") or 0))
        fee = float(o.get("taker_fees_dollars") or 0) + float(o.get("maker_fees_dollars") or 0)
        cost = float(o.get("taker_fill_cost_dollars") or 0)
        return filled, (cost / filled if filled and cost else price), fee

    def _order(self, q: Quote, side: str, action: str, count: int, price: float):
        body = {
            "ticker": q.ticker, "client_order_id": str(uuid.uuid4()), "side": side, "action": action,
            "count": int(count), "type": "limit", f"{side}_price_dollars": f"{price:.4f}",
            "time_in_force": "immediate_or_cancel", "cancel_order_on_pause": True,
        }
        if action == "sell":
            body["reduce_only"] = True
        d = self.c.request("POST", "/portfolio/orders", body=body)
        return self._fill(d.get("order", {}), price)

    def buy(self, q, side, count, price):
        return self._order(q, side, "buy", count, price)

    def sell(self, q, side, count, price):
        return self._order(q, side, "sell", count, price)

    def settle(self) -> None:
        pass


# ----------------------------------------------------------------------------------------------------------------
# Bot
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Signal:
    q: Quote
    side: str
    price: float
    p_win: float
    edge: float
    fair: float
    mid: float
    exp_move: float
    size_avail: float


def aligned(q: Quote, z: float, gap: float) -> bool:
    """Gap fair-vs-market harus searah shock informasi (market tertinggal, bukan sekadar noise/basis)."""
    if q.strike_type in ("greater", "greater_or_equal"):
        return gap * z > 0
    if q.strike_type in ("less", "less_or_equal"):
        return gap * z < 0
    return True


class Bot:
    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        self.state = load_state(cfg.state_file)
        key_id, key_path = os.getenv("KALSHI_API_KEY_ID"), os.getenv("KALSHI_PRIVATE_KEY_PATH")
        if cfg.mode == "live" and not (key_id and key_path):
            sys.exit("Mode live butuh env KALSHI_API_KEY_ID dan KALSHI_PRIVATE_KEY_PATH")
        self.client = KalshiClient(BASE_URLS[cfg.env], key_id, key_path)
        self.feed = SpotFeed(cfg.spot_source, cfg.symbol)
        saved = self.state.get("diffusion", {})
        self.diff = {s: DiffusionModel.from_state(saved.get(s), cfg.poll_sec) for s in cfg.series}
        self.exec = PaperExecutor(cfg, self.state, self.client) if cfg.mode == "paper" \
            else LiveExecutor(cfg, self.client)
        self.basis = BasisTracker(cfg.basis)
        self.prev: dict = {}
        self.last_trade: dict = {}
        self.sigma: float | None = None
        self._vol_ts = 0.0
        self._hb_ts = 0.0
        self._halt_msg = ""
        self.stop = False

    # ---------------- helpers ----------------
    def _journal(self, row: dict) -> None:
        new = not os.path.exists(self.cfg.journal_file)
        with open(self.cfg.journal_file, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)

    def _day(self, equity: float) -> dict:
        key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        d = self.state.setdefault("day", {})
        if d.get("key") != key:
            d.clear()
            d.update({"key": key, "start_equity": equity, "entries": 0})
            log.info("Hari baru %s, equity awal %.2f", key, equity)
        return d

    def _p_hat(self, f: float, mid: float) -> float:
        return clip(mid + self.cfg.model_weight * (f - mid), 0.01, 0.99)

    def _fetch_quotes(self) -> dict:
        quotes = {}
        for s in self.cfg.series:
            for m in self.client.get_markets(s, "open"):
                q = parse_market(m, s)
                if q:
                    quotes[q.ticker] = q
        return quotes

    def _refresh_vol(self, now: float) -> None:
        if now - self._vol_ts < 60:
            return
        self._vol_ts = now
        sg = ewma_sigma(self.feed.minute_closes(300))
        if sg:
            self.sigma = sg
        self.basis.update(self.client, self.cfg.series, self.feed.hist)

    # ---------------- sinyal ----------------
    def entry_signal(self, q: Quote, f: float, z: float) -> Signal | None:
        cfg = self.cfg
        if not q.tradable(cfg.max_spread) or not self.diff[q.series].active(cfg):
            return None
        if abs(z) < cfg.z_min or time.time() - self.last_trade.get(q.ticker, 0) < cfg.cooldown_sec:
            return None
        dm = self.diff[q.series]
        mid = q.mid
        p_hat = self._p_hat(f, mid)
        conv = dm.convergence(cfg.horizon_sec / cfg.poll_sec)
        best = None
        for side, price, p_win, size, gap in (
            ("yes", q.yes_ask, p_hat, q.yes_ask_size, f - mid),
            ("no", q.no_ask, 1.0 - p_hat, q.no_ask_size, mid - f),
        ):
            if not (cfg.min_price <= price <= cfg.max_price) or size < 1:
                continue
            edge = p_win - price - fee_pc(price, cfg.fee_coef)
            exp_move = conv * gap
            if edge >= cfg.min_edge and exp_move >= cfg.min_move and aligned(q, z, f - mid):
                if best is None or edge > best.edge:
                    best = Signal(q, side, price, p_win, edge, f, mid, exp_move, size)
        return best

    def size(self, sig: Signal, equity: float, exposure: float, held: int) -> int:
        cfg = self.cfg
        bank = min(cfg.bankroll, equity)
        c = sig.price + fee_pc(sig.price, cfg.fee_coef)
        if sig.p_win <= c or bank <= 0:
            return 0
        kelly = (sig.p_win - c) / (1.0 - c)
        stake = min(kelly * cfg.kelly_frac * bank, cfg.max_trade_pct * bank,
                    cfg.max_exposure_pct * bank - exposure)
        n = int(stake // c)
        return max(0, min(n, int(sig.size_avail), cfg.max_contracts_per_market - held))

    # ---------------- satu siklus ----------------
    def cycle(self, trade: bool = True) -> None:
        cfg, now = self.cfg, time.time()
        spot = self.feed.price()
        self._refresh_vol(now)
        if self.sigma is None:
            log.warning("Volatilitas belum tersedia (data M1 kurang)")
            return
        spot_eff = spot + self.basis.value
        quotes = self._fetch_quotes()

        # fair value + update diffusion model
        fairs, obs = {}, {s: [] for s in cfg.series}
        for tk, q in quotes.items():
            tau = (q.close_ts - now) / 60.0
            if tau * 60 < cfg.min_seconds_to_close or tau > cfg.max_minutes_to_close:
                continue
            f = fair_yes(q, spot_eff, self.sigma, tau)
            if f is None:
                continue
            fairs[tk] = f
            if q.tradable(cfg.max_spread) and 0.05 < q.mid < 0.95:
                pv = self.prev.get(tk)
                if pv and 0.5 * cfg.poll_sec <= now - pv[2] <= 3 * cfg.poll_sec and 0.05 < pv[1] < 0.95:
                    obs[q.series].append((pv[0] - pv[1], q.mid - pv[1]))
                self.prev[tk] = (f, q.mid, now)
        for tk in [k for k in self.prev if k not in quotes]:
            del self.prev[tk]
        for s, o in obs.items():
            self.diff[s].update_cycle(o)
        self.state["diffusion"] = {s: m.to_state(cfg.poll_sec) for s, m in self.diff.items()}

        self.exec.settle()
        positions = self.exec.positions()
        equity = self.exec.equity(quotes)
        day = self._day(equity)
        pnl = equity - day["start_equity"]

        halt = ""
        if pnl <= -cfg.daily_loss_limit_pct * cfg.bankroll:
            halt = f"daily loss limit tercapai (PnL {pnl:+.2f})"
        elif cfg.daily_profit_lock_pct > 0 and pnl >= cfg.daily_profit_lock_pct * cfg.bankroll:
            halt = f"daily profit lock tercapai (PnL {pnl:+.2f})"
        elif day["entries"] >= cfg.max_entries_per_day:
            halt = "batas entry harian tercapai"
        elif self.feed.stale():
            halt = "harga spot stale (pasar tutup / feed putus)"
        if halt != self._halt_msg:
            log.warning("ENTRY %s", f"DIHENTIKAN: {halt}" if halt else "dilanjutkan")
            self._halt_msg = halt

        z = self.feed.shock_z(cfg.shock_lookback_min, self.sigma)
        self._heartbeat(now, spot, spot_eff, z, equity, pnl, positions)
        if not trade or self.feed.stale():
            return

        # ---- exit ----
        for tk, pos in list(positions.items()):
            q, f = quotes.get(tk), fairs.get(tk)
            if q is None or f is None or not (0 < q.yes_bid < q.yes_ask < 1):
                continue
            p_hat = self._p_hat(f, q.mid)
            p_side = p_hat if pos["side"] == "yes" else 1.0 - p_hat
            bid, bsz = (q.yes_bid, q.yes_bid_size) if pos["side"] == "yes" else (q.no_bid, q.no_bid_size)
            if bid > 0 and bsz >= 1 and bid - fee_pc(bid, cfg.fee_coef) >= p_side - cfg.hold_margin:
                n, px, fee = self.exec.sell(q, pos["side"], pos["count"], bid)
                if n:
                    log.info("EXIT  %s %s x%d @%.2f (p_side=%.3f fee=%.2f)", tk, pos["side"], n, px, p_side, fee)
                    self._journal({"ts": int(now), "mode": cfg.mode, "action": "sell", "ticker": tk,
                                   "side": pos["side"], "count": n, "price": px, "fee": fee, "fair": f,
                                   "mid": q.mid, "edge": "", "kappa": self.diff[q.series].kappa, "z": z})
                    self.last_trade[tk] = now

        # ---- entry ----
        if halt or os.path.exists(cfg.stop_file):
            return
        positions = self.exec.positions()
        exposure = sum(p["count"] * p["avg"] for p in positions.values())
        sigs = []
        for tk, f in fairs.items():
            sg = self.entry_signal(quotes[tk], f, z)
            if sg:
                sigs.append(sg)
        sigs.sort(key=lambda s: s.edge, reverse=True)
        placed = 0
        for sg in sigs:
            if placed >= cfg.max_new_per_cycle or len(positions) >= cfg.max_open_positions:
                break
            held = positions.get(sg.q.ticker)
            if held and held["side"] != sg.side:
                continue
            n = self.size(sg, equity, exposure, held["count"] if held else 0)
            if n < 1:
                continue
            filled, px, fee = self.exec.buy(sg.q, sg.side, n, sg.price)
            self.last_trade[sg.q.ticker] = now
            if filled:
                placed += 1
                day["entries"] += 1
                exposure += filled * px
                positions[sg.q.ticker] = {"side": sg.side, "count": filled + (held["count"] if held else 0), "avg": px}
                dmod = self.diff[sg.q.series]
                log.info("ENTRY %s %s x%d @%.2f | f=%.3f mid=%.3f edge=%.3f move=%.3f kappa=%.2f t=%.1f z=%+.2f",
                         sg.q.ticker, sg.side, filled, px, sg.fair, sg.mid, sg.edge, sg.exp_move,
                         dmod.kappa, dmod.tstat, z)
                self._journal({"ts": int(now), "mode": cfg.mode, "action": "buy", "ticker": sg.q.ticker,
                               "side": sg.side, "count": filled, "price": px, "fee": fee, "fair": sg.fair,
                               "mid": sg.mid, "edge": sg.edge, "kappa": dmod.kappa, "z": z})

    def _heartbeat(self, now, spot, spot_eff, z, equity, pnl, positions) -> None:
        if now - self._hb_ts < 30:
            return
        self._hb_ts = now
        info = " | ".join(f"{s}: k={m.kappa:.2f} t={m.tstat:.1f} n={m.n:.0f}{'*' if m.active(self.cfg) else ''}"
                          for s, m in self.diff.items())
        log.info("spot=%.2f basis=%+.2f sigma1m=%.5f z=%+.2f | %s | equity=%.2f pnl_hari=%+.2f pos=%d",
                 spot, self.basis.value, self.sigma, z, info, equity, pnl, len(positions))

    # ---------------- loop ----------------
    def run(self) -> None:
        cfg = self.cfg
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        log.info("Bot start | mode=%s env=%s series=%s spot=%s | '*' = diffusion model aktif",
                 cfg.mode, cfg.env, ",".join(cfg.series), cfg.spot_source)
        try:                                       # tampilkan aturan settlement agar bisa diverifikasi
            for s in cfg.series:
                ms = self.client.get_markets(s, "open", limit=1)
                if ms:
                    log.info("RULES %s: %s", s, ms[0].get("rules_primary", "-"))
        except Exception as e:
            log.warning("Gagal membaca rules: %s", e)
        fails = 0
        while not self.stop:
            t0 = time.time()
            if os.path.exists(cfg.stop_file):
                log.warning("File %s ditemukan -> berhenti.", cfg.stop_file)
                break
            try:
                self.cycle()
                fails = 0
            except KalshiError as e:
                fails += 1
                log.error("Kalshi error: %s", e)
                if e.status in (401, 403):
                    log.error("Autentikasi gagal, berhenti.")
                    break
            except Exception as e:
                fails += 1
                log.exception("Error siklus: %s", e)
            finally:
                try:
                    save_state(cfg.state_file, self.state)
                except Exception as e:
                    log.error("Gagal simpan state: %s", e)
            time.sleep(max(0.2, cfg.poll_sec * (1 + min(fails, 5)) - (time.time() - t0)))
        log.info("Bot berhenti. Posisi terbuka TIDAK ditutup otomatis (hold sampai settlement).")


def scan(cfg: Cfg) -> None:
    """Tampilkan market + fair value saat ini tanpa trading."""
    bot = Bot(cfg)
    spot = bot.feed.price()
    bot._refresh_vol(time.time())
    if bot.sigma is None:
        sys.exit("Volatilitas tidak tersedia (data M1 kurang).")
    spot_eff = spot + bot.basis.value
    now = time.time()
    print(f"spot={spot:.2f} basis={bot.basis.value:+.2f} sigma_1m={bot.sigma:.5f}")
    print(f"{'ticker':34s} {'type':8s} {'strike':>9s} {'tau_min':>8s} {'fair':>6s} {'bid':>5s} {'ask':>5s} {'gap':>7s}")
    for tk, q in sorted(bot._fetch_quotes().items(), key=lambda kv: (kv[1].close_ts, kv[1].floor or 0)):
        tau = (q.close_ts - now) / 60
        f = fair_yes(q, spot_eff, bot.sigma, tau) if tau > 0 else None
        k = q.floor if q.floor is not None else q.cap
        if f is None:
            print(f"{tk:34s} {q.strike_type or '?':8s} -- dilewati (strike_type tidak didukung / tau<=0)")
            continue
        print(f"{tk:34s} {q.strike_type:8s} {k or 0:9.2f} {tau:8.1f} {f:6.3f} {q.yes_bid:5.2f} {q.yes_ask:5.2f} "
              f"{f - q.mid:+7.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Kalshi XAUUSD bot - Information Diffusion Model")
    d = Cfg()
    ap.add_argument("--mode", choices=["paper", "live"], default=d.mode)
    ap.add_argument("--env", choices=["prod", "demo"], default=d.env)
    ap.add_argument("--series", default=",".join(d.series), help="mis. KXGOLD15M,KXGOLDD,KXGOLDW")
    ap.add_argument("--symbol", default=d.symbol)
    ap.add_argument("--spot-source", choices=["mt5", "yahoo", "sim"], default=d.spot_source)
    ap.add_argument("--basis", type=float, default=d.basis)
    ap.add_argument("--poll", type=float, default=d.poll_sec)
    ap.add_argument("--bankroll", type=float, default=d.bankroll)
    ap.add_argument("--kelly", type=float, default=d.kelly_frac)
    ap.add_argument("--min-edge", type=float, default=d.min_edge)
    ap.add_argument("--daily-loss", type=float, default=d.daily_loss_limit_pct)
    ap.add_argument("--daily-lock", type=float, default=d.daily_profit_lock_pct)
    ap.add_argument("--max-minutes", type=int, default=d.max_minutes_to_close)
    ap.add_argument("--z-min", type=float, default=d.z_min)
    ap.add_argument("--n-eff-min", type=float, default=d.n_eff_min)
    ap.add_argument("--fee-coef", type=float, default=d.fee_coef)
    ap.add_argument("--scan", action="store_true", help="hanya tampilkan market + fair value")
    ap.add_argument("--confirm-real-money", action="store_true", help="wajib untuk --mode live --env prod")
    a = ap.parse_args()

    cfg = Cfg(env=a.env, mode=a.mode, series=[s.strip() for s in a.series.split(",") if s.strip()],
              symbol=a.symbol, spot_source=a.spot_source, basis=a.basis, poll_sec=a.poll, bankroll=a.bankroll,
              kelly_frac=a.kelly, min_edge=a.min_edge, daily_loss_limit_pct=a.daily_loss,
              daily_profit_lock_pct=a.daily_lock, max_minutes_to_close=a.max_minutes, z_min=a.z_min,
              n_eff_min=a.n_eff_min, fee_coef=a.fee_coef)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("goldbot.log")])
    if cfg.mode == "live" and cfg.env == "prod" and not a.confirm_real_money:
        sys.exit("Mode live di PROD memakai uang asli. Tambahkan --confirm-real-money setelah uji paper & demo.")
    if a.scan:
        scan(cfg)
    else:
        Bot(cfg).run()


if __name__ == "__main__":
    main()
