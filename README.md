# Quant Project — Professional Quantitative Trading Framework

Framework trading kuantitatif profesional untuk strategi **Kalshi Information Diffusion** dan **MT5 Neural TCN-Attention-LSTM** (XAUUSD), dibangun sesuai standar industry quantitative trading (terinspirasi QuantConnect LEAN, Backtrader, VectorBT).

## Perbedaan Sebelum vs Sesudah Optimisasi

| Aspek | Sebelum | Sesudah (Standar Quant) |
|-------|---------|-------------------------|
| Konfigurasi | Hardcoded di dataclass / source | YAML + environment variables |
| Rahasia (API keys, token) | Hardcoded di source code | Di `.env`, tidak di-commit |
| Backtesting | Tidak ada | Event-driven engine dengan commission & slippage |
| Performance metrics | Tidak ada | Sharpe, Sortino, MaxDD, Calmar, Win Rate, Profit Factor, VaR/CVaR |
| Manajemen risiko | Tersedak di masing-masing bot | Terpusat: Position Sizer, Risk Limits, Trailing Stop |
| Struktur project | Semua file flat di root | Modular: `src/data`, `src/backtest`, `src/risk`, `src/execution`, `src/strategies`, `src/monitoring` |
| Dependency | Tidak ada file | `pyproject.toml`, `requirements.txt`, `requirements-dev.txt` |
| Testing | Tidak ada | `tests/` + GitHub Actions CI |
| Logging | `print()` + logging dasar | Loguru (structured, rotasi, retention) |
| Trade journal | CSV sederhana | `TradeJournal` class terstruktur |
| Docker / CI | Tidak ada | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |

## Struktur Project

```
quant_project/
├── config/              # YAML config (default, kalshi_gold, mt5_neural)
├── data/                # Data mentah (XAU_1m_data.csv)
├── logs/                # Log dan trade journal (di-gitignore)
├── scripts/             # CLI: backtest.py, train.py
├── src/
│   ├── config.py        # Loader YAML + env vars (rahasia dari env)
│   ├── data/            # Loader, validator, resampler
│   ├── backtest/        # Event-driven engine, portfolio, metrics
│   ├── risk/            # Position sizing, limits, stops
│   ├── execution/       # Broker interface, paper broker
│   ├── strategies/      # Strategy base class + signal
│   └── monitoring/      # Logging, trade journal
├── tests/               # Unit tests
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
├── .env.example
└── README.md
```

## Quick Start

### 1. Install dependensi

```bash
# Buat virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# atau
source venv/bin/activate     # Linux/Mac

# Install dependensi
pip install -r requirements.txt
pip install -r requirements-dev.txt   # untuk development
```

### 2. Konfigurasi environment

```bash
# Salin contoh env
copy .env.example .env       # Windows
# atau
cp .env.example .env         # Linux/Mac

# Edit .env dan isi KALSHI_API_KEY_ID, TELEGRAM_TOKEN, dll.
```

Jangan pernah commit file `.env` ke version control.

### 3. Jalankan backtest (contoh strategi Buy & Hold)

```bash
python scripts/backtest.py \
  --data data/XAU_1m_data.csv \
  --symbol XAUUSD \
  --freq 5min \
  --initial-cash 100000 \
  --commission-pct 0.001 \
  --slippage-pct 0.0005
```

Output akan menampilkan Sharpe, Sortino, Max Drawdown, Calmar, Win Rate, Profit Factor, VaR, CVaR, dll.

### 4. Jalankan unit tests

```bash
pytest
```

### 5. Jalankan dengan Docker

```bash
docker-compose up --build
```

## Peringatan Penting

1. **Tidak ada jaminan profit.** Backtest adalah simulasi historis, bukan jaminan hasil di masa depan.
2. **Selalu uji di mode paper terlebih dahulu**, baru demo, kemudian live dengan modal kecil.
3. **Rahasia API (Kalshi, Telegram, MT5)** harus diisi di file `.env`, tidak boleh hardcode di source code.
4. Strategi Kalshi dan MT5 yang ada di root project (`kalshi_gold_bot.py`, `neural_v3_optimized.py`) **dipertahankan untuk referensi**, namun disarankan memigrasikan logika ke dalam framework `src/` agar dapat di-backtest dan di-monitor secara terstruktur.

## Metrik Kinerja yang Diukur

| Metrik | Deskripsi |
|--------|-----------|
| Sharpe Ratio | Return berlebih per unit volatilitas (semakin tinggi semakin baik) |
| Sortino Ratio | Seperti Sharpe tetapi hanya mempertimbangkan downside deviation |
| Max Drawdown | Penurunan maksimum dari peak ke trough |
| Calmar Ratio | CAGR dibagi Max Drawdown |
| Win Rate | Persentase periode dengan return positif |
| Profit Factor | Total gain dibagi total loss |
| VaR 95% | Value at Risk pada tingkat kepercayaan 95% |
| CVaR 95% | Conditional VaR (expected shortfall di bawah VaR) |

## Pengembangan

```bash
# Format kode
black src/ scripts/
ruff check src/ scripts/

# Type checking
mypy src/

# Jalankan semua test
pytest --cov=src
```

## Lisensi

MIT. Gunakan dengan risiko Anda sendiri.