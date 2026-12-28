# Quant Project — Quantitative Trading Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular quantitative trading framework built for **Kalshi Information Diffusion** and **MetaTrader 5 (MT5) Neural TCN-Attention-LSTM** (`XAUUSD`) strategies. Designed with an institutional-grade separation of concerns across data engineering, event-driven backtesting, centralized risk management, broker execution, and trade monitoring.

---

## Key Features

- **Event-Driven Backtesting Engine** — Simulates historical execution with configurable commission, slippage, and portfolio accounting (`src/backtest/`).
- **Comprehensive Performance Analytics** — Computes Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Calmar Ratio, Win Rate, Profit Factor, Value at Risk (VaR 95%), and Conditional VaR (CVaR 95%).
- **Centralized Risk Management** — Unified fractional Kelly position sizing, daily loss/profit limits, maximum exposure caps, equity drawdown circuit breakers, and trailing stop management (`src/risk/`).
- **Multi-Broker Execution Layer** — Abstracted broker interface supporting Paper Trading, Kalshi (`demo` / `prod`), and MetaTrader 5 (`src/execution/`).
- **Strategy & Runner Architecture** — Base strategy contract (`StrategyBase`) with `KalshiDiffusionStrategy`, `MT5NeuralStrategy`, and a unified `TradingRunner` (`src/strategies/`, `src/trading/`).
- **Configuration & Secrets Isolation** — YAML-based hierarchical configuration (`config/`) paired with `.env` secret management (`src/config.py`).
- **Observability & Trade Journaling** — Structured `loguru` logging with rotation/retention and persistent CSV trade journaling (`src/monitoring/`).
- **Testing, Linting & Containerization** — Unit test suite (`pytest`), GitHub Actions CI, and Docker support (`Dockerfile`, `docker-compose.yml`).

---

## Project Structure

```text
quant-project/
├── config/                  # YAML configurations (default.yaml, kalshi_gold.yaml, mt5_neural.yaml)
├── data/                    # Market data directory (large CSVs are excluded via .gitignore)
├── logs/                    # Runtime logs and trade journals (git-ignored)
├── scripts/
│   ├── backtest.py          # CLI entry point for event-driven backtesting
│   ├── train.py             # CLI data validation & training preparation pipeline
│   ├── test_runner.py       # Runner verification script
│   └── test_endtoend.py     # End-to-end integration test script
├── src/
│   ├── config.py            # YAML + environment variable configuration loader
│   ├── data/                # OHLCV data loader, quality validator, and resampler
│   ├── backtest/            # Event-driven engine, portfolio tracker, and risk/return metrics
│   ├── risk/                # Position sizing, risk limits, and stop-loss rules
│   ├── execution/           # Broker interface, PaperBroker, KalshiBroker, and MT5Broker
│   ├── strategies/          # StrategyBase, KalshiDiffusionStrategy, and MT5NeuralStrategy
│   ├── trading/             # Unified TradingRunner orchestrating paper/live execution
│   └── monitoring/          # Structured logging (loguru) and TradeJournal
├── tests/                   # Unit tests (data, risk, backtest)
├── .github/workflows/ci.yml # CI pipeline
├── .env.example             # Environment variable template
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Prerequisites & Installation

Python **3.10+** is required.

```bash
# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# Install core dependencies
pip install -r requirements.txt

# Install development tools (pytest, black, ruff, mypy)
pip install -r requirements-dev.txt
```

Optional strategy dependencies (PyTorch / MetaTrader5) can be installed via `pyproject.toml` extras:

```bash
pip install -e ".[torch,mt5]"
```

### 2. Environment Configuration

Copy `.env.example` to `.env` and populate your API credentials:

```bash
copy .env.example .env       # Windows
# cp .env.example .env       # Linux / macOS
```

Key environment variables include `KALSHI_API_KEY_ID`, `KALSHI_PRIVATE_KEY_PATH`, `TELEGRAM_TOKEN`, and MT5 credentials. **Never commit `.env` to version control.**

Strategy parameters, risk limits, and execution settings can be tuned in `config/default.yaml`, `config/kalshi_gold.yaml`, and `config/mt5_neural.yaml`.

### 3. Run a Backtest

Place your historical OHLCV CSV file (e.g., `data/XAU_1m_data.csv`, excluded from Git due to GitHub's 100 MB file size limit) in `data/`, then run:

```bash
python scripts/backtest.py \
  --data data/XAU_1m_data.csv \
  --symbol XAUUSD \
  --freq 5min \
  --initial-cash 100000 \
  --commission-pct 0.001 \
  --slippage-pct 0.0005
```

### 4. Data Validation & Training Preparation

Validate and resample OHLCV data before model training:

```bash
python scripts/train.py --data data/XAU_1m_data.csv --freq 5min --validate-only
```

### 5. Run with Docker

```bash
docker-compose up --build
```

---

## Performance Metrics

The backtesting engine evaluates strategies across the following institutional metrics:

| Metric | Description |
|--------|-------------|
| **Sharpe Ratio** | Annualized excess return per unit of total volatility |
| **Sortino Ratio** | Excess return per unit of downside deviation |
| **Max Drawdown** | Maximum observed peak-to-trough equity decline |
| **Calmar Ratio** | Compound Annual Growth Rate (CAGR) divided by Max Drawdown |
| **Win Rate** | Percentage of trades or periods with positive return |
| **Profit Factor** | Ratio of gross profits to gross losses |
| **VaR (95%)** | Value at Risk at the 95% confidence level |
| **CVaR (95%)** | Conditional Value at Risk (expected shortfall beyond VaR) |

---

## Development & Testing

```bash
# Run unit tests
pytest

# Run tests with coverage report
pytest --cov=src

# Format and lint
black src/ scripts/
ruff check src/ scripts/

# Static type checking
mypy src/
```

---

## Risk Disclaimer

1. **No Guarantee of Profit:** Backtests and historical simulations do not guarantee future performance.
2. **Staged Deployment:** Always validate strategies in **paper mode** first, followed by **demo** accounts, before allocating live capital with conservative position sizing.
3. **Legacy Scripts:** Standalone scripts in the root directory (`kalshi_gold_bot.py`, `neural_v3_optimized.py`, `train_neural_v3.py`, `evaluate_neural_v3.py`) are retained for reference; active development should target the modular `src/` framework.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for full details. Use at your own risk.
