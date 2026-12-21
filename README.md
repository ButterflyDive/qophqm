> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# Elliott Wave Trading Bot

A modular, API-driven cryptocurrency trading bot. It detects Elliott Wave impulse structures in live OHLCV data, checks them against strict wave rules and Fibonacci confluence, and — if configured to do so — places risk-sized limit orders on Binance with stop-loss / take-profit attached.

The rules come from a 44-page set of hand-written Elliott Wave course notes (Sinhala + English), translated into deterministic, unit-tested Python — every rule in [`engine/wave_validator.py`](engine/wave_validator.py) and [`engine/fibonacci.py`](engine/fibonacci.py) cites the page it came from.

[![CI](https://github.com/dtwijesekara/Elliott_Waves_Algo_TradingBot/actions/workflows/ci.yml/badge.svg)](https://github.com/dtwijesekara/Elliott_Waves_Algo_TradingBot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-432%20passing-brightgreen.svg)](tests/)
[![Coverage](https://img.shields.io/badge/coverage-92%25-brightgreen.svg)](#testing)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

> **⚠️ Disclaimer** — This project is for **educational and research
> purposes** only. It is not financial advice. Cryptocurrency trading carries
> a substantial risk of loss. Until you fully understand and accept that
> risk, run this bot only with `DRY_RUN=true` or against a testnet/demo
> exchange account. The author is not responsible for any financial losses
> incurred from using this software.

---

## Contents

- [Why this project](#why-this-project)
- [Key features](#key-features)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Elliott Wave rules implemented](#elliott-wave-rules-implemented)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Running the bot](#running-the-bot)
- [Testing](#testing)
- [Tech stack](#tech-stack)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Why this project

Most retail "Elliott Wave bots" hard-code a chart pattern and call it a day. This one treats wave counting as a **rules-validation problem** instead: raw candles are reduced to a sequence of significant pivots, every consecutive 6-pivot window is checked against the three non-negotiable impulse rules (no exceptions), and only windows that survive validation — with optional Fibonacci confluence — become tradeable setups. Position size then comes purely from account risk, not gut feel.

The project started as a personal exercise in turning a paper trading framework into production-shaped code: persistent crash-safe state, rate-limit-aware multi-symbol scanning, retry/backoff on every exchange call, and 460 tests covering the wave logic, order lifecycle, and risk math.

## Key features

- **Elliott Wave impulse validation** — enforces the three hard rules (Wave
  2 retracement bound, Wave 3 never shortest, Wave 4/Wave 1 no-overlap) plus
  optional Fibonacci confluence scoring for Wave 2/4 entries.
- **Two pivot-detection algorithms** — percentage-reversal ZigZag (default)
  or a rolling-window local-extrema detector (`scipy.signal.find_peaks`),
  swappable per run with independently tunable thresholds.
- **Fibonacci engine** — retracement (0.236 – 0.886) and extension levels
  (1.0 – 3.414×) with a tolerance-based "is this price at a Fib level?"
  checker, used both for confluence scoring and take-profit targeting
  (1.618× extension by default).
- **Multi-symbol scanning** — scans an arbitrary list of pairs per tick with
  independent trade gating per symbol (a pending BTC order never blocks an
  ETH entry) plus a global `MAX_OPEN_TRADES` cap across all symbols.
- **Risk-based position sizing** — position size is derived from
  `account_balance × risk_pct ÷ stop_distance`, so a stop-loss hit always
  costs exactly the configured risk percentage, never more.
- **Full order lifecycle management** — limit entry with attached SL/TP
  (native on Binance Futures/OKX/Bybit, with an automatic separate-order
  fallback for spot exchanges), fill detection, pending-order expiry, and
  wave-invalidation cancellation, all polled once per candle tick.
- **Crash-safe persistent state** — every trade is written to an
  atomically-updated JSON file (temp file + `os.replace`) so a bot restart
  recovers exactly where it left off instead of losing track of open orders.
- **Defensive data ingestion** — corrupt/zero-price candles from exchange
  sandboxes are repaired via forward-fill rather than dropped (dropping
  creates timestamp gaps that the pivot detector misreads as real price
  moves), backed by a MAD-based outlier detector as a second line of
  defence.
- **Three safety-graduated run modes** — `DRY_RUN` (paper trading, real
  prices, zero exchange calls for orders) → Binance Testnet → live trading,
  so a strategy change is never tested against real capital first.
- **Rate-limit aware by design** — configurable inter-symbol and
  inter-timeframe sleeps sized for Binance's request budget, with
  exponential backoff and retry on transient network/rate-limit errors.

## Architecture

The bot is organized into four sequential layers plus two cross-cutting
components for persistence and order lifecycle tracking:

```mermaid
flowchart TD
    subgraph L1["Layer 1 · data/"]
        ING["DataIngestion<br/>(ccxt REST/WebSocket, ffill + MAD repair)"]
    end
    subgraph L2["Layer 2 · engine/"]
        PIV["PivotDetector<br/>(ZigZag / rolling-window)"]
        WV["WaveValidator<br/>(3 hard rules + Fib confluence)"]
        FIB["FibonacciLevels / FibonacciChecker"]
    end
    subgraph L3["Layer 3 · execution/"]
        OM["OrderManager<br/>(limit entry + SL/TP, retry/backoff)"]
        MON["OrderMonitor<br/>(fill / expiry / invalidation, per tick)"]
    end
    subgraph L4["Layer 4 · risk/"]
        RM["RiskManager<br/>(position sizing from account risk %)"]
    end
    STATE["StateManager<br/>(atomic JSON persistence, crash recovery)"]

    ING -->|OHLCV DataFrame| PIV
    PIV -->|pivot windows| WV
    WV <--> FIB
    WV -->|DetectedSetup| RM
    RM -->|PositionSize| OM
    OM <-->|exchange orders| MON
    MON <--> STATE
    OM --> STATE

    classDef layer fill:#1f2430,stroke:#5865f2,color:#e6e6e6;
    class ING,PIV,WV,FIB,OM,MON,RM,STATE layer;
```

`main.py` is the only module that wires these layers together — each tick
it rebuilds close prices, runs `OrderMonitor` to reconcile pending/filled
trades against the exchange, then scans every configured symbol for new
setups, sleeping between calls to stay under exchange rate limits.

## Project structure

```
Elliot_Waves_AlgoTradingBot/
│
├── config/
│   └── settings.py            # All config: exchange keys, symbols, risk params (env-driven)
│
├── data/
│   └── ingestion.py            # Layer 1 — REST/WebSocket OHLCV via ccxt, corrupt-candle repair
│
├── engine/
│   ├── wave_validator.py       # Layer 2 — Elliott Wave impulse rules (Wave 1–5) + Fib confluence
│   ├── fibonacci.py            # Retracement/extension levels, "near a Fib level?" checker
│   └── pattern_detector.py     # Pivot detection (ZigZag / rolling-window) → validated setups
│
├── execution/
│   ├── order_manager.py        # Layer 3 — order placement, SL/TP attachment, retries
│   ├── order_monitor.py        # Per-tick fill / expiry / wave-invalidation checks
│   └── state_manager.py        # Atomic JSON persistence + crash recovery for open trades
│
├── risk/
│   └── risk_manager.py         # Layer 4 — position sizing from account risk %, lot-size guards
│
├── utils/
│   └── logger.py                # Console + rotating-file structured logging
│
├── tests/                       # 460 tests (432 run in CI; 28 require live exchange credentials)
├── main.py                      # Entry point — orchestrates the tick loop across all layers
├── requirements.txt / requirements-dev.txt
└── .env.example                 # Full annotated list of every environment variable
```

## Elliott Wave rules implemented

From the course notes, translated into the boolean logic in
[`engine/wave_validator.py`](engine/wave_validator.py):

| Rule | Type | Description |
|---|---|---|
| Wave 2 retracement bound | Hard (blocking) | Wave 2 never retraces beyond the start of Wave 1 |
| Wave 3 length constraint | Hard (blocking) | Wave 3 is never the shortest of Waves 1, 3, and 5 |
| Wave 4 / Wave 1 no-overlap | Hard (blocking) | Wave 4 must not enter Wave 1's price territory |
| Fibonacci confluence | Informational | Wave 2/4 retracements are scored against key Fib zones (0.382/0.5/0.618 for W2, 0.236/0.382 for W4) and attached to the result — non-blocking by default (`require_fib_confluence`) |

A setup only becomes tradeable if it passes all three hard rules; Fibonacci
confluence is surfaced for the caller to weigh but doesn't reject a setup on
its own. Best entries are targeted at the Wave 2 and Wave 4 retracement
zones; the default take-profit target is the 1.618× Fibonacci extension of
Wave 1 projected from Wave 2.

## Quickstart

```bash
git clone https://github.com/dtwijesekara/Elliott_Waves_Algo_TradingBot.git
cd Elliott_Waves_Algo_TradingBot

python -m venv .venv
.venv\Scripts\activate            # Windows — use `source .venv/bin/activate` on macOS/Linux

pip install -r requirements.txt
cp .env.example .env              # then edit .env — see Configuration below
python main.py
```

By default `.env.example` ships with `DRY_RUN=true` and `SANDBOX_MODE=true`
— the bot will scan **real live prices** but simulate every order against a
paper balance, making zero authenticated exchange calls. This is the safe
starting point; no API keys with trading permission are required for it.

## Configuration

Every setting is an environment variable (see the fully-annotated
[`.env.example`](.env.example)), loaded through the `Settings` dataclass in
[`config/settings.py`](config/settings.py). Highlights:

| Variable | Default | Purpose |
|---|---|---|
| `EXCHANGE_ID` | `binance` | Any [ccxt](https://github.com/ccxt/ccxt)-supported exchange id |
| `SANDBOX_MODE` | `true` | Route through the exchange's testnet/demo endpoints |
| `DRY_RUN` | `true` | Simulate orders against `DRY_RUN_BALANCE`; no order-placing API calls |
| `SYMBOLS` | `BTC/USDT` | Comma-separated pairs scanned every tick, e.g. `BTC/USDT,ETH/USDT,SOL/USDT` |
| `SIGNAL_TIMEFRAME` / `ENTRY_TIMEFRAME` | `1h` / `15m` | Wave-confirmation TF vs. entry-trigger TF |
| `RISK_PCT_PER_TRADE` | `0.01` | Fraction of balance risked per trade (1%) |
| `MAX_OPEN_TRADES` | `3` | Global cap on simultaneous trades across all symbols |
| `DEVIATION_THRESHOLD` | `0.03` | ZigZag reversal threshold — see the tuning table in `pattern_detector.py` |
| `MAX_CANDLES_PENDING` | `3` | Candles a limit order can sit unfilled before auto-cancel |
| `INTER_SYMBOL_SLEEP` | `1.0` | Seconds between scanning each symbol (rate-limit guard) |

### The three run modes

| `DRY_RUN` | `SANDBOX_MODE` | Behavior |
|---|---|---|
| `true`  | `true`  | **Safest.** Real prices, simulated orders, paper balance. No trading-permission API keys needed. |
| `false` | `true`  | Real orders on Binance Testnet — fake money, real order-management flow. |
| `false` | `false` | **Live trading with real money.** Only after the above two have been validated. |

## Running the bot

```bash
python main.py
```

The bot aligns its loop to candle closes on `SIGNAL_TIMEFRAME`, then each
tick: refreshes close prices → runs `OrderMonitor` (fill/expiry/invalidation
checks) → scans every symbol in `SYMBOLS` for new setups → persists state →
logs a status summary. `Ctrl-C` triggers a graceful shutdown that closes the
exchange connection and logs final trade counts; `SIGTERM` is handled the
same way. If the process restarts, `StateManager` recovers all open trades
from `data/bot_state.json` before the first tick.

## Testing

```bash
pip install -r requirements.txt -r requirements-dev.txt

# Full suite excluding tests that require live exchange credentials:
pytest -m "not live and not live_integration" -v

# With coverage (matches what CI reports):
pytest -m "not live and not live_integration" \
  --cov=config --cov=data --cov=engine --cov=execution --cov=risk --cov=utils \
  --cov-report=term-missing

# Lint:
ruff check .
```

460 tests total across ingestion, pattern detection, wave validation, risk
sizing, order management, and state persistence; 432 of them run with zero
network access and are enforced in CI on every push (see
[.github/workflows/ci.yml](.github/workflows/ci.yml)). The remaining 28 are
marked `live` / `live_integration` and exercise real Binance Testnet
connectivity — they require credentials in `.env` and are opt-in locally.

Coverage on the application source (`config/`, `data/`, `engine/`,
`execution/`, `risk/`, `utils/` — excluding `main.py`'s live orchestration
loop, which is integration-level rather than unit-tested) is **92%**.

## Tech stack

- **[ccxt](https://github.com/ccxt/ccxt)** — unified REST/WebSocket exchange connectivity
- **pandas / numpy** — OHLCV handling and vectorized wave math
- **scipy** (`find_peaks`) — the rolling-window pivot detection algorithm
- **pytest** / **pytest-cov** — 460 tests, `live` / `live_integration` markers for network-dependent cases, 92% coverage on application code
- **ruff** — linting (config in [`pyproject.toml`](pyproject.toml))
- **GitHub Actions** — CI running lint + coverage-tracked tests on Python 3.10 and 3.13 (oldest and newest supported); Dependabot keeps dependencies and Actions versions current

## Roadmap

- [ ] Backtesting harness against historical OHLCV (currently forward-only)
- [ ] Corrective pattern detection (Diagonal, Flat, Triangle, ABC Zigzag) —
      only 5-wave impulse structures are detected today
- [ ] Web dashboard for live trade/state visibility (currently log-file only)
- [ ] Additional exchange adapters beyond Binance (ccxt makes most of this
      config, not code — WebSocket-based ingestion is a bigger lift)

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for setup
instructions, the test/lint gate PRs are expected to pass, and a note on how
trading-logic changes should be verified before being proposed for live use.
Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).

Found a security issue (credential handling, order execution, etc.)? See
[SECURITY.md](SECURITY.md) for how to report it privately. For a history of
the non-obvious bugs this bot has already been hardened against — phantom
pivots from corrupt exchange data, rate-limit bursts across symbols — see
[CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE) © 2026 Dasun Thejana Wijesekara


---

### 📡 Follow

free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
