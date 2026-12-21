# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
config/settings.py
------------------
Central configuration for the Elliott Wave Trading Bot.
Credentials are loaded from environment variables — never hard-coded.

Multi-symbol support
--------------------
Set SYMBOLS in your .env file as a comma-separated list:
  SYMBOLS=BTC/USDT,ETH/USDT,SOL/USDT

Or override at runtime:
  SYMBOLS="BTC/USDT,ETH/USDT" python main.py

Rate-limit safety for multi-symbol
------------------------------------
Each additional symbol requires 2 extra REST calls per tick
(signal TF + entry TF).  ``INTER_SYMBOL_SLEEP`` adds a mandatory
pause between scanning different symbols to prevent HTTP 429.
Default: 1.0 second.  Do NOT set below 0.5 s with 3+ symbols.
"""

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

load_dotenv()


def _parse_symbols() -> List[str]:
    """Parse the SYMBOLS env var into a list, with a safe default."""
    raw = os.getenv("SYMBOLS", "BTC/USDT")
    return [s.strip() for s in raw.split(",") if s.strip()]


@dataclass
class Settings:
    # ── Exchange ───────────────────────────────────────────────────────────
    EXCHANGE_ID  : str  = os.getenv("EXCHANGE_ID", "binance")
    API_KEY      : str  = os.getenv("API_KEY", "")
    API_SECRET   : str  = os.getenv("API_SECRET", "")
    SANDBOX_MODE : bool = os.getenv("SANDBOX_MODE", "true").lower() == "true"

    # ── Trading Pairs & Timeframes ─────────────────────────────────────────
    #
    # SYMBOLS is a list so the bot scans multiple pairs simultaneously.
    # Each pair is gated individually by symbol_has_active() in StateManager,
    # so a BTC pending order never blocks an ETH entry (and vice versa).
    # The global MAX_OPEN_TRADES cap still applies across all symbols combined.
    #
    # Default: BTC/USDT only.  Override via env var:
    #   SYMBOLS=BTC/USDT,ETH/USDT,SOL/USDT python main.py
    SYMBOLS: List[str] = field(default_factory=_parse_symbols)

    SIGNAL_TIMEFRAME : str = os.getenv("SIGNAL_TIMEFRAME", "1h")
    ENTRY_TIMEFRAME  : str = os.getenv("ENTRY_TIMEFRAME",  "15m")

    # ── Data Ingestion ─────────────────────────────────────────────────────
    OHLCV_LIMIT       : int   = int(os.getenv("OHLCV_LIMIT", "500"))
    FETCH_RETRIES     : int   = int(os.getenv("FETCH_RETRIES", "3"))
    RETRY_DELAY_SECS  : float = float(os.getenv("RETRY_DELAY_SECS", "2.0"))

    # Intra-symbol sleep: pause between fetching the 1h and 15m candles
    # for the same symbol.  0.25 s is safe for a single symbol; fine as-is.
    RATE_LIMIT_SLEEP  : float = float(os.getenv("RATE_LIMIT_SLEEP", "0.25"))

    # Inter-symbol sleep: pause between scanning DIFFERENT symbols.
    # With 3 symbols × 2 TF = 6 calls per tick + 3 close-price calls = 9 calls.
    # 1.0 s between symbols keeps the burst rate well below Binance limits.
    # Increase to 2.0 s if you see HTTP 429 responses in the logs.
    INTER_SYMBOL_SLEEP: float = float(os.getenv("INTER_SYMBOL_SLEEP", "1.0"))

    # ── Risk Management ────────────────────────────────────────────────────
    RISK_PCT_PER_TRADE : float = float(os.getenv("RISK_PCT_PER_TRADE", "0.01"))
    MAX_OPEN_TRADES    : int   = int(os.getenv("MAX_OPEN_TRADES", "3"))
    DEFAULT_LEVERAGE   : int   = int(os.getenv("DEFAULT_LEVERAGE", "1"))

    # ── Elliott Wave Fibonacci Levels (from course notes) ──────────────────
    FIB_RETRACEMENT: List[float] = field(
        default_factory=lambda: [0.236, 0.382, 0.500, 0.618, 0.786, 0.886]
    )
    FIB_EXTENSION: List[float] = field(
        default_factory=lambda: [1.000, 1.272, 1.414, 1.618, 2.000, 2.272,
                                 2.414, 2.618, 3.272, 3.414]
    )
    WAVE3_TARGETS: List[float] = field(
        default_factory=lambda: [1.618, 2.000, 2.272, 2.618, 3.272, 3.414]
    )
    WAVE4_RETRACE_MIN : float = 0.236
    WAVE4_RETRACE_MAX : float = 0.500
    WAVE2_RETRACE_MIN : float = 0.382
    WAVE2_RETRACE_MAX : float = 0.886

    # ── Dry-run / Paper Trading ───────────────────────────────────────────
    #
    # DRY_RUN_BALANCE is used as the paper account balance when DRY_RUN=True.
    # This bypasses exchange.fetch_balance() entirely, so the bot works
    # correctly with Binance Demo Trading API keys that lack the
    # "Spot & Margin Trading" permission (they only need read access for OHLCV).
    #
    # Set to a realistic balance you want to simulate (default: $10,000 USDT).
    DRY_RUN_BALANCE: float = float(os.getenv("DRY_RUN_BALANCE", "10000.0"))

    # ── Logging ────────────────────────────────────────────────────────────
    LOG_LEVEL : str = os.getenv("LOG_LEVEL", "INFO")
    LOG_DIR   : str = "logs"
    LOG_FILE  : str = "bot.log"
