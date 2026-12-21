# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
main.py
-------
Elliott Wave Trading Bot — Orchestrator (v3)

Changes from v2
---------------
• Multi-symbol support: SYMBOLS list in Settings drives a per-symbol scan
  loop.  Each symbol is gated independently by StateManager.symbol_has_active()
  so a BTC pending order never blocks ETH entries.  The global MAX_OPEN_TRADES
  cap still applies across all symbols combined.

• Rate-limit safety (BUG-5 fix): an INTER_SYMBOL_SLEEP pause (default 1 s)
  is inserted between scanning different symbols to prevent HTTP 429 bursts.

• build_close_price_map rate-limit fix (BUG-4): the close-price fetches
  for all symbols now also sleep INTER_SYMBOL_SLEEP between calls.

• Empty-DataFrame guard (BUG-3): build_close_price_map now checks df.empty
  before iloc[-1] to avoid IndexError when a corrupt candle empties the frame.

• Data ingestion now uses ffill() + MAD outlier repair (see ingestion.py v2).

Multi-symbol isolation model
-----------------------------
StateManager:
  symbol_has_active(sym) — True if sym has any PENDING or FILLED trade.
  can_trade(max)          — True if total active count < max (all symbols).

Gate order in run_scan_tick:
  1. can_trade(max_open_trades)    — global slot available?
  2. symbol_has_active(symbol)     — no duplicate for THIS symbol?
  3. [proceed to execute]

This means for SYMBOLS=[BTC/USDT, ETH/USDT, SOL/USDT] with MAX_OPEN_TRADES=3:
  - BTC fills slot 1, ETH fills slot 2, SOL fills slot 3 → all occupied.
  - BTC fills slot 1, ETH skip (no setup) → SOL can still fill slot 2.
  - BTC fills slot 1, BTC has another setup → blocked by symbol_has_active.

Tick loop (v3)
--------------
    A. build_close_price_map()            ← with inter-symbol sleep
    B. OrderMonitor.run_tick()            ← fill / expiry / invalidation
    C. for symbol in cfg.SYMBOLS:         ← multi-symbol scan
           run_scan_tick(symbol)
           time.sleep(INTER_SYMBOL_SLEEP) ← rate-limit guard
    D. StateManager.archive_old_trades()  ← periodic cleanup
    E. Log status summary

Environment variables
---------------------
  See .env.example.  All settings can be overridden without code changes.
  Key new variables:
    SYMBOLS              Comma-separated pairs, e.g. BTC/USDT,ETH/USDT,SOL/USDT
    INTER_SYMBOL_SLEEP   Seconds between symbol scans (default 1.0)
    MAX_CANDLES_PENDING  Ticks before a pending limit order is cancelled (default 3)
"""

from __future__ import annotations

import os
import signal
import sys
import time
from typing import Dict, List, Optional

from config.settings import Settings
from data.ingestion import DataIngestion, IngestionError
from engine.pattern_detector import DetectedSetup, DetectorConfig, PivotDetector
from execution.order_manager import (
    ExecutionError,
    OrderManager,
    OrderManagerConfig,
    OrderRetryExhaustedError,
    OrderTicket,
)
from execution.order_monitor import OrderMonitor
from execution.state_manager import StateManager, TradeRecord
from risk.risk_manager import RiskValidationError
from utils.logger import fmt_price, get_logger

log = get_logger(__name__)

# ── Timeframe → seconds mapping ────────────────────────────────────────────────
TIMEFRAME_SECONDS: Dict[str, int] = {
    "1m": 60,    "3m": 180,   "5m": 300,   "15m": 900,
    "30m": 1800, "1h": 3600,  "2h": 7200,  "4h": 14400,
    "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400,
}

CANDLE_CLOSE_BUFFER_SECS: int = 5


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def build_settings() -> Settings:
    """
    Build Settings from defaults + environment variables.

    SYMBOLS is now read from Settings directly (via the _parse_symbols helper
    in settings.py), so this function just instantiates Settings — no manual
    string parsing needed here.
    """
    return Settings()


# ─────────────────────────────────────────────────────────────────────────────
# Timing helpers
# ─────────────────────────────────────────────────────────────────────────────

def seconds_until_next_candle(timeframe: str) -> float:
    """
    Return seconds until the next UTC candle close + buffer.

    The calculation is UTC-based (time.time() always returns UTC epoch
    seconds regardless of local timezone) so the result is correct even
    when the bot runs in Sri Lanka (UTC+5:30) or any other timezone.
    """
    candle_secs = TIMEFRAME_SECONDS.get(timeframe, 3600)
    offset      = time.time() % candle_secs
    remaining   = candle_secs - offset
    return remaining + CANDLE_CLOSE_BUFFER_SECS


# ─────────────────────────────────────────────────────────────────────────────
# Balance helper
# ─────────────────────────────────────────────────────────────────────────────

def fetch_free_balance(
    order_manager: OrderManager,
    quote: str = "USDT",
    dry_run: bool = False,
    paper_balance: float = 10_000.0,
) -> float:
    """
    Return the free quote-currency balance.

    DRY_RUN behaviour (CRITICAL FIX)
    ---------------------------------
    When dry_run=True the function returns ``paper_balance`` immediately
    WITHOUT making any exchange API call.  This is essential because:

    1. Binance Demo Trading API keys often lack the "Spot & Margin Trading"
       permission required by fetch_balance(), causing -2015 errors.
    2. In dry-run mode we never want exchange state to affect sizing.
    3. The OrderManager already skips real order placement when dry_run=True,
       so using a paper balance is fully consistent.

    Set DRY_RUN_BALANCE in your .env to change the simulated amount.

    Live behaviour
    --------------
    When dry_run=False, the real exchange balance is fetched as before.
    A non-fatal warning is logged and 0.0 is returned on any failure.
    """
    if dry_run:
        log.info(
            "[DRY-RUN] Using paper balance: %.2f %s  "
            "(set DRY_RUN_BALANCE in .env to change)",
            paper_balance, quote,
        )
        return paper_balance

    try:
        bal = order_manager.exchange.fetch_balance()
        return float(bal.get(quote, {}).get("free", 0.0))
    except Exception as exc:
        log.warning("Could not fetch %s balance: %s — using 0.0", quote, exc)
        return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Setup selection
# ─────────────────────────────────────────────────────────────────────────────

def select_best_setup(setups: List[DetectedSetup]) -> Optional[DetectedSetup]:
    """
    Pick the single best setup from a candidate list.

    Scoring:
      +1 pt  Wave 2 inside ideal Fib zone (38.2%–88.6%)
      +1 pt  Wave 4 inside ideal Fib zone (23.6%–50.0%)
      Tiebreak: most recent P5 timestamp
    """
    if not setups:
        return None
    if len(setups) == 1:
        return setups[0]

    def score(s: DetectedSetup) -> tuple:
        fib = s.validation_result.fib
        pts = 0
        if fib:
            if fib.wave2_in_zone:
                pts += 1
            if fib.wave4_in_zone:
                pts += 1
        recency = s.detected_at.timestamp() if s.detected_at else 0.0
        return (pts, recency)

    return max(setups, key=score)


# ─────────────────────────────────────────────────────────────────────────────
# Close-price map (for wave invalidation checks)
# ─────────────────────────────────────────────────────────────────────────────

def build_close_price_map(
    symbols: List[str],
    data_ingestion: DataIngestion,
    signal_timeframe: str,
    inter_symbol_sleep: float = 1.0,
) -> Dict[str, float]:
    """
    Fetch the latest single candle close for every symbol.

    BUG-3 fix: guards ``df.empty`` before ``iloc[-1]`` so a corrupt
    single-candle response (which the new ingestion layer repairs via ffill,
    but might still become empty if all candles were duplicates) cannot
    raise IndexError.

    BUG-4 fix: sleeps ``inter_symbol_sleep`` seconds between each fetch
    to prevent API rate-limit bursts when scanning many symbols.
    """
    prices: Dict[str, float] = {}
    for i, sym in enumerate(symbols):
        # Sleep BEFORE the 2nd, 3rd, ... fetch — not before the first
        if i > 0:
            time.sleep(inter_symbol_sleep)
        try:
            df = data_ingestion.fetch_ohlcv(sym, signal_timeframe, limit=2)
            # BUG-3 guard: empty check before iloc[-1]
            if not df.empty:
                prices[sym] = float(df["close"].iloc[-1])
            else:
                log.warning(
                    "[%s] Received empty DataFrame for close-price fetch — "
                    "skipping invalidation check this tick.",
                    sym,
                )
        except Exception as exc:
            log.warning("Could not fetch close price for %s: %s", sym, exc)
    return prices


# ─────────────────────────────────────────────────────────────────────────────
# Per-symbol scan tick
# ─────────────────────────────────────────────────────────────────────────────

def run_scan_tick(
    symbol: str,
    data_ingestion: DataIngestion,
    pivot_detector: PivotDetector,
    order_manager: OrderManager,
    state_manager: StateManager,
    cfg: Settings,
) -> None:
    """
    Execute one full scan cycle for a single symbol.

    Multi-symbol isolation
    ----------------------
    Gate 3a: ``can_trade`` checks the GLOBAL active count vs MAX_OPEN_TRADES.
    Gate 3b: ``symbol_has_active`` checks THIS SYMBOL only.

    A pending BTC order does NOT prevent an ETH scan from proceeding.
    BTC and ETH are independent up to the MAX_OPEN_TRADES ceiling.

    Steps
    -----
    1. Fetch signal + entry timeframe OHLCV.
    2. Scan for valid impulse setups.
    3a. Global open-trades gate.
    3b. Per-symbol duplicate gate.
    4. Select best setup by Fibonacci confluence score.
    5. Fetch live balance.
    6. Execute via OrderManager → TradeRecord → StateManager.
    """
    log.info("─" * 55)
    log.info("[%s] Starting scan tick", symbol)

    # ── Step 1: Data ingestion ─────────────────────────────────────────────
    try:
        frames = data_ingestion.fetch_multi_timeframe(
            symbol,
            timeframes=[cfg.SIGNAL_TIMEFRAME, cfg.ENTRY_TIMEFRAME],
            limit=cfg.OHLCV_LIMIT,
        )
    except IngestionError as exc:
        log.error("[%s] Data fetch failed: %s", symbol, exc)
        return

    df_signal = frames[cfg.SIGNAL_TIMEFRAME]
    log.info(
        "[%s] Fetched %d candles (%s) | latest close: %s",
        symbol, len(df_signal), cfg.SIGNAL_TIMEFRAME,
        fmt_price(df_signal["close"].iloc[-1]),
    )

    # ── Step 2: Pattern detection ──────────────────────────────────────────
    setups = pivot_detector.scan(df_signal)

    if not setups:
        log.info("[%s] No valid impulse setups found this tick.", symbol)
        return

    log.info("[%s] %d valid setup(s) detected.", symbol, len(setups))

    # ── Step 3a: Global max-open-trades gate ──────────────────────────────
    if not state_manager.can_trade(cfg.MAX_OPEN_TRADES):
        log.warning(
            "[%s] Max open trades reached (%d/%d). Skipping execution.",
            symbol,
            state_manager.active_count,
            cfg.MAX_OPEN_TRADES,
        )
        return

    # ── Step 3b: Per-symbol duplicate gate ────────────────────────────────
    if state_manager.symbol_has_active(symbol):
        log.warning(
            "[%s] Already has an active trade in state. "
            "Skipping to avoid double-entry.",
            symbol,
        )
        return

    # ── Step 4: Select best setup ──────────────────────────────────────────
    best = select_best_setup(setups)
    if best is None:
        return   # defensive — setups is non-empty above

    log.info(
        "[%s] Best setup: %s  P0=%s  P4=%s  SL=%s",
        symbol, best.direction,
        fmt_price(best.pivot_prices[0]), fmt_price(best.pivot_prices[4]),
        fmt_price(best.stop_loss_price),
    )

    # ── Step 5: Fetch live balance (or paper balance in dry-run) ──────────
    quote   = symbol.split("/")[-1] if "/" in symbol else "USDT"
    balance = fetch_free_balance(
        order_manager, quote,
        dry_run=order_manager.om_cfg.dry_run,
        paper_balance=cfg.DRY_RUN_BALANCE,
    )

    if balance <= 0:
        log.error("[%s] Balance is zero or unavailable. Skipping.", symbol)
        return

    log.info("[%s] Free %s balance: %.2f", symbol, quote, balance)

    # ── Step 6: Execute and register ──────────────────────────────────────
    try:
        ticket: OrderTicket = order_manager.execute_wave_setup(
            best, balance=balance
        )

        record = TradeRecord.from_ticket(ticket)
        state_manager.add_trade(record)

        log.info(
            "[%s] ✅ Order placed & persisted: "
            "trade_id=%s  entry_id=%s  R:R=%.2f",
            symbol,
            record.trade_id,
            ticket.entry_order_id,
            ticket.risk_reward(),
        )

    except RiskValidationError as exc:
        log.warning("[%s] Sizing rejected [%s]: %s", symbol, exc.reason, exc.detail)

    except OrderRetryExhaustedError as exc:
        log.error("[%s] Exchange unreachable after retries: %s", symbol, exc)

    except ExecutionError as exc:
        log.error("[%s] Order failed [%s]: %s", symbol, exc.reason, exc.detail)

    except Exception as exc:
        log.exception("[%s] Unexpected error during execution: %s", symbol, exc)


# ─────────────────────────────────────────────────────────────────────────────
# Startup banner
# ─────────────────────────────────────────────────────────────────────────────

def print_banner(cfg: Settings, dry_run: bool, recovered: int) -> None:
    mode    = "[DRY-RUN]" if dry_run else "[LIVE]"
    rec_tag = f"  ↺ {recovered} trade(s) recovered" if recovered else ""
    log.info("╔" + "═" * 66 + "╗")
    log.info("║  Elliott Wave Trading Bot  %s%s", mode, rec_tag)
    log.info("╠" + "═" * 66 + "╣")
    log.info("║  Exchange  : %s  (sandbox=%s)", cfg.EXCHANGE_ID, cfg.SANDBOX_MODE)
    log.info("║  Symbols   : %s", ", ".join(cfg.SYMBOLS))
    log.info("║  Signal TF : %s  |  Entry TF : %s", cfg.SIGNAL_TIMEFRAME, cfg.ENTRY_TIMEFRAME)
    log.info("║  Risk/trade: %.1f%%  |  Max trades: %d  |  Symbol sleep: %.1fs",
             cfg.RISK_PCT_PER_TRADE * 100, cfg.MAX_OPEN_TRADES, cfg.INTER_SYMBOL_SLEEP)
    log.info("╚" + "═" * 66 + "╝")


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Bot main loop (v3 — multi-symbol + rate-limit fixes).

    Boot sequence
    -------------
    1. Load Settings (reads SYMBOLS list from env)
    2. DataIngestion  (Layer 1 — with ffill/MAD repair)
    3. PivotDetector  (Layer 2)
    4. OrderManager + RiskManager (Layers 3 + 4)
    5. StateManager — load persisted trades from disk
    6. OrderMonitor

    Tick loop
    ---------
    A. Close-price map (with inter-symbol sleep)
    B. OrderMonitor.run_tick()
    C. Per-symbol scan (with inter-symbol sleep between symbols)
    D. Archive old trades
    E. Status log
    """

    # ── 1. Configuration ───────────────────────────────────────────────────
    cfg     = build_settings()
    dry_run = os.getenv("DRY_RUN", "false").lower() == "true"
    max_candles_pending = int(os.getenv("MAX_CANDLES_PENDING", "3"))

    log.info(
        "Starting Elliott Wave Bot | symbols=%s | dry_run=%s",
        cfg.SYMBOLS, dry_run,
    )

    # ── 2. Layer 1: Data Ingestion (v2 with ffill repair) ─────────────────
    try:
        data_ingestion = DataIngestion(cfg)
    except Exception as exc:
        log.critical("Failed to initialise DataIngestion: %s", exc)
        sys.exit(1)

    # ── 3. Layer 2: Pattern Detector ──────────────────────────────────────
    deviation_threshold = float(os.getenv("DEVIATION_THRESHOLD", "0.03"))
    detector_cfg = DetectorConfig(
        method="zigzag",
        deviation_threshold=deviation_threshold,
        price_source="close",
        require_fib_confluence=False,
        min_wave_bars=2,
    )
    pivot_detector = PivotDetector(detector_cfg)
    log.info(
        "PatternDetector ready: method=zigzag  threshold=%.1f%%",
        deviation_threshold * 100,
    )

    # ── 4. Layer 3 + 4: OrderManager (contains RiskManager) ───────────────
    om_config = OrderManagerConfig(
        sltp_mode="attached",
        dry_run=dry_run,
        max_retries=cfg.FETCH_RETRIES,
        retry_delay_secs=cfg.RETRY_DELAY_SECS,
    )
    try:
        order_manager = OrderManager(cfg, om_config)
    except Exception as exc:
        log.critical("Failed to initialise OrderManager: %s", exc)
        sys.exit(1)

    # ── 5. StateManager — load persisted state from disk ──────────────────
    state_file = os.getenv("STATE_FILE", "data/bot_state.json")
    state_manager = StateManager(
        state_file=state_file,
        max_candles_pending=max_candles_pending,
    )
    recovered = state_manager.load_state()

    if recovered > 0:
        log.info("↺ Recovered %d active trade(s) from %s", recovered, state_file)
        for rec in state_manager.get_active_trades():
            log.info(
                "  ↺  %s  %s %s  status=%s  candles_open=%d",
                rec.trade_id, rec.direction, rec.symbol,
                rec.status, rec.candles_open,
            )

    # ── 6. OrderMonitor ────────────────────────────────────────────────────
    order_monitor = OrderMonitor(
        order_manager=order_manager,
        state_manager=state_manager,
        max_candles_pending=max_candles_pending,
    )

    print_banner(cfg, dry_run, recovered)

    # ── Graceful SIGTERM handling ──────────────────────────────────────────
    def _shutdown(signum, frame) -> None:  # noqa: ANN001
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _shutdown)

    next_sleep = seconds_until_next_candle(cfg.SIGNAL_TIMEFRAME)
    log.info("Bot is running. Press Ctrl-C to stop.")
    log.info(
        "Sleeping %.0fs until the next %s candle close.",
        next_sleep, cfg.SIGNAL_TIMEFRAME,
    )

    # ── Main loop ──────────────────────────────────────────────────────────
    try:
        while True:
            # ── Candle-aligned sleep ───────────────────────────────────────
            sleep_secs = seconds_until_next_candle(cfg.SIGNAL_TIMEFRAME)
            log.debug("Sleeping %.0fs until next %s candle close.",
                      sleep_secs, cfg.SIGNAL_TIMEFRAME)
            time.sleep(sleep_secs)

            # ── A. Close-price map for wave invalidation ───────────────────
            # BUG-4 fix: inter_symbol_sleep between each symbol's fetch
            log.debug("Fetching close prices for %s…", cfg.SYMBOLS)
            close_prices = build_close_price_map(
                cfg.SYMBOLS,
                data_ingestion,
                cfg.SIGNAL_TIMEFRAME,
                inter_symbol_sleep=cfg.INTER_SYMBOL_SLEEP,
            )

            # ── B. Order monitor: fill / expiry / invalidation ─────────────
            try:
                order_monitor.run_tick(latest_close_prices=close_prices)
            except Exception as exc:
                log.exception("Unexpected error in OrderMonitor.run_tick: %s", exc)

            # ── C. Per-symbol wave scanning ────────────────────────────────
            # BUG-5 fix: INTER_SYMBOL_SLEEP between each symbol's full scan
            for i, symbol in enumerate(cfg.SYMBOLS):
                if i > 0:
                    log.debug(
                        "Sleeping %.1fs between symbol scans (rate-limit guard).",
                        cfg.INTER_SYMBOL_SLEEP,
                    )
                    time.sleep(cfg.INTER_SYMBOL_SLEEP)

                try:
                    run_scan_tick(
                        symbol=symbol,
                        data_ingestion=data_ingestion,
                        pivot_detector=pivot_detector,
                        order_manager=order_manager,
                        state_manager=state_manager,
                        cfg=cfg,
                    )
                except Exception as exc:
                    log.exception(
                        "Unhandled error in scan tick for %s: %s", symbol, exc
                    )

            # ── D. Periodic state file housekeeping ────────────────────────
            try:
                archived = state_manager.archive_old_trades(hours=24)
                if archived:
                    log.debug("Archived %d old trade(s).", archived)
            except Exception as exc:
                log.warning("archive_old_trades failed: %s", exc)

            # ── E. Status log ──────────────────────────────────────────────
            log.info(
                "── Tick complete │ Symbols: %d │ Active: %d/%d │ "
                "Pending: %d │ Filled: %d",
                len(cfg.SYMBOLS),
                state_manager.active_count,
                cfg.MAX_OPEN_TRADES,
                state_manager.pending_count,
                len(state_manager.get_filled_trades()),
            )

    except KeyboardInterrupt:
        log.info("")
        log.info("Shutdown signal received.")

    finally:
        log.info("Closing exchange connection…")
        try:
            if hasattr(order_manager.exchange, "close"):
                order_manager.exchange.close()
        except Exception as exc:
            log.warning("Error closing exchange: %s", exc)

        log.info(
            "Final state: active=%d  pending=%d  filled=%d",
            state_manager.active_count,
            state_manager.pending_count,
            len(state_manager.get_filled_trades()),
        )
        log.info("Elliott Wave Bot stopped cleanly. Goodbye.")


if __name__ == "__main__":
    main()
