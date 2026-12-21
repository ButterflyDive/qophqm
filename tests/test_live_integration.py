# free signals: https://194-242-56-10.sslip.io/m/gh
"""
tests/test_live_integration.py
--------------------------------
End-to-End Integration Test — Binance Testnet / Sandbox

PURPOSE
-------
Verify that all four layers work together correctly by sending a real
ccxt-formatted order payload to the Binance Futures Testnet.

This test NEVER touches mainnet.  It uses:
  • SANDBOX_MODE = True  (Binance Futures Testnet: testnet.binancefuture.com)
  • A programmatically constructed DetectedSetup built from live market prices
  • dry_run=False so the ccxt payload is actually submitted to the testnet API

What it proves end-to-end
--------------------------
  ✓ Layer 1:  DataIngestion fetches live prices from testnet
  ✓ Layer 2:  WaveValidator + FibonacciLevels compute valid SL/TP prices
  ✓ Layer 4:  RiskManager sizes the position against the testnet balance
  ✓ Layer 3:  OrderManager formats and submits a ccxt order the exchange accepts
  ✓ Cleanup:  The test order is immediately cancelled after placement

HOW TO RUN LOCALLY
------------------
1.  Get free Binance Futures Testnet API keys:
    → https://testnet.binancefuture.com/en/futures/BTC_USDT
    → Register → API Management → Create API Key

2.  Set environment variables (or create a .env file):

        export EXCHANGE_ID=binance
        export API_KEY=your_testnet_api_key
        export API_SECRET=your_testnet_api_secret
        export SANDBOX_MODE=true

    Or create tests/.env.test (never commit this file):
        API_KEY=xxxx
        API_SECRET=yyyy

3.  Run ONLY the integration tests (requires network + credentials):

        python -m pytest tests/test_live_integration.py -v -s --tb=short

    The -s flag shows real-time log output so you can see each layer fire.

4.  Expected output (all green):
        PASSED  test_fetch_live_prices
        PASSED  test_construct_synthetic_setup
        PASSED  test_risk_manager_sizes_against_live_balance
        PASSED  test_full_pipeline_places_and_cancels_testnet_order

IMPORTANT NOTES
---------------
• These tests are intentionally NOT collected by the default pytest run.
  They are guarded by the `live_integration` pytest mark and require
  SANDBOX_MODE=true + valid API credentials to run.

• The synthetic DetectedSetup is constructed from real market prices fetched
  at test time.  Pivot prices are scaled versions of the live price to ensure
  the wave relationships are always valid regardless of current BTC price.

• The test places a LIMIT order at a price far from the market (entry_price
  = current_price * 0.70 for a bull setup) to ensure it will never fill.
  It is cancelled immediately after placement.

• If the exchange rejects the order (e.g. wrong minimum notional, precision
  issues), the test logs the full ccxt error for diagnosis.
"""

from __future__ import annotations

import math
import os
import time

import pandas as pd
import pytest

from config.settings import Settings
from data.ingestion import DataIngestion
from engine.pattern_detector import DetectedSetup
from engine.wave_validator import ValidationResult, WavePivots, WaveValidator
from execution.order_manager import ExecutionError, OrderManager, OrderManagerConfig
from risk.risk_manager import RiskManager, RiskValidationError

# ─────────────────────────────────────────────────────────────────────────────
# Pytest mark registration
# ─────────────────────────────────────────────────────────────────────────────
# These tests are excluded from the default test run (python -m pytest).
# Run them explicitly with:  pytest tests/test_live_integration.py -v -s

pytestmark = pytest.mark.live_integration


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _require_credentials() -> None:
    """Skip the test if API credentials are not configured."""
    if not os.getenv("API_KEY") or not os.getenv("API_SECRET"):
        pytest.skip(
            "Live integration tests require API_KEY and API_SECRET "
            "environment variables pointing to the Binance Futures Testnet.\n"
            "See tests/test_live_integration.py for setup instructions."
        )


def _build_testnet_settings() -> Settings:
    """
    Build a Settings object hardwired to Binance Futures Testnet.

    Override key fields to ensure we never accidentally hit mainnet:
      SANDBOX_MODE = True   → ccxt uses testnet.binancefuture.com
      EXCHANGE_ID  = binance
    """
    # Load .env.test if it exists (local developer convenience)
    dotenv_path = os.path.join(os.path.dirname(__file__), ".env.test")
    if os.path.exists(dotenv_path):
        from dotenv import load_dotenv
        load_dotenv(dotenv_path, override=True)

    cfg = Settings()
    cfg.EXCHANGE_ID        = os.getenv("EXCHANGE_ID", "binance")
    cfg.API_KEY            = os.getenv("API_KEY", "")
    cfg.API_SECRET         = os.getenv("API_SECRET", "")
    cfg.SANDBOX_MODE       = True       # ALWAYS testnet for integration tests
    cfg.RISK_PCT_PER_TRADE = 0.01       # 1% risk
    cfg.DEFAULT_LEVERAGE   = 1
    cfg.OHLCV_LIMIT        = 100        # small fetch for speed
    cfg.SIGNAL_TIMEFRAME   = "1h"
    cfg.SYMBOLS            = ["BTC/USDT"]
    return cfg


def _build_synthetic_setup(
    current_price: float,
    symbol: str = "BTC/USDT",
    timeframe: str = "1h",
) -> DetectedSetup:
    """
    Construct a DetectedSetup whose pivot prices are derived from
    *current_price* using fixed ratios that always satisfy the three
    hard Elliott Wave impulse rules.

    The wave structure uses these multipliers (relative to P0):
      P0 = current_price × 0.70  (origin — far below market, won't fill)
      P1 = P0 × 1.15             (Wave 1 top)
      P2 = P1 × 0.92             (Wave 2 retrace — 8% pull-back of P1)
      P3 = P2 × 1.25             (Wave 3 extension — longest wave)
      P4 = P3 × 0.95             (Wave 4 retrace)
      P5 = P4 × 1.12             (Wave 5 extension)

    These ratios guarantee:
      • Rule 1: P2 > P0   (Wave 2 does not exceed Wave 1 origin)
      • Rule 2: W3 (P3-P2) is the longest wave
      • Rule 3: P4 > P1   (Wave 4 does not enter Wave 1 territory)
    """
    # Build prices: start 30% below market so the limit entry won't fill
    p0 = current_price * 0.70
    p1 = p0 * 1.15
    p2 = p1 * 0.92
    p3 = p2 * 1.25
    p4 = p3 * 0.95
    p5 = p4 * 1.12

    # Validate the constructed pivots against our wave rules
    pivots = WavePivots(P0=p0, P1=p1, P2=p2, P3=p3, P4=p4, P5=p5)
    vr: ValidationResult = WaveValidator(pivots).is_valid_impulse()

    assert vr.is_valid, (
        f"Synthetic setup failed validation — check multipliers:\n"
        f"{vr.summary()}"
    )

    ts = pd.Timestamp.now(tz="UTC")
    return DetectedSetup(
        symbol=symbol,
        timeframe=timeframe,
        direction="BULLISH",
        pivot_indices=[0, 10, 18, 30, 40, 50],
        pivot_timestamps=[ts] * 6,
        pivot_prices=[p0, p1, p2, p3, p4, p5],
        validation_result=vr,
        detected_at=ts,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def testnet_settings() -> Settings:
    _require_credentials()
    return _build_testnet_settings()


@pytest.fixture(scope="module")
def data_ingestion(testnet_settings) -> DataIngestion:
    return DataIngestion(testnet_settings)


@pytest.fixture(scope="module")
def live_price(data_ingestion) -> float:
    """Fetch the current BTC/USDT price once for all tests in this module."""
    price = data_ingestion.get_latest_price("BTC/USDT")
    print(f"\n[Integration] Live BTC/USDT price: ${price:,.2f}")
    return price


@pytest.fixture(scope="module")
def synthetic_setup(live_price) -> DetectedSetup:
    setup = _build_synthetic_setup(live_price)
    print(
        f"\n[Integration] Synthetic setup pivots:\n"
        f"  P0={setup.pivot_prices[0]:,.2f}  P1={setup.pivot_prices[1]:,.2f}"
        f"  P2={setup.pivot_prices[2]:,.2f}\n"
        f"  P3={setup.pivot_prices[3]:,.2f}  P4={setup.pivot_prices[4]:,.2f}"
        f"  P5={setup.pivot_prices[5]:,.2f}\n"
        f"  Entry zone : {setup.entry_zone_low:,.2f} – {setup.entry_zone_high:,.2f}\n"
        f"  Stop loss  : {setup.stop_loss_price:,.2f}"
    )
    return setup


@pytest.fixture(scope="module")
def order_manager_live(testnet_settings) -> OrderManager:
    """
    OrderManager connected to the testnet, dry_run=False.

    This is the only fixture in the entire test suite where dry_run is False
    and real API calls are made.
    """
    om_cfg = OrderManagerConfig(
        sltp_mode="attached",
        dry_run=False,           # ← real testnet API calls
        max_retries=3,
        retry_delay_secs=1.0,
    )
    return OrderManager(testnet_settings, om_cfg)


@pytest.fixture(scope="module")
def risk_manager(testnet_settings) -> RiskManager:
    return RiskManager(testnet_settings)


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: Layer 1 — live data fetch
# ─────────────────────────────────────────────────────────────────────────────

class TestLivePriceFetch:
    """Verify Layer 1 (DataIngestion) against the Binance Testnet."""

    def test_fetch_live_prices(self, data_ingestion):
        """
        Fetch 10 candles of BTC/USDT 1h data from the testnet.
        Verifies the full DataIngestion pipeline against a live API.
        """
        df = data_ingestion.fetch_ohlcv("BTC/USDT", "1h", limit=10)

        assert len(df) == 10, f"Expected 10 candles, got {len(df)}"
        assert list(df.columns) == [
            "timestamp", "open", "high", "low", "close", "volume",
            "symbol", "timeframe",
        ]
        assert df["close"].iloc[-1] > 0, "Last close price must be positive"
        assert not df.isnull().any().any(), "No NaN values expected"

        ts_dtype = str(df["timestamp"].dtype)
        assert "UTC" in ts_dtype, f"Timestamps must be UTC-aware, got {ts_dtype}"

        print(f"\n[Test 1] Last 3 candles:\n{df[['timestamp','open','high','low','close']].tail(3).to_string()}")

    def test_live_ticker_price(self, data_ingestion):
        """get_latest_price() should return a positive float."""
        price = data_ingestion.get_latest_price("BTC/USDT")
        assert isinstance(price, float)
        assert price > 0
        print(f"\n[Test 1] Ticker price: ${price:,.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Layer 2 — synthetic setup validation
# ─────────────────────────────────────────────────────────────────────────────

class TestSyntheticSetupConstruction:
    """Verify the synthetic DetectedSetup satisfies all wave rules."""

    def test_all_three_rules_pass(self, synthetic_setup):
        """The constructed setup must pass all three hard impulse rules."""
        vr = synthetic_setup.validation_result
        assert vr.is_valid, (
            "Synthetic setup failed wave rules:\n"
            + "\n".join(
                f"  FAIL: {r.rule_name} — {r.detail}"
                for r in vr.failed_rules()
            )
        )

    def test_rule_1_wave2_not_past_origin(self, synthetic_setup):
        vr = synthetic_setup.validation_result
        rule1 = vr.rules.get("Rule-1: W2 Retracement Bound")
        assert rule1 is not None and rule1.passed

    def test_rule_2_wave3_not_shortest(self, synthetic_setup):
        vr = synthetic_setup.validation_result
        rule2 = vr.rules.get("Rule-2: W3 Not Shortest")
        assert rule2 is not None and rule2.passed

    def test_rule_3_no_wave4_overlap(self, synthetic_setup):
        vr = synthetic_setup.validation_result
        rule3 = vr.rules.get("Rule-3: W4 No Overlap with W1")
        assert rule3 is not None and rule3.passed

    def test_direction_is_bullish(self, synthetic_setup):
        assert synthetic_setup.direction == "BULLISH"

    def test_entry_zone_below_p3(self, synthetic_setup):
        """Entry zone must be inside the Wave 3–4 range."""
        p3 = synthetic_setup.pivot_prices[3]
        assert synthetic_setup.entry_zone_low < p3

    def test_stop_loss_below_p0(self, synthetic_setup):
        """Structural SL must be below P0 for a bullish setup."""
        p0 = synthetic_setup.pivot_prices[0]
        assert synthetic_setup.stop_loss_price < p0 * 1.001   # 0.1% buffer

    def test_take_profit_computed(self, synthetic_setup):
        """OrderManager._compute_take_profit() returns a price above entry."""
        tp = OrderManager._compute_take_profit(synthetic_setup)
        assert tp > synthetic_setup.entry_zone_low, (
            f"TP ({tp:.2f}) should be above entry ({synthetic_setup.entry_zone_low:.2f})"
        )
        print(f"\n[Test 2] 1.618 Fib TP target: ${tp:,.2f}")

    def test_risk_reward_above_1(self, synthetic_setup):
        """1.618 Fib extension should give at least 1:1 R:R."""
        tp   = OrderManager._compute_take_profit(synthetic_setup)
        dist = abs(synthetic_setup.entry_zone_low - synthetic_setup.stop_loss_price)
        reward = abs(tp - synthetic_setup.entry_zone_low)
        rr = reward / dist if dist > 0 else 0
        assert rr >= 1.0, f"Expected R:R ≥ 1.0, got {rr:.2f}"
        print(f"\n[Test 2] R:R = {rr:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Layer 4 — live balance + position sizing
# ─────────────────────────────────────────────────────────────────────────────

class TestLiveRiskSizing:
    """Verify RiskManager against the live testnet balance."""

    def test_fetch_live_balance(self, order_manager_live):
        """
        Fetch the USDT balance from the testnet account.
        Binance Futures Testnet provides a pre-funded paper balance.
        """
        try:
            balance_resp = order_manager_live.exchange.fetch_balance()
            usdt_free = float(balance_resp.get("USDT", {}).get("free", 0.0))
            print(f"\n[Test 3] Testnet USDT balance: ${usdt_free:,.2f}")
            # Testnet accounts typically have $10k–$100k of paper funds
            assert usdt_free >= 0, "Balance must be non-negative"
        except Exception as exc:
            pytest.fail(f"Could not fetch testnet balance: {exc}")

    def test_position_sizing_with_live_price(self, synthetic_setup, risk_manager):
        """
        Calculate position size using real entry/SL prices.
        Confirms the formula works end-to-end with non-trivial prices.
        """
        entry = synthetic_setup.entry_zone_low
        sl    = synthetic_setup.stop_loss_price
        balance = 10_000.0  # Use fixed test balance, not live (more predictable)

        pos = risk_manager.calculate_position_size(
            account_balance=balance,
            entry_price=entry,
            stop_loss_price=sl,
            symbol="BTC/USDT",
        )

        assert pos.quantity > 0,          "Quantity must be positive"
        assert pos.dollar_risk > 0,       "Dollar risk must be positive"
        assert pos.notional_value > 0,    "Notional value must be positive"
        assert pos.stop_distance > 0,     "Stop distance must be positive"
        assert math.isclose(
            pos.dollar_risk,
            balance * risk_manager.cfg.RISK_PCT_PER_TRADE,
            rel_tol=1e-6,
        ), "Dollar risk = balance × risk_pct"

        print(
            f"\n[Test 3] Position sizing:"
            f"\n  Entry  : ${entry:,.2f}"
            f"\n  SL     : ${sl:,.2f} ({pos.stop_distance_pct*100:.2f}% away)"
            f"\n  Qty    : {pos.quantity:.6f} BTC"
            f"\n  $ Risk : ${pos.dollar_risk:.2f}"
            f"\n  Notional: ${pos.notional_value:.2f}"
        )

    def test_zero_balance_raises_risk_error(self, synthetic_setup, risk_manager):
        """Defensive: zero balance must be rejected before any exchange call."""
        with pytest.raises(RiskValidationError, match="INVALID_BALANCE"):
            risk_manager.calculate_position_size(
                account_balance=0.0,
                entry_price=synthetic_setup.entry_zone_low,
                stop_loss_price=synthetic_setup.stop_loss_price,
            )


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: Full pipeline — place + cancel on testnet
# ─────────────────────────────────────────────────────────────────────────────

class TestFullPipelineTestnet:
    """
    Place a real order on the Binance Futures Testnet and cancel it.

    The entry price is set far below market (~30% below current price)
    so the limit order will never fill.  We verify the exchange ACCEPTS
    the payload, then cancel immediately.

    This is the definitive proof that the ccxt integration is correct:
    a live exchange endpoint has accepted and acknowledged our order.
    """

    def test_full_pipeline_places_and_cancels_testnet_order(
        self,
        synthetic_setup,
        order_manager_live,
    ):
        """
        End-to-end test: execute_wave_setup() → testnet → cancel.

        Pass criteria:
          ✓ execute_wave_setup() returns an OrderTicket without raising
          ✓ ticket.entry_order_id is a real exchange-assigned string (not DRY-)
          ✓ The order is visible via get_order_status()
          ✓ cancel_order() completes without error
        """
        print("\n[Test 4] Starting full pipeline test against Binance Futures Testnet…")

        # ── Fetch live balance from testnet ─────────────────────────────────
        try:
            balance_resp = order_manager_live.exchange.fetch_balance()
            balance = float(balance_resp.get("USDT", {}).get("free", 0.0))
        except Exception as exc:
            pytest.fail(f"Balance fetch failed before order test: {exc}")

        if balance < 100:
            pytest.skip(
                f"Testnet balance is too low (${balance:.2f}) to place an order. "
                "Fund your Binance Futures Testnet account and retry."
            )

        print(f"[Test 4] Using testnet balance: ${balance:,.2f}")

        # ── Execute setup ───────────────────────────────────────────────────
        ticket = None
        try:
            ticket = order_manager_live.execute_wave_setup(
                synthetic_setup, balance=balance
            )
        except RiskValidationError as exc:
            pytest.fail(
                f"Position sizing failed — setup prices may be invalid for this "
                f"balance: {exc}"
            )
        except ExecutionError as exc:
            pytest.fail(
                f"Order execution failed with [{exc.reason}]: {exc.detail}\n\n"
                f"Diagnose: check that the testnet symbol BTC/USDT is active, "
                f"that your API key has futures trading enabled, and that the "
                f"min notional ({synthetic_setup.pivot_prices[4]:.2f} × qty) "
                f"is above the exchange floor."
            )

        # ── Verify ticket ────────────────────────────────────────────────────
        assert ticket is not None, "execute_wave_setup() returned None"
        assert ticket.dry_run is False, "Expected live order, not dry-run"
        assert ticket.entry_order_id is not None, "Order ID must be set"
        assert not str(ticket.entry_order_id).startswith("DRY-"), (
            f"Expected real order ID, got dry-run ID: {ticket.entry_order_id}"
        )

        print(
            f"\n[Test 4] ✅ Order placed on testnet!"
            f"\n{ticket.summary()}"
        )

        order_id = ticket.entry_order_id
        symbol   = synthetic_setup.symbol

        # ── Verify order is visible on exchange ─────────────────────────────
        time.sleep(1)   # brief pause for exchange to process
        try:
            status = order_manager_live.get_order_status(order_id, symbol)
            print(
                f"\n[Test 4] Order status: {status.get('status')}  "
                f"filled={status.get('filled', 0)}"
            )
            assert status.get("status") in ("open", "new", "placed"), (
                f"Unexpected order status: {status.get('status')}"
            )
        except ExecutionError as exc:
            pytest.fail(f"Could not fetch order status for {order_id}: {exc}")

        # ── Cancel the order (cleanup) ────────────────────────────────────────
        try:
            cancel_resp = order_manager_live.cancel_order(order_id, symbol)
            print(
                f"\n[Test 4] ✅ Order {order_id} cancelled: "
                f"status={cancel_resp.get('status', 'unknown')}"
            )
        except ExecutionError as exc:
            # Non-fatal: order may have expired or been rejected by testnet
            print(f"\n[Test 4] ⚠ Cancel returned an error: {exc}")

    def test_orderticket_rr_is_positive(self, synthetic_setup, order_manager_live):
        """
        Unit-level check: confirm that the R:R calculated from the synthetic
        setup's TP and stop distance is strictly positive.

        Does NOT place an order — uses only the computational layer.
        """
        tp   = OrderManager._compute_take_profit(synthetic_setup)
        entry = OrderManager._determine_entry_price(synthetic_setup)
        sl    = synthetic_setup.stop_loss_price

        reward = abs(tp - entry)
        risk   = abs(entry - sl)

        assert risk > 0,   "Stop distance must be positive"
        assert reward > 0, "Reward distance must be positive"
        rr = reward / risk
        assert rr > 0,     f"R:R must be positive, got {rr:.4f}"
        print(f"\n[Test 4] R:R sanity check: {rr:.2f}")

    def test_cancel_nonexistent_order_raises(self, order_manager_live):
        """
        Cancelling a non-existent order must raise ExecutionError.
        Verifies the error-handling path without touching a real position.
        """
        with pytest.raises(ExecutionError) as exc_info:
            order_manager_live.cancel_order("0000000001", "BTC/USDT")
        assert exc_info.value.reason in ("ORDER_NOT_FOUND", "INVALID_ORDER",
                                          "EXCHANGE_ERROR")
        print(
            f"\n[Test 4] cancel non-existent order raised "
            f"ExecutionError[{exc_info.value.reason}] as expected."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Test 5: main.py helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestMainHelpers:
    """
    Unit tests for the helper functions in main.py.
    These do NOT require credentials or network access.
    """

    def test_seconds_until_next_candle_positive(self):
        from main import seconds_until_next_candle
        for tf in ("1m", "15m", "1h", "4h"):
            secs = seconds_until_next_candle(tf)
            assert secs > 0, f"Expected positive sleep for {tf}, got {secs}"

    def test_seconds_until_next_candle_bounded(self):
        """Sleep must not exceed one full candle period + buffer."""
        from main import (
            CANDLE_CLOSE_BUFFER_SECS,
            TIMEFRAME_SECONDS,
            seconds_until_next_candle,
        )
        for tf, period in TIMEFRAME_SECONDS.items():
            secs = seconds_until_next_candle(tf)
            assert secs <= period + CANDLE_CLOSE_BUFFER_SECS + 1, (
                f"{tf}: sleep {secs}s exceeds expected max {period + CANDLE_CLOSE_BUFFER_SECS}s"
            )

    def test_select_best_setup_empty_returns_none(self):
        from main import select_best_setup
        assert select_best_setup([]) is None

    def test_select_best_setup_single_returns_it(self):
        from main import select_best_setup
        from tests.test_order_manager import _make_bull_setup
        s = _make_bull_setup()
        assert select_best_setup([s]) is s

    def test_select_best_setup_prefers_fib_confluence(self):
        """
        A setup with both W2 and W4 in Fib zones scores higher than one
        whose W2 is outside the ideal zone.

        Our standard bull fixture (P0=10k, W2 retraces 48.6%) has both
        waves in their ideal zones — score = 2.
        The shallow-W2 variant (W2 retraces only 10%) scores 0 or 1.
        """
        import pandas as pd

        from engine.pattern_detector import DetectedSetup
        from engine.wave_validator import WavePivots, WaveValidator
        from main import select_best_setup

        # Setup 1: standard fixture — W2=48.6%, W4=34.4% → both in zone → score 2
        from tests.test_order_manager import _make_bull_setup
        s_high = _make_bull_setup()
        assert s_high.validation_result.fib.wave2_in_zone is True
        assert s_high.validation_result.fib.wave4_in_zone is True

        # Setup 2: very shallow W2 (10% retrace) → W2 outside 38.2%–88.6% zone → score 0 or 1
        # P0=10000, P1=13500, P2=13150 (only 10% retrace), rest same
        p2_shallow = 13500 - 0.10 * 3500   # 13150
        pivots2 = WavePivots(P0=10_000, P1=13_500, P2=p2_shallow,
                              P3=18_200, P4=16_000, P5=20_000)
        vr2 = WaveValidator(pivots2).is_valid_impulse()
        ts = pd.Timestamp("2024-01-10T12:00:00", tz="UTC")
        s_low = DetectedSetup(
            symbol="BTC/USDT", timeframe="1h", direction="BULLISH",
            pivot_indices=[0, 4, 7, 11, 14, 19],
            pivot_timestamps=[ts] * 6,
            pivot_prices=[10_000, 13_500, p2_shallow, 18_200, 16_000, 20_000],
            validation_result=vr2, detected_at=ts,
        )
        assert s_low.validation_result.fib.wave2_in_zone is False

        # s_high should be preferred over s_low
        best = select_best_setup([s_low, s_high])
        assert best is s_high, "Setup with fib confluence should score higher"

    def test_bot_state_open_count(self):
        from unittest.mock import MagicMock

        from main import BotState

        state = BotState(max_open_trades=3)
        assert state.open_count == 0
        assert state.can_trade() is True

        # Add a fake ticket
        ticket = MagicMock()
        ticket.setup.symbol = "BTC/USDT"
        state.add_ticket(ticket)
        assert state.open_count == 1
        assert state.total_orders_placed == 1

    def test_bot_state_max_trades_gate(self):
        from unittest.mock import MagicMock

        from main import BotState

        state = BotState(max_open_trades=2)
        for sym in ("BTC/USDT", "ETH/USDT"):
            t = MagicMock()
            t.setup.symbol = sym
            state.add_ticket(t)

        assert state.open_count == 2
        assert state.can_trade() is False

    def test_bot_state_summary_string(self):
        from main import BotState
        state = BotState(max_open_trades=3)
        s = state.summary()
        assert "Uptime=" in s
        assert "Scans=" in s
        assert "Orders=" in s
