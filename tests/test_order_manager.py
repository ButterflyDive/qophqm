# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
tests/test_order_manager.py
----------------------------
Unit tests for execution/order_manager.py

All tests run against a fully mocked ccxt exchange — zero network calls.

Run:
    python -m pytest tests/test_order_manager.py -v
"""

from __future__ import annotations

import math
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from config.settings import Settings
from engine.pattern_detector import DetectedSetup
from engine.wave_validator import WavePivots, WaveValidator
from execution.order_manager import (
    TP_FIB_RATIO,
    ExecutionError,
    OrderManager,
    OrderManagerConfig,
    OrderRetryExhaustedError,
    OrderTicket,
)
from risk.risk_manager import RiskValidationError

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def settings() -> Settings:
    cfg = Settings()
    cfg.EXCHANGE_ID        = "binance"
    cfg.API_KEY            = "test-key"
    cfg.API_SECRET         = "test-secret"
    cfg.SANDBOX_MODE       = True
    cfg.RISK_PCT_PER_TRADE = 0.01
    cfg.DEFAULT_LEVERAGE   = 1
    return cfg


@pytest.fixture
def om_config_dry() -> OrderManagerConfig:
    """Dry-run config — no exchange calls."""
    return OrderManagerConfig(dry_run=True, max_retries=2, retry_delay_secs=0.0)


@pytest.fixture
def om_config_attached() -> OrderManagerConfig:
    return OrderManagerConfig(
        sltp_mode="attached", dry_run=False,
        max_retries=2, retry_delay_secs=0.0
    )


@pytest.fixture
def om_config_separate() -> OrderManagerConfig:
    return OrderManagerConfig(
        sltp_mode="separate", dry_run=False,
        max_retries=2, retry_delay_secs=0.0
    )


@pytest.fixture
def mock_exchange() -> MagicMock:
    """Pre-configured mock ccxt exchange."""
    ex = MagicMock()
    ex.has              = {"fetchOHLCV": True, "createOrder": True}
    ex.markets          = {"BTC/USDT": _btc_market()}
    ex.timeframes       = {"1h": "1h", "15m": "15m"}
    ex.set_sandbox_mode = MagicMock()
    ex.load_markets     = MagicMock(return_value={})
    ex.market           = MagicMock(return_value=_btc_market())

    # Default order response for create_order
    ex.create_order = MagicMock(side_effect=_make_order_response)
    ex.cancel_order = MagicMock(return_value={"id": "12345", "status": "canceled"})
    ex.fetch_order  = MagicMock(return_value={"id": "12345", "status": "open",
                                               "filled": 0.0, "remaining": 0.1})
    ex.price_to_precision = MagicMock(side_effect=lambda sym, price: str(round(price, 2)))
    return ex


def _btc_market() -> Dict[str, Any]:
    return {
        "symbol": "BTC/USDT",
        "limits": {
            "amount": {"min": 0.001, "max": 9000.0},
            "price":  {"min": 0.01,  "max": 1_000_000.0},
            "cost":   {"min": 10.0,  "max": None},
        },
        "precision": {"amount": 3, "price": 2},
    }


_order_id_counter = 0

def _make_order_response(symbol, order_type, side, amount, price=None, params=None):
    """Factory that returns a unique synthetic ccxt order dict per call."""
    global _order_id_counter
    _order_id_counter += 1
    return {
        "id":           str(_order_id_counter),
        "clientOrderId": f"ew-{_order_id_counter}",
        "symbol":       symbol,
        "type":         order_type,
        "side":         side,
        "price":        price or 0.0,
        "amount":       amount,
        "filled":       0.0,
        "remaining":    amount,
        "status":       "open",
        "timestamp":    1_700_000_000_000,
        "datetime":     "2024-01-01T00:00:00.000Z",
        "info":         {},
    }


# ── DetectedSetup fixture ─────────────────────────────────────────────────────

def _make_bull_setup() -> DetectedSetup:
    """
    Valid bullish impulse setup.
    P0=10_000  P1=13_500  P2=11_800  P3=18_200  P4=16_000  P5=20_000
    """
    import pandas as pd
    pivots = WavePivots(
        P0=10_000, P1=13_500, P2=11_800,
        P3=18_200, P4=16_000, P5=20_000,
    )
    vr = WaveValidator(pivots).is_valid_impulse()
    ts = pd.Timestamp("2024-01-10T12:00:00", tz="UTC")
    return DetectedSetup(
        symbol="BTC/USDT",
        timeframe="1h",
        direction="BULLISH",
        pivot_indices=[0, 4, 7, 11, 14, 19],
        pivot_timestamps=[ts] * 6,
        pivot_prices=[10_000, 13_500, 11_800, 18_200, 16_000, 20_000],
        validation_result=vr,
        detected_at=ts,
    )


def _make_bear_setup() -> DetectedSetup:
    """Valid bearish impulse setup."""
    import pandas as pd
    pivots = WavePivots(
        P0=20_000, P1=16_500, P2=18_200,
        P3=11_800, P4=14_000, P5=10_000,
    )
    vr = WaveValidator(pivots).is_valid_impulse()
    ts = pd.Timestamp("2024-01-10T12:00:00", tz="UTC")
    return DetectedSetup(
        symbol="BTC/USDT",
        timeframe="1h",
        direction="BEARISH",
        pivot_indices=[0, 4, 7, 11, 14, 19],
        pivot_timestamps=[ts] * 6,
        pivot_prices=[20_000, 16_500, 18_200, 11_800, 14_000, 10_000],
        validation_result=vr,
        detected_at=ts,
    )


@pytest.fixture
def bull_setup() -> DetectedSetup:
    return _make_bull_setup()


@pytest.fixture
def bear_setup() -> DetectedSetup:
    return _make_bear_setup()


# ── OrderManager factory that patches ccxt ────────────────────────────────────

def _make_om(settings, om_config, mock_exchange) -> OrderManager:
    """Build an OrderManager with a pre-injected mock exchange."""
    with patch(
        "execution.order_manager.OrderManager._build_exchange",
        return_value=mock_exchange
    ):
        om = OrderManager(settings, om_config)
    om.exchange = mock_exchange
    return om


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: OrderManagerConfig
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderManagerConfig:

    def test_default_construction(self):
        cfg = OrderManagerConfig()
        assert cfg.sltp_mode == "attached"
        assert cfg.max_retries == 3
        assert cfg.dry_run is False
        assert math.isclose(cfg.price_buffer_pct, 0.0)

    def test_invalid_sltp_mode_raises(self):
        with pytest.raises(ValueError, match="sltp_mode"):
            OrderManagerConfig(sltp_mode="onetrigger")  # type: ignore[arg-type]

    def test_negative_retries_raises(self):
        with pytest.raises(ValueError, match="max_retries"):
            OrderManagerConfig(max_retries=-1)

    def test_negative_delay_raises(self):
        with pytest.raises(ValueError, match="retry_delay_secs"):
            OrderManagerConfig(retry_delay_secs=-0.1)

    def test_buffer_too_large_raises(self):
        with pytest.raises(ValueError, match="price_buffer_pct"):
            OrderManagerConfig(price_buffer_pct=0.10)

    def test_dry_run_flag(self):
        cfg = OrderManagerConfig(dry_run=True)
        assert cfg.dry_run is True

    def test_separate_mode(self):
        cfg = OrderManagerConfig(sltp_mode="separate")
        assert cfg.sltp_mode == "separate"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: OrderManager initialisation
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderManagerInit:

    def test_builds_without_error(self, settings, om_config_dry, mock_exchange):
        om = _make_om(settings, om_config_dry, mock_exchange)
        assert isinstance(om, OrderManager)

    def test_risk_manager_created(self, settings, om_config_dry, mock_exchange):
        om = _make_om(settings, om_config_dry, mock_exchange)
        from risk.risk_manager import RiskManager
        assert isinstance(om.risk, RiskManager)

    def test_invalid_exchange_id_raises(self, settings, mock_exchange):
        settings.EXCHANGE_ID = "notarealexchange99"
        with pytest.raises(ExecutionError, match="INVALID_EXCHANGE"):
            OrderManager(settings)

    def test_dry_run_logged(self, settings, mock_exchange, caplog):
        import logging
        cfg = OrderManagerConfig(dry_run=True)
        with caplog.at_level(logging.INFO):
            _make_om(settings, cfg, mock_exchange)
        assert "DRY-RUN" in caplog.text


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: Take-profit computation
# ═════════════════════════════════════════════════════════════════════════════

class TestTakeProfitComputation:
    """
    TP = P2 + 1.618 × |P1 - P0|    (bullish)
    For bull_setup: P0=10_000  P1=13_500  P2=11_800
      W1_len = |13_500 - 10_000| = 3_500
      TP     = 11_800 + 1.618 × 3_500 = 11_800 + 5_663 = 17_463
    """

    EXPECTED_TP_BULL = 11_800 + 1.618 * 3_500   # 17_463.0

    def test_bullish_tp_formula(self, bull_setup):
        tp = OrderManager._compute_take_profit(bull_setup)
        assert math.isclose(tp, self.EXPECTED_TP_BULL, rel_tol=1e-6)

    def test_bearish_tp_formula(self, bear_setup):
        """
        BEARISH: P0=20_000  P1=16_500  P2=18_200
          W1_len = |16_500 - 20_000| = 3_500
          TP     = 18_200 - 1.618 × 3_500 = 18_200 - 5_663 = 12_537
        """
        tp = OrderManager._compute_take_profit(bear_setup)
        expected = 18_200 - 1.618 * 3_500
        assert math.isclose(tp, expected, rel_tol=1e-6)

    def test_tp_is_above_entry_for_bull(self, bull_setup):
        tp = OrderManager._compute_take_profit(bull_setup)
        assert tp > bull_setup.entry_zone_low

    def test_tp_is_below_entry_for_bear(self, bear_setup):
        tp = OrderManager._compute_take_profit(bear_setup)
        assert tp < bear_setup.entry_zone_high

    def test_tp_uses_1618_ratio(self, bull_setup):
        """Verify the 1.618 ratio is applied, not 2.618 or 1.272."""
        tp = OrderManager._compute_take_profit(bull_setup)
        w1_len = abs(bull_setup.pivot_prices[1] - bull_setup.pivot_prices[0])
        p2     = bull_setup.pivot_prices[2]
        assert math.isclose(tp, p2 + TP_FIB_RATIO * w1_len, rel_tol=1e-6)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: Entry price selection
# ═════════════════════════════════════════════════════════════════════════════

class TestEntryPriceSelection:

    def test_bullish_uses_entry_zone_low(self, bull_setup):
        entry = OrderManager._determine_entry_price(bull_setup)
        assert math.isclose(entry, bull_setup.entry_zone_low, rel_tol=1e-9)

    def test_bearish_uses_entry_zone_high(self, bear_setup):
        entry = OrderManager._determine_entry_price(bear_setup)
        assert math.isclose(entry, bear_setup.entry_zone_high, rel_tol=1e-9)

    def test_bull_entry_is_in_w3_w4_range(self, bull_setup):
        """
        Entry is in the W4 Fibonacci zone, which extends from the 23.6%
        to 38.2% retrace of W3 *measured from P3*, so it can be below P4.
        We verify it is between P2 and P3 (the full Wave 3 range).
        """
        entry = OrderManager._determine_entry_price(bull_setup)
        p2 = bull_setup.pivot_prices[2]
        p3 = bull_setup.pivot_prices[3]
        assert p2 <= entry <= p3

    def test_bear_entry_is_in_w3_w4_range(self, bear_setup):
        entry = OrderManager._determine_entry_price(bear_setup)
        p3 = bear_setup.pivot_prices[3]
        p4 = bear_setup.pivot_prices[4]
        # For bear: P3 < P4 (prices are lower for bearish)
        assert min(p3, p4) <= entry <= max(p3, p4)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: execute_wave_setup() — dry-run mode
# ═════════════════════════════════════════════════════════════════════════════

class TestExecuteWaveSetupDryRun:

    @pytest.fixture
    def om(self, settings, om_config_dry, mock_exchange):
        return _make_om(settings, om_config_dry, mock_exchange)

    def test_returns_order_ticket(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert isinstance(ticket, OrderTicket)

    def test_dry_run_flag_set(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.dry_run is True

    def test_entry_order_has_dry_id(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.entry_order_id.startswith("DRY-")

    def test_no_real_exchange_calls(self, om, bull_setup, mock_exchange):
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        mock_exchange.create_order.assert_not_called()

    def test_bull_setup_produces_buy_order(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.entry_order["side"] == "buy"

    def test_bear_setup_produces_sell_order(self, om, bear_setup):
        ticket = om.execute_wave_setup(bear_setup, balance=50_000.0)
        assert ticket.entry_order["side"] == "sell"

    def test_symbol_propagated(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.setup.symbol == "BTC/USDT"

    def test_take_profit_price_attached(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        expected_tp = OrderManager._compute_take_profit(bull_setup)
        assert math.isclose(ticket.take_profit_price, expected_tp, rel_tol=1e-4)

    def test_stop_loss_price_is_structural_sl(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert math.isclose(
            ticket.position_size.stop_loss_price,
            bull_setup.stop_loss_price,
            rel_tol=1e-6,
        )

    def test_placed_at_is_set(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.placed_at is not None
        assert "T" in ticket.placed_at   # ISO-8601 format

    def test_ticket_summary_is_string(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert isinstance(ticket.summary(), str)

    def test_ticket_summary_contains_dry_run(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert "DRY-RUN" in ticket.summary()

    def test_ticket_summary_contains_symbol(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert "BTC/USDT" in ticket.summary()

    def test_ticket_summary_contains_rr(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert "R:R=" in ticket.summary()

    def test_risk_reward_positive(self, om, bull_setup):
        """TP above entry for bull → positive R:R."""
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.risk_reward() > 0

    def test_position_size_quantity_positive(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.position_size.quantity > 0

    def test_insufficient_balance_raises_risk_error(self, om, bull_setup):
        """
        Tiny balance → qty (after 8dp truncation) below DEFAULT_MIN_QTY.
        balance=0.001: dollar_risk=$0.00001, stop_dist≈5765 → qty≈1.73e-9 < 1e-8.
        """
        with pytest.raises(RiskValidationError):
            om.execute_wave_setup(bull_setup, balance=0.001)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6: execute_wave_setup() — attached SL/TP mode (live mock)
# ═════════════════════════════════════════════════════════════════════════════

class TestExecuteAttachedMode:

    @pytest.fixture
    def om(self, settings, om_config_attached, mock_exchange):
        return _make_om(settings, om_config_attached, mock_exchange)

    def test_create_order_called_once(self, om, bull_setup, mock_exchange):
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert mock_exchange.create_order.call_count == 1

    def test_create_order_called_with_params(self, om, bull_setup, mock_exchange):
        """Params dict must contain stopLoss and takeProfit keys."""
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        call_kwargs = mock_exchange.create_order.call_args
        # params is the last positional arg: (symbol, type, side, amount, price, params)
        params = call_kwargs[0][5] if len(call_kwargs[0]) > 5 else {}
        assert "stopLoss"   in params
        assert "takeProfit" in params

    def test_sl_and_tp_orders_are_none_in_attached(self, om, bull_setup):
        """In attached mode, sl_order and tp_order are not separate objects."""
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.sl_order is None
        assert ticket.tp_order is None

    def test_entry_order_id_is_exchange_assigned(self, om, bull_setup, mock_exchange):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        # The mock returns string IDs; should not start with "DRY-"
        assert ticket.entry_order_id is not None
        assert not str(ticket.entry_order_id).startswith("DRY-")

    def test_order_type_is_limit(self, om, bull_setup, mock_exchange):
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        call_args = mock_exchange.create_order.call_args[0]
        assert call_args[1] == "limit"

    def test_order_side_buy_for_bull(self, om, bull_setup, mock_exchange):
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        call_args = mock_exchange.create_order.call_args[0]
        assert call_args[2] == "buy"

    def test_order_side_sell_for_bear(self, om, bear_setup, mock_exchange):
        om.execute_wave_setup(bear_setup, balance=50_000.0)
        call_args = mock_exchange.create_order.call_args[0]
        assert call_args[2] == "sell"

    def test_returns_order_ticket(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert isinstance(ticket, OrderTicket)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7: execute_wave_setup() — separate SL/TP mode (live mock)
# ═════════════════════════════════════════════════════════════════════════════

class TestExecuteSeparateMode:

    @pytest.fixture
    def om(self, settings, om_config_separate, mock_exchange):
        return _make_om(settings, om_config_separate, mock_exchange)

    def test_three_orders_placed(self, om, bull_setup, mock_exchange):
        """Entry + SL + TP = 3 create_order calls."""
        om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert mock_exchange.create_order.call_count == 3

    def test_entry_sl_tp_orders_all_set(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.entry_order is not None
        assert ticket.sl_order   is not None
        assert ticket.tp_order   is not None

    def test_sl_order_id_different_from_entry(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.entry_order_id != ticket.sl_order_id

    def test_tp_order_id_different_from_entry(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket.entry_order_id != ticket.tp_order_id

    def test_sl_fail_cancels_entry(self, om, bull_setup, mock_exchange):
        """If SL placement fails, entry must be cancelled automatically."""
        import ccxt
        call_count = [0]

        def selective_fail(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 2:
                raise ccxt.ExchangeError("SL rejected")
            return _make_order_response(*args)

        mock_exchange.create_order.side_effect = selective_fail

        with pytest.raises(ExecutionError):
            om.execute_wave_setup(bull_setup, balance=50_000.0)

        # cancel_order must have been called on the entry
        mock_exchange.cancel_order.assert_called_once()

    def test_returns_order_ticket(self, om, bull_setup):
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert isinstance(ticket, OrderTicket)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8: Error handling and retry logic
# ═════════════════════════════════════════════════════════════════════════════

class TestErrorHandlingAndRetry:

    @pytest.fixture
    def om(self, settings, om_config_attached, mock_exchange):
        return _make_om(settings, om_config_attached, mock_exchange)

    def test_network_error_retries(self, om, bull_setup, mock_exchange):
        """NetworkError on first call → retry → success on second."""
        import ccxt
        attempts = [0]

        def fail_once(*args, **kwargs):
            attempts[0] += 1
            if attempts[0] == 1:
                raise ccxt.NetworkError("timeout")
            return _make_order_response(*args)

        mock_exchange.create_order.side_effect = fail_once
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket is not None
        assert mock_exchange.create_order.call_count == 2

    def test_rate_limit_retries(self, om, bull_setup, mock_exchange):
        """RateLimitExceeded on first call → retry → success."""
        import ccxt
        calls = [0]

        def fail_once(*args, **kwargs):
            calls[0] += 1
            if calls[0] == 1:
                raise ccxt.RateLimitExceeded("429")
            return _make_order_response(*args)

        mock_exchange.create_order.side_effect = fail_once
        ticket = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert ticket is not None

    def test_all_retries_exhausted_raises(self, om, bull_setup, mock_exchange):
        """NetworkError on every attempt → OrderRetryExhaustedError."""
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.NetworkError("persistent")
        with pytest.raises(OrderRetryExhaustedError, match="RETRY_EXHAUSTED"):
            om.execute_wave_setup(bull_setup, balance=50_000.0)

    def test_insufficient_funds_raises_immediately(self, om, bull_setup, mock_exchange):
        """InsufficientFunds must not be retried."""
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.InsufficientFunds("no funds")
        with pytest.raises(ExecutionError, match="INSUFFICIENT_FUNDS"):
            om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert mock_exchange.create_order.call_count == 1   # no retry

    def test_invalid_order_raises_immediately(self, om, bull_setup, mock_exchange):
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.InvalidOrder("bad qty")
        with pytest.raises(ExecutionError, match="INVALID_ORDER"):
            om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert mock_exchange.create_order.call_count == 1

    def test_auth_error_raises_immediately(self, om, bull_setup, mock_exchange):
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.AuthenticationError("bad key")
        with pytest.raises(ExecutionError, match="AUTH_FAILED"):
            om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert mock_exchange.create_order.call_count == 1

    def test_exchange_error_raises_immediately(self, om, bull_setup, mock_exchange):
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.ExchangeError("unknown")
        with pytest.raises(ExecutionError, match="EXCHANGE_ERROR"):
            om.execute_wave_setup(bull_setup, balance=50_000.0)

    def test_execution_error_has_reason(self, om, bull_setup, mock_exchange):
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.InsufficientFunds("broke")
        with pytest.raises(ExecutionError) as exc_info:
            om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert exc_info.value.reason == "INSUFFICIENT_FUNDS"

    def test_execution_error_has_detail(self, om, bull_setup, mock_exchange):
        import ccxt
        mock_exchange.create_order.side_effect = ccxt.InsufficientFunds("broke")
        with pytest.raises(ExecutionError) as exc_info:
            om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert len(exc_info.value.detail) > 0

    def test_risk_validation_prevents_exchange_call(self, om, bull_setup, mock_exchange):
        """RiskValidationError must prevent any exchange call."""
        with pytest.raises(RiskValidationError):
            om.execute_wave_setup(bull_setup, balance=0.001)   # too small
        mock_exchange.create_order.assert_not_called()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9: cancel_order()
# ═════════════════════════════════════════════════════════════════════════════

class TestCancelOrder:

    @pytest.fixture
    def om(self, settings, om_config_attached, mock_exchange):
        return _make_om(settings, om_config_attached, mock_exchange)

    def test_cancel_returns_dict(self, om, mock_exchange):
        result = om.cancel_order("12345", "BTC/USDT")
        assert isinstance(result, dict)

    def test_cancel_calls_exchange(self, om, mock_exchange):
        om.cancel_order("12345", "BTC/USDT")
        mock_exchange.cancel_order.assert_called_once_with("12345", "BTC/USDT")

    def test_cancel_dry_run_skips_exchange(self, settings, mock_exchange):
        cfg = OrderManagerConfig(dry_run=True)
        om  = _make_om(settings, cfg, mock_exchange)
        result = om.cancel_order("12345", "BTC/USDT")
        mock_exchange.cancel_order.assert_not_called()
        assert result["status"] == "canceled"

    def test_order_not_found_raises(self, om, mock_exchange):
        """cancel_order has a dedicated except ccxt.OrderNotFound handler."""
        import ccxt
        mock_exchange.cancel_order.side_effect = ccxt.OrderNotFound("gone")
        with pytest.raises(ExecutionError, match="ORDER_NOT_FOUND"):
            om.cancel_order("99999", "BTC/USDT")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10: get_order_status()
# ═════════════════════════════════════════════════════════════════════════════

class TestGetOrderStatus:

    @pytest.fixture
    def om(self, settings, om_config_attached, mock_exchange):
        return _make_om(settings, om_config_attached, mock_exchange)

    def test_returns_dict(self, om):
        status = om.get_order_status("12345", "BTC/USDT")
        assert isinstance(status, dict)

    def test_returns_order_id(self, om):
        status = om.get_order_status("12345", "BTC/USDT")
        assert status.get("id") == "12345"

    def test_dry_run_returns_synthetic(self, settings, mock_exchange):
        cfg = OrderManagerConfig(dry_run=True)
        om  = _make_om(settings, cfg, mock_exchange)
        status = om.get_order_status("12345", "BTC/USDT")
        assert status.get("dry_run") is True

    def test_order_not_found_raises(self, om, mock_exchange):
        """
        OrderNotFound is caught by the dedicated handler in _call_with_retry
        (before InvalidOrder) and re-raised as ORDER_NOT_FOUND.
        """
        import ccxt
        mock_exchange.fetch_order.side_effect = ccxt.OrderNotFound("gone")
        with pytest.raises(ExecutionError, match="ORDER_NOT_FOUND"):
            om.get_order_status("99999", "BTC/USDT")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11: OrderTicket dataclass
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderTicket:

    @pytest.fixture
    def ticket(self, settings, om_config_dry, mock_exchange, bull_setup):
        om = _make_om(settings, om_config_dry, mock_exchange)
        return om.execute_wave_setup(bull_setup, balance=50_000.0)

    def test_entry_order_id_property(self, ticket):
        assert ticket.entry_order_id is not None

    def test_sl_order_id_is_none_in_dry_attached(self, ticket):
        """Dry-run attached mode: no separate SL/TP orders."""
        assert ticket.sl_order_id is None

    def test_tp_order_id_is_none_in_dry_attached(self, ticket):
        assert ticket.tp_order_id is None

    def test_risk_reward_method(self, ticket):
        rr = ticket.risk_reward()
        assert isinstance(rr, float)

    def test_risk_reward_positive_for_bull(self, ticket):
        assert ticket.risk_reward() > 0

    def test_summary_contains_bullish(self, ticket):
        assert "BULLISH" in ticket.summary()

    def test_summary_contains_stop_loss(self, ticket):
        assert "Stop Loss" in ticket.summary()

    def test_summary_contains_take_profit(self, ticket):
        assert "Take Prof" in ticket.summary()

    def test_summary_contains_risk_pct(self, ticket):
        assert "1.00%" in ticket.summary()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 12: Synthetic order helper
# ═════════════════════════════════════════════════════════════════════════════

class TestSyntheticOrder:

    def test_dry_prefix(self):
        order = OrderManager._synthetic_order("BTC/USDT", "limit", "buy", 0.1, 95_000)
        assert order["id"].startswith("DRY-")

    def test_unique_ids(self):
        o1 = OrderManager._synthetic_order("BTC/USDT", "limit", "buy", 0.1, 95_000)
        o2 = OrderManager._synthetic_order("BTC/USDT", "limit", "buy", 0.1, 95_000)
        assert o1["id"] != o2["id"]

    def test_correct_fields(self):
        order = OrderManager._synthetic_order(
            "ETH/USDT", "stop", "sell", 1.5, 2_000.0, "open"
        )
        assert order["symbol"]  == "ETH/USDT"
        assert order["type"]    == "stop"
        assert order["side"]    == "sell"
        assert math.isclose(order["amount"], 1.5)
        assert math.isclose(order["price"],  2_000.0)
        assert order["status"]  == "open"
        assert order["filled"]  == 0.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 13: Price rounding
# ═════════════════════════════════════════════════════════════════════════════

class TestPriceRounding:

    @pytest.fixture
    def om(self, settings, om_config_dry, mock_exchange):
        return _make_om(settings, om_config_dry, mock_exchange)

    def test_round_price_no_market_info(self, om):
        result = om._round_price(12345.6789, None)
        assert math.isclose(result, 12345.68, abs_tol=0.01)

    def test_round_price_with_market_info(self, om, mock_exchange):
        market = {"symbol": "BTC/USDT", "precision": {"price": 2}}
        result = om._round_price(95_123.456, market)
        # Uses price_to_precision mock which returns str(round(price, 2))
        assert math.isclose(result, 95_123.46, abs_tol=0.01)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 14: Edge cases
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_bear_setup_ticket_direction_bearish(
        self, settings, om_config_dry, mock_exchange, bear_setup
    ):
        om = _make_om(settings, om_config_dry, mock_exchange)
        ticket = om.execute_wave_setup(bear_setup, balance=50_000.0)
        assert ticket.setup.direction == "BEARISH"

    def test_multiple_setups_sequential(
        self, settings, om_config_dry, mock_exchange, bull_setup, bear_setup
    ):
        """Executing two setups in sequence should produce unique order IDs."""
        om = _make_om(settings, om_config_dry, mock_exchange)
        t1 = om.execute_wave_setup(bull_setup, balance=50_000.0)
        t2 = om.execute_wave_setup(bull_setup, balance=50_000.0)
        assert t1.entry_order_id != t2.entry_order_id

    def test_zero_balance_raises_before_exchange(
        self, settings, om_config_attached, mock_exchange, bull_setup
    ):
        om = _make_om(settings, om_config_attached, mock_exchange)
        with pytest.raises(RiskValidationError):
            om.execute_wave_setup(bull_setup, balance=0.0)
        mock_exchange.create_order.assert_not_called()
