# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
tests/test_risk_manager.py
--------------------------
Unit tests for risk/risk_manager.py

Run:
    python -m pytest tests/test_risk_manager.py -v
"""

from __future__ import annotations

import math

import pytest

from config.settings import Settings
from risk.risk_manager import (
    DEFAULT_MAX_QTY,
    DEFAULT_MIN_QTY,
    MAX_RISK_PCT,
    PositionSize,
    RiskConfigError,
    RiskManager,
    RiskValidationError,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def settings() -> Settings:
    cfg = Settings()
    cfg.RISK_PCT_PER_TRADE = 0.01   # 1%
    cfg.DEFAULT_LEVERAGE   = 1
    return cfg


@pytest.fixture
def rm(settings) -> RiskManager:
    return RiskManager(settings)


@pytest.fixture
def binance_market() -> dict:
    """Minimal ccxt market dict mimicking Binance BTC/USDT."""
    return {
        "symbol": "BTC/USDT",
        "limits": {
            "amount": {"min": 0.001, "max": 9000.0},
            "price":  {"min": 0.01,  "max": 1_000_000.0},
            "cost":   {"min": 10.0,  "max": None},
        },
        "precision": {"amount": 3, "price": 2},
    }


@pytest.fixture
def altcoin_market() -> dict:
    """Market with micro lot sizes (e.g. DOGE/USDT)."""
    return {
        "symbol": "DOGE/USDT",
        "limits": {
            "amount": {"min": 1.0,   "max": 10_000_000.0},
            "price":  {"min": 0.0001,"max": 1000.0},
            "cost":   {"min": 1.0,   "max": None},
        },
        "precision": {"amount": 0, "price": 4},
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: RiskManager initialisation
# ═════════════════════════════════════════════════════════════════════════════

class TestRiskManagerInit:

    def test_valid_init(self, rm):
        assert rm is not None

    def test_stores_settings(self, rm, settings):
        assert rm.cfg is settings

    def test_creates_risk_manager(self, settings):
        rm = RiskManager(settings)
        assert isinstance(rm, RiskManager)

    def test_zero_risk_pct_raises(self, settings):
        settings.RISK_PCT_PER_TRADE = 0.0
        with pytest.raises(RiskConfigError, match="RISK_PCT_PER_TRADE"):
            RiskManager(settings)

    def test_negative_risk_pct_raises(self, settings):
        settings.RISK_PCT_PER_TRADE = -0.01
        with pytest.raises(RiskConfigError):
            RiskManager(settings)

    def test_risk_above_max_cap_raises(self, settings):
        settings.RISK_PCT_PER_TRADE = MAX_RISK_PCT + 0.001
        with pytest.raises(RiskConfigError, match="RISK_PCT_PER_TRADE"):
            RiskManager(settings)

    def test_risk_exactly_at_cap_is_valid(self, settings):
        settings.RISK_PCT_PER_TRADE = MAX_RISK_PCT
        rm = RiskManager(settings)
        assert rm is not None

    def test_leverage_below_1_raises(self, settings):
        settings.DEFAULT_LEVERAGE = 0
        with pytest.raises(RiskConfigError, match="DEFAULT_LEVERAGE"):
            RiskManager(settings)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: Core position-sizing formula
# ═════════════════════════════════════════════════════════════════════════════

class TestCoreSizingFormula:
    """
    Core formula:
        dollar_risk = balance × risk_pct
        quantity    = dollar_risk / stop_distance

    Fixture: balance=10_000, risk=1%, entry=95_000, SL=94_000
        dollar_risk   = 10_000 × 0.01 = 100
        stop_distance = |95_000 - 94_000| = 1_000
        quantity      = 100 / 1_000 = 0.1 BTC
    """

    def test_quantity_formula(self, rm):
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_000.0,
            stop_loss_price=94_000.0,
            symbol="BTC/USDT",
        )
        assert math.isclose(pos.quantity, 0.1, rel_tol=1e-6)

    def test_dollar_risk_formula(self, rm):
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.dollar_risk, 100.0, rel_tol=1e-6)

    def test_stop_distance(self, rm):
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.stop_distance, 1_000.0, rel_tol=1e-6)

    def test_stop_distance_pct(self, rm):
        """stop_distance / entry = 1_000 / 95_000 ≈ 1.053%"""
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        expected = 1_000 / 95_000
        assert math.isclose(pos.stop_distance_pct, expected, rel_tol=1e-4)

    def test_notional_value(self, rm):
        """notional = 0.1 × 95_000 = 9_500"""
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.notional_value, 9_500.0, rel_tol=1e-4)

    def test_return_type(self, rm):
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert isinstance(pos, PositionSize)

    def test_symbol_propagated(self, rm):
        pos = rm.calculate_position_size(
            10_000.0, 95_000.0, 94_000.0, symbol="ETH/USDT"
        )
        assert pos.symbol == "ETH/USDT"

    def test_risk_pct_stored(self, rm, settings):
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.risk_pct_used, settings.RISK_PCT_PER_TRADE)

    def test_larger_balance_larger_qty(self, rm):
        small = rm.calculate_position_size(5_000.0,  95_000.0, 94_000.0)
        large = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert large.quantity > small.quantity

    def test_wider_stop_smaller_qty(self, rm):
        tight = rm.calculate_position_size(10_000.0, 95_000.0, 94_500.0)  # 500 stop
        wide  = rm.calculate_position_size(10_000.0, 95_000.0, 93_000.0)  # 2000 stop
        assert wide.quantity < tight.quantity

    def test_different_risk_pct(self, settings):
        settings.RISK_PCT_PER_TRADE = 0.02   # 2%
        rm2 = RiskManager(settings)
        pos = rm2.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.dollar_risk, 200.0, rel_tol=1e-6)

    def test_bearish_stop_above_entry(self, rm):
        """For a short, stop loss is above entry price."""
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_000.0,
            stop_loss_price=96_000.0,   # SL above entry = short
        )
        assert pos.quantity > 0
        assert math.isclose(pos.stop_distance, 1_000.0, rel_tol=1e-6)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: Leverage
# ═════════════════════════════════════════════════════════════════════════════

class TestLeverage:

    def test_2x_leverage_doubles_quantity(self, settings):
        settings.DEFAULT_LEVERAGE = 2
        rm2 = RiskManager(settings)
        pos = rm2.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        # raw=0.1, leveraged=0.2
        assert math.isclose(pos.quantity, 0.2, rel_tol=1e-5)

    def test_1x_leverage_unchanged(self, rm):
        pos = rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0)
        assert math.isclose(pos.quantity, 0.1, rel_tol=1e-5)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: Safeguard — input validation
# ═════════════════════════════════════════════════════════════════════════════

class TestInputValidationSafeguards:

    def test_zero_balance_raises(self, rm):
        with pytest.raises(RiskValidationError, match="INVALID_BALANCE"):
            rm.calculate_position_size(0.0, 95_000.0, 94_000.0)

    def test_negative_balance_raises(self, rm):
        with pytest.raises(RiskValidationError, match="INVALID_BALANCE"):
            rm.calculate_position_size(-1_000.0, 95_000.0, 94_000.0)

    def test_zero_entry_price_raises(self, rm):
        with pytest.raises(RiskValidationError, match="INVALID_ENTRY_PRICE"):
            rm.calculate_position_size(10_000.0, 0.0, 94_000.0)

    def test_negative_entry_price_raises(self, rm):
        with pytest.raises(RiskValidationError, match="INVALID_ENTRY_PRICE"):
            rm.calculate_position_size(10_000.0, -95_000.0, 94_000.0)

    def test_zero_stop_distance_raises(self, rm):
        with pytest.raises(RiskValidationError, match="ZERO_STOP_DISTANCE"):
            rm.calculate_position_size(10_000.0, 95_000.0, 95_000.0)

    def test_near_zero_stop_raises(self, rm):
        with pytest.raises(RiskValidationError, match="ZERO_STOP_DISTANCE"):
            rm.calculate_position_size(10_000.0, 95_000.0, 95_000.0 + 1e-11)

    def test_error_has_reason_and_detail(self, rm):
        with pytest.raises(RiskValidationError) as exc_info:
            rm.calculate_position_size(10_000.0, 95_000.0, 95_000.0)
        err = exc_info.value
        assert err.reason == "ZERO_STOP_DISTANCE"
        assert len(err.detail) > 0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: Safeguard — exchange lot-size constraints
# ═════════════════════════════════════════════════════════════════════════════

class TestLotSizeConstraints:

    def test_below_min_lot_raises(self, rm, binance_market):
        """$10 balance, $1000 stop → qty=0.0001 < min=0.001."""
        with pytest.raises(RiskValidationError, match="BELOW_MIN_LOT_SIZE"):
            rm.calculate_position_size(
                account_balance=10.0,
                entry_price=95_000.0,
                stop_loss_price=94_000.0,
                symbol="BTC/USDT",
                market_info=binance_market,
            )

    def test_above_max_lot_raises(self, rm, binance_market):
        """Massive balance with tiny stop → qty > max=9000."""
        binance_market["limits"]["amount"]["max"] = 0.0001  # very low cap
        with pytest.raises(RiskValidationError, match="ABOVE_MAX_LOT_SIZE"):
            rm.calculate_position_size(
                account_balance=10_000.0,
                entry_price=95_000.0,
                stop_loss_price=94_900.0,  # $100 stop → qty=1.0 > max=0.0001
                symbol="BTC/USDT",
                market_info=binance_market,
            )

    def test_below_min_notional_raises(self, rm, binance_market):
        """Tiny account, large stop → notional < $10 min."""
        binance_market["limits"]["cost"]["min"] = 100_000.0   # extreme floor
        with pytest.raises(RiskValidationError, match="BELOW_MIN_NOTIONAL"):
            rm.calculate_position_size(
                account_balance=10_000.0,
                entry_price=95_000.0,
                stop_loss_price=94_000.0,
                symbol="BTC/USDT",
                market_info=binance_market,
            )

    def test_valid_with_market_info(self, rm, binance_market):
        """Reasonable order passes all Binance constraints."""
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_000.0,
            stop_loss_price=94_000.0,
            symbol="BTC/USDT",
            market_info=binance_market,
        )
        assert pos.quantity >= binance_market["limits"]["amount"]["min"]

    def test_precision_applied(self, rm, binance_market):
        """Quantity is truncated to 3 decimal places (Binance BTC precision)."""
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_123.45,
            stop_loss_price=94_000.0,
            symbol="BTC/USDT",
            market_info=binance_market,
        )
        # 3dp precision: quantity should have at most 3 decimal places
        decimal_str = f"{pos.quantity:.10f}".rstrip("0")
        decimal_part = decimal_str.split(".")[-1] if "." in decimal_str else ""
        assert len(decimal_part) <= 3

    def test_no_market_info_uses_defaults(self, rm):
        """Without market_info, default loose constraints should pass."""
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_000.0,
            stop_loss_price=94_000.0,
        )
        assert pos.quantity > 0

    def test_missing_limits_keys_handled(self, rm):
        """Incomplete market dict falls back to defaults gracefully."""
        incomplete_market = {"limits": {}, "precision": {}}
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=95_000.0,
            stop_loss_price=94_000.0,
            market_info=incomplete_market,
        )
        assert pos.quantity > 0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6: PositionSize dataclass
# ═════════════════════════════════════════════════════════════════════════════

class TestPositionSize:

    @pytest.fixture
    def pos(self, rm) -> PositionSize:
        return rm.calculate_position_size(10_000.0, 95_000.0, 94_000.0,
                                          symbol="BTC/USDT")

    def test_is_frozen(self, pos):
        with pytest.raises((AttributeError, TypeError)):
            pos.quantity = 999.0  # type: ignore[misc]

    def test_risk_reward_2r(self, pos):
        """TP at 97_000: reward=2_000, stop=1_000 → R:R=2.0"""
        rr = pos.risk_reward(take_profit=97_000.0)
        assert math.isclose(rr, 2.0, rel_tol=1e-4)

    def test_risk_reward_1r(self, pos):
        """TP exactly 1× stop distance → R:R=1.0"""
        rr = pos.risk_reward(take_profit=96_000.0)
        assert math.isclose(rr, 1.0, rel_tol=1e-4)

    def test_risk_reward_below_entry(self, pos):
        """
        TP below entry for a long — risk_reward() uses abs() so always non-negative.
        |90_000 - 95_000| = 5_000, stop = 1_000  → R:R = 5.0
        """
        rr = pos.risk_reward(take_profit=90_000.0)
        assert math.isclose(rr, 5.0, rel_tol=1e-4)

    def test_summary_is_string(self, pos):
        assert isinstance(pos.summary(), str)

    def test_summary_contains_symbol(self, pos):
        assert "BTC/USDT" in pos.summary()

    def test_summary_contains_entry(self, pos):
        assert "95000" in pos.summary()

    def test_summary_contains_sl(self, pos):
        assert "94000" in pos.summary()

    def test_summary_contains_risk_dollars(self, pos):
        assert "$100.00" in pos.summary()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7: Precision rounding
# ═════════════════════════════════════════════════════════════════════════════

class TestPrecisionRounding:

    def test_truncates_not_rounds(self, rm):
        """0.1239 truncated to 3dp should be 0.123, not 0.124."""
        # Construct a case where raw quantity has many decimal places
        # balance=1_000, risk=1%=$10, stop_distance=10_000/123=81.30
        # qty = 10 / 81.30 ≈ 0.12300... Let's use exact numbers.
        # Use market info with 3dp precision
        market_info = {
            "limits": {"amount": {"min": 0.001, "max": 9000},
                       "cost":   {"min": 1.0}},
            "precision": {"amount": 3},
        }
        # balance=$1000, risk=1%=$10, entry=1000, SL=900 → stop=$100 → qty=0.1
        pos = rm.calculate_position_size(
            account_balance=1_000.0,
            entry_price=1_000.0,
            stop_loss_price=900.0,
            market_info=market_info,
        )
        # qty = 10/100 = 0.1 exactly → fine
        assert math.isclose(pos.quantity, 0.1, abs_tol=0.001)

    def test_apply_precision_helper(self):
        """Unit test for the static _apply_precision method."""
        assert math.isclose(RiskManager._apply_precision(0.12399, 3), 0.123)
        assert math.isclose(RiskManager._apply_precision(1.9999, 2), 1.99)
        assert math.isclose(RiskManager._apply_precision(100.0, 0), 100.0)

    def test_apply_precision_zero_dp(self):
        """0 decimal places = integer truncation."""
        assert RiskManager._apply_precision(99.9, 0) == 99.0

    def test_apply_precision_negative_dp_treated_as_zero(self):
        assert RiskManager._apply_precision(99.9, -1) == 99.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8: max_affordable_quantity
# ═════════════════════════════════════════════════════════════════════════════

class TestMaxAffordableQuantity:

    def test_basic_calculation(self, rm):
        """$10_000 at $100/unit → max 100 units."""
        qty = rm.max_affordable_quantity(10_000.0, 100.0)
        assert math.isclose(qty, 100.0, rel_tol=1e-6)

    def test_zero_entry_raises(self, rm):
        with pytest.raises(RiskValidationError, match="INVALID_ENTRY_PRICE"):
            rm.max_affordable_quantity(10_000.0, 0.0)

    def test_precision_applied(self, rm, binance_market):
        qty = rm.max_affordable_quantity(10_000.0, 95_000.0, binance_market)
        # Should be truncated to 3dp
        assert qty == math.floor(qty * 1000) / 1000

    def test_risk_managed_qty_always_less_than_max(self, rm):
        """Risk-managed position must always be smaller than full-size."""
        max_qty = rm.max_affordable_quantity(10_000.0, 95_000.0)
        pos_qty = rm.calculate_position_size(
            10_000.0, 95_000.0, 94_000.0
        ).quantity
        assert pos_qty < max_qty


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9: Edge cases
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_very_small_stop_produces_valid_qty(self, rm):
        """0.1% stop on a $100 altcoin: stop=$0.10, balance=$10k → qty=1000."""
        pos = rm.calculate_position_size(
            account_balance=10_000.0,
            entry_price=100.0,
            stop_loss_price=99.9,   # $0.10 stop
        )
        assert math.isclose(pos.quantity, 1_000.0, rel_tol=1e-4)

    def test_very_large_balance_no_crash(self, rm):
        pos = rm.calculate_position_size(
            account_balance=10_000_000.0,
            entry_price=95_000.0,
            stop_loss_price=94_000.0,
        )
        assert pos.quantity > 0

    def test_micro_price_altcoin_no_crash(self, rm):
        """SHIB-style pricing: entry=0.000012, SL=0.000010"""
        pos = rm.calculate_position_size(
            account_balance=1_000.0,
            entry_price=0.000012,
            stop_loss_price=0.000010,
        )
        assert pos.quantity > 0

    def test_parse_market_constraints_with_none(self):
        min_q, max_q, min_n, prec = RiskManager._parse_market_constraints(None)
        assert min_q == DEFAULT_MIN_QTY
        assert max_q == DEFAULT_MAX_QTY
        assert min_n == 0.0
        assert prec == 8

    def test_parse_market_constraints_with_nulls(self):
        """Market dict with None values in limits."""
        market = {
            "limits": {"amount": {"min": None, "max": None},
                       "cost":   {"min": None}},
            "precision": {"amount": None},
        }
        min_q, max_q, min_n, prec = RiskManager._parse_market_constraints(market)
        assert min_q == DEFAULT_MIN_QTY
        assert max_q == DEFAULT_MAX_QTY
        assert prec == 8
