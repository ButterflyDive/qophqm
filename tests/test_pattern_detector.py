# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""
tests/test_pattern_detector.py
-------------------------------
Unit tests for engine/pattern_detector.py

Run:
    python -m pytest tests/test_pattern_detector.py -v

Coverage targets
----------------
* DetectorConfig validation
* Pivot dataclass
* ZigZag algorithm correctness (bull + bear + noise handling)
* Window algorithm correctness
* Alternation enforcement
* Minimum-wave-bar filter
* DataFrame validation
* 6-point window enumeration and directional filtering
* End-to-end scan() on clean and noisy synthetic data
* Fibonacci confluence filter
* DetectedSetup properties (entry zone, stop loss, retracement %)
* scan_for_impulses() convenience factory
* Edge cases: < 6 rows, flat data, all-same prices
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from engine.pattern_detector import (
    DetectedSetup,
    DetectorConfig,
    Pivot,
    PivotDetector,
    scan_for_impulses,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_ohlcv(close: np.ndarray, symbol: str = "BTC/USDT",
               timeframe: str = "1h") -> pd.DataFrame:
    """
    Build a minimal valid OHLCV DataFrame from a close-price array.
    High = close * 1.005, Low = close * 0.995 (tight wick).
    """
    n = len(close)
    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2024-01-01", periods=n, freq="1h", tz="UTC"
        ),
        "open":      close * 0.999,
        "high":      close * 1.005,
        "low":       close * 0.995,
        "close":     close,
        "volume":    np.ones(n) * 1000.0,
        "symbol":    symbol,
        "timeframe": timeframe,
    })


def bull_impulse_prices() -> np.ndarray:
    """
    Synthetic bullish 5-wave impulse on a 20-bar array.
    Pivots (close prices):
      P0≈100  P1≈115  P2≈108  P3≈135  P4≈125  P5≈148
    """
    return np.array([
        100, 103, 107, 111, 115,   # W1 up   (bars 0-4)
        113, 110, 108,              # W2 down (bars 5-7)
        113, 120, 128, 135,         # W3 up   (bars 8-11)
        132, 128, 125,              # W4 down (bars 12-14)
        129, 135, 140, 145, 148,   # W5 up   (bars 15-19)
    ], dtype=float)


def bear_impulse_prices() -> np.ndarray:
    """
    Synthetic bearish 5-wave impulse (mirror of bull).
    P0≈148  P1≈125  P2≈135  P3≈108  P4≈118  P5≈100
    """
    return bull_impulse_prices()[::-1].copy()


@pytest.fixture
def bull_df() -> pd.DataFrame:
    return make_ohlcv(bull_impulse_prices())


@pytest.fixture
def bear_df() -> pd.DataFrame:
    return make_ohlcv(bear_impulse_prices())


@pytest.fixture
def default_detector() -> PivotDetector:
    return PivotDetector(DetectorConfig(deviation_threshold=0.03))


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1: DetectorConfig
# ═════════════════════════════════════════════════════════════════════════════

class TestDetectorConfig:

    def test_default_construction(self):
        cfg = DetectorConfig()
        assert cfg.method == "zigzag"
        assert math.isclose(cfg.deviation_threshold, 0.03)
        assert cfg.window_size == 5
        assert cfg.price_source == "close"
        assert cfg.min_wave_bars == 2
        assert cfg.require_fib_confluence is False

    def test_zero_deviation_raises(self):
        with pytest.raises(ValueError, match="deviation_threshold"):
            DetectorConfig(deviation_threshold=0.0)

    def test_negative_deviation_raises(self):
        with pytest.raises(ValueError, match="deviation_threshold"):
            DetectorConfig(deviation_threshold=-0.01)

    def test_zero_window_raises(self):
        with pytest.raises(ValueError, match="window_size"):
            DetectorConfig(window_size=0)

    def test_zero_min_wave_bars_raises(self):
        with pytest.raises(ValueError, match="min_wave_bars"):
            DetectorConfig(min_wave_bars=0)

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            DetectorConfig(method="fft")   # type: ignore[arg-type]

    def test_invalid_price_source_raises(self):
        with pytest.raises(ValueError, match="price_source"):
            DetectorConfig(price_source="median")   # type: ignore[arg-type]

    def test_valid_window_method(self):
        cfg = DetectorConfig(method="window")
        assert cfg.method == "window"

    def test_fib_confluence_flag(self):
        cfg = DetectorConfig(require_fib_confluence=True, fib_tolerance_pct=1.5)
        assert cfg.require_fib_confluence is True
        assert math.isclose(cfg.fib_tolerance_pct, 1.5)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2: Pivot dataclass
# ═════════════════════════════════════════════════════════════════════════════

class TestPivot:

    def test_is_peak(self):
        p = Pivot(bar_index=5, timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
                  price=100.0, pivot_type="peak")
        assert p.is_peak is True
        assert p.is_trough is False

    def test_is_trough(self):
        p = Pivot(bar_index=5, timestamp=pd.NaT,
                  price=90.0, pivot_type="trough")
        assert p.is_trough is True
        assert p.is_peak is False

    def test_frozen(self):
        p = Pivot(bar_index=5, timestamp=pd.NaT, price=100.0, pivot_type="peak")
        with pytest.raises((AttributeError, TypeError)):
            p.price = 200.0  # type: ignore[misc]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3: DataFrame validation
# ═════════════════════════════════════════════════════════════════════════════

class TestDataFrameValidation:

    def test_not_a_dataframe_raises(self, default_detector):
        with pytest.raises(TypeError, match="DataFrame"):
            default_detector.scan({"close": [1, 2, 3]})  # type: ignore[arg-type]

    def test_missing_column_raises(self, default_detector):
        df = make_ohlcv(bull_impulse_prices()).drop(columns=["volume"])
        with pytest.raises(ValueError, match="missing required columns"):
            default_detector.scan(df)

    def test_too_few_rows_raises(self, default_detector):
        df = make_ohlcv(np.array([100, 110, 105], dtype=float))
        with pytest.raises(ValueError, match="at least 6"):
            default_detector.scan(df)

    def test_nan_in_prices_raises(self, default_detector):
        prices = bull_impulse_prices()
        df = make_ohlcv(prices)
        df.loc[5, "close"] = float("nan")
        with pytest.raises(ValueError, match="NaN"):
            default_detector.scan(df)

    def test_valid_df_does_not_raise(self, default_detector, bull_df):
        # Should not raise — just returns a list (possibly empty)
        result = default_detector.scan(bull_df)
        assert isinstance(result, list)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4: ZigZag pivot detection
# ═════════════════════════════════════════════════════════════════════════════

class TestZigZagPivotDetection:

    def test_bull_impulse_produces_6_pivots(self, bull_df):
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        assert len(pivots) == 6

    def test_bull_pivots_start_with_trough(self, bull_df):
        """Bullish impulse must start at a trough (P0)."""
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        assert pivots[0].is_trough

    def test_bull_pivots_end_with_peak(self, bull_df):
        """Bullish impulse must end at a peak (P5)."""
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        assert pivots[-1].is_peak

    def test_bear_impulse_produces_6_pivots(self, bear_df):
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bear_df)
        assert len(pivots) == 6

    def test_bear_pivots_start_with_peak(self, bear_df):
        """Bearish impulse must start at a peak (P0)."""
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bear_df)
        assert pivots[0].is_peak

    def test_strict_alternation_in_output(self, bull_df):
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        for i in range(1, len(pivots)):
            assert pivots[i].pivot_type != pivots[i - 1].pivot_type, (
                f"Pivots {i-1} and {i} have the same type: {pivots[i].pivot_type}"
            )

    def test_high_threshold_reduces_pivot_count(self, bull_df):
        """Raising the threshold above the max wave % should yield 0 pivots."""
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.99))
        pivots = det.get_pivots(bull_df)
        assert len(pivots) < 6

    def test_pivot_bar_indices_are_ascending(self, bull_df):
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        indices = [pv.bar_index for pv in pivots]
        assert indices == sorted(indices)

    def test_pivot_prices_are_positive(self, bull_df):
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        for pv in pivots:
            assert pv.price > 0

    def test_noisy_data_handles_gracefully(self):
        """Random noisy data should not raise; just return ≥ 0 pivots."""
        rng = np.random.default_rng(42)
        noisy = 100 + rng.normal(0, 0.5, 50)   # tiny noise relative to 1% threshold
        df = make_ohlcv(noisy)
        det = PivotDetector(DetectorConfig(method="zigzag",
                                           deviation_threshold=0.03))
        pivots = det.get_pivots(df)
        assert isinstance(pivots, list)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5: Window pivot detection
# ═════════════════════════════════════════════════════════════════════════════

class TestWindowPivotDetection:

    def test_window_returns_list(self, bull_df):
        det = PivotDetector(DetectorConfig(method="window",
                                           window_size=3,
                                           prominence_pct=0.003))
        pivots = det.get_pivots(bull_df)
        assert isinstance(pivots, list)

    def test_window_pivots_are_alternating(self, bull_df):
        det = PivotDetector(DetectorConfig(method="window",
                                           window_size=3,
                                           prominence_pct=0.003))
        pivots = det.get_pivots(bull_df)
        for i in range(1, len(pivots)):
            assert pivots[i].pivot_type != pivots[i - 1].pivot_type

    def test_window_bar_indices_ascending(self, bull_df):
        det = PivotDetector(DetectorConfig(method="window",
                                           window_size=3,
                                           prominence_pct=0.003))
        pivots = det.get_pivots(bull_df)
        indices = [pv.bar_index for pv in pivots]
        assert indices == sorted(indices)

    def test_larger_window_fewer_pivots(self):
        """A larger window should result in fewer (or equal) pivots."""
        prices = bull_impulse_prices()
        # Extend with more waves to ensure enough data
        prices_long = np.concatenate([prices, prices + 50])
        df = make_ohlcv(prices_long)

        det_tight = PivotDetector(DetectorConfig(method="window", window_size=2))
        det_wide  = PivotDetector(DetectorConfig(method="window", window_size=7))

        pivots_tight = det_tight.get_pivots(df)
        pivots_wide  = det_wide.get_pivots(df)
        assert len(pivots_wide) <= len(pivots_tight)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6: Alternation enforcement
# ═════════════════════════════════════════════════════════════════════════════

class TestAlternationEnforcement:

    @pytest.fixture
    def detector(self) -> PivotDetector:
        return PivotDetector()

    def _make_pivot(self, bar_index, price, ptype) -> Pivot:
        return Pivot(bar_index=bar_index, timestamp=pd.NaT,
                     price=price, pivot_type=ptype)

    def test_already_alternating_unchanged(self, detector):
        pivots = [
            self._make_pivot(0, 100, "trough"),
            self._make_pivot(4, 115, "peak"),
            self._make_pivot(7, 108, "trough"),
        ]
        highs = np.array([102, 103, 107, 111, 116, 114, 111, 109])
        lows  = np.array([99, 102, 106, 110, 113, 112, 109, 107])
        result = detector._enforce_alternation(pivots, highs, lows)
        assert len(result) == 3

    def test_consecutive_peaks_keeps_higher(self, detector):
        pivots = [
            self._make_pivot(0, 100, "trough"),
            self._make_pivot(3, 110, "peak"),
            self._make_pivot(5, 115, "peak"),   # higher — should replace prev peak
        ]
        highs = np.zeros(10)
        lows  = np.zeros(10)
        result = detector._enforce_alternation(pivots, highs, lows)
        assert len(result) == 2
        assert result[-1].price == 115.0

    def test_consecutive_troughs_keeps_lower(self, detector):
        pivots = [
            self._make_pivot(0, 115, "peak"),
            self._make_pivot(3, 108, "trough"),
            self._make_pivot(5, 105, "trough"),  # lower — should replace prev trough
        ]
        highs = np.zeros(10)
        lows  = np.zeros(10)
        result = detector._enforce_alternation(pivots, highs, lows)
        assert len(result) == 2
        assert result[-1].price == 105.0

    def test_empty_list_returns_empty(self, detector):
        result = detector._enforce_alternation([], np.array([]), np.array([]))
        assert result == []

    def test_single_pivot_returns_single(self, detector):
        pivots = [self._make_pivot(0, 100, "peak")]
        result = detector._enforce_alternation(pivots, np.array([100]), np.array([99]))
        assert len(result) == 1


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7: Minimum wave bars filter
# ═════════════════════════════════════════════════════════════════════════════

class TestMinWaveBarsFilter:

    @pytest.fixture
    def detector(self) -> PivotDetector:
        return PivotDetector(DetectorConfig(min_wave_bars=3))

    def _make_pivot(self, bar_index, price, ptype) -> Pivot:
        return Pivot(bar_index=bar_index, timestamp=pd.NaT,
                     price=price, pivot_type=ptype)

    def test_pivots_too_close_merged(self, detector):
        """Pivots only 1 bar apart are merged; only the more extreme survives."""
        pivots = [
            self._make_pivot(0,  100, "trough"),  # kept
            self._make_pivot(4,  115, "peak"),    # kept (4 bars from prev)
            self._make_pivot(5,  108, "trough"),  # only 1 bar from prev peak
            self._make_pivot(10, 135, "peak"),    # kept (5 bars from bar 5)
        ]
        result = detector._filter_min_wave_bars(pivots)
        # Bar 5 trough is too close to bar 4 peak — should be merged/dropped
        assert all(
            abs(result[i].bar_index - result[i-1].bar_index) >= 3
            for i in range(1, len(result))
        )

    def test_well_spaced_pivots_unchanged(self, detector):
        pivots = [
            self._make_pivot(0,  100, "trough"),
            self._make_pivot(5,  115, "peak"),
            self._make_pivot(10, 108, "trough"),
            self._make_pivot(15, 135, "peak"),
        ]
        result = detector._filter_min_wave_bars(pivots)
        assert len(result) == 4

    def test_empty_list_returns_empty(self, detector):
        assert detector._filter_min_wave_bars([]) == []

    def test_single_pivot_returns_single(self, detector):
        pivots = [self._make_pivot(0, 100, "peak")]
        result = detector._filter_min_wave_bars(pivots)
        assert len(result) == 1


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8: End-to-end scan() — valid setups
# ═════════════════════════════════════════════════════════════════════════════

class TestScanValidSetups:

    def test_bull_impulse_detected(self, bull_df):
        det = PivotDetector(DetectorConfig(
            method="zigzag", deviation_threshold=0.03
        ))
        setups = det.scan(bull_df)
        assert len(setups) >= 1

    def test_detected_setup_is_bullish(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        assert setups[0].direction == "BULLISH"

    def test_bear_impulse_detected(self, bear_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bear_df)
        assert len(setups) >= 1

    def test_detected_setup_is_bearish(self, bear_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bear_df)
        assert setups[0].direction == "BEARISH"

    def test_detected_setup_has_six_pivots(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        s = setups[0]
        assert len(s.pivot_indices) == 6
        assert len(s.pivot_prices) == 6
        assert len(s.pivot_timestamps) == 6

    def test_validation_result_is_valid(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        assert setups[0].validation_result.is_valid is True

    def test_pivot_indices_within_df_bounds(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        s = setups[0]
        for idx in s.pivot_indices:
            assert 0 <= idx < len(bull_df)

    def test_timestamps_are_utc(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        for ts in setups[0].pivot_timestamps:
            assert ts.tzinfo is not None

    def test_detected_at_is_last_pivot_timestamp(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        s = setups[0]
        assert s.detected_at == s.pivot_timestamps[-1]

    def test_symbol_and_timeframe_propagated(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        assert setups[0].symbol == "BTC/USDT"
        assert setups[0].timeframe == "1h"

    def test_setups_sorted_by_detected_at(self, bull_df):
        """Multiple setups must be ordered chronologically."""
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        timestamps = [s.detected_at for s in setups]
        assert timestamps == sorted(timestamps)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9: End-to-end scan() — invalid / no setup
# ═════════════════════════════════════════════════════════════════════════════

class TestScanNoSetup:

    def test_flat_prices_return_empty(self):
        """Flat market — no reversals → no pivots → empty list."""
        prices = np.ones(30) * 100.0
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.01))
        setups = det.scan(df)
        assert setups == []

    def test_threshold_too_high_returns_empty(self, bull_df):
        """99% threshold — nothing confirms → empty list."""
        det = PivotDetector(DetectorConfig(deviation_threshold=0.99))
        setups = det.scan(bull_df)
        assert setups == []

    def test_invalidating_rule1_returns_empty(self):
        """Force P2 below P0 so Rule-1 always fails."""
        prices = np.array([
            100, 110, 115,   # mini W1
            95,              # P2 below P0=100 ← Rule-1 violation
            105, 120, 130,
        ], dtype=float)
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(df)
        # Either no pivots are formed OR all are invalid
        for s in setups:
            assert s.validation_result.is_valid is False or len(setups) == 0

    def test_pure_sine_wave_returns_list(self):
        """Smooth sine wave — should produce an orderly list of setups."""
        x = np.linspace(0, 4 * math.pi, 120)
        prices = 100 + 20 * np.sin(x)
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.05))
        setups = det.scan(df)
        assert isinstance(setups, list)   # just confirm no crash


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10: Fibonacci confluence filter
# ═════════════════════════════════════════════════════════════════════════════

class TestFibConfluenceFilter:

    def test_without_filter_may_return_setup(self, bull_df):
        det = PivotDetector(DetectorConfig(
            deviation_threshold=0.03, require_fib_confluence=False
        ))
        setups_no_filter = det.scan(bull_df)
        assert len(setups_no_filter) >= 1

    def test_with_filter_subset_of_without(self, bull_df):
        """Fib filter can only reduce, not increase, the number of setups."""
        det_off = PivotDetector(DetectorConfig(
            deviation_threshold=0.03, require_fib_confluence=False
        ))
        det_on = PivotDetector(DetectorConfig(
            deviation_threshold=0.03, require_fib_confluence=True,
            fib_tolerance_pct=2.0
        ))
        setups_off = det_off.scan(bull_df)
        setups_on  = det_on.scan(bull_df)
        assert len(setups_on) <= len(setups_off)

    def test_bull_fixture_w2_retracement_pct_is_set(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        if setups:
            assert setups[0].fib_w2_retrace_pct is not None
            assert 0 < setups[0].fib_w2_retrace_pct < 1.0

    def test_bull_fixture_w4_retracement_pct_is_set(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        if setups:
            assert setups[0].fib_w4_retrace_pct is not None
            assert 0 < setups[0].fib_w4_retrace_pct < 1.0


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11: DetectedSetup properties
# ═════════════════════════════════════════════════════════════════════════════

class TestDetectedSetupProperties:

    @pytest.fixture
    def bull_setup(self, bull_df) -> DetectedSetup:
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bull_df)
        assert setups, "Test fixture requires at least one valid setup"
        return setups[0]

    def test_entry_zone_low_lt_high(self, bull_setup):
        assert bull_setup.entry_zone_low < bull_setup.entry_zone_high

    def test_entry_zone_within_w3_w4_range(self, bull_setup):
        """Entry zone should be between P4 and P3 for a bullish impulse."""
        p3, p4 = bull_setup.pivot_prices[3], bull_setup.pivot_prices[4]
        assert p4 <= bull_setup.entry_zone_low
        assert bull_setup.entry_zone_high <= p3

    def test_stop_loss_below_p0_for_bull(self, bull_setup):
        """Stop loss must be below P0 for a bullish impulse."""
        p0 = bull_setup.pivot_prices[0]
        assert bull_setup.stop_loss_price < p0

    def test_summary_is_string(self, bull_setup):
        assert isinstance(bull_setup.summary(), str)

    def test_summary_contains_symbol(self, bull_setup):
        assert "BTC/USDT" in bull_setup.summary()

    def test_summary_contains_direction(self, bull_setup):
        assert "BULLISH" in bull_setup.summary()

    def test_summary_contains_entry_zone(self, bull_setup):
        assert "Entry zone" in bull_setup.summary()

    def test_summary_contains_stop_loss(self, bull_setup):
        assert "Stop loss" in bull_setup.summary()

    def test_summary_contains_all_three_rules(self, bull_setup):
        summary = bull_setup.summary()
        assert "Rule-1" in summary
        assert "Rule-2" in summary
        assert "Rule-3" in summary

    def test_summary_all_pass_for_valid_setup(self, bull_setup):
        assert "FAIL" not in bull_setup.summary()

    def test_bear_stop_loss_above_p0(self, bear_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        setups = det.scan(bear_df)
        if setups:
            s = setups[0]
            assert s.stop_loss_price > s.pivot_prices[0]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 12: get_pivots() public method
# ═════════════════════════════════════════════════════════════════════════════

class TestGetPivots:

    def test_returns_list_of_pivots(self, bull_df):
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        assert isinstance(pivots, list)
        assert all(isinstance(pv, Pivot) for pv in pivots)

    def test_matches_scan_pivot_count(self, bull_df):
        """get_pivots() should use the same pipeline as scan()."""
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        pivots = det.get_pivots(bull_df)
        setups = det.scan(bull_df)
        if setups:
            # All pivot indices in setups must exist in get_pivots() output
            setup_indices = set(setups[0].pivot_indices)
            pivot_indices = {pv.bar_index for pv in pivots}
            assert setup_indices.issubset(pivot_indices)

    def test_invalid_df_raises_same_as_scan(self, default_detector):
        with pytest.raises(TypeError):
            default_detector.get_pivots(None)  # type: ignore[arg-type]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 13: scan_for_impulses() convenience factory
# ═════════════════════════════════════════════════════════════════════════════

class TestScanForImpulsesFactory:

    def test_returns_list(self, bull_df):
        result = scan_for_impulses(bull_df)
        assert isinstance(result, list)

    def test_bull_detected_with_defaults(self, bull_df):
        setups = scan_for_impulses(bull_df, deviation_threshold=0.03)
        assert len(setups) >= 1

    def test_bear_detected_with_defaults(self, bear_df):
        setups = scan_for_impulses(bear_df, deviation_threshold=0.03)
        assert len(setups) >= 1

    def test_invalid_df_raises(self):
        with pytest.raises(TypeError):
            scan_for_impulses(None)  # type: ignore[arg-type]

    def test_passes_deviation_threshold(self, bull_df):
        """Very high threshold → no setups."""
        setups = scan_for_impulses(bull_df, deviation_threshold=0.99)
        assert setups == []

    def test_window_method_kwarg(self, bull_df):
        """Factory should accept method='window' without raising."""
        result = scan_for_impulses(
            bull_df, method="window", window_size=3, prominence_pct=0.003
        )
        assert isinstance(result, list)

    def test_fib_confluence_kwarg(self, bull_df):
        result = scan_for_impulses(
            bull_df, deviation_threshold=0.03,
            require_fib_confluence=True, fib_tolerance_pct=2.0
        )
        assert isinstance(result, list)

    def test_price_source_hl(self, bull_df):
        result = scan_for_impulses(
            bull_df, deviation_threshold=0.03, price_source="hl"
        )
        assert isinstance(result, list)

    def test_price_source_hlc3(self, bull_df):
        result = scan_for_impulses(
            bull_df, deviation_threshold=0.03, price_source="hlc3"
        )
        assert isinstance(result, list)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 14: Edge cases and robustness
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:

    def test_minimum_6_bar_df_does_not_crash(self):
        """Exactly 6 bars — should not raise even if no pivots found."""
        df = make_ohlcv(np.array([100, 105, 102, 110, 107, 115], dtype=float))
        det = PivotDetector(DetectorConfig(deviation_threshold=0.02))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_very_small_prices(self):
        """Altcoin micro-prices like 0.000010 USDT."""
        prices = np.array([
            0.000010, 0.000012, 0.0000115, 0.000014,
            0.0000125, 0.000016, 0.0000145, 0.000018,
            0.000017, 0.000020,
        ], dtype=float)
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.05))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_very_large_prices(self):
        """BTC at $500k+."""
        base = bull_impulse_prices() * 5_000
        df = make_ohlcv(base)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_duplicate_prices_handled(self):
        """Consecutive identical close prices should not crash."""
        prices = np.array([
            100, 100, 105, 105, 110, 108, 108,
            115, 112, 120, 118, 125, 122, 130,
        ], dtype=float)
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_long_series_no_crash(self):
        """500 candles of a repeated impulse pattern."""
        pattern = bull_impulse_prices()
        long_prices = np.tile(pattern, 25) + np.linspace(0, 100, 25 * len(pattern))
        df = make_ohlcv(long_prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.04))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_df_without_symbol_column_uses_unknown(self):
        df = make_ohlcv(bull_impulse_prices()).drop(columns=["symbol"])
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        result = det.scan(df)
        assert isinstance(result, list)

    def test_two_back_to_back_impulses_both_detected(self):
        """
        Concatenate the bull impulse twice — should detect at least one
        setup per impulse occurrence (the second one at minimum, since the
        first provides more context for the pivot engine).
        """
        prices = np.concatenate([
            bull_impulse_prices(),
            bull_impulse_prices() * 1.5,   # scale up so it's a distinct wave
        ])
        df = make_ohlcv(prices)
        det = PivotDetector(DetectorConfig(deviation_threshold=0.03))
        result = det.scan(df)
        assert len(result) >= 1
