"""
tests/test_wave_engine.py
-------------------------
Unit tests for:
  - engine/fibonacci.py   (FibonacciLevels, FibonacciChecker)
  - engine/wave_validator.py (WavePivots, WaveValidator, validate_impulse)

Run:
    python -m pytest tests/test_wave_engine.py -v
"""

from __future__ import annotations

import math

import pytest

from engine.fibonacci import (
    EXTENSION_RATIOS,
    RETRACEMENT_RATIOS,
    WAVE2_KEY_RATIOS,
    WAVE3_KEY_RATIOS,
    WAVE4_KEY_RATIOS,
    WAVE5_TARGET_RATIOS,
    FibHitResult,
    FibLevel,
    FibonacciChecker,
    FibonacciLevels,
)
from engine.wave_validator import (
    FibConformance,
    ValidationResult,
    WavePivots,
    WaveValidator,
    validate_impulse,
)

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def bull_fib() -> FibonacciLevels:
    """Bullish swing: 10_000 → 15_000  (range = +5_000)."""
    return FibonacciLevels(swing_start=10_000, swing_end=15_000)


@pytest.fixture
def bear_fib() -> FibonacciLevels:
    """Bearish swing: 15_000 → 10_000  (range = -5_000)."""
    return FibonacciLevels(swing_start=15_000, swing_end=10_000)


@pytest.fixture
def valid_bull_pivots() -> WavePivots:
    """
    Classic valid bullish 5-wave impulse.
    W1: 10000→13500 (+3500)   W2: 13500→11800 (-1700, 48.6% retrace)
    W3: 11800→18200 (+6400)   W4: 18200→16000 (-2200, 34.4% retrace)
    W5: 16000→20000 (+4000)
    """
    return WavePivots(
        P0=10_000, P1=13_500, P2=11_800,
        P3=18_200, P4=16_000, P5=20_000,
    )


@pytest.fixture
def valid_bear_pivots() -> WavePivots:
    """Valid bearish 5-wave impulse (mirror of bull)."""
    return WavePivots(
        P0=20_000, P1=16_500, P2=18_200,
        P3=11_800, P4=14_000, P5=10_000,
    )


# =============================================================================
# SECTION 1: FibonacciLevels
# =============================================================================

class TestFibonacciLevelsInit:

    def test_zero_length_swing_raises(self):
        with pytest.raises(ValueError, match="zero-length"):
            FibonacciLevels(swing_start=10_000, swing_end=10_000)

    def test_bullish_flag(self, bull_fib):
        assert bull_fib.is_bullish is True

    def test_bearish_flag(self, bear_fib):
        assert bear_fib.is_bullish is False

    def test_swing_length_absolute(self, bull_fib, bear_fib):
        assert math.isclose(bull_fib.swing_length, 5_000.0)
        assert math.isclose(bear_fib.swing_length, 5_000.0)


class TestFibonacciLevelsRetrace:
    """
    Bullish swing 10_000→15_000 (range=+5_000):
      retrace(r) = 15_000 - r*5_000
    """
    EXPECTED = {
        0.236: 13_820.0, 0.382: 13_090.0, 0.500: 12_500.0,
        0.618: 11_910.0, 0.786: 11_070.0, 0.886: 10_570.0,
    }

    def test_all_default_ratios_present(self, bull_fib):
        levels = bull_fib.retracement_levels()
        ratios_found = {lv.ratio for lv in levels}
        assert set(RETRACEMENT_RATIOS).issubset(ratios_found)

    def test_bullish_retracement_prices(self, bull_fib):
        d = bull_fib.retracement_dict()
        for ratio, expected_price in self.EXPECTED.items():
            assert math.isclose(d[str(ratio)], expected_price, rel_tol=1e-6), (
                f"ratio={ratio}: expected {expected_price}, got {d[str(ratio)]}"
            )

    def test_bearish_retracement_prices(self, bear_fib):
        """Bearish swing 15_000→10_000: retrace(r)=10_000+r*5_000"""
        d = bear_fib.retracement_dict(ratios=(0.382, 0.618))
        assert math.isclose(d["0.382"], 11_910.0, rel_tol=1e-6)
        assert math.isclose(d["0.618"], 13_090.0, rel_tol=1e-6)

    def test_sorted_ascending_by_ratio(self, bull_fib):
        levels = bull_fib.retracement_levels()
        ratios = [lv.ratio for lv in levels]
        assert ratios == sorted(ratios)

    def test_is_key_flag_for_wave2_ratios(self, bull_fib):
        levels = bull_fib.retracement_levels(key_ratios=WAVE2_KEY_RATIOS)
        key_ratios = {lv.ratio for lv in levels if lv.is_key}
        assert key_ratios == set(WAVE2_KEY_RATIOS)

    def test_custom_single_ratio(self, bull_fib):
        levels = bull_fib.retracement_levels(ratios=(0.5,))
        assert len(levels) == 1
        assert math.isclose(levels[0].price, 12_500.0, rel_tol=1e-6)

    def test_dict_keys_are_strings(self, bull_fib):
        d = bull_fib.retracement_dict()
        for k in d:
            assert isinstance(k, str)


class TestFibonacciLevelsExtension:
    """
    Bullish 10_000→15_000, base=11_800:
      ext(r) = 11_800 + r*5_000
    """

    def test_bullish_w3_extension(self, bull_fib):
        d = bull_fib.extension_dict(ratios=(1.618, 2.0, 2.618), base_price=11_800)
        assert math.isclose(d["1.618"], 19_890.0, rel_tol=1e-6)
        assert math.isclose(d["2.0"],   21_800.0, rel_tol=1e-6)
        assert math.isclose(d["2.618"], 24_890.0, rel_tol=1e-6)

    def test_bearish_extension_goes_lower(self, bear_fib):
        """Bearish 15_000→10_000, base=18_200: ext(1.618)=18_200-8_090=10_110"""
        d = bear_fib.extension_dict(ratios=(1.618,), base_price=18_200)
        assert math.isclose(d["1.618"], 10_110.0, rel_tol=1e-6)

    def test_sorted_ascending_by_ratio(self, bull_fib):
        levels = bull_fib.extension_levels()
        ratios = [lv.ratio for lv in levels]
        assert ratios == sorted(ratios)

    def test_wave3_targets_contains_key_ratios(self, bull_fib):
        targets = bull_fib.wave3_targets(wave2_low=11_800)
        key = {lv.ratio for lv in targets if lv.is_key}
        assert key == set(WAVE3_KEY_RATIOS)

    def test_wave5_targets_all_ratios_present(self, bull_fib):
        targets = bull_fib.wave5_targets(wave4_low=16_000)
        ratios = {lv.ratio for lv in targets}
        for r in WAVE5_TARGET_RATIOS:
            assert r in ratios

    def test_wave4_zone_returns_ordered_bounds(self, bull_fib):
        lo, hi = bull_fib.wave4_retracement_zone()
        assert lo < hi

    def test_default_base_is_swing_start(self, bull_fib):
        d_default  = bull_fib.extension_dict(ratios=(1.0,))
        d_explicit = bull_fib.extension_dict(ratios=(1.0,), base_price=bull_fib.swing_start)
        assert math.isclose(d_default["1.0"], d_explicit["1.0"], rel_tol=1e-9)


# =============================================================================
# SECTION 2: FibonacciChecker
# =============================================================================

class TestFibonacciChecker:

    @pytest.fixture
    def checker(self, bull_fib) -> FibonacciChecker:
        return FibonacciChecker(bull_fib, default_tolerance_pct=0.5)

    def test_exact_hit_at_382(self, checker):
        result = checker.is_at_retracement(13_090.0, ratios=(0.382,))
        assert result.hit is True
        assert math.isclose(result.nearest_ratio, 0.382)
        assert math.isclose(result.deviation_pct, 0.0, abs_tol=1e-3)

    def test_within_tolerance_hit(self, checker):
        """0.4% away from 0.382 level → hit at tol=0.5%."""
        result = checker.is_at_retracement(13_090.0 * 1.004, ratios=(0.382,))
        assert result.hit is True

    def test_outside_tolerance_miss(self, checker):
        """1.0% away from nearest level → miss at tol=0.5%."""
        result = checker.is_at_retracement(13_090.0 * 1.010, ratios=(0.382,))
        assert result.hit is False

    def test_result_is_fibhitresult(self, checker):
        assert isinstance(checker.is_at_retracement(12_500.0), FibHitResult)

    def test_nearest_retracement_type(self, checker):
        assert isinstance(checker.nearest_retracement(12_490.0), FibLevel)

    def test_nearest_retracement_accuracy(self, checker):
        """12_490 is closest to 0.5 level (12_500)."""
        nearest = checker.nearest_retracement(12_490.0)
        assert math.isclose(nearest.ratio, 0.5)

    def test_nearest_extension_accuracy(self, checker):
        """19_900 is closest to 1.618 target (19_890)."""
        nearest = checker.nearest_extension(19_900.0, base_price=11_800)
        assert math.isclose(nearest.ratio, 1.618)

    def test_retracement_pct_at_swing_end(self, checker):
        assert math.isclose(checker.retracement_pct(15_000.0), 0.0, abs_tol=1e-6)

    def test_retracement_pct_at_origin(self, checker):
        assert math.isclose(checker.retracement_pct(10_000.0), 1.0, abs_tol=1e-6)

    def test_retracement_pct_at_618_level(self, checker):
        assert math.isclose(checker.retracement_pct(11_910.0), 0.618, abs_tol=1e-4)

    def test_extension_hit(self, checker):
        result = checker.is_at_extension(19_890.0, ratios=(1.618,), base_price=11_800)
        assert result.hit is True

    def test_custom_strict_tolerance(self, bull_fib):
        checker_strict = FibonacciChecker(bull_fib, default_tolerance_pct=0.1)
        result = checker_strict.is_at_retracement(13_090.0 * 1.004, ratios=(0.382,))
        assert result.hit is False


# =============================================================================
# SECTION 3: WavePivots
# =============================================================================

class TestWavePivots:

    def test_valid_creation(self, valid_bull_pivots):
        assert valid_bull_pivots.P0 == 10_000

    def test_negative_price_raises(self):
        with pytest.raises(ValueError, match="non-positive"):
            WavePivots(P0=-1, P1=100, P2=80, P3=150, P4=120, P5=180)

    def test_zero_price_raises(self):
        with pytest.raises(ValueError, match="non-positive"):
            WavePivots(P0=0, P1=100, P2=80, P3=150, P4=120, P5=180)

    def test_zero_wave1_raises(self):
        with pytest.raises(ValueError, match="zero length"):
            WavePivots(P0=100, P1=100, P2=80, P3=150, P4=120, P5=180)

    def test_wave_lengths_bull(self, valid_bull_pivots):
        p = valid_bull_pivots
        assert math.isclose(p.wave1_length, 3_500.0)
        assert math.isclose(p.wave2_length, 1_700.0)
        assert math.isclose(p.wave3_length, 6_400.0)
        assert math.isclose(p.wave4_length, 2_200.0)
        assert math.isclose(p.wave5_length, 4_000.0)

    def test_is_bullish(self, valid_bull_pivots):
        assert valid_bull_pivots.is_bullish is True

    def test_is_bearish(self, valid_bear_pivots):
        assert valid_bear_pivots.is_bullish is False

    def test_as_dict_has_six_keys(self, valid_bull_pivots):
        assert set(valid_bull_pivots.as_dict()) == {"P0","P1","P2","P3","P4","P5"}

    def test_dict_unpacking_construction(self):
        data = dict(P0=1000, P1=1350, P2=1180, P3=1820, P4=1600, P5=2000)
        p = WavePivots(**data)
        assert p.P0 == 1000

    def test_frozen_immutability(self, valid_bull_pivots):
        with pytest.raises((AttributeError, TypeError)):
            valid_bull_pivots.P0 = 99_999  # type: ignore[misc]


# =============================================================================
# SECTION 4: Rule 1 — Wave 2 retracement bound
# =============================================================================

class TestRule1Wave2Retracement:

    def test_valid_bull_passes(self, valid_bull_pivots):
        assert WaveValidator(valid_bull_pivots).check_wave_2_retracement().passed

    def test_valid_bear_passes(self, valid_bear_pivots):
        assert WaveValidator(valid_bear_pivots).check_wave_2_retracement().passed

    def test_bull_w2_below_p0_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=9_500,
                       P3=18_200, P4=16_000, P5=20_000)
        assert not WaveValidator(p).check_wave_2_retracement().passed

    def test_bull_w2_exactly_at_p0_fails(self):
        """100% retrace — treated as violation."""
        p = WavePivots(P0=10_000, P1=13_500, P2=10_000,
                       P3=18_200, P4=16_000, P5=20_000)
        assert not WaveValidator(p).check_wave_2_retracement().passed

    def test_bear_w2_above_p0_fails(self):
        p = WavePivots(P0=20_000, P1=16_500, P2=21_000,
                       P3=11_800, P4=14_000, P5=10_000)
        assert not WaveValidator(p).check_wave_2_retracement().passed

    def test_result_has_rule1_name(self, valid_bull_pivots):
        r = WaveValidator(valid_bull_pivots).check_wave_2_retracement()
        assert "Rule-1" in r.rule_name

    def test_detail_contains_percentage(self, valid_bull_pivots):
        r = WaveValidator(valid_bull_pivots).check_wave_2_retracement()
        assert "%" in r.detail

    def test_886_retrace_valid_if_above_p0(self):
        """88.6% retrace is deep but still valid if P2 > P0."""
        deep_p2 = 13_500 - 0.886 * 3_500    # ≈10_399 > P0=10_000
        p = WavePivots(P0=10_000, P1=13_500, P2=deep_p2,
                       P3=18_200, P4=16_000, P5=20_000)
        assert WaveValidator(p).check_wave_2_retracement().passed


# =============================================================================
# SECTION 5: Rule 2 — Wave 3 not shortest
# =============================================================================

class TestRule2Wave3Length:

    def test_valid_bull_passes(self, valid_bull_pivots):
        assert WaveValidator(valid_bull_pivots).check_wave_3_length().passed

    def test_valid_bear_passes(self, valid_bear_pivots):
        assert WaveValidator(valid_bear_pivots).check_wave_3_length().passed

    def test_w3_shorter_than_w1_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=14_500,                        # W3=2700 < W1=3500
                       P4=13_500, P5=17_000)
        assert not WaveValidator(p).check_wave_3_length().passed

    def test_w3_shorter_than_w5_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=14_000,                        # W3=2200
                       P4=12_000, P5=18_000)             # W5=6000 > W3
        assert not WaveValidator(p).check_wave_3_length().passed

    def test_w5_shortest_is_valid(self):
        """W5 is shortest — W3 is not shortest → valid."""
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=18_200, P4=16_000,
                       P5=17_500)                        # W5=1500 — shortest
        assert WaveValidator(p).check_wave_3_length().passed

    def test_w3_does_not_break_w1_high_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=13_000,                        # P3 < P1 — no breakout
                       P4=12_000, P5=15_000)
        assert not WaveValidator(p).check_wave_3_length().passed

    def test_detail_contains_lengths(self, valid_bull_pivots):
        r = WaveValidator(valid_bull_pivots).check_wave_3_length()
        assert "W1=" in r.detail and "W3=" in r.detail and "W5=" in r.detail


# =============================================================================
# SECTION 6: Rule 3 — Wave 4 no overlap
# =============================================================================

class TestRule3Wave4Overlap:

    def test_valid_bull_passes(self, valid_bull_pivots):
        assert WaveValidator(valid_bull_pivots).check_wave_4_overlap().passed

    def test_valid_bear_passes(self, valid_bear_pivots):
        assert WaveValidator(valid_bear_pivots).check_wave_4_overlap().passed

    def test_bull_w4_below_p1_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=18_200, P4=13_000,             # P4 < P1 — overlap
                       P5=20_000)
        assert not WaveValidator(p).check_wave_4_overlap().passed

    def test_bull_w4_exactly_at_p1_fails(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=18_200, P4=13_500,             # P4 == P1
                       P5=20_000)
        assert not WaveValidator(p).check_wave_4_overlap().passed

    def test_bear_w4_above_p1_fails(self):
        p = WavePivots(P0=20_000, P1=16_500, P2=18_200,
                       P3=11_800, P4=17_000,             # P4 > P1
                       P5=10_000)
        assert not WaveValidator(p).check_wave_4_overlap().passed

    def test_p4_one_unit_above_p1_passes(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=18_200, P4=13_501,             # just above P1
                       P5=20_000)
        assert WaveValidator(p).check_wave_4_overlap().passed

    def test_detail_shows_overlap_status(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=11_800,
                       P3=18_200, P4=13_000, P5=20_000)
        r = WaveValidator(p).check_wave_4_overlap()
        assert "YES" in r.detail or "NO" in r.detail


# =============================================================================
# SECTION 7: is_valid_impulse() master method
# =============================================================================

class TestIsValidImpulse:

    def test_all_rules_pass_bull(self, valid_bull_pivots):
        assert WaveValidator(valid_bull_pivots).is_valid_impulse().is_valid

    def test_all_rules_pass_bear(self, valid_bear_pivots):
        assert WaveValidator(valid_bear_pivots).is_valid_impulse().is_valid

    def test_single_rule_fail_invalidates(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=9_500,
                       P3=18_200, P4=16_000, P5=20_000)
        assert not WaveValidator(p).is_valid_impulse().is_valid

    def test_result_has_three_rules(self, valid_bull_pivots):
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        assert len(result.rules) == 3

    def test_fib_conformance_attached(self, valid_bull_pivots):
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        assert isinstance(result.fib, FibConformance)

    def test_pivots_attached(self, valid_bull_pivots):
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        assert result.pivots is valid_bull_pivots

    def test_failed_rules_empty_when_valid(self, valid_bull_pivots):
        assert WaveValidator(valid_bull_pivots).is_valid_impulse().failed_rules() == []

    def test_failed_rules_returns_violations(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=9_500,
                       P3=18_200, P4=16_000, P5=20_000)
        failed = WaveValidator(p).is_valid_impulse().failed_rules()
        assert len(failed) >= 1
        assert any("Rule-1" in r.rule_name for r in failed)

    def test_rules_1_and_3_fail_simultaneously(self):
        p = WavePivots(P0=10_000, P1=13_500, P2=9_500,   # Rule-1
                       P3=18_200, P4=12_500, P5=20_000)  # Rule-3
        failed_names = {r.rule_name for r in WaveValidator(p).is_valid_impulse().failed_rules()}
        assert "Rule-1: W2 Retracement Bound" in failed_names
        assert "Rule-3: W4 No Overlap with W1" in failed_names

    def test_summary_contains_valid_keyword(self, valid_bull_pivots):
        assert "VALID" in WaveValidator(valid_bull_pivots).is_valid_impulse().summary()

    def test_summary_contains_p0_price(self, valid_bull_pivots):
        assert "10000.00" in WaveValidator(valid_bull_pivots).is_valid_impulse().summary()

    def test_summary_contains_wave_lengths(self, valid_bull_pivots):
        s = WaveValidator(valid_bull_pivots).is_valid_impulse().summary()
        assert "W1=" in s and "W3=" in s


# =============================================================================
# SECTION 8: FibConformance
# =============================================================================

class TestFibConformance:

    def test_w2_in_zone_for_fixture(self, valid_bull_pivots):
        """W2 retraces 48.6% — inside the 38.2%–88.6% ideal zone."""
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        assert result.fib.wave2_in_zone is True

    def test_w4_in_zone_for_fixture(self, valid_bull_pivots):
        """W4 retraces 34.4% — inside the 23.6%–50.0% ideal zone."""
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        assert result.fib.wave4_in_zone is True

    def test_w2_outside_zone_when_too_shallow(self):
        """W2 only 10% retrace → outside 38.2%–88.6% zone."""
        p = WavePivots(P0=10_000, P1=13_500, P2=13_150,  # ~10% retrace
                       P3=18_200, P4=16_000, P5=20_000)
        result = WaveValidator(p).is_valid_impulse()
        assert result.fib.wave2_in_zone is False

    def test_fib_summary_is_str(self, valid_bull_pivots):
        result = WaveValidator(valid_bull_pivots).is_valid_impulse()
        s = result.fib.summary()
        assert isinstance(s, str)
        assert "Wave 2" in s and "Wave 4" in s


# =============================================================================
# SECTION 9: validate_impulse convenience factory
# =============================================================================

class TestValidateImpulseFactory:

    def test_returns_validation_result(self):
        r = validate_impulse(10_000, 13_500, 11_800, 18_200, 16_000, 20_000)
        assert isinstance(r, ValidationResult)

    def test_valid_case(self):
        assert validate_impulse(10_000, 13_500, 11_800, 18_200, 16_000, 20_000).is_valid

    def test_invalid_case(self):
        assert not validate_impulse(10_000, 13_500, 9_500, 18_200, 16_000, 20_000).is_valid

    def test_custom_fib_tolerance(self):
        r = validate_impulse(10_000, 13_500, 11_800, 18_200, 16_000, 20_000,
                             fib_tolerance_pct=1.0)
        assert isinstance(r, ValidationResult)

    def test_negative_price_raises(self):
        with pytest.raises(ValueError):
            validate_impulse(-1, 13_500, 11_800, 18_200, 16_000, 20_000)


# =============================================================================
# SECTION 10: Edge cases and numerical precision
# =============================================================================

class TestEdgeCases:

    def test_very_small_prices(self):
        """Altcoin prices like 0.000012 USDT."""
        p = WavePivots(P0=0.000010, P1=0.000014, P2=0.000012,
                       P3=0.000020, P4=0.000016, P5=0.000025)
        assert WaveValidator(p).is_valid_impulse().is_valid

    def test_very_large_prices(self):
        """BTC at $500k+."""
        p = WavePivots(P0=500_000, P1=650_000, P2=580_000,
                       P3=850_000, P4=750_000, P5=950_000)
        assert WaveValidator(p).is_valid_impulse().is_valid

    def test_retracement_ratios_cardinality(self):
        assert len(RETRACEMENT_RATIOS) == 6

    def test_extension_ratios_cardinality(self):
        assert len(EXTENSION_RATIOS) == 9

    def test_retracement_ratios_in_0_1(self):
        for r in RETRACEMENT_RATIOS:
            assert 0 < r < 1, f"{r} out of (0,1)"

    def test_extension_ratios_gte_1(self):
        for r in EXTENSION_RATIOS:
            assert r >= 1.0, f"{r} < 1.0"

    def test_wave3_key_ratios_cardinality(self):
        assert len(WAVE3_KEY_RATIOS) == 2

    def test_wave4_key_ratios_cardinality(self):
        assert len(WAVE4_KEY_RATIOS) == 2

    def test_wave5_target_ratios_cardinality(self):
        assert len(WAVE5_TARGET_RATIOS) == 3

    def test_fiblevel_is_frozen(self, bull_fib):
        lv = bull_fib.retracement_levels()[0]
        with pytest.raises((AttributeError, TypeError)):
            lv.price = 0.0  # type: ignore[misc]

    def test_wavepivots_is_frozen(self, valid_bull_pivots):
        with pytest.raises((AttributeError, TypeError)):
            valid_bull_pivots.P0 = 99_999  # type: ignore[misc]
