# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""
tests/test_ingestion.py
-----------------------
Unit + integration tests for the Data Ingestion Layer.

Run all tests:
    python -m pytest tests/test_ingestion.py -v

Run only unit tests (no network):
    python -m pytest tests/test_ingestion.py -v -m "not live"

Run live exchange tests (requires network):
    python -m pytest tests/test_ingestion.py -v -m live
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from config.settings import Settings
from data.ingestion import (
    DataIngestion,
    EmptyDataError,
    ExchangeConnectionError,
    IngestionError,
    UnsupportedTimeframeError,
    build_ingestion,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def settings() -> Settings:
    """Default settings pointed at Binance in sandbox mode."""
    cfg = Settings()
    cfg.FETCH_RETRIES = 2
    cfg.RETRY_DELAY_SECS = 0.01   # Keep unit tests fast
    return cfg


@pytest.fixture
def mock_exchange() -> MagicMock:
    """A mock ccxt exchange that returns minimal valid data."""
    ex = MagicMock()
    ex.has = {"fetchOHLCV": True}
    ex.timeframes = {"1h": "1h", "15m": "15m", "4h": "4h", "1d": "1d"}
    ex.markets = {"BTC/USDT": {}, "ETH/USDT": {}}
    # Build 10 synthetic candles starting at Unix epoch (ms)
    base_ts = 1_700_000_000_000  # ~Nov 2023
    ex.fetch_ohlcv.return_value = [
        [base_ts + i * 3_600_000, 30000 + i, 30100 + i,
         29900 + i, 30050 + i, 100.0 + i]
        for i in range(10)
    ]
    return ex


@pytest.fixture
def di(settings, mock_exchange, monkeypatch) -> DataIngestion:
    """DataIngestion wired to a mock exchange — no network calls."""
    with patch("data.ingestion.DataIngestion._build_exchange",
               return_value=mock_exchange), \
         patch("data.ingestion.DataIngestion._validate_exchange"):
        instance = DataIngestion(settings)
        instance.exchange = mock_exchange
    return instance


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame Schema Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataFrameSchema:

    def test_column_names(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert list(df.columns) == DataIngestion.COLUMNS

    def test_dtypes(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        # pandas 2.x uses datetime64[ms, UTC]; pandas 1.x uses datetime64[ns, UTC]
        # Both are timezone-aware UTC — accept either resolution.
        ts_dtype = str(df["timestamp"].dtype)
        assert ts_dtype.startswith("datetime64") and "UTC" in ts_dtype, (
            f"Expected UTC-aware datetime64 dtype, got: {ts_dtype}"
        )
        for col in ["open", "high", "low", "close", "volume"]:
            assert df[col].dtype == "float64", f"Column '{col}' is not float64"

    def test_symbol_and_timeframe_tags(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "15m")
        assert (df["symbol"] == "BTC/USDT").all()
        assert (df["timeframe"] == "15m").all()

    def test_row_count_matches_mock(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert len(df) == 10   # mock returns 10 candles

    def test_sorted_ascending(self, di):
        """Timestamps must be monotonically increasing."""
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert df["timestamp"].is_monotonic_increasing

    def test_no_null_values(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert not df.isnull().any().any()

    def test_index_reset(self, di):
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert list(df.index) == list(range(len(df)))


# ─────────────────────────────────────────────────────────────────────────────
# Data Cleaning Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDataCleaning:

    def test_ffill_repairs_zero_price_candles(self, di, mock_exchange):
        """
        BUG-1 fix: zero-price candles are REPAIRED via ffill, not dropped.

        Old behaviour (WRONG): drop the row → index gap → phantom ZigZag pivot.
        New behaviour (CORRECT): replace with previous valid candle → zero
        net movement → no phantom pivot.

        The DataFrame must still have 2 rows after cleaning.
        The repaired candle's OHLC must equal the previous candle's values.
        """
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts,             100, 110, 95, 105, 20],  # good
            [base_ts + 3_600_000, 0,   0,   0,   0,  0],  # corrupt: open=0
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        # Row count PRESERVED (not dropped)
        assert len(df) == 2, (
            "Corrupt candle must be REPAIRED (not dropped) to preserve index alignment"
        )
        # Repaired candle takes previous valid OHLC values via ffill
        assert df.iloc[1]["open"]  == 100.0
        assert df.iloc[1]["close"] == 105.0

    def test_ffill_zero_price_preserves_row_count(self, di, mock_exchange):
        """Row count is unchanged when a zero-price candle is repaired."""
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts,               100, 110, 95, 100, 20],
            [base_ts + 3_600_000,   0,   0,   0,   0,  0],   # corrupt
            [base_ts + 7_200_000,   102, 112, 97, 102, 22],
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert len(df) == 3

    def test_bfill_repairs_first_candle_zero(self, di, mock_exchange):
        """
        When the FIRST candle is corrupt (no prior candle to ffill from),
        bfill must be applied as a fallback.
        """
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts,             0,   0,   0,   0,   0],  # corrupt first candle
            [base_ts + 3_600_000, 100, 110, 95, 105, 20],  # good
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert len(df) == 2
        # bfill gives the first candle the values of the second
        assert df.iloc[0]["close"] == 105.0

    def test_nan_open_repaired_via_ffill(self, di, mock_exchange):
        """
        BUG-1 fix for NaN: NaN OHLC prices are forward-filled, not dropped.
        The DataFrame retains both rows.
        """
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts,             100, 110, 95, 105, 20],
            [base_ts + 3_600_000, None, None, None, None, 15],  # NaN OHLC
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        # Both rows present (not dropped)
        assert len(df) == 2
        # Repaired row gets previous valid values
        assert df.iloc[1]["close"] == 105.0

    def test_drops_duplicate_timestamps(self, di, mock_exchange):
        """Exact timestamp duplicates are still dropped (correct behaviour)."""
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts, 100, 110, 95, 105, 20],
            [base_ts, 100, 110, 95, 105, 20],  # exact duplicate
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert len(df) == 1

    def test_volume_zero_is_not_repaired(self, di, mock_exchange):
        """
        Volume=0 is legitimate (e.g. weekend trading, thin markets).
        It must NOT be treated as corrupt and must NOT be forward-filled.
        """
        base_ts = 1_700_000_000_000
        mock_exchange.fetch_ohlcv.return_value = [
            [base_ts,             100, 110, 95, 105, 50],
            [base_ts + 3_600_000, 102, 112, 97, 107, 0],   # zero volume — valid
        ]
        df = di.fetch_ohlcv("BTC/USDT", "1h")
        assert len(df) == 2
        # Volume zero is preserved as-is
        assert df.iloc[1]["volume"] == 0.0

    def test_mad_outlier_detection_repairs_implausible_price(self, di, mock_exchange):
        """
        BUG-1 (defence-in-depth): a non-zero but implausible price
        (e.g. Binance Sandbox returning 1097 for BTC) is caught by the MAD
        outlier detector and forward-filled.

        We inject 20 candles at ~76,000 with a single candle at 1,097
        (98.5% below the median) and verify:
        - The DataFrame has 20 rows (no drop).
        - The outlier candle's close is set to the previous candle's close
          (~76,000), not 1,097.
        """
        base_ts  = 1_700_000_000_000
        good_val = 76_000.0
        bad_val  = 1_097.56   # Binance Sandbox artefact

        # 10 good candles, 1 corrupt, 9 more good
        raw = [
            [base_ts + i * 3_600_000, good_val, good_val + 100, good_val - 100,
             good_val, 100.0]
            for i in range(10)
        ]
        raw.append([base_ts + 10 * 3_600_000, bad_val, bad_val + 5,
                     bad_val - 5, bad_val, 50.0])
        raw += [
            [base_ts + (11 + i) * 3_600_000, good_val, good_val + 100,
             good_val - 100, good_val, 100.0]
            for i in range(9)
        ]
        mock_exchange.fetch_ohlcv.return_value = raw

        # Use a lower outlier threshold so it triggers on synthetic data

        from data.ingestion import DataIngestion
        cfg = di.cfg
        di_sensitive = DataIngestion.__new__(DataIngestion)
        di_sensitive.cfg = cfg
        di_sensitive._outlier_z = 5.0  # more sensitive threshold for test
        di_sensitive.exchange = di.exchange

        df = di_sensitive._clean(di._raw_to_dataframe(raw, "BTC/USDT", "1h"))

        assert len(df) == 20, "Row count must be preserved (no drops)"
        # The outlier candle (index 10) should be repaired to ~76,000
        repaired_close = df.iloc[10]["close"]
        assert repaired_close > 70_000, (
            f"Outlier close {repaired_close} should be ~76,000 after ffill, "
            f"not 1,097"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Error Handling Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestErrorHandling:

    def test_empty_response_raises(self, di, mock_exchange):
        mock_exchange.fetch_ohlcv.return_value = []
        with pytest.raises(EmptyDataError, match="0 candles"):
            di.fetch_ohlcv("BTC/USDT", "1h")

    def test_unsupported_timeframe_raises(self, di):
        with pytest.raises(UnsupportedTimeframeError, match="5m"):
            di.fetch_ohlcv("BTC/USDT", "5m")   # not in mock timeframes

    def test_network_error_retries_then_raises(self, di, mock_exchange, settings):
        import ccxt
        mock_exchange.fetch_ohlcv.side_effect = ccxt.NetworkError("timeout")
        with pytest.raises(ExchangeConnectionError, match="attempts failed"):
            di.fetch_ohlcv("BTC/USDT", "1h")
        # Should have retried FETCH_RETRIES times
        assert mock_exchange.fetch_ohlcv.call_count == settings.FETCH_RETRIES

    def test_bad_symbol_does_not_retry(self, di, mock_exchange):
        import ccxt
        mock_exchange.fetch_ohlcv.side_effect = ccxt.BadSymbol("unknown pair")
        with pytest.raises(IngestionError):
            di.fetch_ohlcv("FAKE/USDT", "1h")
        assert mock_exchange.fetch_ohlcv.call_count == 1   # no retry


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Timeframe Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMultiTimeframe:

    def test_returns_both_timeframes(self, di):
        frames = di.fetch_multi_timeframe("BTC/USDT", ["1h", "15m"])
        assert set(frames.keys()) == {"1h", "15m"}
        for _tf, df in frames.items():
            assert isinstance(df, pd.DataFrame)
            assert len(df) > 0

    def test_default_timeframes_from_settings(self, di, settings):
        frames = di.fetch_multi_timeframe("BTC/USDT")
        assert settings.SIGNAL_TIMEFRAME in frames
        assert settings.ENTRY_TIMEFRAME in frames

    def test_each_frame_has_correct_tag(self, di):
        frames = di.fetch_multi_timeframe("BTC/USDT", ["1h", "15m"])
        assert (frames["1h"]["timeframe"] == "1h").all()
        assert (frames["15m"]["timeframe"] == "15m").all()


# ─────────────────────────────────────────────────────────────────────────────
# Factory Function
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildIngestion:

    def test_factory_returns_ingestion_instance(self, monkeypatch):
        """build_ingestion() should construct a DataIngestion without crashing."""
        with patch("data.ingestion.DataIngestion._build_exchange",
                   return_value=MagicMock(
                       has={"fetchOHLCV": True},
                       timeframes={"1h": "1h"},
                       markets={}
                   )), \
             patch("data.ingestion.DataIngestion._validate_exchange"):
            di = build_ingestion()
        assert isinstance(di, DataIngestion)


# ─────────────────────────────────────────────────────────────────────────────
# Live Exchange Test (skipped unless --live flag or "live" marker)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.live
class TestLiveExchange:
    """
    These tests make REAL network calls to Binance (public endpoints only).
    Skipped in normal CI runs — enable with:  pytest -m live
    """

    @pytest.fixture
    def live_di(self) -> DataIngestion:
        cfg = Settings()
        cfg.EXCHANGE_ID = "binance"
        cfg.SANDBOX_MODE = False   # public data — no auth needed
        cfg.API_KEY = ""
        cfg.API_SECRET = ""
        return DataIngestion(cfg)

    def test_live_fetch_btc_1h(self, live_di):
        df = live_di.fetch_ohlcv("BTC/USDT", "1h", limit=10)
        assert len(df) == 10
        assert df["close"].iloc[-1] > 0

    def test_live_fetch_multi_timeframe(self, live_di):
        frames = live_di.fetch_multi_timeframe("BTC/USDT", ["1h", "15m"],
                                               limit=5)
        assert len(frames["1h"]) == 5
        assert len(frames["15m"]) == 5

    def test_live_latest_price(self, live_di):
        price = live_di.get_latest_price("BTC/USDT")
        assert price > 0
