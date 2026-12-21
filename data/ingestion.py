"""
data/ingestion.py
-----------------
Layer 1 — Data Ingestion  (v2: ffill repair + outlier detection)

Bug fixes in this version
--------------------------
BUG-1 (CRITICAL — Phantom Pivot):
  The previous version used ``dropna()`` + ``df[prices > 0]`` to remove
  corrupt candles.  Dropping rows breaks the ZigZag algorithm because it
  creates a timestamp gap that the detector interprets as a genuine price
  move.  When Binance Sandbox returned a corrupt candle with close=0, the
  next real candle appeared to jump from ~76,000 to 1,097 (the 2017 BTC
  all-time-low that leaked through the sandbox data feed).  This generated
  a phantom P1=1,097 pivot — a fake 98.6% crash that invalidated the entire
  wave count.

  FIX: Replace corrupt OHLC values with ``ffill()`` (forward fill from the
  previous valid candle).  The repaired candle has zero net movement, so
  the ZigZag sees it as a flat bar and generates no pivot.  A ``bfill()``
  fallback handles the edge case where the very first candle is corrupt.
  Index alignment and DataFrame shape are preserved.

BUG-2 (Outlier detector — defence-in-depth):
  Even with ffill, a non-zero but implausible price could pass through
  (e.g. Binance Sandbox sending 1,097.56 instead of 0).  A MAD-based
  outlier detector flags candles whose OHLC values deviate more than
  ``outlier_zscore_threshold`` × MAD from the rolling median of the series.
  Flagged candles are repaired by ffill, not dropped.

BUG-3 (Empty-DataFrame crash in build_close_price_map):
  When ``limit=1`` is requested and the single returned candle is corrupt,
  the previous code called ``iloc[-1]`` on an empty DataFrame, raising
  ``IndexError``.  Fixed by guarding ``df.empty`` before access — the caller
  in main.py already wraps in try/except, but the guard prevents the
  misleading stack trace.

Design decisions
----------------
* REPAIR over DROP: All corrupted rows are healed in place.  The output
  DataFrame always has the same number of rows as the raw API response
  (minus exact timestamp duplicates, which remain dropped).
* Volume is NOT outlier-filtered: zero volume is legitimate on thin
  markets and weekends.  Only OHLC prices are screened.
* The outlier threshold defaults to 20× MAD (very conservative) to avoid
  false positives on legitimate volatile assets.

DataFrame schema (unchanged)
----------------------------
  timestamp : pd.Timestamp (UTC)
  open      : float64
  high      : float64
  low       : float64
  close     : float64
  volume    : float64
  symbol    : str
  timeframe : str
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import ccxt
import numpy as np
import pandas as pd

from config.settings import Settings
from utils.logger import get_logger

log = get_logger(__name__)


# ── Custom Exceptions ──────────────────────────────────────────────────────────

class IngestionError(Exception):
    """Base exception for all data-ingestion failures."""


class ExchangeConnectionError(IngestionError):
    """Raised when the exchange cannot be reached after all retries."""


class EmptyDataError(IngestionError):
    """Raised when the exchange returns zero candles for a valid request."""


class UnsupportedTimeframeError(IngestionError):
    """Raised when the exchange does not support the requested timeframe."""


# ── DataIngestion ──────────────────────────────────────────────────────────────

class DataIngestion:
    """
    Fetches and normalises OHLCV data from a ccxt-compatible exchange.

    Parameters
    ----------
    settings : Settings
        Populated settings object (exchange ID, API keys, retry params, etc.).
    outlier_zscore_threshold : float
        How many MAD units a price must deviate from the rolling median before
        it is treated as corrupt and repaired via ffill.  Default: 20.0
        (very conservative — only catches absurd Sandbox data, not real moves).
    """

    COLUMNS: List[str] = [
        "timestamp", "open", "high", "low", "close", "volume",
        "symbol", "timeframe",
    ]
    PRICE_COLS: List[str] = ["open", "high", "low", "close"]

    def __init__(
        self,
        settings: Settings,
        outlier_zscore_threshold: float = 20.0,
    ) -> None:
        self.cfg = settings
        self._outlier_z = outlier_zscore_threshold
        self.exchange = self._build_exchange()
        self._validate_exchange()

    # ── Public API ─────────────────────────────────────────────────────────────

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: Optional[int] = None,
        since: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles for *symbol* on *timeframe*.

        Returns a clean DataFrame with the same number of rows as received
        from the exchange (minus exact duplicate timestamps).  Corrupt candles
        are repaired in place — never dropped — to preserve index alignment
        for the ZigZag pivot detector.

        Raises
        ------
        UnsupportedTimeframeError : timeframe not available on this exchange.
        ExchangeConnectionError   : exchange unreachable after all retries.
        EmptyDataError            : exchange returned zero candles.
        """
        limit = limit or self.cfg.OHLCV_LIMIT
        self._assert_timeframe_supported(timeframe)

        log.info("Fetching %s  %s  (limit=%d)", symbol, timeframe, limit)
        raw = self._fetch_with_retry(symbol, timeframe, limit, since)

        if not raw:
            raise EmptyDataError(
                f"Exchange returned 0 candles for {symbol} {timeframe}. "
                "The symbol may be delisted or the time range is in the future."
            )

        df = self._raw_to_dataframe(raw, symbol, timeframe)
        df = self._clean(df)

        # BUG-3 guard: if all candles were corrupt AND duplicates, df is empty
        if df.empty:
            raise EmptyDataError(
                f"All {len(raw)} candle(s) received for {symbol} {timeframe} "
                "were corrupt or duplicates after cleaning.  "
                "The exchange data feed may be unreliable."
            )

        log.info(
            "  ✓ %d candles | %s → %s",
            len(df),
            df["timestamp"].iloc[0].isoformat(),
            df["timestamp"].iloc[-1].isoformat(),
        )
        return df

    def fetch_multi_timeframe(
        self,
        symbol: str,
        timeframes: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch multiple timeframes for *symbol*.

        A ``RATE_LIMIT_SLEEP`` delay is inserted between each REST call to
        avoid HTTP 429 responses from the exchange.
        """
        if timeframes is None:
            timeframes = [self.cfg.SIGNAL_TIMEFRAME, self.cfg.ENTRY_TIMEFRAME]

        result: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            result[tf] = self.fetch_ohlcv(symbol, tf, limit=limit)
            time.sleep(self.cfg.RATE_LIMIT_SLEEP)

        return result

    def get_latest_price(self, symbol: str) -> float:
        """
        Return the current last-traded price via the ticker endpoint.

        Raises ExchangeConnectionError on any ccxt failure.
        """
        try:
            ticker = self.exchange.fetch_ticker(symbol)
            price = float(ticker["last"])
            log.debug("Latest price for %s: %.4f", symbol, price)
            return price
        except ccxt.BaseError as exc:
            raise ExchangeConnectionError(
                f"Could not fetch ticker for {symbol}: {exc}"
            ) from exc

    # ── Internal helpers — data pipeline ──────────────────────────────────────

    @staticmethod
    def _raw_to_dataframe(
        raw: list,
        symbol: str,
        timeframe: str,
    ) -> pd.DataFrame:
        """Convert ccxt raw OHLCV list [[ts_ms, o, h, l, c, v], …] to DataFrame."""
        df = pd.DataFrame(
            raw,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df["symbol"]    = symbol
        df["timeframe"] = timeframe
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Repair and normalise the raw OHLCV DataFrame.

        Pipeline
        --------
        1. Sort by timestamp, drop exact duplicate timestamps.
        2. Cast OHLCV to float64.
        3. Replace non-positive OHLC prices (0, negative, NaN) with NaN so
           they are invisible to forward-fill.  Volume is left untouched
           (zero volume is valid on thin markets).
        4. Statistical outlier detection: use a rolling MAD to flag candles
           with implausible prices (Binance Sandbox artefacts).
        5. Forward-fill NaN OHLC values from the previous valid candle.
        6. Backward-fill any leading NaNs (first-candle edge case).
        7. Drop any rows where NaN persists after both fills (entire series
           was corrupt — extremely rare, essentially impossible in practice).
        8. Reset integer index.
        """
        # ── Step 1: sort + deduplicate ─────────────────────────────────────
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        df = df.reset_index(drop=True)

        # ── Step 2: cast to float64 ────────────────────────────────────────
        all_numeric = ["open", "high", "low", "close", "volume"]
        df[all_numeric] = df[all_numeric].astype("float64")

        # ── Step 3: mask zero/negative/NaN OHLC prices ────────────────────
        #    Volume is excluded from this check intentionally.
        invalid_ohlc_mask = (
            df[self.PRICE_COLS].isna() |
            (df[self.PRICE_COLS] <= 0)
        ).any(axis=1)

        n_invalid = int(invalid_ohlc_mask.sum())
        if n_invalid > 0:
            log.warning(
                "%d candle(s) with zero/NaN OHLC prices found — "
                "repairing via ffill (NOT dropping).",
                n_invalid,
            )
            df.loc[invalid_ohlc_mask, self.PRICE_COLS] = np.nan

        # ── Step 4: statistical outlier detection (MAD-based) ─────────────
        #    Catches non-zero but implausible prices that pass the above mask
        #    (e.g. Binance Sandbox returning 1097.56 instead of 0 for BTC).
        df = self._repair_price_outliers(df)

        # ── Step 5: forward-fill repaired NaN prices ───────────────────────
        #    ffill propagates the LAST VALID close into the corrupt candle.
        #    Net price movement = 0 → ZigZag generates no phantom pivot.
        df[self.PRICE_COLS] = df[self.PRICE_COLS].ffill()

        # ── Step 6: backward-fill for the leading-NaN edge case ───────────
        #    If the very first N candles are all corrupt, ffill leaves them
        #    as NaN.  bfill repairs them from the first valid candle below.
        n_leading = int(df[self.PRICE_COLS].isna().any(axis=1).sum())
        if n_leading > 0:
            log.warning(
                "%d leading candle(s) still NaN after ffill — "
                "applying bfill fallback.",
                n_leading,
            )
            df[self.PRICE_COLS] = df[self.PRICE_COLS].bfill()

        # ── Step 7: final drop for any rows still entirely NaN ────────────
        #    This only fires if the ENTIRE series was corrupt (never seen
        #    in practice, but guards against it).
        before = len(df)
        df = df.dropna(subset=self.PRICE_COLS)
        if len(df) < before:
            log.error(
                "Dropped %d rows that remained NaN after ffill+bfill. "
                "The data feed for this symbol may be completely broken.",
                before - len(df),
            )

        df = df.reset_index(drop=True)
        return df[self.COLUMNS]

    def _repair_price_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect statistically implausible close prices using a rolling
        Median Absolute Deviation (MAD) z-score and replace them with NaN
        so the next ffill pass repairs them seamlessly.

        Why MAD instead of standard deviation
        --------------------------------------
        Standard deviation is sensitive to the very outliers we are trying
        to detect.  MAD is robust: one corrupt candle at 1,097 cannot inflate
        the median or MAD of a 500-bar BTC series.

        Why rolling instead of global
        ------------------------------
        A global median works well for a flat instrument, but fails for an
        asset that has genuinely moved 50%+ over the lookback window (e.g.
        BTC during a bull run).  A rolling window with ``center=True`` gives
        each candle a local reference that adapts to trend.

        Algorithm
        ---------
        For each bar i, compute:
          rolling_median = median of close[i-win:i+win]
          rolling_MAD    = median(|close[i-win:i+win] - rolling_median|)
          z_score        = |close[i] - rolling_median| / (1.4826 × rolling_MAD)

        The 1.4826 factor makes MAD-z comparable to standard-deviation z
        for normally distributed data.

        If z_score > outlier_zscore_threshold (default 20), the candle's
        OHLC values are set to NaN.  A 20-sigma event in financial returns
        is essentially impossible for any legitimate market move; the last
        genuine 10-sigma event in crypto was the May 2021 crash (~55% drop
        in three weeks, not in one candle).

        Parameters
        ----------
        df : DataFrame with PRICE_COLS already cast to float64.  Rows that
             are already NaN (from Step 3) are excluded from the computation.

        Returns
        -------
        The same DataFrame with any detected outlier rows' PRICE_COLS set
        to NaN.
        """
        if len(df) < 5 or self._outlier_z <= 0:
            # Not enough data for meaningful statistics, or detection disabled
            return df

        close = df["close"].copy()
        win = min(20, max(5, len(df) // 25))  # ~4% of window, floor=5, cap=20

        rolling_median = close.rolling(window=win, min_periods=3, center=True).median()
        rolling_mad = close.rolling(window=win, min_periods=3, center=True).apply(
            lambda x: float(np.median(np.abs(x - np.median(x)))),
            raw=True,
        )

        # Guard against MAD=0 on flat data (e.g. stablecoin with no movement)
        # Use 0.5% of the rolling median as the minimum MAD floor
        mad_floor = rolling_median.abs() * 0.005
        rolling_mad = rolling_mad.clip(lower=mad_floor)

        # Guard against division by NaN (first/last few bars may have no window)
        with np.errstate(invalid="ignore", divide="ignore"):
            z_scores = (close - rolling_median).abs() / (rolling_mad * 1.4826)

        outlier_mask = z_scores > self._outlier_z

        # Also exclude rows already NaN from Step 3 (they're not real outliers)
        already_nan  = df[self.PRICE_COLS].isna().any(axis=1)
        outlier_mask = outlier_mask & ~already_nan

        n_outliers = int(outlier_mask.sum())
        if n_outliers > 0:
            log.warning(
                "%d candle(s) detected as statistical outliers "
                "(|z| > %.1f × MAD) — repairing via ffill. "
                "Suspect values: %s",
                n_outliers,
                self._outlier_z,
                df.loc[outlier_mask, "close"].tolist(),
            )
            df.loc[outlier_mask, self.PRICE_COLS] = np.nan

        return df

    # ── Internal helpers — exchange connectivity ───────────────────────────────

    def _build_exchange(self) -> ccxt.Exchange:
        """Instantiate and configure the ccxt exchange object."""
        exchange_cls = getattr(ccxt, self.cfg.EXCHANGE_ID, None)
        if exchange_cls is None:
            raise IngestionError(
                f"'{self.cfg.EXCHANGE_ID}' is not a valid ccxt exchange ID. "
                f"Run `ccxt.exchanges` for a full list."
            )

        params: dict = {
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        }
        if self.cfg.API_KEY:
            params["apiKey"] = self.cfg.API_KEY
        if self.cfg.API_SECRET:
            params["secret"] = self.cfg.API_SECRET
        if self.cfg.SANDBOX_MODE:
            params["options"]["sandboxMode"] = True

        exchange = exchange_cls(params)

        if self.cfg.SANDBOX_MODE:
            try:
                exchange.set_sandbox_mode(True)
                log.info("Sandbox mode ENABLED on %s", self.cfg.EXCHANGE_ID)
            except AttributeError:
                log.warning(
                    "%s does not support sandbox mode — running in live mode.",
                    self.cfg.EXCHANGE_ID,
                )

        log.info("Exchange '%s' initialised.", self.cfg.EXCHANGE_ID)
        return exchange

    def _validate_exchange(self) -> None:
        """Load exchange markets and confirm OHLCV support."""
        try:
            self.exchange.load_markets()
        except ccxt.BaseError as exc:
            raise ExchangeConnectionError(
                f"Failed to load markets from {self.cfg.EXCHANGE_ID}: {exc}"
            ) from exc

        if not self.exchange.has.get("fetchOHLCV"):
            raise IngestionError(
                f"{self.cfg.EXCHANGE_ID} does not support fetchOHLCV. "
                "Choose an exchange that provides OHLCV data."
            )
        log.info(
            "Markets loaded: %d symbols available.",
            len(self.exchange.markets),
        )

    def _assert_timeframe_supported(self, timeframe: str) -> None:
        """Raise UnsupportedTimeframeError if *timeframe* is unavailable."""
        available = self.exchange.timeframes or {}
        if available and timeframe not in available:
            raise UnsupportedTimeframeError(
                f"Timeframe '{timeframe}' not supported by "
                f"{self.cfg.EXCHANGE_ID}. "
                f"Available: {sorted(available.keys())}"
            )

    def _fetch_with_retry(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        since: Optional[int],
    ) -> list:
        """
        Call exchange.fetch_ohlcv with exponential back-off on transient errors.

        Retries:   NetworkError, RequestTimeout, RateLimitExceeded
        No retry:  BadSymbol, BadRequest, AuthenticationError
        """
        last_exc: Exception = RuntimeError("Unreachable")

        for attempt in range(1, self.cfg.FETCH_RETRIES + 1):
            try:
                return self.exchange.fetch_ohlcv(
                    symbol, timeframe, since=since, limit=limit
                )

            except (ccxt.NetworkError, ccxt.RequestTimeout,
                    ccxt.RateLimitExceeded) as exc:
                wait = self.cfg.RETRY_DELAY_SECS * (2 ** (attempt - 1))
                log.warning(
                    "Attempt %d/%d failed for %s %s: %s. Retrying in %.1fs…",
                    attempt, self.cfg.FETCH_RETRIES,
                    symbol, timeframe, exc, wait,
                )
                last_exc = exc
                time.sleep(wait)

            except (ccxt.BadSymbol, ccxt.BadRequest,
                    ccxt.AuthenticationError) as exc:
                raise IngestionError(
                    f"Non-retryable error fetching {symbol} {timeframe}: {exc}"
                ) from exc

        raise ExchangeConnectionError(
            f"All {self.cfg.FETCH_RETRIES} attempts failed for "
            f"{symbol} {timeframe}: {last_exc}"
        ) from last_exc


# ── Convenience factory ────────────────────────────────────────────────────────

def build_ingestion(settings: Optional[Settings] = None) -> DataIngestion:
    """Return a DataIngestion with default or supplied settings."""
    return DataIngestion(settings or Settings())
