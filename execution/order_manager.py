# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
execution/order_manager.py
--------------------------
Layer 3 — Execution Layer

Handles all authenticated interaction with the exchange: placing limit entry
orders, attaching stop-loss and take-profit legs, querying order status, and
cancelling open orders.

Security model
--------------
API credentials are read exclusively from environment variables (or a .env
file loaded by ``config/settings.py``).  They are NEVER accepted as function
arguments or stored in any log output.

Order flow for ``execute_wave_setup()``
---------------------------------------
1.  ``RiskManager.calculate_position_size()`` is called first.  If it raises,
    no exchange call is made.
2.  A limit entry order is placed at ``setup.entry_zone_low`` (BULLISH) or
    ``setup.entry_zone_high`` (BEARISH).
3.  Stop-loss and take-profit prices are computed and attached via the
    exchange's ``params`` dict in the same ``create_order`` call.
4.  All three prices (entry, SL, TP) are precision-rounded before submission.
5.  The full response is wrapped in an ``OrderTicket`` dataclass and returned.

SL/TP attachment strategy
--------------------------
The ccxt unified API supports attaching SL/TP to the primary order via the
``params`` dict using the ``stopLoss`` and ``takeProfit`` keys.  This is
supported natively by Binance Futures, OKX, Bybit, and others.

For spot exchanges that do NOT support attached SL/TP, ``OrderManager``
falls back to placing the SL/TP as separate ``STOP_LOSS_LIMIT`` and
``TAKE_PROFIT_LIMIT`` orders immediately after the primary fill.  The
fallback is controlled by the ``sltp_mode`` constructor parameter.

Take-profit target
------------------
The 1.618× Fibonacci extension of Wave 1 (projected from P2) is used as
the primary take-profit level, consistent with course notes pages 11–13.
This is computed directly from ``DetectedSetup.pivot_prices`` using
``FibonacciLevels`` from Layer 2.

Error-handling strategy
-----------------------
  ccxt.NetworkError / RequestTimeout   → Retry up to ``max_retries`` times
                                          with exponential back-off.
  ccxt.RateLimitExceeded               → Sleep then retry (same budget).
  ccxt.InsufficientFunds               → Reject immediately; no retry.
  ccxt.InvalidOrder                    → Reject immediately; log full detail.
  ccxt.ExchangeError                   → Reject immediately; log full detail.
  ccxt.AuthenticationError             → Fatal; raises ExecutionError.
  RiskValidationError                  → Reject; no exchange call made.

Public API
----------
    from execution.order_manager import OrderManager, OrderManagerConfig
    from config.settings import Settings

    cfg = Settings()
    om  = OrderManager(cfg)

    # Execute a full wave setup (entry + SL + TP):
    ticket = om.execute_wave_setup(setup, balance=10_000.0)
    print(ticket.summary())

    # Cancel an open order:
    om.cancel_order(order_id='12345', symbol='BTC/USDT')

    # Fetch current order status:
    status = om.get_order_status(order_id='12345', symbol='BTC/USDT')
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional

import ccxt

from config.settings import Settings
from engine.fibonacci import FibonacciLevels
from engine.pattern_detector import DetectedSetup
from risk.risk_manager import PositionSize, RiskManager
from utils.logger import get_logger

log = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

#: Primary TP ratio from course notes (p.11–13, starred Wave 3 key level).
TP_FIB_RATIO: float = 1.618

#: Fallback TP ratio if the primary cannot be computed.
TP_FIB_FALLBACK: float = 1.272

# ── Custom Exceptions ──────────────────────────────────────────────────────────

class ExecutionError(Exception):
    """
    Raised when an order cannot be placed due to an unrecoverable error.

    Attributes
    ----------
    reason : Short machine-readable code (e.g. "INSUFFICIENT_FUNDS").
    detail : Full human-readable explanation.
    """

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"[{reason}] {detail}")


class OrderRetryExhaustedError(ExecutionError):
    """Raised when all retry attempts for a transient error are exhausted."""


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class OrderManagerConfig:
    """
    Fine-grained configuration for the OrderManager.

    Parameters
    ----------
    sltp_mode : "attached" | "separate"
        How stop-loss and take-profit orders are submitted.

        "attached"  (default) — SL and TP are passed inside the ``params``
                    dict of the primary entry order.  Supported by Binance
                    Futures, Bybit, OKX, and most derivatives exchanges.
                    One API call, atomic from the exchange's perspective.

        "separate"  — After the primary entry order is placed, two additional
                    stop orders (STOP_LOSS_LIMIT + TAKE_PROFIT_LIMIT) are
                    submitted as independent orders.  Use this for spot
                    exchanges (e.g. Binance Spot) or when "attached" is
                    rejected by the exchange.

    max_retries : int
        Number of retry attempts for transient errors (NetworkError,
        RequestTimeout, RateLimitExceeded).  Default: 3.

    retry_delay_secs : float
        Base delay for exponential back-off between retries.  The actual wait
        on attempt N is ``retry_delay_secs * (2 ** (N-1))``.  Default: 2.0.

    dry_run : bool
        If True, ALL exchange API calls are skipped and a synthetic
        OrderTicket is returned.  Use during development and testing to
        exercise the full pipeline without touching live markets.
        Default: False.

    price_buffer_pct : float
        A small buffer added to entry, SL, and TP prices to account for
        precision rounding and bid/ask spread slippage.
        For limit entries: 0.0 (exact levels, default).
        Increase slightly (e.g. 0.0005 = 0.05%) for tighter fills on fast
        markets.  Default: 0.0.
    """

    sltp_mode        : Literal["attached", "separate"] = "attached"
    max_retries      : int   = 3
    retry_delay_secs : float = 2.0
    dry_run          : bool  = False
    price_buffer_pct : float = 0.0

    def __post_init__(self) -> None:
        if self.sltp_mode not in ("attached", "separate"):
            raise ValueError(
                f"sltp_mode must be 'attached' or 'separate', "
                f"got '{self.sltp_mode}'"
            )
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.retry_delay_secs < 0:
            raise ValueError("retry_delay_secs must be >= 0")
        if not (0.0 <= self.price_buffer_pct < 0.05):
            raise ValueError(
                f"price_buffer_pct must be in [0, 0.05), "
                f"got {self.price_buffer_pct}"
            )


# ── Output dataclass ───────────────────────────────────────────────────────────

@dataclass
class OrderTicket:
    """
    A record of all orders placed for a single Elliott Wave setup.

    Attributes
    ----------
    setup            : The ``DetectedSetup`` that triggered this order.
    position_size    : The ``PositionSize`` computed by ``RiskManager``.
    entry_order      : ccxt order response dict for the limit entry.
    sl_order         : ccxt order response for the stop-loss (may be None if
                       attached mode was used or if placement failed partially).
    tp_order         : ccxt order response for the take-profit (same caveat).
    take_profit_price: Computed 1.618 extension TP price.
    entry_price_used : Actual price submitted for the entry order.
    dry_run          : True if this ticket was generated in dry-run mode.
    placed_at        : ISO-8601 UTC timestamp when the ticket was created.
    """

    setup             : DetectedSetup
    position_size     : PositionSize
    entry_order       : Dict[str, Any]
    sl_order          : Optional[Dict[str, Any]]
    tp_order          : Optional[Dict[str, Any]]
    take_profit_price : float
    entry_price_used  : float
    dry_run           : bool
    placed_at         : str

    @property
    def entry_order_id(self) -> Optional[str]:
        """Exchange-assigned ID for the entry order."""
        return self.entry_order.get("id") if self.entry_order else None

    @property
    def sl_order_id(self) -> Optional[str]:
        """Exchange-assigned ID for the stop-loss order."""
        return self.sl_order.get("id") if self.sl_order else None

    @property
    def tp_order_id(self) -> Optional[str]:
        """Exchange-assigned ID for the take-profit order."""
        return self.tp_order.get("id") if self.tp_order else None

    def risk_reward(self) -> float:
        """R:R ratio using TP price and position_size stop distance."""
        return self.position_size.risk_reward(self.take_profit_price)

    def summary(self) -> str:
        """Compact multi-line log-friendly summary of the placed ticket."""
        dr_tag = "  [DRY-RUN]" if self.dry_run else ""
        rr     = self.risk_reward()
        lines = [
            "╔" + "═" * 60 + "╗",
            f"║  ORDER TICKET{dr_tag}",
            f"║  Symbol    : {self.setup.symbol}  [{self.setup.direction}]"
            f"  {self.setup.timeframe}",
            f"║  Placed at : {self.placed_at}",
            "╠" + "═" * 60 + "╣",
            f"║  Entry     : {self.entry_price_used:.4f}  "
            f"(id={self.entry_order_id})",
            f"║  Stop Loss : {self.position_size.stop_loss_price:.4f}  "
            f"({self.position_size.stop_distance_pct * 100:.2f}% away)",
            f"║  Take Prof : {self.take_profit_price:.4f}  "
            f"(1.618 Fib ext)  R:R={rr:.2f}",
            "╠" + "═" * 60 + "╣",
            f"║  Quantity  : {self.position_size.quantity:.6f}",
            f"║  Notional  : ${self.position_size.notional_value:.2f}",
            f"║  $ at Risk : ${self.position_size.dollar_risk:.2f} "
            f"({self.position_size.risk_pct_used * 100:.2f}%)",
            "╚" + "═" * 60 + "╝",
        ]
        return "\n".join(lines)


# ── OrderManager ───────────────────────────────────────────────────────────────

class OrderManager:
    """
    Executes Elliott Wave trading setups via authenticated ccxt API calls.

    Orchestrates:
      * RiskManager for position sizing
      * FibonacciLevels for TP price computation
      * ccxt for order placement, cancellation, and status queries
      * Retry logic for transient errors

    Parameters
    ----------
    settings : Settings
        Provides EXCHANGE_ID, API_KEY, API_SECRET, SANDBOX_MODE, and all
        risk parameters.  Credentials are read from env vars inside Settings.
    om_config : OrderManagerConfig
        Fine-grained execution options (sltp_mode, dry_run, retries…).
        Defaults to ``OrderManagerConfig()`` if not provided.
    """

    def __init__(
        self,
        settings: Settings,
        om_config: Optional[OrderManagerConfig] = None,
    ) -> None:
        self.cfg    = settings
        self.om_cfg = om_config or OrderManagerConfig()
        self.risk   = RiskManager(settings)
        self.exchange = self._build_exchange()

        mode_tag = "[DRY-RUN] " if self.om_cfg.dry_run else ""
        log.info(
            "%sOrderManager ready: exchange=%s  sandbox=%s  sltp=%s",
            mode_tag,
            self.cfg.EXCHANGE_ID,
            self.cfg.SANDBOX_MODE,
            self.om_cfg.sltp_mode,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Primary public method
    # ═══════════════════════════════════════════════════════════════════════

    def execute_wave_setup(
        self,
        setup: DetectedSetup,
        balance: float,
        market_info: Optional[Dict[str, Any]] = None,
    ) -> OrderTicket:
        """
        Execute the full entry + SL + TP order sequence for a detected setup.

        Sequence
        --------
        1. Compute take-profit price from the 1.618 Fib extension of Wave 1.
        2. Call ``RiskManager.calculate_position_size()`` — raises
           ``RiskValidationError`` on failure (no exchange call is made).
        3. Precision-round all prices to exchange standards.
        4. Place the limit entry order.
        5. Attach SL/TP in the same call (``sltp_mode="attached"``) or as
           follow-up orders (``sltp_mode="separate"``).
        6. Return an ``OrderTicket`` with all order IDs and a full summary.

        Parameters
        ----------
        setup       : ``DetectedSetup`` from the Pattern Detector.
        balance     : Current free account balance in quote currency (USDT).
        market_info : Optional ccxt market dict for precision + lot-size
                      constraints.  If None, exchange.market() is called
                      automatically to fetch it.

        Returns
        -------
        OrderTicket  — Full record of placed orders.

        Raises
        ------
        RiskValidationError     — Sizing failed before any exchange call.
        ExecutionError          — Order rejected by the exchange.
        OrderRetryExhaustedError— All retries exhausted for transient error.
        """
        symbol = setup.symbol
        log.info(
            "Executing %s %s setup for %s  (P0=%.4f P4=%.4f SL=%.4f)",
            setup.direction, setup.timeframe, symbol,
            setup.pivot_prices[0], setup.pivot_prices[4],
            setup.stop_loss_price,
        )

        # ── Step 1: Compute take-profit price (1.618 Fib extension) ─────────
        take_profit_price = self._compute_take_profit(setup)
        log.info(
            "[%s] TP target (1.618 ext): %.4f", symbol, take_profit_price
        )

        # ── Step 2: Determine entry price and fetch market info ─────────────
        entry_price = self._determine_entry_price(setup)

        if market_info is None and not self.om_cfg.dry_run:
            market_info = self._fetch_market_info(symbol)

        # ── Step 3: Size the position ────────────────────────────────────────
        # RiskValidationError propagates to the caller — no order is placed.
        position_size = self.risk.calculate_position_size(
            account_balance=balance,
            entry_price=entry_price,
            stop_loss_price=setup.stop_loss_price,
            symbol=symbol,
            market_info=market_info,
        )

        # ── Step 4: Precision-round prices ───────────────────────────────────
        entry_price_rounded = self._round_price(entry_price, market_info)
        sl_price_rounded    = self._round_price(setup.stop_loss_price, market_info)
        tp_price_rounded    = self._round_price(take_profit_price, market_info)

        log.info(
            "[%s] Order prices — entry=%.4f  SL=%.4f  TP=%.4f  qty=%.6f",
            symbol,
            entry_price_rounded, sl_price_rounded, tp_price_rounded,
            position_size.quantity,
        )

        # ── Step 5: Place orders ─────────────────────────────────────────────
        side = "buy" if setup.direction == "BULLISH" else "sell"

        if self.om_cfg.sltp_mode == "attached":
            entry_order, sl_order, tp_order = self._place_attached(
                symbol=symbol,
                side=side,
                quantity=position_size.quantity,
                entry_price=entry_price_rounded,
                sl_price=sl_price_rounded,
                tp_price=tp_price_rounded,
            )
        else:
            entry_order, sl_order, tp_order = self._place_separate(
                symbol=symbol,
                side=side,
                quantity=position_size.quantity,
                entry_price=entry_price_rounded,
                sl_price=sl_price_rounded,
                tp_price=tp_price_rounded,
            )

        # ── Step 6: Build and return ticket ──────────────────────────────────
        import datetime
        ticket = OrderTicket(
            setup=setup,
            position_size=position_size,
            entry_order=entry_order,
            sl_order=sl_order,
            tp_order=tp_order,
            take_profit_price=tp_price_rounded,
            entry_price_used=entry_price_rounded,
            dry_run=self.om_cfg.dry_run,
            placed_at=datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
        )

        log.info(
            "Order ticket created for %s: entry_id=%s  R:R=%.2f",
            symbol, ticket.entry_order_id, ticket.risk_reward(),
        )
        log.info(ticket.summary())
        return ticket

    # ── Order management helpers ───────────────────────────────────────────────

    def cancel_order(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """
        Cancel an open order by its exchange-assigned ID.

        Parameters
        ----------
        order_id : str  — The ``id`` field from a previous order response.
        symbol   : str  — Trading pair (e.g. "BTC/USDT").

        Returns
        -------
        Dict  — Raw ccxt cancellation response.

        Raises
        ------
        ExecutionError  — If the exchange rejects the cancellation.
        """
        log.info("Cancelling order id=%s for %s", order_id, symbol)

        if self.om_cfg.dry_run:
            log.info("[DRY-RUN] Cancel skipped for order id=%s", order_id)
            return {"id": order_id, "status": "canceled", "dry_run": True}

        try:
            response = self._call_with_retry(
                self.exchange.cancel_order, order_id, symbol
            )
            log.info(
                "Order %s cancelled: status=%s",
                order_id, response.get("status", "unknown"),
            )
            return response
        except ccxt.OrderNotFound as exc:
            raise ExecutionError(
                "ORDER_NOT_FOUND",
                f"Order {order_id} not found on {self.cfg.EXCHANGE_ID}. "
                "It may have already been filled or cancelled.",
            ) from exc

    def get_order_status(self, order_id: str, symbol: str) -> Dict[str, Any]:
        """
        Fetch the current status of an order.

        Returns the raw ccxt order dict (keys: id, status, filled,
        remaining, average, …).

        Raises
        ------
        ExecutionError  — If the order cannot be retrieved.
        """
        log.debug("Fetching status for order id=%s %s", order_id, symbol)

        if self.om_cfg.dry_run:
            return {"id": order_id, "status": "open", "dry_run": True}

        try:
            order = self._call_with_retry(
                self.exchange.fetch_order, order_id, symbol
            )
            log.debug(
                "Order %s: status=%s  filled=%.6f  remaining=%.6f",
                order_id,
                order.get("status", "?"),
                order.get("filled", 0),
                order.get("remaining", 0),
            )
            return order
        except ccxt.OrderNotFound as exc:
            raise ExecutionError(
                "ORDER_NOT_FOUND",
                f"Order {order_id} not found on {self.cfg.EXCHANGE_ID}.",
            ) from exc

    # ═══════════════════════════════════════════════════════════════════════
    # Internal — order placement strategies
    # ═══════════════════════════════════════════════════════════════════════

    def _place_attached(
        self,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
    ) -> tuple[Dict, Optional[Dict], Optional[Dict]]:
        """
        Place a limit order with SL and TP attached via the ``params`` dict.

        This is the preferred method for Binance Futures, Bybit, and OKX.
        The exchange is responsible for placing and managing the conditional
        orders — they trigger even if our process goes offline.

        ccxt ``params`` structure (exchange-specific):
          Binance Futures:
            params = {
                'stopLoss':   {'type': 'STOP_MARKET',        'stopPrice': sl_price},
                'takeProfit': {'type': 'TAKE_PROFIT_MARKET', 'stopPrice': tp_price},
            }
          OKX:
            params = {
                'slTriggerPx': sl_price, 'slOrdPx': sl_price,
                'tpTriggerPx': tp_price, 'tpOrdPx': tp_price,
            }
          Bybit:
            params = {'stopLoss': sl_price, 'takeProfit': tp_price}
        """
        sl_type = "STOP_MARKET"
        tp_type = "TAKE_PROFIT_MARKET"

        params: Dict[str, Any] = {
            "stopLoss": {
                "type":      sl_type,
                "stopPrice": sl_price,
            },
            "takeProfit": {
                "type":      tp_type,
                "stopPrice": tp_price,
            },
        }

        log.info(
            "[%s] Placing LIMIT %s %.6f @ %.4f  SL=%.4f  TP=%.4f  (attached)",
            symbol, side.upper(), quantity, entry_price, sl_price, tp_price,
        )

        if self.om_cfg.dry_run:
            entry_order = self._synthetic_order(
                symbol, "limit", side, quantity, entry_price, "open"
            )
            log.info("[DRY-RUN] Entry order: %s", entry_order["id"])
            return entry_order, None, None

        entry_order = self._call_with_retry(
            self.exchange.create_order,
            symbol, "limit", side, quantity, entry_price, params,
        )

        log.info(
            "[%s] Entry order placed: id=%s  status=%s",
            symbol, entry_order.get("id"), entry_order.get("status"),
        )
        # SL/TP are attached — no separate order objects returned
        return entry_order, None, None

    def _place_separate(
        self,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        sl_price: float,
        tp_price: float,
    ) -> tuple[Dict, Optional[Dict], Optional[Dict]]:
        """
        Place the entry order, then submit SL and TP as separate orders.

        Used for spot exchanges that do not support attached conditional orders.

        The SL and TP are placed as ``STOP_LOSS_LIMIT`` and
        ``TAKE_PROFIT_LIMIT`` order types.  The exit side is always opposite
        to the entry side.

        IMPORTANT: If the entry placement succeeds but SL/TP placement fails,
        the entry order is cancelled to avoid an unprotected position.  The
        original ``ExecutionError`` is re-raised after the cancellation.
        """
        log.info(
            "[%s] Placing LIMIT %s %.6f @ %.4f  (separate SL/TP)",
            symbol, side.upper(), quantity, entry_price,
        )

        if self.om_cfg.dry_run:
            entry_order = self._synthetic_order(
                symbol, "limit", side, quantity, entry_price, "open"
            )
            sl_order = self._synthetic_order(
                symbol, "stop", "sell" if side == "buy" else "buy",
                quantity, sl_price, "open",
            )
            tp_order = self._synthetic_order(
                symbol, "take_profit_limit",
                "sell" if side == "buy" else "buy",
                quantity, tp_price, "open",
            )
            log.info(
                "[DRY-RUN] entry=%s  SL=%s  TP=%s",
                entry_order["id"], sl_order["id"], tp_order["id"],
            )
            return entry_order, sl_order, tp_order

        # ── 1. Place entry order ─────────────────────────────────────────────
        entry_order = self._call_with_retry(
            self.exchange.create_order,
            symbol, "limit", side, quantity, entry_price,
        )
        log.info(
            "[%s] Entry placed: id=%s  status=%s",
            symbol, entry_order.get("id"), entry_order.get("status"),
        )

        exit_side = "sell" if side == "buy" else "buy"

        # ── 2. Place SL order ────────────────────────────────────────────────
        sl_order: Optional[Dict] = None
        tp_order: Optional[Dict] = None
        try:
            sl_order = self._call_with_retry(
                self.exchange.create_order,
                symbol,
                "stop_loss_limit",
                exit_side,
                quantity,
                sl_price,
                {"stopPrice": sl_price, "timeInForce": "GTC"},
            )
            log.info(
                "[%s] SL order placed: id=%s  stopPrice=%.4f",
                symbol, sl_order.get("id"), sl_price,
            )

            # ── 3. Place TP order ────────────────────────────────────────────
            tp_order = self._call_with_retry(
                self.exchange.create_order,
                symbol,
                "take_profit_limit",
                exit_side,
                quantity,
                tp_price,
                {"stopPrice": tp_price, "timeInForce": "GTC"},
            )
            log.info(
                "[%s] TP order placed: id=%s  limitPrice=%.4f",
                symbol, tp_order.get("id"), tp_price,
            )

        except ExecutionError as exc:
            # SL or TP placement failed — cancel entry to avoid naked exposure
            entry_id = entry_order.get("id", "unknown")
            log.error(
                "[%s] SL/TP placement failed after entry order %s. "
                "Cancelling entry to prevent unprotected position. Error: %s",
                symbol, entry_id, exc,
            )
            try:
                self.cancel_order(entry_id, symbol)
                log.warning(
                    "[%s] Entry order %s cancelled successfully after SL/TP failure.",
                    symbol, entry_id,
                )
            except ExecutionError as cancel_exc:
                log.critical(
                    "[%s] CRITICAL: Entry order %s could NOT be cancelled "
                    "after SL/TP failure. MANUAL INTERVENTION REQUIRED. "
                    "Cancel error: %s",
                    symbol, entry_id, cancel_exc,
                )
            raise   # re-raise the original SL/TP placement error

        return entry_order, sl_order, tp_order

    # ═══════════════════════════════════════════════════════════════════════
    # Internal — retry wrapper and error mapping
    # ═══════════════════════════════════════════════════════════════════════

    def _call_with_retry(self, fn, *args, **kwargs) -> Any:
        """
        Call a ccxt method with exponential back-off for transient errors.

        Retries on:  NetworkError, RequestTimeout, RateLimitExceeded.
        Raises immediately on:
          InsufficientFunds  → ExecutionError("INSUFFICIENT_FUNDS")
          InvalidOrder       → ExecutionError("INVALID_ORDER")
          AuthenticationError→ ExecutionError("AUTH_FAILED")  [fatal]
          ExchangeError      → ExecutionError("EXCHANGE_ERROR")

        After ``max_retries`` exhausted → ``OrderRetryExhaustedError``.
        """
        last_exc: Exception = RuntimeError("unreachable")

        for attempt in range(1, self.om_cfg.max_retries + 2):
            try:
                return fn(*args, **kwargs)

            # ── Transient — retry ────────────────────────────────────────────
            except (ccxt.NetworkError,
                    ccxt.RequestTimeout,
                    ccxt.RateLimitExceeded) as exc:
                last_exc = exc
                if attempt > self.om_cfg.max_retries:
                    break
                wait = self.om_cfg.retry_delay_secs * (2 ** (attempt - 1))
                log.warning(
                    "Transient error on attempt %d/%d: %s — retrying in %.1fs",
                    attempt, self.om_cfg.max_retries, exc, wait,
                )
                time.sleep(wait)

            # ── Non-retryable ccxt errors ────────────────────────────────────
            except ccxt.InsufficientFunds as exc:
                raise ExecutionError(
                    "INSUFFICIENT_FUNDS",
                    f"Not enough balance to place the order: {exc}",
                ) from exc

            except ccxt.OrderNotFound as exc:
                # Must be caught before InvalidOrder (OrderNotFound IS-A InvalidOrder)
                raise ExecutionError(
                    "ORDER_NOT_FOUND",
                    f"Order not found on {self.cfg.EXCHANGE_ID}: {exc}",
                ) from exc

            except ccxt.InvalidOrder as exc:
                raise ExecutionError(
                    "INVALID_ORDER",
                    f"Order rejected by exchange (check qty/price precision, "
                    f"min notional, or order type): {exc}",
                ) from exc

            except ccxt.AuthenticationError as exc:
                raise ExecutionError(
                    "AUTH_FAILED",
                    f"Authentication failed — check API_KEY / API_SECRET "
                    f"environment variables: {exc}",
                ) from exc

            except ccxt.ExchangeError as exc:
                raise ExecutionError(
                    "EXCHANGE_ERROR",
                    f"Exchange returned an error: {exc}",
                ) from exc

        raise OrderRetryExhaustedError(
            "RETRY_EXHAUSTED",
            f"All {self.om_cfg.max_retries} retry attempts failed. "
            f"Last error: {last_exc}",
        ) from last_exc

    # ═══════════════════════════════════════════════════════════════════════
    # Internal — price/setup computation helpers
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _compute_take_profit(setup: DetectedSetup) -> float:
        """
        Compute the 1.618× Fibonacci extension of Wave 1 as the take-profit.

        Projection basis (from course notes p.11–13):
          * Swing  : Wave 1   (P0 → P1)
          * Base   : Wave 2 low / high (P2)
          * Ratio  : 1.618

        For BULLISH: TP = P2 + 1.618 × |P1 − P0|
        For BEARISH: TP = P2 − 1.618 × |P1 − P0|
        """
        p0, p1, p2 = (
            setup.pivot_prices[0],
            setup.pivot_prices[1],
            setup.pivot_prices[2],
        )

        fib = FibonacciLevels(swing_start=p0, swing_end=p1)
        targets = fib.extension_levels(
            ratios=(TP_FIB_RATIO, TP_FIB_FALLBACK),
            base_price=p2,
        )
        # Return the 1.618 level (first key target)
        tp_level = next(
            (lv for lv in targets if lv.ratio == TP_FIB_RATIO), targets[-1]
        )
        return tp_level.price

    @staticmethod
    def _determine_entry_price(setup: DetectedSetup) -> float:
        """
        Select the limit entry price from the detected setup.

        BULLISH — enter at ``entry_zone_low`` (lower edge of W4 pullback zone).
                  Provides the best reward-to-risk from the deepest retrace.
        BEARISH — enter at ``entry_zone_high`` (upper edge of the bearish W4
                  bounce zone).
        """
        if setup.direction == "BULLISH":
            return setup.entry_zone_low
        return setup.entry_zone_high

    def _round_price(
        self,
        price: float,
        market_info: Optional[Dict[str, Any]],
    ) -> float:
        """
        Round a price to the exchange's price precision.

        Uses the ccxt ``price_to_precision()`` method if markets are loaded,
        otherwise falls back to 2 decimal places (adequate for most USDT pairs).
        """
        if market_info is None:
            return round(price, 2)
        precision = market_info.get("precision", {}).get("price")
        if precision is None:
            return round(price, 2)
        try:
            rounded = self.exchange.price_to_precision(
                market_info.get("symbol", ""), price
            )
            return float(rounded)
        except Exception:
            return round(price, int(precision) if isinstance(precision, (int, float)) else 2)

    def _fetch_market_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Fetch the ccxt market dict for *symbol*.

        Returns None (gracefully) if markets are not loaded or the symbol is
        not found — the caller falls back to default precision values.
        """
        try:
            if not self.exchange.markets:
                self.exchange.load_markets()
            return self.exchange.market(symbol)
        except Exception as exc:
            log.warning(
                "Could not fetch market info for %s: %s. "
                "Falling back to default precision.",
                symbol, exc,
            )
            return None

    # ═══════════════════════════════════════════════════════════════════════
    # Internal — exchange initialisation
    # ═══════════════════════════════════════════════════════════════════════

    def _build_exchange(self) -> ccxt.Exchange:
        """
        Instantiate the ccxt exchange from Settings.

        Credentials are read from the Settings object (which sources them
        from environment variables via python-dotenv).  They are never
        logged or exposed in exceptions.
        """
        exchange_cls = getattr(ccxt, self.cfg.EXCHANGE_ID, None)
        if exchange_cls is None:
            raise ExecutionError(
                "INVALID_EXCHANGE",
                f"'{self.cfg.EXCHANGE_ID}' is not a valid ccxt exchange ID.",
            )

        init_params: Dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": "spot"},
        }
        if self.cfg.API_KEY:
            init_params["apiKey"] = self.cfg.API_KEY
        if self.cfg.API_SECRET:
            init_params["secret"] = self.cfg.API_SECRET

        exchange = exchange_cls(init_params)

        if self.cfg.SANDBOX_MODE:
            try:
                exchange.set_sandbox_mode(True)
                log.info(
                    "Sandbox mode ENABLED on %s — no real funds at risk.",
                    self.cfg.EXCHANGE_ID,
                )
            except AttributeError:
                log.warning(
                    "%s does not support sandbox mode.",
                    self.cfg.EXCHANGE_ID,
                )

        return exchange

    # ═══════════════════════════════════════════════════════════════════════
    # Internal — dry-run helpers
    # ═══════════════════════════════════════════════════════════════════════

    _dry_run_counter: int = 0

    @classmethod
    def _synthetic_order(
        cls,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float,
        status: str = "open",
    ) -> Dict[str, Any]:
        """
        Build a synthetic ccxt-shaped order dict for dry-run mode.

        The ``id`` field uses a monotonically increasing counter prefixed with
        ``DRY-`` so dry-run orders are unambiguously identifiable in logs.
        """
        cls._dry_run_counter += 1
        return {
            "id":           f"DRY-{cls._dry_run_counter:06d}",
            "clientOrderId": f"ew-bot-dry-{cls._dry_run_counter:06d}",
            "symbol":       symbol,
            "type":         order_type,
            "side":         side,
            "price":        price,
            "amount":       amount,
            "filled":       0.0,
            "remaining":    amount,
            "status":       status,
            "timestamp":    int(time.time() * 1000),
            "datetime":     "",
            "info":         {"dry_run": True},
        }
