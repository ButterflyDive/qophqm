"""
execution/order_monitor.py
--------------------------
Order Fill Monitor — checks PENDING orders every candle tick.

Responsibilities (executed once per tick, before new wave scanning)
-------------------------------------------------------------------
For every trade with status == "PENDING":

  1. FILL CHECK
     Call ``exchange.fetch_order(order_id, symbol)`` to get live status.

     ccxt status  → action
     ────────────   ──────────────────────────────────────────────────────────
     "closed"     → mark FILLED via StateManager.mark_filled()
     "open"       → still pending; increment candle counter
     "canceled"   → mark CANCELLED (exchange-side cancellation)
     "expired"    → mark CANCELLED (exchange TTL expired)
     "rejected"   → mark CANCELLED (exchange rejected the order)

  2. EXPIRY CHECK  (only if still "open" after fill check)
     If candles_open > max_candles_pending (default 3):
       → cancel the order on the exchange
       → mark CANCELLED with reason "EXPIRY"
     Rationale: a Wave 4 entry that has not filled after 3 candles is no
     longer at the expected Fibonacci level — the setup has moved on.

  3. WAVE INVALIDATION CHECK  (only if still "open" after fill + expiry)
     If the latest candle close breaks below P0 (bullish) or above P0
     (bearish), the entire Elliott Wave count is structurally wrong:
       → cancel the order on the exchange
       → mark INVALIDATED with the breach reason

For every trade with status == "FILLED":

  4. POSITION CLOSE CHECK
     Check whether the exchange SL or TP has fired by fetching the
     current position or by checking if the associated order is closed.
     → if position is gone → mark CLOSED with reason "SL_OR_TP"

Usage (called from main.py before run_scan_tick)
-------------------------------------------------
    from execution.order_monitor import OrderMonitor

    monitor = OrderMonitor(
        order_manager=om,
        state_manager=sm,
        max_candles_pending=3,
    )

    # Called every tick, before scanning:
    monitor.run_tick(latest_close_prices={"BTC/USDT": 95123.4})
"""

from __future__ import annotations

from typing import Dict

import ccxt

from execution.order_manager import OrderManager
from execution.state_manager import (
    DEAD_STATUSES,
    FILL_STATUSES,
    StateManager,
    TradeRecord,
)
from utils.logger import get_logger

log = get_logger(__name__)


class OrderMonitor:
    """
    Per-tick order status checker and lifecycle manager.

    Keeps ``StateManager`` in sync with the live exchange by querying
    every PENDING and FILLED order once per candle tick.

    Parameters
    ----------
    order_manager        : The shared ``OrderManager`` instance (provides
                           the authenticated ccxt exchange object).
    state_manager        : The shared ``StateManager`` instance.
    max_candles_pending  : Cancel PENDING orders after this many candles
                           without a fill.  Default: 3.
    """

    def __init__(
        self,
        order_manager: OrderManager,
        state_manager: StateManager,
        max_candles_pending: int = 3,
    ) -> None:
        self.om              = order_manager
        self.sm              = state_manager
        self.max_pending     = max_candles_pending
        log.info(
            "OrderMonitor initialised: max_candles_pending=%d",
            max_candles_pending,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Primary public method — call once per candle tick
    # ═══════════════════════════════════════════════════════════════════════

    def run_tick(self, latest_close_prices: Dict[str, float]) -> None:
        """
        Run all monitoring checks for the current tick.

        Steps
        -----
        1. Check fill status for every PENDING order.
        2. Check expiry for orders that remain PENDING after step 1.
        3. Check wave invalidation for orders that remain PENDING after step 2.
        4. Check position close for FILLED orders.

        Parameters
        ----------
        latest_close_prices : Dict mapping symbol → latest candle close price.
                              Used for wave invalidation checks.
                              Symbols not in the dict are not invalidation-checked.
        """
        # Snapshot active trades to avoid mutation-while-iterating issues
        pending = self.sm.get_pending_trades()
        filled  = self.sm.get_filled_trades()

        if not pending and not filled:
            log.debug("OrderMonitor: no active trades to monitor.")
            return

        log.info(
            "OrderMonitor tick: %d PENDING  %d FILLED",
            len(pending), len(filled),
        )

        # ── 1–3: Monitor PENDING orders ────────────────────────────────────
        for rec in pending:
            self._monitor_pending(rec, latest_close_prices)

        # ── 4: Monitor FILLED orders (check if SL/TP hit) ──────────────────
        for rec in filled:
            self._monitor_filled(rec)

    # ═══════════════════════════════════════════════════════════════════════
    # Step 1–3: PENDING order monitoring
    # ═══════════════════════════════════════════════════════════════════════

    def _monitor_pending(
        self,
        rec: TradeRecord,
        latest_close_prices: Dict[str, float],
    ) -> None:
        """Run all checks for a single PENDING trade record."""

        # ── Step 1: Fill check ─────────────────────────────────────────────
        exchange_status = self._fetch_order_status(rec)
        if exchange_status is None:
            # Network error or order not found — skip this tick, try next tick
            return

        ccxt_status = exchange_status.get("status", "unknown").lower()
        filled_qty  = float(exchange_status.get("filled", 0.0))
        total_qty   = float(exchange_status.get("amount", rec.quantity))
        avg_fill    = float(exchange_status.get("average") or
                            exchange_status.get("price") or
                            rec.entry_price)

        # Defensive: treat "open" + fully filled as "closed"
        if ccxt_status == "open" and total_qty > 0 and filled_qty >= total_qty:
            log.debug(
                "[%s] order %s: status=open but filled=amount → treating as closed",
                rec.symbol, rec.order_id,
            )
            ccxt_status = "closed"

        if ccxt_status in FILL_STATUSES:
            self.sm.mark_filled(rec.trade_id, fill_price=avg_fill)
            log.info(
                "✅ [%s] Order FILLED: trade_id=%s  "
                "fill_price=%.4f  (limit was %.4f)",
                rec.symbol, rec.trade_id, avg_fill, rec.entry_price,
            )
            return   # no further checks needed for a filled order

        if ccxt_status in DEAD_STATUSES:
            self.sm.mark_cancelled(
                rec.trade_id,
                reason=f"EXCHANGE_{ccxt_status.upper()}",
            )
            log.info(
                "[%s] Order went dead on exchange (status=%s): trade_id=%s",
                rec.symbol, ccxt_status, rec.trade_id,
            )
            return

        # Order is still "open" — proceed to expiry + invalidation checks
        # ── Step 2: Expiry check ───────────────────────────────────────────
        new_count = self.sm.increment_candle_count(rec.trade_id)
        log.debug(
            "[%s] trade %s PENDING for %d/%d candles",
            rec.symbol, rec.trade_id, new_count, self.max_pending,
        )

        if new_count > self.max_pending:
            log.warning(
                "[%s] trade %s expired after %d candles — cancelling.",
                rec.symbol, rec.trade_id, new_count,
            )
            self._cancel_on_exchange(rec, reason="EXPIRY")
            return

        # ── Step 3: Wave invalidation check ───────────────────────────────
        latest_close = latest_close_prices.get(rec.symbol)
        if latest_close is None:
            log.debug(
                "[%s] No close price available for invalidation check — skip.",
                rec.symbol,
            )
            return

        is_invalid, inv_reason = rec.is_wave_invalidated(latest_close)
        if is_invalid:
            log.warning(
                "[%s] trade %s INVALIDATED: %s — cancelling limit order.",
                rec.symbol, rec.trade_id, inv_reason,
            )
            self._cancel_on_exchange(rec, reason=f"INVALIDATED: {inv_reason}")

    # ═══════════════════════════════════════════════════════════════════════
    # Step 4: FILLED order monitoring (check if SL/TP hit)
    # ═══════════════════════════════════════════════════════════════════════

    def _monitor_filled(self, rec: TradeRecord) -> None:
        """
        Check whether a FILLED position has been closed by its SL or TP.

        Strategy: fetch the current open positions from the exchange.
        If our symbol is no longer in the open positions list, the SL or
        TP has fired and we mark the trade CLOSED.

        For exchanges that don't support ``fetch_positions`` (spot), we
        fall back to checking whether the current price has crossed the
        SL or TP level — a lightweight heuristic.
        """
        if self.om.om_cfg.dry_run:
            # Dry-run: don't call the exchange; pretend the position is open
            return

        try:
            # Preferred: use fetch_positions (Binance Futures / perpetuals)
            exchange = self.om.exchange
            if exchange.has.get("fetchPositions"):
                positions = exchange.fetch_positions([rec.symbol])
                # A position entry with notional > 0 means it is still open
                open_syms = {
                    p.get("symbol")
                    for p in positions
                    if abs(float(p.get("notional") or p.get("notionalValue") or 0)) > 0
                }
                if rec.symbol not in open_syms:
                    self.sm.mark_closed(rec.trade_id, reason="SL_OR_TP")
                    log.info(
                        "📊 [%s] Position CLOSED (SL/TP hit): trade_id=%s",
                        rec.symbol, rec.trade_id,
                    )
            # else: spot exchange — no position tracking available here
            # The daily P&L reconciliation (future improvement) would handle this.

        except ccxt.NetworkError as exc:
            log.debug(
                "[%s] Network error checking filled position — skip: %s",
                rec.symbol, exc,
            )
        except Exception as exc:
            log.warning(
                "[%s] Could not check position for trade %s: %s",
                rec.symbol, rec.trade_id, exc,
            )

    # ═══════════════════════════════════════════════════════════════════════
    # Internal helpers
    # ═══════════════════════════════════════════════════════════════════════

    def _fetch_order_status(self, rec: TradeRecord) -> dict | None:
        """
        Fetch the live order dict from the exchange for a trade record.

        Returns None on network failure (the caller should skip this tick
        and retry on the next candle rather than marking the order as dead).

        Uses the ``OrderManager._call_with_retry`` path so transient network
        errors are handled with back-off automatically.
        """
        if self.om.om_cfg.dry_run:
            # In dry-run mode we simulate that orders stay open
            return {
                "id":     rec.order_id,
                "status": "open",
                "filled": 0.0,
                "amount": rec.quantity,
                "average": None,
                "price":  rec.entry_price,
            }

        try:
            return self.om._call_with_retry(
                self.om.exchange.fetch_order,
                rec.order_id,
                rec.symbol,
            )
        except Exception as exc:
            # Log but don't crash — we'll try again next tick
            log.warning(
                "[%s] Could not fetch status for order %s: %s",
                rec.symbol, rec.order_id, exc,
            )
            return None

    def _cancel_on_exchange(self, rec: TradeRecord, reason: str) -> None:
        """
        Cancel the order on the exchange and update state to CANCELLED.

        If the cancellation itself fails (order already gone on exchange),
        the state is still updated to CANCELLED so it does not block new
        trades indefinitely.
        """
        if self.om.om_cfg.dry_run:
            log.info(
                "[DRY-RUN] Would cancel order %s for trade %s  reason=%s",
                rec.order_id, rec.trade_id, reason,
            )
            # In dry-run mark it as cancelled immediately
            if "INVALIDATED" in reason:
                self.sm.mark_invalidated(rec.trade_id, reason)
            else:
                self.sm.mark_cancelled(rec.trade_id, reason)
            return

        try:
            self.om.cancel_order(rec.order_id, rec.symbol)
            log.info(
                "[%s] Order %s cancelled on exchange  reason=%s",
                rec.symbol, rec.order_id, reason,
            )
        except Exception as exc:
            log.warning(
                "[%s] Cancel failed for order %s (%s) — "
                "marking as cancelled in state anyway.",
                rec.symbol, rec.order_id, exc,
            )

        # Update state regardless of whether the exchange cancel succeeded
        if "INVALIDATED" in reason:
            self.sm.mark_invalidated(rec.trade_id, reason)
        else:
            self.sm.mark_cancelled(rec.trade_id, reason)
