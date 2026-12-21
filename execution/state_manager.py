"""
execution/state_manager.py
--------------------------
Persistent state management for the Elliott Wave Trading Bot.

Problem this solves
-------------------
The original ``BotState`` class lived entirely in RAM.  If the bot process
crashed, restarted, or was rebooted by the OS, it lost all knowledge of:
  • Which limit orders were still PENDING (waiting to fill)
  • Which orders had already FILLED (open positions)
  • How many candles each order had been waiting

Without persistence the ``max_open_trades`` gate is permanently broken after
any restart — the bot believes it has zero open trades and happily places new
orders on top of existing ones.

How it works
------------
Every trade the bot places is represented as a ``TradeRecord`` dataclass.
The full list is serialised to a JSON file (``data/bot_state.json``) after
every mutation.  Writes are **atomic** (temp file + os.replace) so a crash
mid-write can never produce a corrupt state file.

On startup, ``StateManager.load_state()`` reads the file and rebuilds the
in-memory index.  The main loop then immediately calls ``OrderMonitor`` to
re-sync each recovered record against the live exchange before scanning.

TradeRecord lifecycle
---------------------
    PENDING
       │  ← exchange order fills
       ▼
    FILLED   ← position is open; SL/TP now protect it
       │  ← exchange SL or TP fires (detected via fill monitor)
       ▼
    CLOSED   ← trade is done; kept in history for 24h then archived

    PENDING → CANCELLED   (user cancels / expiry / API rejection)
    PENDING → INVALIDATED (wave structure broken before fill)
    FILLED  → CLOSED      (SL or TP hit — detected by fill monitor)

File layout
-----------
    data/
      bot_state.json        ← live active + recent closed trades
      bot_state_archive.json← trades older than 24h (appended, not overwritten)

JSON schema (one element of ``active_trades``)
----------------------------------------------
    {
      "trade_id":      "BTC-USDT-20260609-083021-001",
      "order_id":      "12345678",
      "symbol":        "BTC/USDT",
      "direction":     "BULLISH",
      "timeframe":     "1h",
      "status":        "PENDING",
      "entry_price":   95000.50,
      "stop_loss":     94000.00,
      "take_profit":   97463.00,
      "quantity":      0.001,
      "dollar_risk":   10.00,
      "pivot_p0":      88000.0,
      "pivot_p1":      93500.0,
      "pivot_p2":      91000.0,
      "pivot_p3":     100000.0,
      "pivot_p4":      97000.0,
      "pivot_p5":     102000.0,
      "placed_at":    "2026-06-09T08:30:21Z",
      "updated_at":   "2026-06-09T08:30:21Z",
      "candles_open":  0,
      "fill_price":    null,
      "cancel_reason": null
    }

Public API
----------
    from execution.state_manager import StateManager, TradeRecord

    sm = StateManager("data/bot_state.json")
    sm.load_state()   # call once at startup

    # After placing an order:
    record = TradeRecord.from_ticket(ticket)
    sm.add_trade(record)

    # After the fill monitor confirms a fill:
    sm.mark_filled(trade_id="...", fill_price=95001.0)

    # After cancellation:
    sm.mark_cancelled(trade_id="...", reason="EXPIRY")

    # Query:
    pending = sm.get_pending_trades()
    open_count = sm.active_count
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from execution.order_manager import OrderTicket
from utils.logger import get_logger

log = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

STATE_VERSION = "1.1"

#: ccxt statuses we treat as "order filled"
FILL_STATUSES: frozenset = frozenset({"closed"})

#: ccxt statuses we treat as "order still pending"
ACTIVE_STATUSES: frozenset = frozenset({"open", "new"})

#: ccxt statuses we treat as "order dead (not filled)"
DEAD_STATUSES: frozenset = frozenset({"canceled", "cancelled", "expired", "rejected"})

TradeStatus = Literal["PENDING", "FILLED", "CANCELLED", "INVALIDATED", "CLOSED"]


# ── TradeRecord ────────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    """
    A single serialisable record of one trade placed by the bot.

    All fields use plain Python types (str, float, int, None) so they
    round-trip through JSON with no custom encoder needed.

    Do NOT use frozen=True — the fill monitor needs to update fields in place.
    """

    # ── Identity ───────────────────────────────────────────────────────────
    trade_id    : str    # unique bot-assigned ID e.g. "BTC-USDT-20260609-083021-001"
    order_id    : str    # exchange-assigned order ID
    symbol      : str    # e.g. "BTC/USDT"
    direction   : str    # "BULLISH" or "BEARISH"
    timeframe   : str    # e.g. "1h"

    # ── Current lifecycle state ─────────────────────────────────────────────
    status      : TradeStatus = "PENDING"

    # ── Price levels (needed for invalidation + fill monitoring) ───────────
    entry_price : float  = 0.0   # submitted limit price
    stop_loss   : float  = 0.0   # structural stop loss (P0 ± buffer)
    take_profit : float  = 0.0   # 1.618 Fib extension target
    quantity    : float  = 0.0   # sized by RiskManager
    dollar_risk : float  = 0.0   # balance × risk_pct

    # ── Wave pivots (needed for wave-invalidation check) ───────────────────
    pivot_p0    : float  = 0.0
    pivot_p1    : float  = 0.0
    pivot_p2    : float  = 0.0
    pivot_p3    : float  = 0.0
    pivot_p4    : float  = 0.0
    pivot_p5    : float  = 0.0

    # ── Timestamps ──────────────────────────────────────────────────────────
    placed_at   : str    = ""   # ISO-8601 UTC
    updated_at  : str    = ""   # ISO-8601 UTC (last status change)

    # ── Fill monitoring counters ────────────────────────────────────────────
    candles_open: int    = 0    # incremented on every tick while PENDING

    # ── Post-lifecycle data ─────────────────────────────────────────────────
    fill_price    : Optional[float] = None  # set when status → FILLED
    cancel_reason : Optional[str]  = None  # set when status → CANCELLED/INVALIDATED

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_ticket(cls, ticket: OrderTicket) -> "TradeRecord":
        """
        Build a TradeRecord from a freshly placed OrderTicket.

        This is the primary constructor called by main.py immediately after
        ``OrderManager.execute_wave_setup()`` returns successfully.
        """
        setup = ticket.setup
        ps    = ticket.position_size
        now   = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pivots = setup.pivot_prices   # [P0, P1, P2, P3, P4, P5]

        # Build a deterministic, human-readable trade ID
        sym_clean = setup.symbol.replace("/", "-")
        ts_tag    = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        trade_id  = f"{sym_clean}-{ts_tag}-{str(ticket.entry_order_id)[-6:]}"

        return cls(
            trade_id    = trade_id,
            order_id    = str(ticket.entry_order_id or "DRY-UNKNOWN"),
            symbol      = setup.symbol,
            direction   = setup.direction,
            timeframe   = setup.timeframe,
            status      = "PENDING",
            entry_price = ticket.entry_price_used,
            stop_loss   = ps.stop_loss_price,
            take_profit = ticket.take_profit_price,
            quantity    = ps.quantity,
            dollar_risk = ps.dollar_risk,
            pivot_p0    = pivots[0],
            pivot_p1    = pivots[1],
            pivot_p2    = pivots[2],
            pivot_p3    = pivots[3],
            pivot_p4    = pivots[4],
            pivot_p5    = pivots[5],
            placed_at   = now,
            updated_at  = now,
            candles_open = 0,
            fill_price   = None,
            cancel_reason = None,
        )

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Convert to a plain dict suitable for JSON serialisation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TradeRecord":
        """Reconstruct a TradeRecord from a JSON-loaded dict."""
        # Accept extra keys gracefully (forward-compat with future schema additions)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    # ── Queries ───────────────────────────────────────────────────────────────

    @property
    def is_pending(self) -> bool:
        return self.status == "PENDING"

    @property
    def is_filled(self) -> bool:
        return self.status == "FILLED"

    @property
    def is_active(self) -> bool:
        """True if this trade is still occupying a slot (PENDING or FILLED)."""
        return self.status in ("PENDING", "FILLED")

    def is_wave_invalidated(self, latest_close: float) -> tuple[bool, str]:
        """
        Check whether the latest candle close has structurally invalidated
        the Elliott Wave count for this trade.

        Invalidation rules (from course notes):
          BULLISH: a close BELOW P0 erases Wave 1 — count is wrong.
          BEARISH: a close ABOVE P0 erases Wave 1 — count is wrong.

        Only meaningful for PENDING orders (not yet filled).
        A FILLED order is protected by its exchange-side SL.

        Returns
        -------
        (True, reason_string)  if invalidated
        (False, "")            if still valid
        """
        if self.direction == "BULLISH":
            if latest_close < self.pivot_p0:
                return (
                    True,
                    f"Close {latest_close:.4f} broke below P0={self.pivot_p0:.4f}",
                )
        else:  # BEARISH
            if latest_close > self.pivot_p0:
                return (
                    True,
                    f"Close {latest_close:.4f} broke above P0={self.pivot_p0:.4f}",
                )
        return False, ""

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"TradeRecord(id={self.trade_id!r}  sym={self.symbol}  "
            f"dir={self.direction}  status={self.status}  "
            f"entry={self.entry_price:.2f}  candles={self.candles_open})"
        )


# ── StateManager ──────────────────────────────────────────────────────────────

class StateManager:
    """
    Manages persistent trade state for the bot.

    Thread-safe via an internal ``threading.Lock``.  All public methods
    acquire the lock before touching ``_trades`` or the JSON file, so the
    fill-monitor loop and the scan loop can safely call them concurrently.

    Parameters
    ----------
    state_file : str
        Path to the JSON state file.  Created automatically if it does not
        exist.  Default: ``"data/bot_state.json"``.
    max_candles_pending : int
        Number of candles a limit order may remain PENDING before it is
        automatically cancelled as stale.  Default: ``3``.
    """

    def __init__(
        self,
        state_file: str = "data/bot_state.json",
        max_candles_pending: int = 3,
    ) -> None:
        self._state_file        = pathlib.Path(state_file)
        self._archive_file      = self._state_file.with_suffix(".archive.json")
        self._max_pending       = max_candles_pending
        self._trades: Dict[str, TradeRecord] = {}   # trade_id → record
        self._lock              = threading.Lock()
        log.info(
            "StateManager initialised: file=%s  max_pending_candles=%d",
            self._state_file, self._max_pending,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # Boot-time: load / save
    # ═══════════════════════════════════════════════════════════════════════

    def load_state(self) -> int:
        """
        Load persisted state from the JSON file at boot time.

        Must be called once before the main loop starts.  Returns the number
        of active (PENDING + FILLED) trades recovered so the caller can log
        how many positions were restored.

        Safety
        ------
        If the file is missing, empty, or corrupt, ``load_state`` logs a
        warning and starts with a clean empty state rather than crashing.
        A corrupt file is renamed to ``*.corrupt`` for manual inspection.

        Returns
        -------
        int  — number of active trade records recovered.
        """
        with self._lock:
            if not self._state_file.exists():
                log.info(
                    "No state file found at %s — starting with clean state.",
                    self._state_file,
                )
                return 0

            try:
                raw = self._state_file.read_text(encoding="utf-8").strip()
                if not raw:
                    log.warning("State file is empty — starting clean.")
                    return 0

                data = json.loads(raw)
                records_raw = data.get("active_trades", [])

                recovered = 0
                skipped   = 0
                for rec_dict in records_raw:
                    try:
                        rec = TradeRecord.from_dict(rec_dict)
                        self._trades[rec.trade_id] = rec
                        if rec.is_active:
                            recovered += 1
                    except Exception as exc:
                        log.warning(
                            "Skipping malformed trade record: %s — %s",
                            rec_dict.get("trade_id", "?"), exc,
                        )
                        skipped += 1

                log.info(
                    "State loaded: %d total records  "
                    "(%d active, %d skipped malformed)  "
                    "file=%s",
                    len(self._trades), recovered, skipped,
                    self._state_file,
                )
                return recovered

            except json.JSONDecodeError as exc:
                corrupt_path = self._state_file.with_suffix(".corrupt")
                log.error(
                    "State file is corrupt (JSONDecodeError: %s). "
                    "Renaming to %s and starting clean.",
                    exc, corrupt_path,
                )
                try:
                    self._state_file.rename(corrupt_path)
                except OSError:
                    pass
                return 0

    def save_state(self) -> None:
        """
        Atomically persist the current in-memory state to disk.

        Uses a write-to-temp-then-rename pattern so a crash mid-write
        cannot produce a corrupt state file.

        Must be called (with the lock already held or released — this method
        acquires it internally) after every mutation.
        """
        with self._lock:
            self._save_locked()

    # ═══════════════════════════════════════════════════════════════════════
    # Mutations — add, update, remove
    # ═══════════════════════════════════════════════════════════════════════

    def add_trade(self, record: TradeRecord) -> None:
        """
        Register a newly placed order with the state manager.

        Called immediately after ``OrderManager.execute_wave_setup()``
        returns successfully.  Persists the new record to disk before
        returning so even an instant crash cannot lose the order.

        Parameters
        ----------
        record : TradeRecord  — built via ``TradeRecord.from_ticket(ticket)``.
        """
        with self._lock:
            if record.trade_id in self._trades:
                log.warning(
                    "Trade %s already exists in state — skipping add.",
                    record.trade_id,
                )
                return
            self._trades[record.trade_id] = record
            self._save_locked()
            log.info(
                "Trade added: %s  %s %s  entry=%.4f  SL=%.4f  TP=%.4f",
                record.trade_id, record.direction, record.symbol,
                record.entry_price, record.stop_loss, record.take_profit,
            )

    def mark_filled(self, trade_id: str, fill_price: float) -> None:
        """
        Mark a PENDING trade as FILLED after the exchange confirms the fill.

        Parameters
        ----------
        trade_id   : The bot-assigned trade_id of the record to update.
        fill_price : The average fill price returned by the exchange.
        """
        with self._lock:
            rec = self._trades.get(trade_id)
            if rec is None:
                log.warning("mark_filled: trade_id %s not found.", trade_id)
                return
            if rec.status != "PENDING":
                log.debug(
                    "mark_filled: trade %s already has status %s — ignoring.",
                    trade_id, rec.status,
                )
                return

            rec.status     = "FILLED"
            rec.fill_price = fill_price
            rec.updated_at = _utcnow()
            self._save_locked()
            log.info(
                "Trade FILLED: %s  %s  fill_price=%.4f  "
                "(entry was %.4f, slippage=%.4f)",
                trade_id, rec.symbol,
                fill_price, rec.entry_price,
                fill_price - rec.entry_price,
            )

    def mark_cancelled(self, trade_id: str, reason: str) -> None:
        """
        Mark a PENDING trade as CANCELLED (expiry, invalidation, or API rejection).

        Parameters
        ----------
        trade_id : The bot-assigned trade_id to cancel.
        reason   : Short reason string stored in ``cancel_reason`` for logging.
        """
        with self._lock:
            rec = self._trades.get(trade_id)
            if rec is None:
                log.warning("mark_cancelled: trade_id %s not found.", trade_id)
                return
            if not rec.is_active:
                log.debug(
                    "mark_cancelled: trade %s already inactive (%s) — ignoring.",
                    trade_id, rec.status,
                )
                return

            prev_status    = rec.status
            rec.status     = "CANCELLED"
            rec.cancel_reason = reason
            rec.updated_at = _utcnow()
            self._save_locked()
            log.info(
                "Trade CANCELLED: %s  %s  prev=%s  reason=%s",
                trade_id, rec.symbol, prev_status, reason,
            )

    def mark_invalidated(self, trade_id: str, reason: str) -> None:
        """
        Mark a PENDING trade as INVALIDATED (wave structure broken).

        Semantically distinct from CANCELLED: the trade was structurally
        wrong, not just expired or user-cancelled.  Both prevent re-entry
        via the ``symbol_has_active`` guard.

        Parameters
        ----------
        trade_id : The bot-assigned trade_id.
        reason   : Human-readable invalidation reason for logs.
        """
        with self._lock:
            rec = self._trades.get(trade_id)
            if rec is None:
                log.warning("mark_invalidated: trade_id %s not found.", trade_id)
                return
            if rec.status != "PENDING":
                return

            rec.status        = "INVALIDATED"
            rec.cancel_reason = reason
            rec.updated_at    = _utcnow()
            self._save_locked()
            log.warning(
                "Trade INVALIDATED: %s  %s  reason=%s",
                trade_id, rec.symbol, reason,
            )

    def mark_closed(self, trade_id: str, reason: str = "SL_OR_TP") -> None:
        """
        Mark a FILLED trade as CLOSED (SL or TP hit, detected by fill monitor).

        Parameters
        ----------
        trade_id : The bot-assigned trade_id.
        reason   : "SL_HIT" | "TP_HIT" | "MANUAL" | "SL_OR_TP" (default).
        """
        with self._lock:
            rec = self._trades.get(trade_id)
            if rec is None:
                log.warning("mark_closed: trade_id %s not found.", trade_id)
                return

            rec.status        = "CLOSED"
            rec.cancel_reason = reason   # repurposed as close_reason here
            rec.updated_at    = _utcnow()
            self._save_locked()
            log.info(
                "Trade CLOSED: %s  %s  reason=%s",
                trade_id, rec.symbol, reason,
            )

    def increment_candle_count(self, trade_id: str) -> int:
        """
        Increment the ``candles_open`` counter for a PENDING trade.

        Called once per candle tick for every PENDING record.
        Returns the new counter value so the caller can check expiry.
        """
        with self._lock:
            rec = self._trades.get(trade_id)
            if rec is None or not rec.is_pending:
                return 0
            rec.candles_open += 1
            rec.updated_at   = _utcnow()
            self._save_locked()
            return rec.candles_open

    # ═══════════════════════════════════════════════════════════════════════
    # Queries (read-only, still lock for consistency)
    # ═══════════════════════════════════════════════════════════════════════

    def get_pending_trades(self) -> List[TradeRecord]:
        """Return all trades currently in PENDING status."""
        with self._lock:
            return [r for r in self._trades.values() if r.is_pending]

    def get_filled_trades(self) -> List[TradeRecord]:
        """Return all trades currently in FILLED status."""
        with self._lock:
            return [r for r in self._trades.values() if r.is_filled]

    def get_active_trades(self) -> List[TradeRecord]:
        """Return all PENDING + FILLED trades."""
        with self._lock:
            return [r for r in self._trades.values() if r.is_active]

    def get_trade(self, trade_id: str) -> Optional[TradeRecord]:
        """Return a single record by its trade_id, or None if not found."""
        with self._lock:
            return self._trades.get(trade_id)

    @property
    def active_count(self) -> int:
        """Number of PENDING + FILLED trades (occupies max_open_trades slots)."""
        with self._lock:
            return sum(1 for r in self._trades.values() if r.is_active)

    @property
    def pending_count(self) -> int:
        """Number of PENDING trades."""
        with self._lock:
            return sum(1 for r in self._trades.values() if r.is_pending)

    def symbol_has_active(self, symbol: str) -> bool:
        """True if there is any PENDING or FILLED trade for this symbol."""
        with self._lock:
            return any(
                r.symbol == symbol and r.is_active
                for r in self._trades.values()
            )

    def can_trade(self, max_open_trades: int) -> bool:
        """True if active_count is below max_open_trades."""
        return self.active_count < max_open_trades

    @property
    def max_candles_pending(self) -> int:
        """The expiry threshold in candles."""
        return self._max_pending

    # ═══════════════════════════════════════════════════════════════════════
    # Archive management
    # ═══════════════════════════════════════════════════════════════════════

    def archive_old_trades(self, hours: int = 24) -> int:
        """
        Move all non-active trades older than *hours* hours to the archive file.

        Call once per day (or once per candle — it's fast) to prevent the
        active state file from growing indefinitely.

        Returns
        -------
        int  — number of trades archived.
        """
        from datetime import timedelta

        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        archived = []

        with self._lock:
            to_remove = []
            for tid, rec in self._trades.items():
                if rec.is_active:
                    continue   # never archive active trades
                try:
                    updated = datetime.fromisoformat(
                        rec.updated_at.replace("Z", "+00:00")
                    )
                    if updated < cutoff:
                        to_remove.append(tid)
                        archived.append(rec.to_dict())
                except (ValueError, TypeError):
                    pass   # malformed timestamp — leave it

            for tid in to_remove:
                del self._trades[tid]

            if archived:
                self._append_to_archive(archived)
                self._save_locked()
                log.info("Archived %d old trade(s) to %s", len(archived), self._archive_file)

        return len(archived)

    # ═══════════════════════════════════════════════════════════════════════
    # Internal helpers
    # ═══════════════════════════════════════════════════════════════════════

    def _save_locked(self) -> None:
        """
        Write current state to disk atomically.

        Caller MUST hold ``self._lock`` before calling this method.
        """
        payload = {
            "version"      : STATE_VERSION,
            "saved_at"     : _utcnow(),
            "active_trades": [r.to_dict() for r in self._trades.values()],
        }
        _atomic_write_json(self._state_file, payload)

    def _append_to_archive(self, records: list) -> None:
        """Append a list of serialised records to the archive file."""
        existing: list = []
        if self._archive_file.exists():
            try:
                data = json.loads(self._archive_file.read_text(encoding="utf-8"))
                existing = data.get("archived_trades", [])
            except (json.JSONDecodeError, OSError):
                existing = []
        existing.extend(records)
        _atomic_write_json(
            self._archive_file,
            {"version": STATE_VERSION, "archived_trades": existing},
        )


# ── Module-level utilities ─────────────────────────────────────────────────────

def _utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string with Z suffix."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: pathlib.Path, data: dict) -> None:
    """
    Write *data* to *path* atomically using a sibling temp file.

    On POSIX, ``os.replace`` is a single atomic syscall.
    On Windows, it is not strictly atomic but is safe enough for our use case
    (the OS will not leave a half-written file visible).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pathlib.Path(str(path) + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        log.error("Failed to write state file %s: %s", path, exc)
        # Don't raise — a failed save is bad but must not crash the bot
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
