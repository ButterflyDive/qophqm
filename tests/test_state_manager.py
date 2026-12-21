"""
tests/test_state_manager.py
----------------------------
Unit tests for:
  execution/state_manager.py  (StateManager, TradeRecord)
  execution/order_monitor.py  (OrderMonitor)

Run:
    python -m pytest tests/test_state_manager.py -v
"""

from __future__ import annotations

import json
import math
import pathlib
import time
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from config.settings import Settings
from engine.pattern_detector import DetectedSetup
from engine.wave_validator import WavePivots, WaveValidator
from execution.order_manager import OrderManager, OrderManagerConfig, OrderTicket
from execution.order_monitor import OrderMonitor
from execution.state_manager import (
    ACTIVE_STATUSES,
    DEAD_STATUSES,
    FILL_STATUSES,
    StateManager,
    TradeRecord,
    _utcnow,
)
from risk.risk_manager import PositionSize

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures and helpers
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_state_file(tmp_path) -> str:
    """A fresh temp path for each test — never pollutes the project directory."""
    return str(tmp_path / "bot_state.json")


@pytest.fixture
def sm(tmp_state_file) -> StateManager:
    """A fresh StateManager backed by a temp file."""
    return StateManager(state_file=tmp_state_file, max_candles_pending=3)


def _make_trade_record(
    trade_id: str = "BTC-USDT-20260609-001",
    order_id: str = "EX-12345",
    symbol: str = "BTC/USDT",
    direction: str = "BULLISH",
    timeframe: str = "1h",
    status: str = "PENDING",
    entry_price: float = 95_000.0,
    stop_loss: float = 94_000.0,
    take_profit: float = 97_463.0,
    quantity: float = 0.001,
    dollar_risk: float = 10.0,
    pivot_p0: float = 88_000.0,
    candles_open: int = 0,
) -> TradeRecord:
    now = _utcnow()
    return TradeRecord(
        trade_id=trade_id,
        order_id=order_id,
        symbol=symbol,
        direction=direction,
        timeframe=timeframe,
        status=status,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        quantity=quantity,
        dollar_risk=dollar_risk,
        pivot_p0=pivot_p0,
        pivot_p1=93_500.0,
        pivot_p2=91_000.0,
        pivot_p3=100_000.0,
        pivot_p4=97_000.0,
        pivot_p5=102_000.0,
        placed_at=now,
        updated_at=now,
        candles_open=candles_open,
    )


def _make_order_ticket(
    symbol: str = "BTC/USDT",
    direction: str = "BULLISH",
    entry_price: float = 95_000.0,
    stop_loss: float = 94_000.0,
    take_profit: float = 97_463.0,
    order_id: str = "EX-12345",
) -> OrderTicket:
    """Build a minimal valid OrderTicket for testing TradeRecord.from_ticket()."""
    pivots = WavePivots(
        P0=88_000, P1=93_500, P2=91_000,
        P3=100_000, P4=97_000, P5=102_000,
    )
    vr = WaveValidator(pivots).is_valid_impulse()
    ts = pd.Timestamp("2026-01-01T00:00:00", tz="UTC")
    setup = DetectedSetup(
        symbol=symbol, timeframe="1h", direction=direction,
        pivot_indices=[0, 10, 18, 30, 40, 50],
        pivot_timestamps=[ts] * 6,
        pivot_prices=[88_000, 93_500, 91_000, 100_000, 97_000, 102_000],
        validation_result=vr, detected_at=ts,
    )
    ps = PositionSize(
        quantity=0.001,
        entry_price=entry_price,
        stop_loss_price=stop_loss,
        dollar_risk=10.0,
        stop_distance=abs(entry_price - stop_loss),
        stop_distance_pct=abs(entry_price - stop_loss) / entry_price,
        notional_value=entry_price * 0.001,
        risk_pct_used=0.01,
        symbol=symbol,
    )
    return OrderTicket(
        setup=setup,
        position_size=ps,
        entry_order={"id": order_id, "status": "open"},
        sl_order=None,
        tp_order=None,
        take_profit_price=take_profit,
        entry_price_used=entry_price,
        dry_run=False,
        placed_at="2026-01-01T00:00:00Z",
    )


def _make_mock_order_manager(dry_run: bool = False) -> OrderManager:
    """Build a mock OrderManager that never hits the network."""
    settings = Settings()
    settings.EXCHANGE_ID = "binance"
    settings.RISK_PCT_PER_TRADE = 0.01
    cfg = OrderManagerConfig(dry_run=dry_run, max_retries=1, retry_delay_secs=0.0)
    mock_ex = MagicMock()
    mock_ex.has = {"fetchOHLCV": True, "fetchPositions": True}
    mock_ex.markets = {}
    mock_ex.set_sandbox_mode = MagicMock()
    with patch("execution.order_manager.OrderManager._build_exchange",
               return_value=mock_ex):
        om = OrderManager(settings, cfg)
    om.exchange = mock_ex
    return om


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — TradeRecord
# ═════════════════════════════════════════════════════════════════════════════

class TestTradeRecord:

    def test_default_status_is_pending(self):
        rec = _make_trade_record()
        assert rec.status == "PENDING"

    def test_is_pending_property(self):
        rec = _make_trade_record(status="PENDING")
        assert rec.is_pending is True
        assert rec.is_filled is False
        assert rec.is_active is True

    def test_is_filled_property(self):
        rec = _make_trade_record(status="FILLED")
        assert rec.is_filled is True
        assert rec.is_pending is False
        assert rec.is_active is True

    def test_cancelled_is_not_active(self):
        rec = _make_trade_record(status="CANCELLED")
        assert rec.is_active is False

    def test_invalidated_is_not_active(self):
        rec = _make_trade_record(status="INVALIDATED")
        assert rec.is_active is False

    def test_closed_is_not_active(self):
        rec = _make_trade_record(status="CLOSED")
        assert rec.is_active is False

    # ── Wave invalidation ────────────────────────────────────────────────

    def test_bull_invalidated_below_p0(self):
        rec = _make_trade_record(direction="BULLISH", pivot_p0=88_000.0)
        invalid, reason = rec.is_wave_invalidated(87_999.0)
        assert invalid is True
        assert "P0" in reason

    def test_bull_not_invalidated_above_p0(self):
        rec = _make_trade_record(direction="BULLISH", pivot_p0=88_000.0)
        invalid, _ = rec.is_wave_invalidated(88_001.0)
        assert invalid is False

    def test_bull_not_invalidated_at_exact_p0(self):
        """Close exactly at P0 is NOT invalidated (must be strictly below)."""
        rec = _make_trade_record(direction="BULLISH", pivot_p0=88_000.0)
        invalid, _ = rec.is_wave_invalidated(88_000.0)
        assert invalid is False

    def test_bear_invalidated_above_p0(self):
        rec = _make_trade_record(direction="BEARISH", pivot_p0=88_000.0)
        invalid, reason = rec.is_wave_invalidated(88_001.0)
        assert invalid is True
        assert "P0" in reason

    def test_bear_not_invalidated_below_p0(self):
        rec = _make_trade_record(direction="BEARISH", pivot_p0=88_000.0)
        invalid, _ = rec.is_wave_invalidated(87_999.0)
        assert invalid is False

    # ── Serialisation ────────────────────────────────────────────────────

    def test_to_dict_all_plain_types(self):
        rec = _make_trade_record()
        d = rec.to_dict()
        for k, v in d.items():
            assert isinstance(v, (str, int, float, bool, type(None))), (
                f"Field {k!r} has non-plain type {type(v)}"
            )

    def test_round_trip_json(self):
        rec = _make_trade_record()
        serialised = json.dumps(rec.to_dict())
        loaded_dict = json.loads(serialised)
        rec2 = TradeRecord.from_dict(loaded_dict)
        assert rec2.trade_id == rec.trade_id
        assert rec2.symbol   == rec.symbol
        assert math.isclose(rec2.entry_price, rec.entry_price)
        assert rec2.status   == rec.status

    def test_from_dict_ignores_unknown_keys(self):
        """Forward-compat: extra keys in JSON must not crash reconstruction."""
        rec = _make_trade_record()
        d = rec.to_dict()
        d["future_field_v2"] = "some_value"
        rec2 = TradeRecord.from_dict(d)
        assert rec2.trade_id == rec.trade_id

    def test_from_dict_handles_none_fill_price(self):
        rec = _make_trade_record()
        d = rec.to_dict()
        assert d["fill_price"] is None
        rec2 = TradeRecord.from_dict(d)
        assert rec2.fill_price is None

    # ── from_ticket factory ──────────────────────────────────────────────

    def test_from_ticket_creates_record(self):
        ticket = _make_order_ticket()
        rec = TradeRecord.from_ticket(ticket)
        assert isinstance(rec, TradeRecord)
        assert rec.status == "PENDING"
        assert rec.symbol == "BTC/USDT"

    def test_from_ticket_order_id_matches(self):
        ticket = _make_order_ticket(order_id="EX-99999")
        rec = TradeRecord.from_ticket(ticket)
        assert rec.order_id == "EX-99999"

    def test_from_ticket_prices_correct(self):
        ticket = _make_order_ticket(
            entry_price=95_000.0,
            stop_loss=94_000.0,
            take_profit=97_463.0,
        )
        rec = TradeRecord.from_ticket(ticket)
        assert math.isclose(rec.entry_price, 95_000.0)
        assert math.isclose(rec.stop_loss,   94_000.0)
        assert math.isclose(rec.take_profit, 97_463.0)

    def test_from_ticket_pivots_set(self):
        ticket = _make_order_ticket()
        rec = TradeRecord.from_ticket(ticket)
        assert rec.pivot_p0 == 88_000.0
        assert rec.pivot_p5 == 102_000.0

    def test_from_ticket_candles_open_zero(self):
        rec = TradeRecord.from_ticket(_make_order_ticket())
        assert rec.candles_open == 0

    def test_from_ticket_trade_id_unique(self):
        t1 = _make_order_ticket(order_id="1")
        t2 = _make_order_ticket(order_id="2")
        time.sleep(0.001)
        r1 = TradeRecord.from_ticket(t1)
        r2 = TradeRecord.from_ticket(t2)
        assert r1.trade_id != r2.trade_id


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — StateManager: load / save / atomic writes
# ═════════════════════════════════════════════════════════════════════════════

class TestStateManagerPersistence:

    def test_load_state_no_file_returns_zero(self, sm):
        n = sm.load_state()
        assert n == 0

    def test_load_state_creates_clean_state(self, sm):
        sm.load_state()
        assert sm.active_count == 0

    def test_add_trade_persists_to_file(self, sm, tmp_state_file):
        sm.load_state()
        rec = _make_trade_record()
        sm.add_trade(rec)
        assert pathlib.Path(tmp_state_file).exists()
        data = json.loads(pathlib.Path(tmp_state_file).read_text())
        assert len(data["active_trades"]) == 1
        assert data["active_trades"][0]["trade_id"] == rec.trade_id

    def test_state_file_has_version(self, sm, tmp_state_file):
        sm.load_state()
        sm.add_trade(_make_trade_record())
        data = json.loads(pathlib.Path(tmp_state_file).read_text())
        assert "version" in data
        assert "saved_at" in data

    def test_load_recovers_added_trade(self, tmp_state_file):
        """Create a StateManager, add a trade, then reload in a new instance."""
        sm1 = StateManager(state_file=tmp_state_file)
        sm1.load_state()
        sm1.add_trade(_make_trade_record(trade_id="ABC-001", status="PENDING"))

        sm2 = StateManager(state_file=tmp_state_file)
        n = sm2.load_state()
        assert n == 1
        rec = sm2.get_trade("ABC-001")
        assert rec is not None
        assert rec.symbol == "BTC/USDT"

    def test_load_counts_only_active(self, tmp_state_file):
        """load_state returns count of PENDING + FILLED, not CANCELLED."""
        sm1 = StateManager(state_file=tmp_state_file)
        sm1.load_state()
        sm1.add_trade(_make_trade_record(trade_id="T1", status="PENDING"))
        sm1.add_trade(_make_trade_record(trade_id="T2", status="CANCELLED"))

        sm2 = StateManager(state_file=tmp_state_file)
        n = sm2.load_state()
        assert n == 1   # only T1 is active

    def test_corrupt_file_starts_clean(self, tmp_state_file):
        """Corrupt JSON must not crash — rename and start clean."""
        pathlib.Path(tmp_state_file).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(tmp_state_file).write_text("{ not valid json }", encoding="utf-8")
        sm = StateManager(state_file=tmp_state_file)
        n = sm.load_state()
        assert n == 0
        corrupt = pathlib.Path(tmp_state_file).with_suffix(".corrupt")
        assert corrupt.exists()

    def test_empty_file_starts_clean(self, tmp_state_file):
        pathlib.Path(tmp_state_file).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(tmp_state_file).write_text("", encoding="utf-8")
        sm = StateManager(state_file=tmp_state_file)
        n = sm.load_state()
        assert n == 0

    def test_no_tmp_file_left_after_save(self, sm, tmp_state_file):
        sm.load_state()
        sm.add_trade(_make_trade_record())
        assert not pathlib.Path(tmp_state_file + ".tmp").exists()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — StateManager: mutations
# ═════════════════════════════════════════════════════════════════════════════

class TestStateManagerMutations:

    @pytest.fixture(autouse=True)
    def setup(self, sm):
        sm.load_state()
        self.sm = sm

    def test_add_trade_increments_active_count(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        assert self.sm.active_count == 1

    def test_add_duplicate_trade_id_is_noop(self):
        rec = _make_trade_record(trade_id="T1")
        self.sm.add_trade(rec)
        self.sm.add_trade(rec)  # duplicate
        assert self.sm.active_count == 1

    def test_mark_filled_updates_status(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        self.sm.mark_filled("T1", fill_price=95_010.0)
        rec = self.sm.get_trade("T1")
        assert rec.status == "FILLED"
        assert math.isclose(rec.fill_price, 95_010.0)

    def test_mark_filled_still_counts_as_active(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        self.sm.mark_filled("T1", fill_price=95_010.0)
        assert self.sm.active_count == 1

    def test_mark_filled_nonexistent_is_noop(self):
        self.sm.mark_filled("DOES-NOT-EXIST", fill_price=1.0)
        # No exception, no change
        assert self.sm.active_count == 0

    def test_mark_filled_already_filled_is_noop(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1", status="FILLED"))
        self.sm.mark_filled("T1", fill_price=95_010.0)
        # Should not crash or double-update

    def test_mark_cancelled_removes_from_active(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        self.sm.mark_cancelled("T1", reason="EXPIRY")
        assert self.sm.active_count == 0
        rec = self.sm.get_trade("T1")
        assert rec.status == "CANCELLED"
        assert rec.cancel_reason == "EXPIRY"

    def test_mark_invalidated_removes_from_active(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        self.sm.mark_invalidated("T1", reason="Close below P0")
        assert self.sm.active_count == 0
        rec = self.sm.get_trade("T1")
        assert rec.status == "INVALIDATED"

    def test_mark_closed_on_filled_trade(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1", status="FILLED"))
        self.sm.mark_closed("T1", reason="TP_HIT")
        rec = self.sm.get_trade("T1")
        assert rec.status == "CLOSED"
        assert self.sm.active_count == 0

    def test_increment_candle_count(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        n1 = self.sm.increment_candle_count("T1")
        n2 = self.sm.increment_candle_count("T1")
        assert n1 == 1
        assert n2 == 2
        assert self.sm.get_trade("T1").candles_open == 2

    def test_increment_candle_count_nonexistent(self):
        n = self.sm.increment_candle_count("DOES-NOT-EXIST")
        assert n == 0

    def test_increment_candle_ignores_non_pending(self):
        self.sm.add_trade(_make_trade_record(trade_id="T1", status="FILLED"))
        n = self.sm.increment_candle_count("T1")
        assert n == 0   # only PENDING trades are counted

    def test_mutations_persist_to_disk(self, tmp_state_file):
        self.sm.add_trade(_make_trade_record(trade_id="T1"))
        self.sm.mark_filled("T1", fill_price=95_010.0)

        sm2 = StateManager(state_file=tmp_state_file)
        sm2.load_state()
        rec = sm2.get_trade("T1")
        assert rec.status == "FILLED"
        assert math.isclose(rec.fill_price, 95_010.0)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — StateManager: queries
# ═════════════════════════════════════════════════════════════════════════════

class TestStateManagerQueries:

    @pytest.fixture(autouse=True)
    def setup(self, sm):
        sm.load_state()
        sm.add_trade(_make_trade_record(trade_id="T1", status="PENDING",
                                         symbol="BTC/USDT"))
        sm.add_trade(_make_trade_record(trade_id="T2", status="FILLED",
                                         symbol="ETH/USDT"))
        sm.add_trade(_make_trade_record(trade_id="T3", status="CANCELLED",
                                         symbol="BTC/USDT"))
        self.sm = sm

    def test_get_pending_trades(self):
        pending = self.sm.get_pending_trades()
        assert len(pending) == 1
        assert pending[0].trade_id == "T1"

    def test_get_filled_trades(self):
        filled = self.sm.get_filled_trades()
        assert len(filled) == 1
        assert filled[0].trade_id == "T2"

    def test_get_active_trades_includes_pending_and_filled(self):
        active = self.sm.get_active_trades()
        ids = {r.trade_id for r in active}
        assert ids == {"T1", "T2"}

    def test_active_count(self):
        assert self.sm.active_count == 2

    def test_pending_count(self):
        assert self.sm.pending_count == 1

    def test_symbol_has_active_true(self):
        assert self.sm.symbol_has_active("BTC/USDT") is True

    def test_symbol_has_active_false_for_cancelled(self):
        """T3 is CANCELLED — BTC/USDT still has T1 active."""
        assert self.sm.symbol_has_active("BTC/USDT") is True
        # Cancel T1
        self.sm.mark_cancelled("T1", "TEST")
        assert self.sm.symbol_has_active("BTC/USDT") is False

    def test_symbol_has_active_unknown_symbol(self):
        assert self.sm.symbol_has_active("SOL/USDT") is False

    def test_can_trade_below_max(self):
        assert self.sm.can_trade(max_open_trades=3) is True

    def test_can_trade_at_max(self):
        assert self.sm.can_trade(max_open_trades=2) is False

    def test_can_trade_above_max(self):
        assert self.sm.can_trade(max_open_trades=1) is False

    def test_get_trade_by_id(self):
        rec = self.sm.get_trade("T1")
        assert rec is not None
        assert rec.symbol == "BTC/USDT"

    def test_get_trade_nonexistent_returns_none(self):
        assert self.sm.get_trade("DOES-NOT-EXIST") is None


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — StateManager: archiving
# ═════════════════════════════════════════════════════════════════════════════

class TestStateManagerArchiving:

    def test_archive_old_moves_closed_trades(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file)
        sm.load_state()

        # Add a CLOSED trade with an old updated_at timestamp
        rec = _make_trade_record(trade_id="OLD-1", status="CLOSED")
        rec.updated_at = "2000-01-01T00:00:00Z"   # definitely old
        sm.add_trade(rec)

        # Also add an active trade that must NOT be archived
        sm.add_trade(_make_trade_record(trade_id="NEW-1", status="PENDING"))

        archived = sm.archive_old_trades(hours=1)
        assert archived == 1
        assert sm.get_trade("OLD-1") is None      # removed from active
        assert sm.get_trade("NEW-1") is not None  # still present

    def test_archive_creates_archive_file(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file)
        sm.load_state()
        rec = _make_trade_record(trade_id="OLD-1", status="CANCELLED")
        rec.updated_at = "2000-01-01T00:00:00Z"
        sm.add_trade(rec)
        sm.archive_old_trades(hours=1)

        archive_path = pathlib.Path(tmp_state_file).with_suffix(".archive.json")
        assert archive_path.exists()

    def test_archive_does_not_move_active_trades(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file)
        sm.load_state()
        rec = _make_trade_record(trade_id="ACT-1", status="PENDING")
        rec.updated_at = "2000-01-01T00:00:00Z"   # old but active
        sm.add_trade(rec)

        archived = sm.archive_old_trades(hours=1)
        assert archived == 0
        assert sm.get_trade("ACT-1") is not None


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — OrderMonitor: fill check
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderMonitorFillCheck:

    @pytest.fixture
    def monitor_and_sm(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file, max_candles_pending=3)
        sm.load_state()
        om = _make_mock_order_manager(dry_run=False)
        monitor = OrderMonitor(
            order_manager=om,
            state_manager=sm,
            max_candles_pending=3,
        )
        return monitor, sm, om

    def test_closed_order_marks_filled(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", order_id="EX-001")
        sm.add_trade(rec)

        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "closed",
            "filled": 0.001, "amount": 0.001, "average": 95_010.0, "price": 95_000.0,
        }
        monitor.run_tick({"BTC/USDT": 95_100.0})

        assert sm.get_trade("T1").status == "FILLED"
        assert math.isclose(sm.get_trade("T1").fill_price, 95_010.0)

    def test_open_order_stays_pending(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", order_id="EX-001")
        sm.add_trade(rec)

        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "open",
            "filled": 0.0, "amount": 0.001, "average": None, "price": 95_000.0,
        }
        monitor.run_tick({"BTC/USDT": 94_500.0})   # price above P0=88_000, no invalidation

        assert sm.get_trade("T1").status == "PENDING"

    def test_canceled_by_exchange_marks_cancelled(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", order_id="EX-001")
        sm.add_trade(rec)

        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "canceled",
            "filled": 0.0, "amount": 0.001, "average": None, "price": 95_000.0,
        }
        monitor.run_tick({"BTC/USDT": 94_500.0})

        assert sm.get_trade("T1").status == "CANCELLED"

    def test_fully_filled_open_treated_as_closed(self, monitor_and_sm):
        """open + filled==amount is treated as closed (defensive)."""
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", order_id="EX-001")
        sm.add_trade(rec)

        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "open",
            "filled": 0.001, "amount": 0.001, "average": 95_005.0, "price": 95_000.0,
        }
        monitor.run_tick({"BTC/USDT": 95_100.0})

        assert sm.get_trade("T1").status == "FILLED"

    def test_network_error_leaves_pending(self, monitor_and_sm):
        """A fetch_order network error should not mark the trade cancelled."""
        import ccxt
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", order_id="EX-001")
        sm.add_trade(rec)

        om.exchange.fetch_order.side_effect = ccxt.NetworkError("timeout")
        monitor.run_tick({"BTC/USDT": 95_100.0})

        assert sm.get_trade("T1").status == "PENDING"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — OrderMonitor: expiry check
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderMonitorExpiry:

    @pytest.fixture
    def monitor_and_sm(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file, max_candles_pending=3)
        sm.load_state()
        om = _make_mock_order_manager(dry_run=False)
        # Configure exchange to always return "open"
        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "open",
            "filled": 0.0, "amount": 0.001, "average": None, "price": 95_000.0,
        }
        om.exchange.cancel_order.return_value = {"id": "EX-001", "status": "canceled"}
        monitor = OrderMonitor(
            order_manager=om, state_manager=sm, max_candles_pending=3
        )
        return monitor, sm, om

    def test_expired_after_max_candles(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001", candles_open=3
        )
        sm.add_trade(rec)

        # This tick increments candles_open to 4 > max=3
        monitor.run_tick({"BTC/USDT": 94_500.0})

        assert sm.get_trade("T1").status == "CANCELLED"
        assert "EXPIRY" in sm.get_trade("T1").cancel_reason

    def test_not_expired_below_max(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001", candles_open=1
        )
        sm.add_trade(rec)

        # candles_open becomes 2 — still below max=3
        monitor.run_tick({"BTC/USDT": 94_500.0})

        assert sm.get_trade("T1").status == "PENDING"

    def test_expiry_cancels_order_on_exchange(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001", candles_open=3
        )
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 94_500.0})

        om.exchange.cancel_order.assert_called_once_with("EX-001", "BTC/USDT")

    def test_candle_counter_increments_each_tick(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001", candles_open=0
        )
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 94_500.0})
        assert sm.get_trade("T1").candles_open == 1

        monitor.run_tick({"BTC/USDT": 94_500.0})
        assert sm.get_trade("T1").candles_open == 2


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — OrderMonitor: wave invalidation
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderMonitorInvalidation:

    @pytest.fixture
    def monitor_and_sm(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file, max_candles_pending=10)
        sm.load_state()
        om = _make_mock_order_manager(dry_run=False)
        om.exchange.fetch_order.return_value = {
            "id": "EX-001", "status": "open",
            "filled": 0.0, "amount": 0.001, "average": None, "price": 95_000.0,
        }
        om.exchange.cancel_order.return_value = {"id": "EX-001", "status": "canceled"}
        monitor = OrderMonitor(
            order_manager=om, state_manager=sm, max_candles_pending=10
        )
        return monitor, sm, om

    def test_bull_invalidated_when_close_below_p0(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001",
            direction="BULLISH", pivot_p0=88_000.0,
        )
        sm.add_trade(rec)

        # Close below P0 → invalidated
        monitor.run_tick({"BTC/USDT": 87_000.0})

        assert sm.get_trade("T1").status == "INVALIDATED"

    def test_bull_not_invalidated_close_above_p0(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001",
            direction="BULLISH", pivot_p0=88_000.0,
        )
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 89_000.0})

        assert sm.get_trade("T1").status == "PENDING"

    def test_bear_invalidated_when_close_above_p0(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001",
            direction="BEARISH", pivot_p0=88_000.0,
        )
        sm.add_trade(rec)

        # Close above P0 for bearish → invalidated
        monitor.run_tick({"BTC/USDT": 89_000.0})

        assert sm.get_trade("T1").status == "INVALIDATED"

    def test_invalidation_cancels_order_on_exchange(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001",
            direction="BULLISH", pivot_p0=88_000.0,
        )
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 87_000.0})

        om.exchange.cancel_order.assert_called_once()

    def test_missing_close_price_skips_invalidation(self, monitor_and_sm):
        """If close price is not in the map, invalidation is skipped."""
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(
            trade_id="T1", order_id="EX-001",
            direction="BULLISH", pivot_p0=88_000.0,
        )
        sm.add_trade(rec)

        # Pass empty close prices — no invalidation possible
        monitor.run_tick({})

        assert sm.get_trade("T1").status == "PENDING"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — OrderMonitor: dry-run mode
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderMonitorDryRun:

    @pytest.fixture
    def monitor_and_sm(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file, max_candles_pending=3)
        sm.load_state()
        om = _make_mock_order_manager(dry_run=True)
        monitor = OrderMonitor(
            order_manager=om, state_manager=sm, max_candles_pending=3
        )
        return monitor, sm, om

    def test_dry_run_orders_never_call_exchange(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", candles_open=5)
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 80_000.0})  # below P0 — would invalidate live

        # In dry-run, exchange.cancel_order must never be called
        om.exchange.cancel_order.assert_not_called()

    def test_dry_run_pending_stays_open_indefinitely(self, monitor_and_sm):
        """In dry-run the fill mock always returns 'open'."""
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", candles_open=0)
        sm.add_trade(rec)

        # Simulate several ticks — candle count goes up but expiry logic
        # in dry-run still cancels state (just not on exchange)
        for _ in range(2):
            monitor.run_tick({"BTC/USDT": 94_500.0})

        assert sm.get_trade("T1").status == "PENDING"

    def test_dry_run_expiry_updates_state_not_exchange(self, monitor_and_sm):
        """Expiry in dry-run: state is updated but exchange.cancel_order not called."""
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", candles_open=3)
        sm.add_trade(rec)

        monitor.run_tick({"BTC/USDT": 94_500.0})

        # State is updated to CANCELLED
        assert sm.get_trade("T1").status == "CANCELLED"
        # But exchange was not touched
        om.exchange.cancel_order.assert_not_called()


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — OrderMonitor: FILLED position monitoring
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderMonitorFilledPositions:

    @pytest.fixture
    def monitor_and_sm(self, tmp_state_file):
        sm = StateManager(state_file=tmp_state_file)
        sm.load_state()
        om = _make_mock_order_manager(dry_run=False)
        om.exchange.has = {"fetchPositions": True, "fetchOHLCV": True}
        monitor = OrderMonitor(order_manager=om, state_manager=sm)
        return monitor, sm, om

    def test_filled_position_closed_when_not_in_positions(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", symbol="BTC/USDT", status="FILLED")
        rec.fill_price = 95_010.0
        sm.add_trade(rec)

        # fetch_positions returns empty list → position is gone → mark CLOSED
        om.exchange.fetch_positions.return_value = []
        monitor.run_tick({"BTC/USDT": 97_000.0})

        assert sm.get_trade("T1").status == "CLOSED"

    def test_filled_position_stays_filled_when_still_open(self, monitor_and_sm):
        monitor, sm, om = monitor_and_sm
        rec = _make_trade_record(trade_id="T1", symbol="BTC/USDT", status="FILLED")
        rec.fill_price = 95_010.0
        sm.add_trade(rec)

        # fetch_positions returns the symbol with non-zero notional
        om.exchange.fetch_positions.return_value = [
            {"symbol": "BTC/USDT", "notional": 100.0}
        ]
        monitor.run_tick({"BTC/USDT": 96_000.0})

        assert sm.get_trade("T1").status == "FILLED"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11 — Constants and edge cases
# ═════════════════════════════════════════════════════════════════════════════

class TestConstants:

    def test_fill_statuses_contains_closed(self):
        assert "closed" in FILL_STATUSES

    def test_dead_statuses_contains_canceled(self):
        assert "canceled" in DEAD_STATUSES

    def test_active_statuses_contains_open(self):
        assert "open" in ACTIVE_STATUSES

    def test_utcnow_is_iso8601(self):
        ts = _utcnow()
        assert "T" in ts and ts.endswith("Z")

    def test_state_manager_thread_safety(self, tmp_state_file):
        """Multiple threads adding trades must not corrupt the state file."""
        import threading
        sm = StateManager(state_file=tmp_state_file)
        sm.load_state()

        def add_trades(n: int) -> None:
            for i in range(n):
                sm.add_trade(_make_trade_record(
                    trade_id=f"THREAD-{threading.get_ident()}-{i}"
                ))

        threads = [threading.Thread(target=add_trades, args=(5,)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # All 20 trades (4 threads × 5 each) must be present
        assert sm.active_count == 20
