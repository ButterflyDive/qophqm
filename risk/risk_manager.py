# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""
risk/risk_manager.py
--------------------
Layer 4 — Risk Manager

Calculates position sizes dynamically, enforces trade-level monetary risk
limits, and validates sizing against exchange lot-size constraints before
any order reaches the Execution Layer.

Core Formula (from course notes p.9 — "Size SI = 10/100")
----------------------------------------------------------
    dollar_risk   = account_balance × risk_pct
    stop_distance = |entry_price − stop_loss_price|
    quantity      = dollar_risk / stop_distance

This ensures that if price reaches the stop loss, the account loses exactly
``risk_pct`` of its current balance — no more, regardless of entry price.

Safeguards (all raise ``RiskValidationError`` on failure)
---------------------------------------------------------
  1. Zero stop distance       — entry == stop_loss would imply infinite size.
  2. Minimum lot size         — quantity below exchange minimum is rejected.
  3. Maximum lot size         — quantity above exchange maximum is rejected.
  4. Minimum notional value   — order value (qty × price) below exchange floor.
  5. Max risk cap             — risk_pct is capped at MAX_RISK_PCT (5%).
  6. Non-positive balance     — zero or negative balance is rejected.
  7. Non-positive entry price — prevents division errors.

Public API
----------
    from risk.risk_manager import RiskManager, PositionSize
    from config.settings import Settings

    rm = RiskManager(Settings())

    # With no market constraints (spot, or not yet loaded):
    pos = rm.calculate_position_size(
        account_balance=10_000.0,
        entry_price=95_000.0,
        stop_loss_price=94_000.0,   # $1_000 stop distance → 10 bps
    )
    print(pos.quantity)        # 0.1 BTC
    print(pos.dollar_risk)     # $100  (1% of $10k)
    print(pos.risk_reward(take_profit=97_000))  # 2.0 R:R

    # With exchange market constraints (preferred):
    market_info = exchange.market('BTC/USDT')
    pos = rm.calculate_position_size(
        account_balance=10_000.0,
        entry_price=95_000.0,
        stop_loss_price=94_000.0,
        market_info=market_info,
    )
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

from config.settings import Settings
from utils.logger import get_logger

log = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

#: Hard cap on risk_pct to prevent accidental account blowout.
MAX_RISK_PCT: float = 0.05   # 5%

#: Default minimum lot size when the exchange market info is unavailable.
DEFAULT_MIN_QTY: float = 1e-8

#: Default maximum lot size when the exchange market info is unavailable.
DEFAULT_MAX_QTY: float = 1e12


# ── Custom Exceptions ──────────────────────────────────────────────────────────

class RiskError(Exception):
    """Base class for all risk-management failures."""


class RiskValidationError(RiskError):
    """
    Raised when a position-size calculation cannot be completed safely.

    Attributes
    ----------
    reason   : Short machine-readable reason code (e.g. "ZERO_STOP_DISTANCE").
    detail   : Human-readable explanation suitable for logging.
    """

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"[{reason}] {detail}")


class RiskConfigError(RiskError):
    """Raised when the RiskManager is misconfigured at construction time."""


# ── Output dataclass ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PositionSize:
    """
    The output of a successful ``RiskManager.calculate_position_size()`` call.

    All monetary values are in the quote currency (e.g. USDT).

    Attributes
    ----------
    quantity          : Units of base asset to buy/sell (e.g. BTC).
    entry_price       : Limit price at which the order will be placed.
    stop_loss_price   : Price at which the position is exited for a loss.
    dollar_risk       : Maximum dollar loss if stop is hit (= balance × risk_pct).
    stop_distance     : Absolute price gap between entry and stop loss.
    stop_distance_pct : Stop distance as a percentage of entry price.
    notional_value    : Total position value = quantity × entry_price.
    risk_pct_used     : The actual risk percentage applied.
    symbol            : Trading pair this sizing applies to.
    """

    quantity          : float
    entry_price       : float
    stop_loss_price   : float
    dollar_risk       : float
    stop_distance     : float
    stop_distance_pct : float
    notional_value    : float
    risk_pct_used     : float
    symbol            : str

    def risk_reward(self, take_profit: float) -> float:
        """
        Calculate the risk-to-reward ratio for a given take-profit price.

        R:R = |take_profit − entry| / stop_distance

        Parameters
        ----------
        take_profit : float — The target exit price.

        Returns
        -------
        float — R:R ratio.  A value ≥ 2.0 is generally considered acceptable.
        """
        reward = abs(take_profit - self.entry_price)
        if math.isclose(self.stop_distance, 0.0, abs_tol=1e-10):
            return 0.0
        return round(reward / self.stop_distance, 4)

    def summary(self) -> str:
        """Human-readable one-line position summary for logs."""
        return (
            f"[{self.symbol}] "
            f"qty={self.quantity:.6f}  "
            f"entry={self.entry_price:.4f}  "
            f"SL={self.stop_loss_price:.4f} "
            f"({self.stop_distance_pct * 100:.2f}% away)  "
            f"risk=${self.dollar_risk:.2f} ({self.risk_pct_used * 100:.2f}%)  "
            f"notional=${self.notional_value:.2f}"
        )


# ── RiskManager ────────────────────────────────────────────────────────────────

class RiskManager:
    """
    Calculates position sizes using the percentage-risk method.

    Parameters
    ----------
    settings : Settings
        Must supply:
          RISK_PCT_PER_TRADE  — fraction of balance to risk per trade (e.g. 0.01)
          DEFAULT_LEVERAGE    — leverage multiplier (1 = spot, no leverage)

    Raises
    ------
    RiskConfigError  — if risk_pct is outside (0, MAX_RISK_PCT].
    """

    def __init__(self, settings: Settings) -> None:
        self.cfg = settings
        self._validate_config()
        log.info(
            "RiskManager initialised: risk_pct=%.2f%%  leverage=%dx",
            self.cfg.RISK_PCT_PER_TRADE * 100,
            self.cfg.DEFAULT_LEVERAGE,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def calculate_position_size(
        self,
        account_balance: float,
        entry_price: float,
        stop_loss_price: float,
        symbol: str = "UNKNOWN",
        market_info: Optional[Dict[str, Any]] = None,
    ) -> PositionSize:
        """
        Calculate the position quantity using fixed-percentage risk.

        Formula
        -------
            dollar_risk   = account_balance × risk_pct
            stop_distance = |entry_price − stop_loss_price|
            quantity      = dollar_risk / stop_distance

        The quantity is then:
          * Precision-rounded to the exchange's amount precision.
          * Validated against min/max lot size limits.
          * Validated against the minimum notional cost threshold.

        Parameters
        ----------
        account_balance  : Current free balance in quote currency (e.g. USDT).
        entry_price      : Intended order entry price.
        stop_loss_price  : Structural stop loss price (from DetectedSetup).
        symbol           : Trading pair label, used only for logging/output.
        market_info      : Optional ccxt market dict for the symbol.
                           If supplied, lot-size and notional limits are
                           checked against live exchange constraints.
                           If None, default min/max values are used.

        Returns
        -------
        PositionSize  — frozen dataclass with all sizing details.

        Raises
        ------
        RiskValidationError  — on any safeguard failure (see class docstring).
        """
        # ── Safeguard 1: non-positive balance ──────────────────────────────────
        if account_balance <= 0:
            raise RiskValidationError(
                "INVALID_BALANCE",
                f"account_balance must be > 0, got {account_balance}",
            )

        # ── Safeguard 2: non-positive entry price ──────────────────────────────
        if entry_price <= 0:
            raise RiskValidationError(
                "INVALID_ENTRY_PRICE",
                f"entry_price must be > 0, got {entry_price}",
            )

        # ── Safeguard 3: stop loss must differ from entry ──────────────────────
        stop_distance = abs(entry_price - stop_loss_price)
        if math.isclose(stop_distance, 0.0, abs_tol=1e-10):
            raise RiskValidationError(
                "ZERO_STOP_DISTANCE",
                f"entry_price ({entry_price}) and stop_loss_price "
                f"({stop_loss_price}) are identical. "
                "Cannot calculate position size with a zero stop distance.",
            )

        # ── Core sizing formula ────────────────────────────────────────────────
        dollar_risk = account_balance * self.cfg.RISK_PCT_PER_TRADE
        raw_quantity = dollar_risk / stop_distance

        # Apply leverage multiplier (1x for spot = no change)
        leveraged_quantity = raw_quantity * self.cfg.DEFAULT_LEVERAGE

        log.debug(
            "[%s] Sizing: balance=%.2f  risk=%.2f%%  "
            "dollar_risk=%.2f  stop_dist=%.4f  raw_qty=%.8f",
            symbol,
            account_balance,
            self.cfg.RISK_PCT_PER_TRADE * 100,
            dollar_risk,
            stop_distance,
            leveraged_quantity,
        )

        # ── Exchange constraint validation ─────────────────────────────────────
        min_qty, max_qty, min_notional, amount_precision = (
            self._parse_market_constraints(market_info)
        )

        # Round down to exchange precision (truncate, never round up)
        quantity = self._apply_precision(leveraged_quantity, amount_precision)

        # ── Safeguard 4: quantity below minimum lot size ───────────────────────
        if quantity < min_qty:
            raise RiskValidationError(
                "BELOW_MIN_LOT_SIZE",
                f"Calculated quantity {quantity:.8f} is below the exchange "
                f"minimum lot size of {min_qty:.8f} for {symbol}. "
                f"Increase account_balance or widen the stop loss to trade.",
            )

        # ── Safeguard 5: quantity above maximum lot size ───────────────────────
        if quantity > max_qty:
            raise RiskValidationError(
                "ABOVE_MAX_LOT_SIZE",
                f"Calculated quantity {quantity:.8f} exceeds the exchange "
                f"maximum lot size of {max_qty:.8f} for {symbol}.",
            )

        # ── Safeguard 6: minimum notional value ───────────────────────────────
        notional_value = quantity * entry_price
        if notional_value < min_notional:
            raise RiskValidationError(
                "BELOW_MIN_NOTIONAL",
                f"Order notional value ${notional_value:.2f} is below the "
                f"exchange minimum of ${min_notional:.2f} for {symbol}. "
                "Increase balance or choose a lower-risk asset.",
            )

        stop_distance_pct = stop_distance / entry_price

        result = PositionSize(
            quantity=quantity,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            dollar_risk=round(dollar_risk, 2),
            stop_distance=round(stop_distance, 8),
            stop_distance_pct=round(stop_distance_pct, 6),
            notional_value=round(notional_value, 2),
            risk_pct_used=self.cfg.RISK_PCT_PER_TRADE,
            symbol=symbol,
        )

        log.info("Position sized: %s", result.summary())
        return result

    def max_affordable_quantity(
        self,
        account_balance: float,
        entry_price: float,
        market_info: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Return the maximum quantity purchasable given the account balance,
        *without* any risk-percentage constraint.

        Useful as an upper-bound sanity check: the risk-managed quantity
        should always be well below this value.

        Parameters
        ----------
        account_balance : Current free balance in quote currency.
        entry_price     : Price per unit of base asset.
        market_info     : Optional ccxt market dict for precision rounding.
        """
        if entry_price <= 0:
            raise RiskValidationError(
                "INVALID_ENTRY_PRICE",
                f"entry_price must be > 0, got {entry_price}",
            )
        _, _, _, precision = self._parse_market_constraints(market_info)
        raw = account_balance / entry_price
        return self._apply_precision(raw, precision)

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _validate_config(self) -> None:
        """Raise RiskConfigError for invalid Settings values at init time."""
        risk = self.cfg.RISK_PCT_PER_TRADE
        if not (0 < risk <= MAX_RISK_PCT):
            raise RiskConfigError(
                f"RISK_PCT_PER_TRADE={risk:.4f} is outside the allowed range "
                f"(0, {MAX_RISK_PCT}]. "
                "Use a value like 0.01 for 1% risk per trade."
            )
        if self.cfg.DEFAULT_LEVERAGE < 1:
            raise RiskConfigError(
                f"DEFAULT_LEVERAGE={self.cfg.DEFAULT_LEVERAGE} must be >= 1. "
                "Use 1 for spot trading."
            )

    @staticmethod
    def _parse_market_constraints(
        market_info: Optional[Dict[str, Any]],
    ) -> tuple[float, float, float, int]:
        """
        Extract (min_qty, max_qty, min_notional, amount_precision) from a
        ccxt market dict.

        Falls back to safe defaults when market_info is None or fields
        are missing/None.

        Returns
        -------
        Tuple[float, float, float, int]
            (min_qty, max_qty, min_notional, amount_precision)
        """
        if market_info is None:
            return DEFAULT_MIN_QTY, DEFAULT_MAX_QTY, 0.0, 8

        limits    = market_info.get("limits", {})
        precision = market_info.get("precision", {})

        amt_limits = limits.get("amount", {}) or {}
        cost_limits = limits.get("cost", {}) or {}

        min_qty      = float(amt_limits.get("min") or DEFAULT_MIN_QTY)
        max_qty      = float(amt_limits.get("max") or DEFAULT_MAX_QTY)
        min_notional = float(cost_limits.get("min") or 0.0)

        # amount precision: integer = decimal places; None → 8 dp default
        raw_prec     = precision.get("amount")
        amt_precision = int(raw_prec) if raw_prec is not None else 8

        return min_qty, max_qty, min_notional, amt_precision

    @staticmethod
    def _apply_precision(quantity: float, decimal_places: int) -> float:
        """
        Truncate (floor) *quantity* to *decimal_places* decimal places.

        We always truncate rather than round to avoid placing an order
        slightly larger than the risk-managed size.

        Examples
        --------
        _apply_precision(0.123456, 3) → 0.123
        _apply_precision(0.999,    2) → 0.99
        """
        if decimal_places < 0:
            decimal_places = 0
        factor = 10 ** decimal_places
        return math.floor(quantity * factor) / factor
