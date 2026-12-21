# Changelog

This project doesn't cut versioned releases yet (single `main` branch), so
this isn't a semver changelog — it's a record of the real bugs found and
fixed during development, kept because each one changed a design decision
and the reasoning is worth keeping visible. Sourced from the fix notes in
the code itself (`data/ingestion.py`, `main.py`) rather than written after
the fact.

## Data ingestion hardening

- **BUG-1 (critical — phantom pivot):** corrupt candles were originally
  removed with `dropna()` + a positive-price filter. Dropping rows created
  a timestamp gap that the ZigZag pivot detector read as a real price move.
  On Binance Sandbox, a corrupt `close=0` candle made the next real candle
  look like a jump from ~76,000 to 1,097 (a leaked 2017 all-time-low from
  the sandbox feed) — a fake 98.6% crash that invalidated an entire wave
  count. **Fix:** repair corrupt OHLC values via forward-fill (with a
  backward-fill fallback for a corrupt first candle) instead of dropping
  them, so a repaired candle reads as a flat bar with zero net movement.
- **BUG-2 (defence-in-depth):** even with ffill repair, a non-zero but
  implausible price could pass through silently. Added a MAD-based outlier
  detector that flags and repairs (never drops) candles that deviate too
  far from the rolling median.
- **BUG-3 (empty-DataFrame crash):** `build_close_price_map` called
  `iloc[-1]` on the result of a single-candle fetch; if that one candle was
  corrupt, the DataFrame could end up empty and the call raised an
  unguarded `IndexError`. Fixed with an explicit `df.empty` guard.

## Multi-symbol rate-limiting

- **BUG-4:** close-price fetches across multiple symbols had no pacing
  between exchange calls, risking HTTP 429 bursts. Fixed by adding
  `INTER_SYMBOL_SLEEP` between each symbol's fetch in
  `build_close_price_map`.
- **BUG-5:** the same rate-limit gap existed in the main per-symbol scan
  loop. Fixed by sleeping `INTER_SYMBOL_SLEEP` between each symbol's full
  scan tick, so `SYMBOLS=BTC/USDT,ETH/USDT,SOL/USDT` stays well under
  Binance's request budget instead of bursting all three at once.

## Architecture evolution

- Multi-symbol support was added on top of the original single-symbol
  design: each symbol is gated independently via
  `StateManager.symbol_has_active()` so a pending order on one pair never
  blocks entries on another, while `MAX_OPEN_TRADES` still caps total
  exposure across all symbols combined.


---

📡 Signals: [free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
