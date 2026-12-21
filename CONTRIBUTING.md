# Contributing

Thanks for considering a contribution to the Elliott Wave Trading Bot.

## Getting set up

```bash
git clone https://github.com/dtwijesekara/Elliott_Waves_Algo_TradingBot.git
cd Elliott_Waves_Algo_TradingBot
python -m venv .venv
.venv\Scripts\activate        # Windows — use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env          # then fill in Binance Demo/Testnet keys — see .env.example
```

## Before opening a PR

```bash
ruff check .                                        # lint
pytest -m "not live and not live_integration" -v     # unit + integration tests (no network)
```

Both must pass. CI runs the same checks on every push and PR (see
[.github/workflows/ci.yml](.github/workflows/ci.yml)).

Tests marked `live` or `live_integration` hit a real exchange (Binance
Testnet) and require credentials in `.env` — they're excluded from CI and
most local runs. Only add to them if you're changing exchange-facing code
and have testnet keys to verify against.

## Project layout

The bot is organized as four sequential layers — `data/` → `engine/` →
`risk/` + `execution/` — plus `execution/state_manager.py` and
`execution/order_monitor.py` for persistence and lifecycle tracking. See the
[README architecture section](README.md#architecture) for the full picture.
When adding a feature, keep it inside the layer it belongs to rather than
reaching across layers directly — `main.py` is the only place that wires
them together.

## Code style

- Match the existing docstring style: a module-level docstring explaining
  *why* a design decision was made, not just what the code does.
- Run `ruff check .` (config lives in `pyproject.toml`) before committing.
- New logic needs test coverage in the corresponding `tests/test_*.py` file.
- Elliott Wave rule changes should cite the source rule/page (see existing
  docstrings in `engine/wave_validator.py` and `engine/fibonacci.py` for the
  convention) so the reasoning is traceable.

## Reporting bugs / proposing features

Use the issue templates — they ask for the context that's actually useful
for a wave-detection or execution bug (symbol, timeframe, config, logs).

## A note on trading logic changes

This bot places real orders when `DRY_RUN=false`. Any change touching
`execution/`, `risk/`, or order-sizing logic should be tested in `DRY_RUN=true`
and then on Binance Testnet (`SANDBOX_MODE=true`) before being proposed for
live use. Please describe your testing in the PR — see the checklist in the
PR template.
