# Security Policy

## Reporting a vulnerability

If you find a security issue — in credential handling, order execution, or
anywhere else — please report it privately via
[GitHub's private vulnerability reporting](https://github.com/dtwijesekara/Elliott_Waves_Algo_TradingBot/security/advisories/new)
rather than opening a public issue. Include enough detail to reproduce it;
you should get an initial response within a few days.

## Handling API credentials

This bot authenticates to a real exchange account. A few rules the code
already enforces, and that apply to anyone deploying it:

- **Credentials are read only from environment variables** (via `.env`,
  loaded by `config/settings.py`) — never hard-coded, never passed as
  function arguments, and never written to log output
  (see [`execution/order_manager.py`](execution/order_manager.py)'s
  "Security model" docstring).
- `.env` is git-ignored. If you ever commit one by accident, treat the keys
  as compromised: revoke them on the exchange immediately and issue new ones
  — don't rely on removing the commit.
- Start with `SANDBOX_MODE=true` and Binance Demo/Testnet keys (see
  [`.env.example`](.env.example) for how to generate them). These keys can't
  touch real funds even if mishandled.
- Scope live API keys to the minimum permissions the bot needs (spot/futures
  trading) and **never enable withdrawal permissions** on a key used by this
  bot.

## Supported versions

This is a single-branch (`main`) personal project — security fixes land on
`main` and there isn't a maintained older-version branch to backport to.


---

📡 daily picks: [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
