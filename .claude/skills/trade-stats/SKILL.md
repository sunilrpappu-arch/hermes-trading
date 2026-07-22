---
name: trade-stats
description: Compute win rate, PnL, profit factor, and the reflection green-gate from trades.jsonl. Use for any "how are the trades doing / win rate / PF / are we live-ready" question instead of ad-hoc jq or python one-liners.
model: haiku
---

```bash
python3 scripts/analyze_trades.py                        # overall + green-gate
python3 scripts/analyze_trades.py --by strategy_version  # per-version breakdown
python3 scripts/analyze_trades.py --by asset
python3 scripts/analyze_trades.py --by close_reason
python3 scripts/analyze_trades.py --file <path>          # e.g. a pulled Railway copy
```

- Green-gate = net PnL > 0, profit factor ≥ 1.3, avgWin/avgLoss ≥ 1.6 — the script computes it identically every time; quote its PASS/fail checks rather than re-deriving.
- Local `state/trades.jsonl` may be empty — live trades accumulate on the Railway instance. If it's empty, say so and analyze a pulled copy via `--file` instead of concluding "no trades".
