# Hermes Crypto — HANDOFF
_Last updated: 2026-07-30_

## 2026-12-15 — sentinel stop no longer latches (on branch `claude/sentinel-auto-resume`, not yet on main)
- Finding: the black-swan sentinel set `all_stop` around 3 Dec (extreme fear) and nothing ever cleared it, so the bot took no paper trades for 12 days. Sunil had not stopped it.
- Fix (`run.py`, `dashboard.py`): a stop set by the sentinel is tagged `all_stop_source: "sentinel"` in `controls.json` and is lifted automatically when the sentinel stops reporting a critical event. A stop set from the dashboard is tagged `manual` and stays until Resume is pressed.
- Ops done the same day at Sunil's request: stats reset via `/api/reset-stats` (735 trades archived on the volume as `history/trades_archive_1797316924.jsonl`; hypotheses cleared), then `resume`. Fresh paper baseline starts 15 Dec 2026, still v30.

## Status
**v30 — live on Railway, flat $50 sizing**

Trades.jsonl archived to `state/trades_pre_v28b.jsonl` (525 trades, -$219.45 total).
Reflection state reset. Fresh baseline starts now.

## What changed v27 → v29

### v28 (A1–A5, commit af41c1b)
- **A1** conviction gate: min_conviction set to 0 (scoring was noise across 525 trades)
- **A2** ATR trailing + fee-adjusted breakeven floor (entry ± 2×fee)
- **A3** risk-based sizing: deployed = risk_usd / (sl_pct × leverage); conviction_risk tiers $2/$3/$4
- **A4** min R:R 1.8× fee-net; TP fallback 4.5% (was 3.0%)
- **A5** backtest.py now models fees (0.2% round-trip) + ATR trailing

### v28b patch (commit d3b14aa)
- Trail activation delayed **1R → 1.5R** in loop.py (`one_r_half` variable)
- ATR mult widened **1.5× → 2.5×** in strategy.yaml

### v29 (self-improve fixed)
- **SELF_IMPROVE_APPLY default flipped to `true`** — backtest parity now trusted
- Fixed stale PARAM_BOUNDS: `conviction_sizing.*` keys replaced with `conviction_risk.*`
- Added `trailing_sl.atr_mult` as tunable (bounds 1.5–3.5, step 0.5)
- Added step sizes for new conviction_risk params

### v30 (flat $50 sizing)
- **Risk-based sizing disabled** — replaced with flat $50 per trade
- `conviction_risk.*` tiers removed from strategy.yaml and PARAM_BOUNDS
- Self-improve now tunes `flat_position_usdt` ($25–$100, step $5) based on overall WR
- Downtime shadow comparison updated to reflect flat sizing

## Why we were losing (525-trade root cause)
- 94.5% of trades exited via stop_loss; only 3.6% hit TP
- avgWin $1.20 < avgLoss $1.78 → effective R:R 0.67 (breakeven needed 59.7% WR vs actual 45.7%)
- Root cause: 1.5×ATR trail activating at 1R on 15m candles evicted winners before they could reach TP
- Conviction scoring was pure noise: WR 41%→54% with no trend across scores 1–5
- Dynamic sizing hurt: Score 5 avgLoss -$3.48 vs Score 1 -$1.28

## Next milestone
**50 trades**: compare stop_loss vs take_profit split against 94.5%/3.6% baseline.
If TP hit rate is climbing toward 10%+, the trail widening is working.

**Green gate** (60 trades): net > 0, profit factor ≥ 1.3, avg win/loss ≥ 1.6.
Once green gate passes, consider raising conviction_risk caps.

## Key files
- `hermes_trading/version.py` — bump STRATEGY_VERSION here only (single source of truth)
- `hermes_trading/loop.py:~955` — trail activation (`one_r_half = entry ± sl_dist * 1.5`)
- `hermes_trading/self_improve.py` — PARAM_BOUNDS, PARAM_STEPS, _apply_enabled default
- `hermes_trading/backtest.py` — must model fees + ATR trailing (done in A5)
- `state/strategy.yaml` — live params; hot-reloaded each loop iteration (no restart needed)
- `state/trades.jsonl` — `exit_price` presence = closed trade; `net_pnl_usdt` = fee-adjusted PnL
- `state/trades_pre_v28b.jsonl` — archived 525-trade history

## Railway ops
- Auto-deploy on `git push` to main
- Console: `kill 1` restarts container (Railway auto-restarts from latest deploy)
- `state/strategy.yaml` changes take effect next loop tick without restart
- Telegram + *.up.railway.app blocked on local network — verify via Railway GraphQL logs

## Gotchas
- Local `state/trades.jsonl` is empty — real data lives on the Railway volume
- `pnl_pct` in trade records already includes leverage; don't double-count
- Paper mode charges commission but NOT slippage; live adds 0.1%
- Always commit + push after every code change; update dashboard strategy modal and this file
