# HANDOFF — Implement v28 (exit-engine fix)

**Written 2026-07-16 by Fable 5. For the next session (Sonnet 5 / Opus 4.8) in `~/hermes-trading`.**
**Read `pnl_eval_V0.md` first — it is the full diagnosis + spec. This file is the work order.**

## Context in one paragraph

255 paper trades, net −$128. Diagnosis (verified against code, not just stats): the exit
engine truncates winners (breakeven-at-1R + percent-of-peak trailing) while losers run to
full stop; sizing puts the most capital on the widest-stop setups; real fee drag is 0.2%
of notional (~0.3–0.4% of deployed with leverage), not 0.10%; and backtest.py models
neither fees nor trailing, so self_improve's verdicts are noise. Win rate is fine (52–58%).
v26-era exits needed 66% WR to break even. Do NOT touch entry logic in v28.

## Work order (do in this sequence, one commit per step)

### 1. A1 — Conviction gate: block score 0–1, shadow-log instead
- `loop.py` entry path (~line 1455): after `_conviction_capital()` returns
  `(usdt, score)`, if `score < min_conviction` → skip deployment, call
  `record_shadow_trade(...)` (already imported at loop.py:51 from downtime.py) with the
  full setup so self-improve keeps the data, then `continue`/return without opening.
- `strategy.yaml` + `state_defaults/strategy.yaml`: add
  ```yaml
  entry_gates:
    min_conviction: 2
  ```
- Remove/ignore the `low:` tier in `conviction_sizing` (it can no longer fire).

### 2. A2 — ATR trailing + fee-adjusted breakeven floor
- `loop.py:935–975`. Keep activation at 1R and keep SL monotonic (never loosen).
- Breakeven floor: `entry ± 2×COMMISSION_PCT×entry` (≈0.4% beyond entry, direction-aware)
  instead of raw `entry_p` — scratches must net ≥ $0.
- Trail distance: `1.5 × atr(highs, lows, closes, 14)` on 15m candles from peak.
  `atr()` already exists — `indicators.py:175`. 15m candles are already fetched in the
  loop; pass highs/lows/closes through to the trail block.
- Replace `trail_pct` config with:
  ```yaml
  trailing_sl:
    enabled: true
    mode: atr          # was pct
    atr_mult: 1.5
    atr_period: 14
  ```
  Keep the pct branch as fallback if `mode: pct` for easy rollback.

### 3. A3 — Risk-based sizing (replaces capital tiers)
- `loop.py:_conviction_capital()` (~line 603): return risk dollars, and compute
  `deployed = risk_usd / (sl_distance_pct × leverage)`, capped at $100. SL distance is
  known at entry (structural levels from indicators.py); wire it into the sizing call.
- `strategy.yaml`:
  ```yaml
  conviction_risk:     # max $ lost if SL hits (replaces conviction_sizing)
    medium:    2.0
    high:      3.0
    very_high: 4.0
  ```
- Watch out: self_improve.py tunes `conviction_sizing` bounds — update or disable that
  tuner so it doesn't resurrect the old block (see step 5).

### 4. A4 — Fee-aware min_rr + asymmetric TP
- `loop.py` ~line 1306: `min_rr = 1.8`, computed net of fees:
  `(tp_dist − 2×COMMISSION_PCT×price) / (sl_dist + 2×COMMISSION_PCT×price) ≥ 1.8`.
- `strategy.yaml`: `take_profit_pct: 3.0 → 4.5` (fallback only; pattern/measured-move
  TP stays preferred).

### 5. A5 — Backtest parity + freeze self_improve auto-apply
- `backtest.py` candle loop (lines ~89–120): port the exact trailing logic from loop.py
  (breakeven floor + ATR trail), and subtract `0.002 × notional` per round trip.
- Until parity is verified: make self_improve advisory-only (log recommendations,
  don't write strategy.yaml). Flag or env var, e.g. `SELF_IMPROVE_APPLY=false` default.

### 6. Version bump + deploy verification
- Bump `hermes_trading/version.py` `STRATEGY_VERSION` to `'28'` (single source of truth —
  do NOT edit version in strategy.yaml).
- Add a startup log line echoing effective config (min_conviction, trail mode/mult,
  risk tiers, min_rr, TP) — v26's trail fix silently failed to deploy because the YAML
  block was missing and code fell back to defaults; this line makes that impossible to miss.
- Update the 📋 Strategy modal in `dashboard.py` (standing convention).
- Commit + push (Railway auto-deploys). Verify via **Railway GraphQL logs API** —
  `*.up.railway.app` is blocked on Sunil's local network. Confirm the startup echo shows
  v28 params. Also check `state/strategy.yaml` ON RAILWAY has the new blocks (the live
  runtime state file is separate from the repo copy; the v26 bug was exactly this).

## After deploy — hands off

Collect **60 clean v28 trades** (~3–4 weeks at 2–3/day). No parameter changes during
collection unless the 8% portfolio DD guard trips.
- Green gate at 60 trades: net > 0 after fees, profit factor ≥ 1.3, avgWin/avgLoss ≥ 1.6.
- If it fails → the problem is entries, and only then is entry-side work justified.
- Live-money bar: 100+ trades net-positive across 2 consecutive reflection cycles,
  DD < 8%, fixed backtest reproducing live WR within ±5pp.

## Gotchas the next session must know

- **Local `state/trades.jsonl` is EMPTY** — real data lives on the Railway instance
  (Argus reads its `/api/state`). Don't conclude "no trades" from local state.
- `pnl_pct` in trade records **already includes leverage** (loop.py:911). Don't double-count.
- Paper mode charges commission but NOT slippage (loop.py:520); live adds 0.1%.
- Conventions: commit + push after every change; update dashboard strategy modal with
  every strategy change; update the hermes-crypto project memory; rewrite this HANDOFF.md
  before ending the session.
- Breakeven math for sanity checks: WR_be = (avgLoss + fee) / (avgWin + avgLoss), all in
  pnl_pct-on-deployed units, fee ≈ 0.002 × leverage.
