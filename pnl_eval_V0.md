# P&L Evaluation — Why Hermes Is Still Red, and the v28 Fix Spec

**V0 · July 2026 · Evaluated by Fable 5 against 255 paper trades (briefing artifact) + code audit of loop.py / backtest.py / score.py / strategy.yaml.**
**Audience: a future Claude session (Sonnet 5 / Opus 4.8) implementing v28. Everything needed is in this doc.**

---

## 1 · Diagnosis: it is an EXIT problem, amplified by fees. Not a win-rate problem.

Win rate is fine (52% all-time, 58% in the v26 era). The system loses because the exit
engine systematically truncates winners while letting losers run to full stop, and fees
eat the sliver that remains.

### The math (all pnl_pct figures are on deployed capital, leverage included — loop.py:911 `pnl_pct = price_pct * pos_leverage`)

Fee reality check: commission is `notional × 0.1% × 2 legs` (loop.py:516-520), and
notional = deployed × leverage. So the true fee drag is **0.2% of notional = ~0.3% of
deployed capital at 1.5× leverage, ~0.4% at 2×** — three to four times the "0.10%"
assumed in the briefing. ($47 over 255 trades ≈ $0.18/trade confirms this: ~$60 avg
deployed × 1.5× lev × 0.2%.)

Breakeven win rate = (avgLoss + fee) / (avgWin + avgLoss):

| Exit profile              | Avg win | Avg loss | Fee   | Breakeven WR | Actual WR | Verdict |
|---------------------------|---------|----------|-------|--------------|-----------|---------|
| v26 era (trail bug @50%)  | +1.78%  | −2.58%   | 0.30% | **66%**      | 58%       | Structurally unwinnable |
| Pre-v26 (trail @50%, no caps) | +3.05% | −2.74% | 0.30% | **52.5%**    | 49%       | Marginal loser |
| **v28 target**            | +3.4%   | −1.9%    | 0.30% | **41.5%**    | ~50%      | +0.45%/trade EV |

The v26 changes RAISED the breakeven bar from 52.5% to 66% — win rate improved to 58%
and the bot lost money faster per trade. That is the whole story of the red P&L.

### Why winners get truncated (three compounding mechanisms in loop.py:935-975)

1. **Breakeven at exactly 1R.** The moment price tags 1R (~1.8% price move), SL jumps to
   `max(trail_sl, entry, sl)`. 15m crypto tags 1R and retraces constantly → a large class
   of would-be winners exits at entry = **0 gross = −0.3% net (fee)**. Scratches are
   recorded as losses.
2. **Percent-of-peak trailing has a built-in pathology.** Giveback is proportional to the
   gain: at trail 0.50 (what actually ran live until this session's YAML fix), a trade
   peaking at +4% gives back 2% before exiting at +2%. At trail 0.70 a +6% peak gives
   back 4.2%. Small gains get stopped by noise; big gains hand most of the move back.
   68 trail@50% exits pre-v26 + 18 more in the v26 era = ~34% of all trades exited this way.
3. **TP is decorative.** With trailing active from 1R, price rarely survives to the 3% TP —
   trailing is the de facto exit, so avg win is set by the trail mechanics, not by TP.

### Why losers are outsized (the sizing inversion)

Conviction tiers allocate **capital**, not **risk**. A very_high trade gets $100 into the
most volatile setups the system trades (RSI <20/>80 knife-catches, liquidity-grab
reversals) with wide structural SLs — high tier's avg loss is −4.24% vs medium's −2.10%.
Dollar risk per trade varies ~4× between tiers in exactly the wrong direction:
the most capital rides the widest stops. very_high is the single worst bucket: −$63.68.

### Fees are a multiplier, not the root cause

6–7 trades/day × ~$0.18 ≈ **$35/month fee burn = a 3.5%/month hurdle on $1,000**.
But even at zero fees, v26-era exits had negative gross EV (0.58×1.78 − 0.42×2.58 =
−0.05%/trade). Fix exits first; the fee problem then shrinks itself via fewer, better trades.

### The one clean positive signal

Last 30 trades (clean v27 scoring): score ≥2 trades made **+$12.15** (18 trades,
medium R:R 1.88, high R:R 5.68); score 0–1 trades made **−$3.59** (12 trades, 33% WR,
R:R 0.92). The edge exists — it's being diluted by low-conviction volume and truncated
by the exit engine.

---

## 2 · v28 Implementation Spec (ranked by impact)

### A1 — Block score 0–1 entries; shadow-log them instead  【highest confidence】
- In loop.py entry path (~line 1455, after `_conviction_capital` returns), if
  `_conv_score < min_conviction` → do not deploy capital; record the setup as a shadow
  trade (downtime.py already has shadow-trade infrastructure — reuse it) so self-improve
  still gets the data points.
- strategy.yaml: add `min_conviction: 2` under a new `entry_gates:` block.
- Expected effect: ~40% fewer trades, kills the only consistently negative-EV bucket,
  fee burn drops proportionally.

### A2 — Rebuild the trailing exit  【highest impact】
Replace percent-of-peak with ATR-anchored trailing (loop.py:935-975):
- **Activation:** unchanged at 1R, BUT the breakeven floor becomes
  `entry ± 2×fee_pct×entry` (fee-adjusted breakeven, ~0.4% beyond entry) so scratch
  exits net ≥ $0 instead of −$0.18.
- **Trail distance:** `1.5 × ATR(14) on 15m` from peak (indicators.py already computes
  ATR — verify; add if missing). Constant giveback ≈ market noise, independent of gain
  size: small winners aren't noise-stopped, big winners keep most of the move.
- **Keep** `new_sl` monotonic (never loosen), same as now.
- Fallback if ATR plumbing is a pain: ratcheted percent trail — 0.70 until 2R,
  0.50 from 2R–3R, 0.35 beyond 3R. Better than flat 0.70, worse than ATR.

### A3 — Size by risk, not capital  【fixes the loss asymmetry】
Replace conviction → capital tiers with conviction → **dollar risk** tiers:
```yaml
conviction_risk:      # max $ lost if SL hits (replaces conviction_sizing)
  medium:    2.0      # 0.2% of $1k account
  high:      3.0
  very_high: 4.0      # low tier no longer trades (A1)
deployed = risk_usd / (sl_distance_pct × leverage), capped at $100
```
- Every loss becomes ≈ constant 1R in dollars regardless of how wide the structural SL is.
- Wide-stop volatile setups (the current very_high killers) automatically get less
  capital; tight-stop setups get more. This is the standard professional sizing model.

### A4 — Fee-aware R:R gate + asymmetric TP
- `min_rr: 1.5 → 1.8`, computed **net of fees**:
  `(tp_dist − 2×fee×price) / (sl_dist + 2×fee×price) ≥ 1.8` (loop.py ~line 1306).
- `take_profit_pct: 3.0 → 4.5` (fallback only; pattern/measured-move TP stays preferred).
  With ATR trailing as the real exit, TP's only job is to not cap the best winners —
  3% caps them.

### A5 — Fix the backtest before trusting self-improve  【answers "why has it never approved anything"】
backtest.py exits ONLY on fixed SL/TP touch (lines 96-108) — **no trailing SL, no
breakeven move, and no fees anywhere**. Live exits are ~34% trail-driven and pay 0.2%
of notional. self_improve is comparing a fee-free, trail-free simulation against
fee-dragged, trail-truncated live trades — its verdicts are noise. Lowering
MIN_BACKTEST_TRADES / MIN_WR_IMPROVEMENT_PP made it *easier* to act on noise, not better.
- Port the exact trailing logic from loop.py into the backtest candle loop.
- Subtract `0.002 × notional` per round trip in backtest pnl.
- Until both are done: **freeze self_improve auto-apply** (advisory logging only).

### A6 — Do NOT add more entry gates or new signals
v26/v27 already improved WR. The 58% WR era lost money purely on exit mechanics.
Adding entry complexity now adds unmeasurable variables while the exit fix is unproven.
No new indicators, no threshold tweaks to RSI 35/60, no new regimes in v28.

---

## 3 · Direct answers to the briefing's 8 questions

1. **Fees:** real drag is 0.2% of notional (0.3–0.4% of deployed w/ leverage), not 0.10%.
   Fix = fewer trades (A1) + fee-aware min_rr (A4), not a blanket trade cap.
2. **Block score 0–1?** Yes — shadow-log them (A1). The "we need volume for self-improve"
   argument fails because self-improve is currently broken anyway (A5); shadow trades
   preserve the data without the −EV and fees.
3. **Why is high tier's R:R worse than medium's?** (a) pre-v27 score inflation pollutes
   the all-time high/very_high buckets; (b) RSI-extreme + lq-grab setups are reversal
   knife-catches with wide structural SLs and violent failure modes, and capital-based
   sizing puts the MOST money on them (A3 fixes); (c) in the clean last-30, high tier is
   actually the best bucket (R:R 5.68) — the all-time table is the polluted view.
4. **Trailing mechanism:** percent-of-peak is the wrong primitive for 15m crypto —
   giveback scales with gain. ATR-anchored trail (A2) is the right one. Also fee-adjust
   the breakeven floor.
5. **3%/1.8% too symmetric?** Yes at the margin (1.67 barely clears 1.5 before fees;
   ~1.35 after fees). But TP barely governs exits — fix trailing first, raise fallback
   TP to 4.5%, keep pattern TP preferred (A4).
6. **Is the backtest trustworthy?** No — no fees, no trailing, fixed SL/TP only.
   See A5. This is why self-improve never approves anything meaningful.
7. **Theoretical breakeven:** WR_be = (L+fee)/(W+L). Current v26 exits: 66% WR needed.
   Pre-v26: 52.5%. v28 target (W 3.4 / L 1.9): 41.5% — comfortable at your actual 50-58%.
8. **Over-trading?** Yes, but as a symptom. A1+A4 organically cut to ~2-3 trades/day.
   Don't add an arbitrary daily cap on top.

---

## 4 · Path to green — gates, not dates

1. **Implement A1–A5 as v28** (single version bump, update the 📋 Strategy modal in
   dashboard.py per standing convention, commit + push, verify on Railway via GraphQL
   logs — public URL is blocked locally).
2. **Verify the YAML actually deployed** — v26's trail fix silently didn't (missing
   block → code default). After deploy, grep Railway logs for the v28 param echo at
   startup. Add a startup log line printing effective trail/risk config if none exists.
3. **Collect 60 clean v28 trades** (~3–4 weeks at 2–3/day). Do not touch parameters
   during collection unless the account hits the 8% portfolio DD guard.
4. **Green gate (evaluate at 60 trades):** net PnL > 0 after fees AND profit factor
   ≥ 1.3 AND avg win / avg loss ≥ 1.6. If failed → the problem is entries, and only
   then is entry-side work justified.
5. **Live-money bar:** 100+ v28 trades, net-positive after fees across two consecutive
   reflection cycles, max portfolio DD < 8%, and the backtest (post-A5) reproducing
   live WR within ±5pp on the same period. Not before.

---

## 5 · What a future session needs to know

- Trade data lives on Railway, NOT in local `state/trades.jsonl` (empty locally).
  Verify deploys via Railway GraphQL logs API; `*.up.railway.app` is blocked on
  Sunil's network.
- `pnl_pct` in trades.jsonl includes leverage. Don't double-multiply.
- Paper mode charges commission but not slippage (`loop.py:520`); live adds 0.1% slippage.
- Standing conventions: commit + push after every code change; update the 📋 Strategy
  modal in dashboard.py with every strategy change; write HANDOFF.md before ending a
  build session.
