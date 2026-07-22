---
name: strategy-bump
description: Ship a strategy change - version bump, dashboard modal check, commit, push, deploy verify. Use whenever a strategy rule/gate/knob changes in hermes-trading.
---

After making the strategy code/config edits (including updating the 📋 Strategy modal in `hermes_trading/dashboard.py` — mandatory for every strategy change):

```bash
python3 scripts/bump_strategy.py <NEW_VERSION> -m "<one-line summary>"
```

- The script bumps `STRATEGY_VERSION` in `hermes_trading/version.py`, **refuses to commit if `dashboard.py` wasn't touched** (pass `--allow-no-modal` only when user-facing rules genuinely didn't change), commits `strategy vN: summary`, and pushes (Railway auto-deploys).
- Then wait ~2–3 min and run `python3 scripts/verify_deploy.py` (see the deploy-verify skill) to confirm the new version echoed on Railway.
- Never edit `strategy.yaml` inside the Railway container by hand (python heredocs over SSH) — change `state_defaults/` in the repo and deploy.
