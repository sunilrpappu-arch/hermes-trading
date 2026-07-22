---
name: deploy-verify
description: Verify the latest Railway deploy of hermes-trading via GraphQL logs (dashboard URL is blocked locally). Use after every push, or when asked "did the deploy work / is vN live".
model: haiku
---

Run the script — do not hand-build GraphQL curl queries:

```bash
python3 scripts/verify_deploy.py
```

- It reads Railway creds from `.env`, fetches the latest deployment, and checks the startup logs echo the current `STRATEGY_VERSION` from `hermes_trading/version.py`. Exit 0 = verified, non-zero = investigate.
- `--expect "some string"` overrides the sentinel; `--filter error` (repeatable) dumps matching log lines; `--limit N` widens the window.
- FAIL on the version check is the known silent-fail class: the deploy succeeded but the running instance doesn't have the new strategy blocks — check `state/strategy.yaml` ON the Railway volume vs `state_defaults/`, not the repo copy.
- If creds are missing the script says exactly which — ask the user to add them to `.env`; never paste tokens into chat or commit them.
