#!/usr/bin/env python3
"""Strategy version bump + deploy helper.

Enforces the full release checklist mechanically:
  1. Bump STRATEGY_VERSION in the package's version.py to the given version.
  2. Refuse to commit unless dashboard.py was also modified in this working
     tree (the 📋 Strategy modal must be updated with every strategy change)
     — override with --allow-no-modal for changes that truly don't alter rules.
  3. git add -A, commit "strategy vN: <summary>", push (Railway auto-deploys).
  4. Remind you to run scripts/verify_deploy.py once the deploy settles.

Usage:
  bump_strategy.py 28 -m "widen RSI bypass to 22/78"
  bump_strategy.py 28 -m "..." --allow-no-modal
  bump_strategy.py 28 -m "..." --no-push
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_pkg() -> Path:
    for pkg in ("hermes_trading", "nse_hermes"):
        if (REPO_ROOT / pkg / "version.py").exists():
            return REPO_ROOT / pkg
    sys.exit("FAIL: no package version.py found")


def run(*cmd: str) -> str:
    r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"FAIL: {' '.join(cmd)}\n{r.stderr}")
    return r.stdout


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("version", help="new strategy version, e.g. 28")
    ap.add_argument("-m", "--message", required=True, help="one-line summary of the change")
    ap.add_argument("--allow-no-modal", action="store_true",
                    help="skip the dashboard-modal-updated check")
    ap.add_argument("--no-push", action="store_true")
    args = ap.parse_args()

    pkg = find_pkg()
    vp = pkg / "version.py"
    text = vp.read_text()
    m = re.search(r'STRATEGY_VERSION\s*=\s*["\'](\w+)["\']', text)
    if not m:
        sys.exit(f"FAIL: STRATEGY_VERSION not found in {vp}")
    old = m.group(1)
    if old == args.version:
        print(f"note: version.py already at {args.version}")
    else:
        vp.write_text(text[:m.start()] +
                      f'STRATEGY_VERSION = "{args.version}"' + text[m.end():])
        print(f"bumped {vp.relative_to(REPO_ROOT)}: {old} -> {args.version}")

    changed = run("git", "status", "--porcelain")
    if not args.allow_no_modal and "dashboard.py" not in changed:
        sys.exit("FAIL: dashboard.py not modified — update the 📋 Strategy modal "
                 "with every strategy change (or pass --allow-no-modal if the "
                 "user-facing rules genuinely didn't change). Nothing committed.")

    run("git", "add", "-A")
    run("git", "commit", "-m", f"strategy v{args.version}: {args.message}")
    print(f"committed: strategy v{args.version}: {args.message}")
    if not args.no_push:
        run("git", "push")
        print("pushed — Railway is auto-deploying.")
        print("Next: wait ~2-3 min, then run scripts/verify_deploy.py to confirm "
              f"the startup echo shows v{args.version} on Railway.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
