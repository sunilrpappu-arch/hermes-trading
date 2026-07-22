#!/usr/bin/env python3
"""Deterministic new-trade check for the hermes-trade-monitor scheduled task.

Reads state/trades.jsonl and state/.last_notified_count, prints ONE JSON blob
describing anything new (or nothing at all when there is nothing to report),
and updates the counter. All counting/diffing/PnL math lives here so the
monitoring agent only has to phrase a notification.

Exit codes: 0 = ran fine (output may be empty), 1 = error.

Usage:
  check_new_trades.py [--state-dir DIR] [--no-update]
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", default=str(REPO_ROOT / "state"))
    ap.add_argument("--no-update", action="store_true",
                    help="don't write .last_notified_count (dry run)")
    args = ap.parse_args()

    state = Path(args.state_dir)
    trades_file = state / "trades.jsonl"
    counter_file = state / ".last_notified_count"

    if not trades_file.exists():
        print(json.dumps({"status": "error",
                          "message": f"{trades_file} does not exist"}))
        return 1

    lines = [l for l in trades_file.read_text().splitlines() if l.strip()]
    count = len(lines)

    try:
        last = int(counter_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        last = 0

    if count == last:
        if count == 0:
            # Surface the dead-file case instead of no-oping forever: the bot
            # runs on Railway and this local file may never fill up.
            print(json.dumps({"status": "empty",
                              "message": "trades.jsonl has 0 trades locally; "
                                         "live trades are on the Railway instance"}))
        return 0

    if count < last:
        # File was wiped/reset (e.g. data-version bump) — resync the counter.
        if not args.no_update:
            counter_file.write_text(str(count))
        print(json.dumps({"status": "reset",
                          "message": f"trade count dropped {last} -> {count}; "
                                     "counter resynced, no notification needed"}))
        return 0

    all_trades = []
    for l in lines:
        try:
            all_trades.append(json.loads(l))
        except json.JSONDecodeError:
            all_trades.append({})

    new = all_trades[last:]
    wins = sum(1 for t in new if (t.get("pnl_pct") or 0) > 0)
    losses = len(new) - wins
    cum_pnl = sum((t.get("pnl_pct") or 0) for t in all_trades)
    reflection_fired = (count // 5) > (last // 5)

    out = {
        "status": "new_trades",
        "new_count": len(new),
        "total_count": count,
        "wins": wins,
        "losses": losses,
        "cum_pnl_pct": round(cum_pnl, 2),
        "reflection_fired": reflection_fired,
        "trades": [
            {
                "asset": t.get("asset"),
                "pnl_pct": t.get("pnl_pct"),
                "close_reason": t.get("close_reason"),
                "strategy_version": t.get("strategy_version"),
            }
            for t in new
        ],
    }

    if not args.no_update:
        counter_file.write_text(str(count))

    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
