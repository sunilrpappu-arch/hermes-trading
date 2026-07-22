#!/usr/bin/env python3
"""Trade statistics over state/trades.jsonl — replaces the ad-hoc jq/python
one-liners re-derived every session, and computes the reflection green-gate
the same way every time.

Green-gate (live-money readiness per HANDOFF): net PnL > 0 after fees,
profit factor >= 1.3, avgWin/avgLoss >= 1.6.

Usage:
  analyze_trades.py                        # overall stats + green-gate
  analyze_trades.py --by strategy_version  # grouped breakdown
  analyze_trades.py --by asset
  analyze_trades.py --by close_reason
  analyze_trades.py --file other.jsonl
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def stats(trades: list[dict]) -> dict:
    pnls = [(t.get("pnl_pct") or 0) for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    avg_win = gross_win / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    pf = gross_win / gross_loss if gross_loss else float("inf") if gross_win else 0.0
    ratio = avg_win / avg_loss if avg_loss else float("inf") if avg_win else 0.0
    return {
        "n": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100 * len(wins) / len(trades), 1) if trades else 0.0,
        "net_pnl_pct": round(sum(pnls), 2),
        "profit_factor": round(pf, 2) if pf != float("inf") else "inf",
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "win_loss_ratio": round(ratio, 2) if ratio != float("inf") else "inf",
    }


def green_gate(s: dict) -> dict:
    pf = s["profit_factor"]
    ratio = s["win_loss_ratio"]
    pf_ok = pf == "inf" or pf >= 1.3
    ratio_ok = ratio == "inf" or ratio >= 1.6
    checks = {
        "net_positive": s["net_pnl_pct"] > 0,
        "profit_factor_ge_1.3": bool(pf_ok and s["n"] > 0),
        "avgwin_avgloss_ge_1.6": bool(ratio_ok and s["n"] > 0),
    }
    checks["PASS"] = all(checks.values())
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(REPO_ROOT / "state" / "trades.jsonl"))
    ap.add_argument("--by", choices=["strategy_version", "asset", "close_reason"])
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(json.dumps({"error": f"{path} does not exist"}))
        return 1
    trades = []
    for l in path.read_text().splitlines():
        if l.strip():
            try:
                trades.append(json.loads(l))
            except json.JSONDecodeError:
                pass

    overall = stats(trades)
    out = {"file": str(path), "overall": overall, "green_gate": green_gate(overall)}

    if args.by:
        groups = defaultdict(list)
        for t in trades:
            groups[str(t.get(args.by, "unknown"))].append(t)
        out["by_" + args.by] = {k: stats(v) for k, v in sorted(groups.items())}

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
