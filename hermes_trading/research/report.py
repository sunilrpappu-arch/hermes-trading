"""Reproducible v30 baseline report.

    .venv/bin/python -m hermes_trading.research.report

Runs the shared strategy over every full-history symbol for each config source
and writes ``reports/v30_baseline.md`` plus one trades parquet per config.
The holdout (see walkforward.py) stays sealed unless --include-holdout.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import metrics, walkforward
from .sim import full_history_symbols, run_universe
from .strategy import CONFIG_SOURCES

NOT_MODELLED = [
    "Per-pair / portfolio drawdown halts and the daily-loss halt",
    "News adjustment and fear/greed score (treated as absent)",
    "Per-pair thresholds and volatility-regime leverage (fixed 1.5x, $50 flat => $75 notional)",
    "Intrabar behaviour: live evaluates on ticks; the sim decides only at 15m closes "
    "and fills at the next bar's open",
    "Order-book effects beyond the fixed slippage percentage",
]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def _f(x, nd=3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float):
        return "inf" if math.isinf(x) else f"{x:.{nd}f}"
    return str(x)


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_f(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _breakdown_table(trades: pd.DataFrame, by: str) -> str:
    b = metrics.breakdown(trades, by)
    rows = [[r[by], int(r["n"]), f"{r['win_rate']:.1%}", r["expectancy_r"],
             r["gross_expectancy_r"], r["profit_factor"], r["total_r"]]
            for _, r in b.iterrows()]
    return _table([by, "trades", "win rate", "net R/trade", "gross R/trade", "PF", "total R"], rows)


def config_section(name: str, trades: pd.DataFrame, funnel: dict, stats: dict) -> str:
    s = metrics.summarize(trades)
    lo, hi = s["expectancy_ci"]
    lines = [f"## Config `{name}` ({CONFIG_SOURCES[name].name} in `{CONFIG_SOURCES[name].parent.name}/`)", ""]
    lines.append(_table(["metric", "value"], [
        ["trades", s["n"]],
        ["win rate", f"{s['win_rate']:.1%}" if s["n"] else "n/a"],
        ["net expectancy (R/trade)", s["expectancy_r"]],
        ["95% CI, weekly cluster bootstrap", f"[{_f(lo)}, {_f(hi)}]"],
        ["gross expectancy before fees+funding (R/trade)", s["gross_expectancy_r"]],
        ["profit factor (net R)", s["profit_factor"]],
        ["total net R", s["total_r"]],
        ["max drawdown (R)", s["max_dd_r"]],
        ["net PnL (USD, $50 flat)", s["pnl_usd"]],
        ["fees paid (USD)", s["fees"]],
        ["funding (USD, + = paid)", s["funding"]],
        ["reached >= 1R at some point", f"{s['mfe_ge_1r']:.1%}" if s["n"] else "n/a"],
        ["reached >= 1.5R (trail arms)", f"{s['mfe_ge_1_5r']:.1%}" if s["n"] else "n/a"],
        ["reached >= 3R", f"{s['mfe_ge_3r']:.1%}" if s["n"] else "n/a"],
        ["avg bars held (15m)", s["avg_bars_held"]],
    ]))
    if s["n"]:
        lines += ["", "### Exit reasons", ""]
        rows = [[k, len(g), f"{len(g) / s['n']:.1%}", float(g["r"].mean()), float(g["gross_r"].mean())]
                for k, g in trades.groupby("reason")]
        lines.append(_table(["reason", "trades", "share", "mean net R", "mean gross R"], rows))
        lines += ["", "### By quarter of entry (out-of-sample slices; nothing is fitted)", "",
                  _breakdown_table(metrics.add_quarter(trades), "quarter"),
                  "", "### By direction", "", _breakdown_table(trades, "direction"),
                  "", "### By symbol", "", _breakdown_table(trades, "symbol")]
    lines += ["", "### Entry funnel (all symbols)", "",
              _table(["stage", "count"], [[k, v] for k, v in sorted(funnel.items(), key=lambda kv: -kv[1])])]
    errors = sum(int(v.get("errors", 0)) for v in stats.values())
    gaps = sum(int(v.get("skip_gap", 0)) for v in stats.values())
    evals = sum(int(v.get("evals", 0)) for v in stats.values())
    lines += ["", f"Simulator: {evals} strategy evaluations, {errors} evaluation errors, "
                  f"{gaps} signals skipped because the next open gapped through SL/TP.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--configs", nargs="+", default=["intended", "live_effective"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--include-holdout", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--symbols", nargs="*", default=None)
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    symbols = a.symbols or full_history_symbols(a.data)
    end = None if a.include_holdout else walkforward.HOLDOUT_START
    period = f"{walkforward.DATA_START} .. {walkforward.HOLDOUT_END if a.include_holdout else end} (end exclusive)"

    head = [
        "# v30 baseline — research harness", "",
        f"- Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"- Code: commit `{_git('rev-parse', '--short', 'HEAD')}`"
        f"{' + uncommitted changes' if _git('status', '--porcelain') else ''}",
        f"- Command: `.venv/bin/python -m hermes_trading.research.report {' '.join(argv if argv is not None else sys.argv[1:])}`".rstrip(" `") + "`",
        f"- Period: {period}; signals start after ~17 days of warm-up (100 closed 4h bars).",
        f"- Holdout {walkforward.HOLDOUT_START} .. {walkforward.HOLDOUT_END}: "
        + ("**UNSEALED in this run**" if a.include_holdout else "sealed, not in this report"),
        f"- Universe ({len(symbols)} symbols with full history): {', '.join(symbols)}",
        "- Survivorship bias: the universe is today's high-volume perps that already existed in "
        "Jan 2025; delisted and newer contracts are absent, which flatters results if anything.",
        "- Costs: 0.10% commission per side, 0.05% slippage per side, historical funding. "
        "Same-bar SL and TP resolves SL first.",
        "- `intended` = `state/strategy.yaml` (v30 as designed). `live_effective` = "
        "the archived v24 config (`research/fixtures/strategy_v24_live_effective.yaml`) that the "
        "deployed bot actually loaded on every boot until the config-drift fix.",
        "- R = PnL divided by the initial stop distance of that trade. Net R includes fees, "
        "slippage and funding; gross R includes slippage only.",
        "", "Not modelled:", "", *[f"- {x}" for x in NOT_MODELLED], "",
        "Parity caveat: the entry logic is a re-implementation of `loop.py` that calls the same "
        "indicator functions; it is not yet the code path the live bot runs.", "",
    ]
    body = []
    for cfg in a.configs:
        trades, funnel, stats = run_universe(symbols, cfg, a.data, end=end, workers=a.workers)
        trades.to_parquet(out / f"v30_baseline_trades_{cfg}.parquet", index=False)
        body.append(config_section(cfg, trades, funnel, stats))
        print(f"[report] {cfg}: {len(trades)} trades", flush=True)
    (out / "v30_baseline.md").write_text("\n".join(head + body))
    print(f"[report] wrote {out / 'v30_baseline.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
