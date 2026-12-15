"""Trade metrics in R multiples (replaces score.py for research purposes).

Input is the trades DataFrame produced by ``sim.run_universe`` (one row per
closed trade; timestamps are epoch ms; ``r`` is net of fees, slippage and
funding, ``gross_r`` is before fees/funding).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

MS_WEEK = 7 * 86_400_000


def profit_factor(r: pd.Series) -> float:
    wins = float(r[r > 0].sum())
    losses = float(-r[r < 0].sum())
    if losses == 0:
        return math.inf if wins > 0 else math.nan
    return wins / losses


def max_drawdown_r(trades: pd.DataFrame) -> float:
    """Largest peak-to-trough fall of cumulative R, trades ordered by exit."""
    if trades.empty:
        return 0.0
    cum = trades.sort_values("exit_ts")["r"].to_numpy().cumsum()
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return float(np.max(peak - cum))


def bootstrap_ci(trades: pd.DataFrame, n_boot: int = 2000, seed: int = 7,
                 col: str = "r") -> tuple[float, float]:
    """95% CI for mean R by resampling whole weeks (cluster bootstrap).

    Trades in the same week share a market regime, so they are not
    independent; resampling weeks instead of trades keeps the CI honest.
    """
    if trades.empty:
        return (math.nan, math.nan)
    week = trades["exit_ts"].to_numpy() // MS_WEEK
    g = trades.groupby(week)[col].agg(["sum", "count"])
    if len(g) < 2:
        return (math.nan, math.nan)
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def summarize(trades: pd.DataFrame, n_boot: int = 2000, seed: int = 7) -> dict:
    n = int(len(trades))
    if n == 0:
        return {"n": 0, "win_rate": math.nan, "expectancy_r": math.nan,
                "expectancy_ci": (math.nan, math.nan), "gross_expectancy_r": math.nan,
                "profit_factor": math.nan, "total_r": 0.0, "max_dd_r": 0.0,
                "pnl_usd": 0.0, "fees": 0.0, "funding": 0.0, "reasons": {},
                "mfe_ge_1r": math.nan, "mfe_ge_1_5r": math.nan, "mfe_ge_3r": math.nan,
                "avg_bars_held": math.nan}
    r = trades["r"]
    return {
        "n": n,
        "win_rate": float((r > 0).mean()),
        "expectancy_r": float(r.mean()),
        "expectancy_ci": bootstrap_ci(trades, n_boot, seed),
        "gross_expectancy_r": float(trades["gross_r"].mean()),
        "profit_factor": profit_factor(r),
        "total_r": float(r.sum()),
        "max_dd_r": max_drawdown_r(trades),
        "pnl_usd": float(trades["pnl_usd"].sum()),
        "fees": float(trades["fees"].sum()),
        "funding": float(trades["funding"].sum()),
        "reasons": {k: int(v) for k, v in trades["reason"].value_counts().items()},
        "mfe_ge_1r": float((trades["mfe_r"] >= 1.0).mean()),
        "mfe_ge_1_5r": float((trades["mfe_r"] >= 1.5).mean()),
        "mfe_ge_3r": float((trades["mfe_r"] >= 3.0).mean()),
        "avg_bars_held": float(trades["bars_held"].mean()),
    }


def add_quarter(trades: pd.DataFrame, ts_col: str = "entry_ts") -> pd.DataFrame:
    out = trades.copy()
    dt = pd.to_datetime(out[ts_col], unit="ms", utc=True)
    out["quarter"] = dt.dt.year.astype(str) + "Q" + dt.dt.quarter.astype(str)
    return out


def breakdown(trades: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per-group n / win rate / expectancy / PF / total R / mean gross R."""
    rows = []
    if trades.empty:
        return pd.DataFrame(columns=[by, "n", "win_rate", "expectancy_r",
                                     "gross_expectancy_r", "profit_factor", "total_r"])
    for key, g in trades.groupby(by, sort=True):
        rows.append({by: key, "n": len(g), "win_rate": float((g["r"] > 0).mean()),
                     "expectancy_r": float(g["r"].mean()),
                     "gross_expectancy_r": float(g["gross_r"].mean()),
                     "profit_factor": profit_factor(g["r"]),
                     "total_r": float(g["r"].sum())})
    return pd.DataFrame(rows)
