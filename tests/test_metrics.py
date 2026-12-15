import math

import pandas as pd

from hermes_trading.research import metrics, walkforward

DAY = 86_400_000


def _trades(rs, step=DAY):
    n = len(rs)
    return pd.DataFrame({
        "symbol": ["X"] * n, "direction": ["long"] * n,
        "entry_ts": [i * step for i in range(n)], "exit_ts": [i * step + 1 for i in range(n)],
        "r": rs, "gross_r": [r + 0.1 for r in rs], "pnl_usd": rs, "fees": [0.1] * n,
        "funding": [0.0] * n, "mfe_r": [max(r, 0.0) for r in rs], "bars_held": [4] * n,
        "reason": ["tp" if r > 0 else "sl" for r in rs],
    })


def test_summary_basics():
    s = metrics.summarize(_trades([2.0, -1.0, -1.0, 3.0, -1.0]))
    assert s["n"] == 5
    assert s["win_rate"] == 0.4
    assert math.isclose(s["expectancy_r"], 0.4)
    assert math.isclose(s["gross_expectancy_r"], 0.5)
    assert math.isclose(s["profit_factor"], 5.0 / 3.0)
    assert math.isclose(s["total_r"], 2.0)
    assert s["reasons"] == {"sl": 3, "tp": 2}
    assert math.isclose(s["mfe_ge_3r"], 0.2)


def test_max_drawdown():
    # cumulative: 2, 1, 0, 3, 2 -> worst fall is 2 (from 2 to 0)
    assert math.isclose(metrics.max_drawdown_r(_trades([2.0, -1.0, -1.0, 3.0, -1.0])), 2.0)
    # starts underwater: peak is the 0 starting equity
    assert math.isclose(metrics.max_drawdown_r(_trades([-1.0, -1.0, 0.5])), 2.0)


def test_empty():
    s = metrics.summarize(_trades([]))
    assert s["n"] == 0 and math.isnan(s["expectancy_r"])
    assert metrics.breakdown(_trades([]), "symbol").empty


def test_bootstrap_deterministic_and_brackets_mean():
    rs = [1.5, -1.0, -1.0, 2.0, -1.0, 0.5, -1.0, 3.0] * 15
    t = _trades(rs)
    a = metrics.bootstrap_ci(t, n_boot=500, seed=7)
    b = metrics.bootstrap_ci(t, n_boot=500, seed=7)
    assert a == b
    assert a[0] <= sum(rs) / len(rs) <= a[1]
    assert a[0] < a[1]


def test_bootstrap_single_week_is_nan():
    lo, hi = metrics.bootstrap_ci(_trades([1.0, -1.0], step=1000))
    assert math.isnan(lo) and math.isnan(hi)


def test_walk_forward_splits():
    sp = walkforward.walk_forward_splits("2025-01-01", "2026-06-01", 6, 3)
    assert sp[0] == {"train_start": "2025-01-01", "train_end": "2025-07-01",
                     "test_start": "2025-07-01", "test_end": "2025-10-01"}
    for a, b in zip(sp, sp[1:]):
        assert a["test_end"] == b["test_start"]          # contiguous, no overlap
    for s in sp:
        assert s["train_end"] <= s["test_start"]          # train strictly before test
        assert s["test_end"] <= walkforward.HOLDOUT_START  # never touches the holdout


def test_quarter_folds_and_assign():
    folds = walkforward.quarter_folds("2025-01-01", "2026-06-01")
    assert [f["name"] for f in folds][:2] == ["2025Q1", "2025Q2"]
    assert folds[-1] == {"name": "2026Q2", "start": "2026-04-01", "end": "2026-06-01"}
    ts = int(pd.Timestamp("2025-05-10", tz="UTC").timestamp() * 1000)
    late = int(pd.Timestamp("2026-07-01", tz="UTC").timestamp() * 1000)
    df = walkforward.assign_fold(pd.DataFrame({"entry_ts": [ts, late]}), folds)
    assert df["fold"].tolist() == ["2025Q2", None]
    assert walkforward.in_holdout(late) and not walkforward.in_holdout(ts)
