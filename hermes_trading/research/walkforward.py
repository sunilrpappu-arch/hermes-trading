"""Walk-forward splits and the sealed holdout.

The last six months of the data store are a holdout: nothing may be tuned or
even looked at there until a candidate strategy is frozen. Reports exclude it
unless explicitly unsealed.
"""
from __future__ import annotations

import pandas as pd

DATA_START = "2025-01-01"
HOLDOUT_START = "2026-06-01"
HOLDOUT_END = "2026-12-01"


def _ts(value) -> pd.Timestamp:
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _ms(value) -> int:
    return int(_ts(value).timestamp() * 1000)


def in_holdout(ts_ms: int) -> bool:
    return _ms(HOLDOUT_START) <= int(ts_ms) < _ms(HOLDOUT_END)


def walk_forward_splits(start: str = DATA_START, end: str = HOLDOUT_START,
                        train_months: int = 6, test_months: int = 3) -> list[dict]:
    """Rolling train/test windows; test windows are contiguous and never overlap.

    All bounds are half-open [start, end) ISO dates. Nothing reaches past
    ``end`` (default: the holdout boundary).
    """
    out = []
    t0, t_end = _ts(start), _ts(end)
    while True:
        train_end = t0 + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if test_end > t_end:
            break
        out.append({"train_start": t0.strftime("%Y-%m-%d"),
                    "train_end": train_end.strftime("%Y-%m-%d"),
                    "test_start": train_end.strftime("%Y-%m-%d"),
                    "test_end": test_end.strftime("%Y-%m-%d")})
        t0 = t0 + pd.DateOffset(months=test_months)
    return out


def quarter_folds(start: str = DATA_START, end: str = HOLDOUT_START) -> list[dict]:
    """Calendar-quarter slices [start, end) clipped to the given range."""
    out = []
    t, t_end = _ts(start), _ts(end)
    while t < t_end:
        q_end = (t + pd.offsets.QuarterBegin(startingMonth=1)).normalize()
        stop = min(q_end, t_end)
        out.append({"name": f"{t.year}Q{t.quarter}",
                    "start": t.strftime("%Y-%m-%d"), "end": stop.strftime("%Y-%m-%d")})
        t = stop
    return out


def assign_fold(trades: pd.DataFrame, folds: list[dict], ts_col: str = "entry_ts") -> pd.DataFrame:
    """Add a ``fold`` column (fold name, or None when outside every fold)."""
    out = trades.copy()
    out["fold"] = None
    for f in folds:
        lo = _ms(f.get("start", f.get("test_start")))
        hi = _ms(f.get("end", f.get("test_end")))
        name = f.get("name", f"{f.get('test_start')}..{f.get('test_end')}")
        mask = (out[ts_col] >= lo) & (out[ts_col] < hi)
        out.loc[mask, "fold"] = name
    return out
