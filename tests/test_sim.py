"""Simulator / shared-strategy tests: no look-ahead, SL-first, exits, config."""
import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from hermes_trading.research import sim
from hermes_trading.research.strategy import (Position, V30Strategy, frozen_clock,
                                              load_config)

REPO = Path(__file__).resolve().parents[1]
HAS_DATA = (REPO / "data" / "klines" / "15m" / "BTCUSDT.parquet").exists()
T0 = 1_700_006_400_000  # aligned to a 4h boundary


def _bar(o, h, l, c, ts=T0):
    return {"ts": ts, "open": o, "high": h, "low": l, "close": c, "volume": 1.0}


@pytest.fixture(scope="module")
def strat():
    return V30Strategy(load_config("intended"))


def _long():
    return Position(direction="long", entry=100.0, sl=99.0, tp=103.0, sl_dist=1.0, opened_ts=T0)


def _short():
    return Position(direction="short", entry=100.0, sl=101.0, tp=97.0, sl_dist=1.0, opened_ts=T0)


# ---------------------------------------------------------------- manage()

def test_quiet_bar_no_exit(strat):
    assert strat.manage(_long(), _bar(100, 100.5, 99.5, 100.2), 0.3) is None
    assert strat.manage(_short(), _bar(100, 100.5, 99.5, 99.8), 0.3) is None


def test_same_bar_sl_and_tp_resolves_sl_first(strat):
    assert strat.manage(_long(), _bar(100, 103.5, 98.5, 103.2), 0.3) == ("sl", 99.0)
    assert strat.manage(_short(), _bar(100, 101.5, 96.5, 96.8), 0.3) == ("sl", 101.0)


def test_gap_through_stop_fills_at_open(strat):
    assert strat.manage(_long(), _bar(98.0, 98.4, 97.5, 98.2), 0.3) == ("sl", 98.0)
    assert strat.manage(_short(), _bar(102.0, 102.5, 101.6, 101.8), 0.3) == ("sl", 102.0)


def test_take_profit(strat):
    assert strat.manage(_long(), _bar(100, 103.5, 99.5, 103.2), 0.3) == ("tp", 103.0)
    assert strat.manage(_short(), _bar(100, 100.5, 96.5, 96.8), 0.3) == ("tp", 97.0)


def test_trail_arms_at_1_5r_and_locks_profit(strat):
    pos = _long()
    assert strat.manage(pos, _bar(100, 102.0, 99.8, 101.9), 0.2) is None
    assert pos.trailed and pos.sl > pos.entry          # stop is now above breakeven
    locked = pos.sl
    reason, px = strat.manage(pos, _bar(101.8, 101.85, 100.2, 100.4), 0.2)
    assert reason in ("trail", "sl") and px == pytest.approx(locked)

    pos = _short()
    assert strat.manage(pos, _bar(100, 100.2, 98.0, 98.1), 0.2) is None
    assert pos.trailed and pos.sl < pos.entry


def test_no_trail_below_1_5r(strat):
    pos = _long()
    assert strat.manage(pos, _bar(100, 101.2, 99.8, 101.1), 0.2) is None
    assert not pos.trailed and pos.sl == 99.0


# ------------------------------------------------------------ htf_window()

def _synthetic(n=800):
    d15 = []
    for i in range(n):
        base = 100 + (i % 37) * 0.1 + i * 0.01
        d15.append({"ts": T0 + i * sim.MS_15M, "open": base, "high": base + 0.5 + (i % 5) * 0.1,
                    "low": base - 0.5, "close": base + 0.2, "volume": 10.0 + i})
    return d15


def _aggregate(d15, ms):
    out = {}
    for b in d15:
        k = b["ts"] - b["ts"] % ms
        if k not in out:
            out[k] = dict(b, ts=k)
        else:
            o = out[k]
            o["high"], o["low"] = max(o["high"], b["high"]), min(o["low"], b["low"])
            o["close"], o["volume"] = b["close"], o["volume"] + b["volume"]
    return [out[k] for k in sorted(out)]


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_htf_window_never_sees_the_future(tf):
    ms = sim.MS_TF[tf]
    d15 = _synthetic()
    ts15 = [b["ts"] for b in d15]
    dtf = _aggregate(d15, ms)          # includes bars that are still forming at time t
    ts_tf = [b["ts"] for b in dtf]
    for i in range(500, 540):
        t = ts15[i] + sim.MS_15M       # decision time = close of 15m bar i
        window, n_closed = sim.htf_window(d15, ts15, i, dtf, ts_tf, ms)
        assert len(window) <= sim.WINDOW
        last = window[-1]
        if t % ms == 0:
            assert last == dtf[n_closed - 1] and last["ts"] == t - ms
            closed = window
        else:
            htf_open = t - t % ms
            part = [b for b in d15[: i + 1] if b["ts"] >= htf_open]
            assert last["ts"] == htf_open
            assert last["open"] == part[0]["open"] and last["close"] == d15[i]["close"]
            assert last["high"] == max(b["high"] for b in part)
            assert last["low"] == min(b["low"] for b in part)
            assert last != dtf[ts_tf.index(htf_open)] or len(part) * sim.MS_15M == ms
            closed = window[:-1]
        assert all(b["ts"] + ms <= t for b in closed)


# ------------------------------------------------------- config and clock

def test_config_sources_are_explicit_and_differ():
    a, b = load_config("intended"), load_config("live_effective")
    assert a["_source"] == "intended" and b["_source"] == "live_effective"
    assert a["_path"].endswith("state/strategy.yaml")
    assert b["_path"].endswith("fixtures/strategy_v24_live_effective.yaml")
    assert a["take_profit_pct"] == 4.5 and b["take_profit_pct"] == 3.0
    assert "trailing_sl" in a and "trailing_sl" not in b   # the drift the report calls out


def test_state_defaults_matches_intended_strategy():
    # bootstrap_state() overwrites live strategy.yaml from state_defaults/ on every boot,
    # so the two files must never drift apart again.
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    assert (root / "state_defaults" / "strategy.yaml").read_text() == (root / "state" / "strategy.yaml").read_text()


def test_frozen_clock_restores():
    real = dt.datetime
    now = real(2026, 3, 4, 13, 45, tzinfo=dt.timezone.utc)
    with frozen_clock(now):
        assert dt.datetime.now(dt.timezone.utc) == now
    assert dt.datetime is real


def test_to_ms():
    assert sim.to_ms(None) is None
    assert sim.to_ms(123) == 123
    assert sim.to_ms("2026-03-01") == int(real_ts("2026-03-01"))


def real_ts(s):
    return pd.Timestamp(s, tz="UTC").timestamp() * 1000


# ------------------------------------------------ look-ahead on real data

@pytest.mark.skipif(not HAS_DATA, reason="data store not downloaded")
def test_truncating_the_future_does_not_change_past_trades():
    """Trades closed before the cut must be identical whether or not later data exists."""
    kw = dict(config_source="intended", data_dir=str(REPO / "data"), start="2026-03-01")
    short = pd.DataFrame(sim.simulate_symbol("BTCUSDT", end="2026-03-15", **kw)["trades"])
    full = pd.DataFrame(sim.simulate_symbol("BTCUSDT", end="2026-03-22", **kw)["trades"])
    assert len(short) > 0
    settled = short[short["reason"] != "eod"].reset_index(drop=True)
    assert len(settled) > 0
    same = full[full["entry_ts"].isin(settled["entry_ts"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(settled, same.iloc[: len(settled)], check_dtype=False)
