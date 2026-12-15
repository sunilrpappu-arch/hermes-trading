"""Live backtest delegates to the shared research simulator."""
import asyncio
import math

from hermes_trading import backtest
from hermes_trading.adapters import candles
from hermes_trading.research.strategy import load_config

MS = {"15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _synthetic(interval, bars, now_ms):
    step = MS[interval]
    last = (now_ms // step) * step
    out = []
    for i in range(bars):
        ts = last - (bars - 1 - i) * step
        x = ts / 3_600_000
        px = 100 + 8 * math.sin(x / 30) + 2 * math.sin(x / 3) + 0.002 * x % 5
        out.append({"ts": ts, "open": px, "high": px * 1.004, "low": px * 0.996,
                    "close": px * (1 + 0.001 * math.sin(x)), "volume": 1000 + 300 * math.sin(x / 2)})
    return out


def _patch(monkeypatch, calls):
    import time
    now_ms = int(time.time() * 1000)

    async def fake(asset, interval, bars):
        calls.append((asset, interval, bars))
        return _synthetic(interval, bars, now_ms)
    monkeypatch.setattr(candles, "fetch_history", fake)


KEYS = {"pair", "days", "total_trades", "wins", "losses", "win_rate", "total_pnl_pct",
        "avg_rr", "max_drawdown", "trades", "error"}


def test_run_backtest_uses_shared_sim_and_legacy_keys(monkeypatch):
    calls = []
    _patch(monkeypatch, calls)
    cfg = load_config("intended")
    r = asyncio.run(backtest.run_backtest("BTC/USDT", cfg, lookback_days=10))
    assert set(r) == KEYS
    assert r["error"] is None or r["total_trades"] == 0
    assert {c[1] for c in calls} == {"15m", "1h", "4h"}
    assert dict((c[1], c[2]) for c in calls)["15m"] >= 10 * 96
    assert 9 <= r["days"] <= 10
    assert r["wins"] + r["losses"] == r["total_trades"] == len(r["trades"])
    for t in r["trades"]:
        assert "pnl_pct" in t and "actual_rr" in t and abs(t["pnl_pct"]) < 1


def test_run_backtest_no_data(monkeypatch):
    async def fake(asset, interval, bars):
        return []
    monkeypatch.setattr(candles, "fetch_history", fake)
    r = asyncio.run(backtest.run_backtest("BTC/USDT", {}, lookback_days=5))
    assert set(r) == KEYS and r["total_trades"] == 0 and r["error"]


def test_run_backtest_never_raises(monkeypatch):
    async def fake(asset, interval, bars):
        raise RuntimeError("boom")
    monkeypatch.setattr(candles, "fetch_history", fake)
    r = asyncio.run(backtest.run_backtest("BTC/USDT", {}, lookback_days=5))
    assert r["total_trades"] == 0 and "boom" in r["error"]
