import asyncio

from hermes_trading.adapters import candles


def test_cache_key_includes_limit(monkeypatch):
    candles._cache.clear()
    seen = []

    async def fake(symbol, interval, limit):
        seen.append(limit)
        return [{"ts": i, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1} for i in range(limit)]
    monkeypatch.setattr(candles, "_fetch_futures", fake)
    a = asyncio.run(candles.fetch("BTC", "1h", 10))
    b = asyncio.run(candles.fetch("BTC", "1h", 50))
    c = asyncio.run(candles.fetch("BTC", "1h", 10))
    assert (len(a), len(b), len(c)) == (10, 50, 10)
    assert seen == [10, 50]          # third call served from cache
    candles._cache.clear()


def test_fetch_history_paginates(monkeypatch):
    step = 900_000
    allbars = [{"ts": i * step, "open": 1, "high": 1, "low": 1, "close": 1, "volume": 1} for i in range(2600)]
    pages = []

    async def fake(url, symbol, interval, limit, end_time=None):
        rows = [b for b in allbars if end_time is None or b["ts"] <= end_time][-limit:]
        pages.append(len(rows))
        return rows
    monkeypatch.setattr(candles, "_get_klines", fake)
    out = asyncio.run(candles.fetch_history("BTC", "15m", 2500))
    ts = [b["ts"] for b in out]
    assert len(out) == 2500 and ts == sorted(set(ts)) and ts[-1] == allbars[-1]["ts"]
    assert pages == [1000, 1000, 500]
    # asking for more than exists returns what there is
    assert len(asyncio.run(candles.fetch_history("BTC", "15m", 5000))) == 2600
