"""Offline tests for the data store: synthetic zips, monkeypatched fetch."""
import io
import zipfile

from hermes_trading.research import data


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def _kline_csv(t0: int, n: int, step: int, header: bool, scale: int = 1) -> str:
    rows = []
    if header:
        rows.append("open_time,open,high,low,close,volume,close_time,quote_volume,count,tbv,tbqv,ignore")
    for i in range(n):
        t = (t0 + i * step) * scale
        rows.append(f"{t},100,101,99,100.5,10,{t + step - 1},1000,5,5,500,0")
    return "\n".join(rows) + "\n"


def test_months_inclusive_across_year():
    assert data.months("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


def test_parse_klines_header_and_microseconds():
    a = data.parse_klines(_zip("a.csv", _kline_csv(1_700_000_000_000, 3, 900_000, header=True)))
    b = data.parse_klines(_zip("b.csv", _kline_csv(1_700_000_000_000, 3, 900_000, header=False, scale=1000)))
    assert list(a.columns) == data.KLINE_COLS
    assert a["ts"].tolist() == b["ts"].tolist() == [1_700_000_000_000 + i * 900_000 for i in range(3)]
    assert str(a["close"].dtype) == "float64"


def test_download_roundtrip_dedup_missing_and_validate(tmp_path, monkeypatch):
    t0, step = 1_700_000_000_000, 900_000
    calls = []

    def fake_fetch(rel, retries=3):
        calls.append(rel)
        if "fundingRate" in rel:
            if "2025-02" in rel:
                return None
            return _zip("f.csv", "calc_time,funding_interval_hours,last_funding_rate\n%d,8,0.0001\n" % t0)
        if "2025-01" in rel:
            return _zip("k.csv", _kline_csv(t0, 4, step, header=True))
        # second month overlaps one bar and then skips two bars -> one gap of 2
        return _zip("k.csv", _kline_csv(t0 + 3 * step, 1, step, False) + _kline_csv(t0 + 6 * step, 2, step, False))

    monkeypatch.setattr(data, "fetch", fake_fetch)
    s = data.download(["XYZUSDT"], ["15m"], "2025-01", "2025-02", out_dir=tmp_path, concurrency=2)
    k = data.load_klines("XYZUSDT", "15m", tmp_path)
    assert len(k) == 6 and k["ts"].is_monotonic_increasing and not k["ts"].duplicated().any()
    assert len(data.load_funding("XYZUSDT", tmp_path)) == 1
    assert s["missing"] == ["fundingRate/XYZUSDT/XYZUSDT-fundingRate-2025-02.zip"]
    rep = data.validate(tmp_path)
    assert rep[0]["gaps"] == 1 and rep[0]["missing_bars"] == 2 and rep[0]["duplicates"] == 0

    # second run is served from the raw cache (only the 404 is retried)
    n = len(calls)
    data.download(["XYZUSDT"], ["15m"], "2025-01", "2025-02", out_dir=tmp_path)
    assert len(calls) == n + 1


def test_load_missing_returns_empty_frames(tmp_path):
    assert list(data.load_klines("NOPE", "15m", tmp_path).columns) == data.KLINE_COLS
    assert list(data.load_funding("NOPE", tmp_path).columns) == data.FUNDING_COLS
