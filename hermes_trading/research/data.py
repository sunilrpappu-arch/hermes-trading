"""Historical data store for the research harness.

Source: Binance public archive (data.binance.vision), USDT-M futures, monthly zips.
Output:
    {out}/klines/{interval}/{SYM}.parquet   ts (int64 ms, bar OPEN time), open, high, low, close, volume
    {out}/funding/{SYM}.parquet             ts (int64 ms), rate
    {out}/raw/...                           cached zips, mirroring the URL path

Caveat: `top_symbols` ranks by *today's* 24h volume, so a universe picked with it is
survivorship-biased (delisted / faded pairs are missing). Reports must say so.

CLI:
    python -m hermes_trading.research.data download --top 40 --intervals 15m,1h,4h \
        --start 2025-01 --end 2026-11 --out data
    python -m hermes_trading.research.data validate --out data
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um/monthly"
KLINE_COLS = ["ts", "open", "high", "low", "close", "volume"]
FUNDING_COLS = ["ts", "rate"]
INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def months(start: str, end: str) -> list[str]:
    """Inclusive list of 'YYYY-MM' between start and end."""
    y, m = (int(x) for x in start.split("-"))
    ey, em = (int(x) for x in end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def kline_path(symbol: str, interval: str, month: str) -> str:
    return f"klines/{symbol}/{interval}/{symbol}-{interval}-{month}.zip"


def funding_path(symbol: str, month: str) -> str:
    return f"fundingRate/{symbol}/{symbol}-fundingRate-{month}.zip"


def fetch(rel_path: str, retries: int = 3) -> bytes | None:
    """Fetch one archive file. Returns None on 404 (month not published / pair not listed)."""
    url = f"{BASE}/{rel_path}"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = httpx.get(url, timeout=60, follow_redirects=True)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001 - retry any transport/HTTP error
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _cached(rel_path: str, out_dir: Path) -> bytes | None:
    raw = out_dir / "raw" / rel_path
    if raw.exists() and raw.stat().st_size > 0:
        return raw.read_bytes()
    blob = fetch(rel_path)
    if blob is not None:
        raw.parent.mkdir(parents=True, exist_ok=True)
        tmp = raw.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(raw)
    return blob


def _read_zip_csv(blob: bytes) -> pd.DataFrame:
    """Read the single CSV inside a zip, in memory, with or without a header row."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        text = zf.read(name).decode("utf-8")
    first = text.split("\n", 1)[0].split(",")[0].strip()
    has_header = not first.lstrip("-").replace(".", "", 1).isdigit()
    return pd.read_csv(io.StringIO(text), header=0 if has_header else None)


def _to_ms(ts: pd.Series) -> pd.Series:
    ts = ts.astype("int64")
    return ts.where(ts < 10**14, ts // 1000)  # microsecond stamps -> ms


def parse_klines(blob: bytes) -> pd.DataFrame:
    df = _read_zip_csv(blob).iloc[:, :6]
    df.columns = KLINE_COLS
    df["ts"] = _to_ms(df["ts"])
    for c in KLINE_COLS[1:]:
        df[c] = df[c].astype("float64")
    return df


def parse_funding(blob: bytes) -> pd.DataFrame:
    df = _read_zip_csv(blob)
    df = df.iloc[:, [0, 2]]  # calc_time, funding_interval_hours, last_funding_rate
    df.columns = FUNDING_COLS
    df["ts"] = _to_ms(df["ts"])
    df["rate"] = df["rate"].astype("float64")
    return df


def _finish(frames: list[pd.DataFrame], cols: list[str]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c == "ts" else "float64") for c in cols})
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("ts", keep="last").sort_values("ts").reset_index(drop=True)


def download(symbols, intervals, start: str, end: str, out_dir="data", concurrency: int = 8) -> dict:
    """Download klines + funding for every symbol; returns a summary incl. missing files."""
    out = Path(out_dir)
    ms = months(start, end)
    jobs: list[tuple[str, str, str]] = []  # (kind, symbol, interval)
    for s in symbols:
        jobs += [("klines", s, iv) for iv in intervals] + [("funding", s, "")]
    missing: list[str] = []
    written: dict[str, int] = {}

    def run(job):
        kind, sym, iv = job
        rels = [kline_path(sym, iv, m) if kind == "klines" else funding_path(sym, m) for m in ms]
        frames, miss = [], []
        for rel in rels:
            blob = _cached(rel, out)
            if blob is None:
                miss.append(rel)
                continue
            frames.append(parse_klines(blob) if kind == "klines" else parse_funding(blob))
        if kind == "klines":
            dst, df = out / "klines" / iv / f"{sym}.parquet", _finish(frames, KLINE_COLS)
        else:
            dst, df = out / "funding" / f"{sym}.parquet", _finish(frames, FUNDING_COLS)
        if len(df):
            dst.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dst, index=False)
        return str(dst.relative_to(out)), len(df), miss

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        for name, rows, miss in ex.map(run, jobs):
            written[name] = rows
            missing += miss
    summary = {"symbols": list(symbols), "intervals": list(intervals), "start": start, "end": end,
               "rows": written, "missing": missing}
    out.mkdir(parents=True, exist_ok=True)
    (out / "download_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_klines(symbol: str, interval: str, data_dir="data") -> pd.DataFrame:
    p = Path(data_dir) / "klines" / interval / f"{symbol}.parquet"
    return pd.read_parquet(p) if p.exists() else _finish([], KLINE_COLS)


def load_funding(symbol: str, data_dir="data") -> pd.DataFrame:
    p = Path(data_dir) / "funding" / f"{symbol}.parquet"
    return pd.read_parquet(p) if p.exists() else _finish([], FUNDING_COLS)


def validate(data_dir="data") -> list[dict]:
    """One row per kline file: rows, range, gaps, duplicates, bad prices."""
    rows = []
    root = Path(data_dir) / "klines"
    for p in sorted(root.glob("*/*.parquet")):
        iv = p.parent.name
        df = pd.read_parquet(p)
        step = INTERVAL_MS.get(iv)
        diffs = df["ts"].diff().dropna()
        rows.append({
            "symbol": p.stem, "interval": iv, "rows": len(df),
            "first_ts": int(df["ts"].iloc[0]) if len(df) else None,
            "last_ts": int(df["ts"].iloc[-1]) if len(df) else None,
            "gaps": int((diffs > step).sum()) if step else None,
            "missing_bars": int(((diffs[diffs > step] // step) - 1).sum()) if step else None,
            "duplicates": int(df["ts"].duplicated().sum()),
            "non_positive": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
            "high_lt_low": int((df["high"] < df["low"]).sum()),
        })
    return rows


def top_symbols(n: int = 40) -> list[str]:
    """Top-n USDT perps by current 24h quote volume. Survivorship-biased by construction."""
    r = httpx.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=30)
    r.raise_for_status()
    rows = [x for x in r.json() if x["symbol"].endswith("USDT") and "_" not in x["symbol"]]
    rows.sort(key=lambda x: float(x["quoteVolume"]), reverse=True)
    return [x["symbol"] for x in rows[:n]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hermes_trading.research.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--symbols", default="")
    d.add_argument("--top", type=int, default=0)
    d.add_argument("--intervals", default="15m,1h,4h")
    d.add_argument("--start", required=True)
    d.add_argument("--end", required=True)
    d.add_argument("--out", default="data")
    d.add_argument("--concurrency", type=int, default=8)
    v = sub.add_parser("validate")
    v.add_argument("--out", default="data")
    a = ap.parse_args(argv)
    if a.cmd == "download":
        syms = [s for s in a.symbols.split(",") if s] or top_symbols(a.top or 40)
        s = download(syms, a.intervals.split(","), a.start, a.end, a.out, a.concurrency)
        print(f"symbols={len(syms)} files={len(s['rows'])} missing_months={len(s['missing'])}")
    else:
        rep = validate(a.out)
        bad = [r for r in rep if r["gaps"] or r["duplicates"] or r["non_positive"] or r["high_lt_low"]]
        print(f"files={len(rep)} with_issues={len(bad)}")
        for r in bad[:40]:
            print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
