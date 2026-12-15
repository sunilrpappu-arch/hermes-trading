"""Event-accurate 15m simulator for the research harness.

One symbol is simulated independently, bar by bar, on closed 15m candles:

* A signal is evaluated at the close of 15m bar ``i`` using only data that
  was available at that instant (closed 15m bars, closed 1h/4h bars, plus the
  still-forming 1h/4h bar synthesised from the 15m bars seen so far).
* The order fills at the OPEN of bar ``i+1`` with slippage.
* Exits are checked on every bar from the entry bar on, stop first
  (conservative: if a bar touches both SL and TP, the SL is taken).
* Costs: commission on both legs, slippage on both legs (also on TP exits),
  and funding payments for every funding timestamp the position spans.

Assumptions / not modelled (stated in every report):

* Live ticks mid-bar; here decisions happen only at 15m closes.
* Pair / portfolio drawdown halts, daily-loss halt, news adjustment,
  fear-greed input, per-pair thresholds, volatility-regime leverage.
* The 30-minute stop-loss cooldown is applied after a plain ``sl`` exit only
  (not after a trailed stop or a TP).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import os
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hermes_trading import indicators as ind
from hermes_trading.loop import COMMISSION_PCT, SLIPPAGE_PCT
from hermes_trading.research.strategy import Position, V30Strategy, load_config

MS_15M = 900_000
MS_TF = {"1h": 3_600_000, "4h": 14_400_000}
WINDOW = 100  # live fetches limit=100 per timeframe
UTC = _dt.timezone.utc


def to_ms(value) -> int | None:
    """Accept None, epoch ms, or an ISO date/datetime string (UTC)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    d = _dt.datetime.fromisoformat(str(value))
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return int(d.timestamp() * 1000)


def _records(symbol: str, tf: str, data_dir: str) -> list[dict]:
    from hermes_trading.research.data import load_klines  # lazy: pyarrow is research-only
    df = load_klines(symbol, tf, data_dir)
    out = []
    for ts, o, h, l, c, v in zip(
        df["ts"].tolist(), df["open"].tolist(), df["high"].tolist(),
        df["low"].tolist(), df["close"].tolist(), df["volume"].tolist(),
    ):
        out.append({"ts": int(ts), "open": float(o), "high": float(h),
                    "low": float(l), "close": float(c), "volume": float(v)})
    return out


def htf_window(d15: list[dict], ts15: list[int], i: int,
               dtf: list[dict], ts_tf: list[int], ms_tf: int) -> tuple[list[dict], int]:
    """Higher-timeframe window as live would see it at the close of 15m bar i.

    Returns (window, n_closed). The last element is the forming bar built from
    15m bars when the 15m close is not on a higher-timeframe boundary.
    """
    t = ts15[i] + MS_15M
    n_closed = bisect_right(ts_tf, t - ms_tf)
    htf_open = (t // ms_tf) * ms_tf
    if htf_open == t:
        return dtf[max(0, n_closed - WINDOW):n_closed], n_closed
    j = i
    while j > 0 and ts15[j - 1] >= htf_open:
        j -= 1
    part = d15[j:i + 1]
    forming = {
        "ts": htf_open,
        "open": part[0]["open"],
        "high": max(b["high"] for b in part),
        "low": min(b["low"] for b in part),
        "close": part[-1]["close"],
        "volume": sum(b["volume"] for b in part),
    }
    return dtf[max(0, n_closed - (WINDOW - 1)):n_closed] + [forming], n_closed


def _close_trade(pos: Position, symbol: str, reason: str, px: float, exit_ts: int,
                 bars_held: int, mfe_r: float, notional: float, slippage: float,
                 commission: float, f_ts: list[int], f_rate: list[float]) -> dict:
    d = 1 if pos.direction == "long" else -1
    exit_px = px * (1 - slippage) if d == 1 else px * (1 + slippage)
    qty = notional / pos.entry
    gross = (exit_px - pos.entry) * qty * d
    fees = commission * (notional + qty * exit_px)
    lo = bisect_right(f_ts, pos.opened_ts)
    hi = bisect_right(f_ts, exit_ts)
    funding = notional * sum(f_rate[lo:hi]) * d  # long pays a positive rate
    net = gross - fees - funding
    risk = qty * pos.sl_dist
    m = pos.meta
    return {
        "symbol": symbol, "direction": pos.direction,
        "signal_ts": m.get("signal_ts"), "entry_ts": pos.opened_ts, "exit_ts": exit_ts,
        "entry": pos.entry, "exit": exit_px, "sl0": m.get("sl0"), "tp0": m.get("tp0"),
        "reason": reason, "r": net / risk if risk else 0.0,
        "gross_r": gross / risk if risk else 0.0, "pnl_usd": net,
        "fees": fees, "funding": funding, "mfe_r": mfe_r, "bars_held": bars_held,
        "note": m.get("note", ""), "conviction": m.get("conviction"),
        "regime": m.get("regime", ""), "in_session": bool(m.get("in_session", False)),
    }


def simulate_symbol(symbol: str, config_source: str = "intended", data_dir: str = "data",
                    start=None, end=None, slippage: float = SLIPPAGE_PCT,
                    commission: float = COMMISSION_PCT) -> dict:
    start_ms, end_ms = to_ms(start), to_ms(end)
    cfg = load_config(config_source)

    d15 = _records(symbol, "15m", data_dir)
    dh = {tf: _records(symbol, tf, data_dir) for tf in MS_TF}
    if end_ms is not None:  # truncation: nothing at or after `end` is visible
        d15 = [b for b in d15 if b["ts"] + MS_15M <= end_ms]
        dh = {tf: [b for b in bars if b["ts"] + MS_TF[tf] <= end_ms] for tf, bars in dh.items()}
    from hermes_trading.research.data import load_funding  # lazy: pyarrow is research-only
    fdf = load_funding(symbol, data_dir)
    f_ts = [int(round(int(t) / 60_000)) * 60_000 for t in fdf["ts"].tolist()]
    f_rate = [float(r) for r in fdf["rate"].tolist()]
    return simulate_bars(symbol, cfg, d15, dh, f_ts, f_rate, start_ms=start_ms,
                         slippage=slippage, commission=commission, config_label=config_source)


def simulate_bars(symbol: str, cfg: dict, d15: list[dict], dh: dict, f_ts: list, f_rate: list,
                  start_ms=None, slippage: float = SLIPPAGE_PCT,
                  commission: float = COMMISSION_PCT, config_label=None) -> dict:
    """Pure simulation over in-memory bars (no parquet/pyarrow).

    Shared by the research harness and the live `hermes_trading.backtest`, so both
    simulate the same strategy code. `dh` maps "1h"/"4h" to closed bars.
    """
    strat = V30Strategy(cfg)
    ts15 = [b["ts"] for b in d15]
    tsh = {tf: [b["ts"] for b in bars] for tf, bars in dh.items()}

    lev = cfg.get("leverage", {})
    leverage = min(float(lev.get("normal", 1.5)), float(lev.get("max", 3.0)))
    notional = float(cfg.get("flat_position_usdt", 50.0)) * leverage
    atr_period = int(cfg.get("trailing_sl", {}).get("atr_period", 14))
    cooldown_ms = int(float(cfg.get("cooldown", {}).get("after_stop_loss_minutes", 30)) * 60_000)

    trades: list[dict] = []
    stats = {"bars": len(d15), "evals": 0, "errors": 0, "first_error": "", "skip_gap": 0,
             "notional": notional, "leverage": leverage, "config": cfg.get("_source", config_label)}
    pos: Position | None = None
    pending = None
    pending_ts = 0
    cooldown_until = 0
    entry_i = 0
    mfe = 0.0
    n = len(d15)

    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        for i in range(n):
            bar = d15[i]
            t = bar["ts"] + MS_15M

            # 1. fill a pending signal at this bar's open
            if pending is not None and pos is None:
                o = bar["open"]
                long = pending.direction == "long"
                fill = o * (1 + slippage) if long else o * (1 - slippage)
                ok = pending.sl < fill < pending.tp if long else pending.tp < fill < pending.sl
                if ok:
                    pos = Position(
                        direction=pending.direction, entry=fill, sl=pending.sl, tp=pending.tp,
                        sl_dist=abs(fill - pending.sl), opened_ts=bar["ts"],
                        meta={"signal_ts": pending_ts, "sl0": pending.sl, "tp0": pending.tp,
                              "note": pending.note, "conviction": pending.conviction,
                              "regime": pending.regime, "in_session": pending.in_session},
                    )
                    entry_i, mfe = i, 0.0
                else:
                    stats["skip_gap"] += 1
            pending = None

            # 2. manage the open position on this bar (stop first)
            if pos is not None:
                w = d15[max(0, i - (WINDOW - 1)):i + 1]
                atr = ind.atr([b["high"] for b in w], [b["low"] for b in w],
                              [b["close"] for b in w], period=atr_period)
                long = pos.direction == "long"
                res = strat.manage(pos, bar, atr)
                if res is None:
                    fav = (bar["high"] - pos.entry) if long else (pos.entry - bar["low"])
                    mfe = max(mfe, fav / pos.sl_dist)
                else:
                    reason, px = res
                    if reason == "tp":
                        mfe = max(mfe, abs(px - pos.entry) / pos.sl_dist)
                    trades.append(_close_trade(pos, symbol, reason, px, bar["ts"], i - entry_i + 1,
                                               mfe, notional, slippage, commission, f_ts, f_rate))
                    if reason == "sl":
                        cooldown_until = t + cooldown_ms
                    pos = None

            # 3. evaluate a new signal at this bar's close
            if pos is not None or i + 1 >= n or i < WINDOW - 1:
                continue
            if (start_ms is not None and t < start_ms) or t < cooldown_until:
                continue
            w4, n4 = htf_window(d15, ts15, i, dh["4h"], tsh["4h"], MS_TF["4h"])
            if n4 < WINDOW:
                continue
            w1, _ = htf_window(d15, ts15, i, dh["1h"], tsh["1h"], MS_TF["1h"])
            candles = {"15m": d15[i - (WINDOW - 1):i + 1], "1h": w1, "4h": w4}
            stats["evals"] += 1
            try:
                sig = strat.signal(candles, _dt.datetime.fromtimestamp(t / 1000, tz=UTC), bar["close"])
            except Exception as exc:  # noqa: BLE001 - count, keep going
                stats["errors"] += 1
                if not stats["first_error"]:
                    stats["first_error"] = f"{type(exc).__name__}: {exc}"[:300]
                sig = None
            if sig is not None:
                pending, pending_ts = sig, t

    if pos is not None and n:
        last = d15[-1]
        trades.append(_close_trade(pos, symbol, "eod", last["close"], last["ts"], n - entry_i,
                                   mfe, notional, slippage, commission, f_ts, f_rate))
    return {"symbol": symbol, "trades": trades, "funnel": dict(strat.funnel), "stats": stats}


def _worker(args: tuple) -> dict:
    return simulate_symbol(*args)


def run_universe(symbols: list[str], config_source: str = "intended", data_dir: str = "data",
                 start=None, end=None, workers: int | None = None):
    """Simulate every symbol independently. Returns (trades_df, funnel, per_symbol_stats)."""
    import pandas as pd

    jobs = [(s, config_source, data_dir, start, end) for s in symbols]
    workers = workers or min(len(jobs), max(1, (os.cpu_count() or 2) - 1))
    if workers <= 1:
        results = [_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker, jobs))
    trades = [t for r in results for t in r["trades"]]
    funnel: dict = {}
    for r in results:
        for k, v in r["funnel"].items():
            funnel[k] = funnel.get(k, 0) + v
    df = pd.DataFrame(trades)
    if len(df):
        df = df.sort_values(["exit_ts", "symbol"]).reset_index(drop=True)
    return df, funnel, {r["symbol"]: r["stats"] for r in results}


def full_history_symbols(data_dir: str = "data", start="2025-01-01", end="2026-12-01",
                         min_cover: float = 0.99) -> list[str]:
    """Symbols whose 15m history covers [start, end) almost completely."""
    s, e = to_ms(start), to_ms(end)
    expected = (e - s) // MS_15M
    out = []
    from hermes_trading.research.data import load_klines  # lazy: pyarrow is research-only
    for p in sorted((Path(data_dir) / "klines" / "15m").glob("*.parquet")):
        ts = load_klines(p.stem, "15m", data_dir)["ts"].tolist()
        if not ts or ts[0] > s + 86_400_000 or ts[-1] < e - 86_400_000:
            continue
        inside = bisect_left(ts, e) - bisect_left(ts, s)
        if inside >= min_cover * expected:
            out.append(p.stem)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate one symbol and print a one-line summary")
    ap.add_argument("symbol")
    ap.add_argument("--config", default="intended")
    ap.add_argument("--data", default="data")
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    r = simulate_symbol(a.symbol, a.config, a.data, a.start, a.end)
    tr = r["trades"]
    reasons: dict = {}
    for x in tr:
        reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
    print(json.dumps({
        "symbol": a.symbol, "config": a.config, "trades": len(tr),
        "mean_r": round(sum(x["r"] for x in tr) / len(tr), 4) if tr else None,
        "reasons": reasons, "funnel": r["funnel"], "stats": r["stats"],
    }))


if __name__ == "__main__":
    main()
