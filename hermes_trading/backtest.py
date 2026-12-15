"""
Backtesting engine — replays recent candles through the SAME strategy code the
research harness uses (hermes_trading.research.sim.simulate_bars / V30Strategy).

Previously this module carried its own simplified simulation which had drifted
from the live strategy (different entries, exits and costs). It now delegates to
the shared simulator so self_improve.py / downtime.py validate parameter changes
against the strategy that actually trades.

Limitations: no funding costs, 15m bar resolution (no intrabar ticks), no
portfolio-level halts, no news / fear-greed adjustment.
"""
from __future__ import annotations
import time

from hermes_trading.adapters import candles as _candles

_DAY_MS = 86_400_000


async def run_backtest(pair: str, strategy: dict, lookback_days: int = 30) -> dict:
    """
    Simulate `strategy` on `pair` over the last `lookback_days` days.

    Returns the legacy result dict: pair, days, total_trades, wins, losses,
    win_rate, total_pnl_pct (percent of notional, net of fees/slippage), avg_rr,
    max_drawdown (percent), trades, error. `days` is the span actually covered,
    which can be shorter than requested if the exchange has less history.
    """
    try:
        # Lazy import: research.sim imports hermes_trading.loop (circular otherwise).
        from hermes_trading.research.sim import simulate_bars, WINDOW

        need = {
            "15m": lookback_days * 96 + WINDOW + 2,
            "1h": lookback_days * 24 + WINDOW + 2,
            "4h": lookback_days * 6 + WINDOW + 2,
        }
        data = {}
        for tf, bars in need.items():
            rows = await _candles.fetch_history(pair, tf, bars)
            data[tf] = rows[:-1]          # drop the still-forming bar
        d15 = data["15m"]
        if len(d15) < WINDOW + 1 or len(data["1h"]) < WINDOW or len(data["4h"]) < WINDOW:
            return _empty_result(pair, 0, "insufficient candle data")

        now_ms = int(time.time() * 1000)
        start_ms = max(now_ms - lookback_days * _DAY_MS, d15[WINDOW - 1]["ts"])
        days = max(0, round((d15[-1]["ts"] - start_ms) / _DAY_MS))

        res = simulate_bars(pair, strategy, d15, {"1h": data["1h"], "4h": data["4h"]},
                            [], [], start_ms=start_ms)
        stats = res.get("stats", {})
        if stats.get("errors") and not res["trades"]:
            return _empty_result(pair, days, f"strategy errors: {stats.get('first_error')}")
        notional = float(stats.get("notional") or 0) or 1.0

        trades, cum, peak, max_dd = [], 0.0, 0.0, 0.0
        for t in res["trades"]:
            pnl_pct = t["pnl_usd"] / notional
            trades.append({**t, "pnl_pct": pnl_pct, "actual_rr": t["r"]})
            cum += pnl_pct
            peak = max(peak, cum)
            max_dd = max(max_dd, peak - cum)
        return _metrics(trades, pair, days, max_dd)
    except Exception as e:  # never raise into self_improve / downtime
        return _empty_result(pair, lookback_days, f"{type(e).__name__}: {e}")


def _metrics(trades: list[dict], pair: str, days: int, max_dd: float) -> dict:
    if not trades:
        return _empty_result(pair, days)
    wins   = [t for t in trades if t.get("pnl_pct", 0) > 0]
    losses = [t for t in trades if t.get("pnl_pct", 0) <= 0]
    wr     = len(wins) / len(trades) * 100 if trades else 0
    total_pnl = sum(t.get("pnl_pct", 0) for t in trades)
    rr_vals   = [t.get("actual_rr", 0) for t in trades if t.get("actual_rr", 0) > 0]
    avg_rr    = sum(rr_vals) / len(rr_vals) if rr_vals else 0
    return {
        "pair":          pair,
        "days":          days,
        "total_trades":  len(trades),
        "wins":          len(wins),
        "losses":        len(losses),
        "win_rate":      round(wr, 1),
        "total_pnl_pct": round(total_pnl * 100, 3),
        "avg_rr":        round(avg_rr, 3),
        "max_drawdown":  round(max_dd * 100, 3),
        "trades":        trades,
        "error":         None,
    }


def _empty_result(pair: str, days: int, error: str = None) -> dict:
    return {
        "pair": pair, "days": days, "total_trades": 0, "wins": 0, "losses": 0,
        "win_rate": 0.0, "total_pnl_pct": 0.0, "avg_rr": 0.0,
        "max_drawdown": 0.0, "trades": [], "error": error,
    }
