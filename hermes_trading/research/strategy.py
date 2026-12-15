"""Pure v30 strategy: the live entry/exit decision logic of ``loop.TradingLoop.tick``
re-expressed without I/O, so it can be driven by a simulator (or, later, by paper/live).

Parity approach
---------------
* Every indicator is the *live* function from ``hermes_trading.indicators``.
* HTF confirmation and conviction scoring call the live ``TradingLoop`` helpers unbound
  (they use no instance state).
* Indicators that read the wall clock (``prev_day_levels``, ``opening_range``, ``vwap``)
  run inside ``frozen_clock(now)`` so they see simulated time.
* Config is the named yaml loaded as-is. Like ``loop.load_strategy`` there is NO merge
  with ``DEFAULT_STRATEGY``; missing keys fall back to the same inline defaults as loop.py.

Not modelled (absent in a backtest): news adjustment, fear/greed score, per-pair
threshold overrides, volatility-regime leverage (R-multiples do not depend on leverage).
"""
from __future__ import annotations

import contextlib
import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from hermes_trading import indicators as ind
from hermes_trading.loop import COMMISSION_PCT, TradingLoop
from hermes_trading.session_windows import current_session, session_volume_multiplier

REPO = Path(__file__).resolve().parents[2]
CONFIG_SOURCES = {
    # what the repo intends v30 to be
    "intended": REPO / "state" / "strategy.yaml",
    # the v24 config live actually ran until the drift fix (bootstrap_state() overwrote
    # strategy.yaml from state_defaults/ on every boot); archived as a fixture
    "live_effective": Path(__file__).parent / "fixtures" / "strategy_v24_live_effective.yaml",
}


def load_config(source: str = "intended") -> dict:
    """Load one explicit, named config source. No merging with defaults."""
    path = CONFIG_SOURCES[source] if source in CONFIG_SOURCES else Path(source)
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_source"] = source
    cfg["_path"] = str(path)
    return cfg


# ── simulated clock ──────────────────────────────────────────────────────────
_REAL_DT = _dt.datetime


class _FrozenDT(_REAL_DT):
    _frozen: _dt.datetime | None = None

    @classmethod
    def now(cls, tz=None):
        f = cls._frozen
        return f.astimezone(tz) if tz is not None else f.replace(tzinfo=None)

    @classmethod
    def utcnow(cls):
        return cls._frozen.astimezone(_dt.timezone.utc).replace(tzinfo=None)

    @classmethod
    def today(cls):
        return cls.now()


@contextlib.contextmanager
def frozen_clock(now: _dt.datetime):
    """Make function-local ``from datetime import datetime; datetime.now()`` return ``now``."""
    _FrozenDT._frozen = now
    _dt.datetime = _FrozenDT
    try:
        yield
    finally:
        _dt.datetime = _REAL_DT


# ── data classes ─────────────────────────────────────────────────────────────
@dataclass
class Signal:
    direction: str            # "long" | "short"
    price: float              # decision price (close of the signal bar)
    sl: float
    tp: float
    note: str
    htf_reasons: list
    conviction: int
    regime: str
    sl_method: str = ""
    tp_method: str = ""
    in_session: bool = False


@dataclass
class Position:
    direction: str
    entry: float
    sl: float
    tp: float
    sl_dist: float            # initial |entry - sl|, defines 1R
    opened_ts: int
    peak: float | None = None
    trailed: bool = False
    meta: dict = field(default_factory=dict)


_EMPTY_PAT = {"patterns": [], "bullish_patterns": [], "bearish_patterns": [],
              "best_bullish": None, "best_bearish": None}
_BB_EMPTY = {"bb": None, "squeeze": False, "expanding": False, "was_squeezing": False,
             "expansion_dir": None, "price_above_mid": False,
             "at_upper_band": False, "at_lower_band": False}
_BULL_CONT = {"ascending_triangle", "bull_flag", "ascending_channel", "inv_head_shoulders",
              "cup_and_handle", "double_bottom", "triple_bottom"}
_BEAR_CONT = {"descending_triangle", "bear_flag", "descending_channel", "head_shoulders",
              "double_top", "triple_top"}


class V30Strategy:
    """signal(candles, now, price) -> Signal|None ; manage(position, bar, atr) -> exit|None."""

    def __init__(self, config: dict):
        self.cfg = config
        self.funnel: dict[str, int] = {}

    def _count(self, key: str) -> None:
        self.funnel[key] = self.funnel.get(key, 0) + 1

    # ── entry ────────────────────────────────────────────────────────────────
    def signal(self, candles: dict, now: _dt.datetime, price: float) -> Signal | None:
        with frozen_clock(now):
            return self._signal(candles, now, price)

    def _signal(self, candles, now, price):
        s = self.cfg
        c15r, c1hr, c4hr = candles["15m"], candles["1h"], candles["4h"]
        c15 = [c["close"] for c in c15r]
        c1h = [c["close"] for c in c1hr]
        if len(c15) < 15:
            return None

        lq_enabled = s.get("liquidity_grab", {}).get("enabled", True)
        mtf_require = int(s.get("mtf", {}).get("require_signals", 1))
        sb = s.get("session_breakout", {})
        sb_enabled = sb.get("enabled", True)
        sb_rsi_relax = int(sb.get("rsi_relax_pts", 5))
        sb_vol_min = float(sb.get("volume_spike_min", 1.5))
        sb_require_bb = sb.get("require_bb_expanding", True)
        sw = s.get("sideways", {})
        sw_entry_pct = float(sw.get("range_entry_pct", 0.20))
        sw_swing_lbk = int(sw.get("swing_lookback", 20))
        bull_cfg, bear_cfg = s.get("bull", {}), s.get("bear", {})

        rsi_15m = ind.rsi(c15)
        ma50 = ind.sma(c1h, 50)
        trend = "warming_up" if ma50 is None else ("uptrend" if price > ma50 else "downtrend")

        lq = (ind.liquidity_grab(c15r) if lq_enabled and len(c15r) >= 5
              else {"bullish": False, "bearish": False, "wick_pct": 0.0})
        bo = (ind.breakout_detector(c15r) if len(c15r) >= 22
              else {"breakout": False, "breakdown": False, "false_breakout": False,
                    "false_breakdown": False, "resistance": 0.0, "support": 0.0})
        cs = ind.candlestick_patterns(c15r)
        rsi_div = (ind.rsi_divergence(c15) if len(c15) >= 54
                   else {"bullish": False, "bearish": False})
        bb = ind.bb_squeeze(c15) if len(c15) >= 70 else _BB_EMPTY

        active_session = current_session(now)
        vol_mul = session_volume_multiplier(c15r)
        in_session = bool(sb_enabled and active_session is not None and vol_mul >= sb_vol_min
                          and (not sb_require_bb or bb["expanding"]))

        range_lvls = ind.prev_day_levels(c1hr)
        sw_lvls = ind.swing_levels(c1hr, sw_swing_lbk)
        rng_high = rng_low = None
        if range_lvls:
            rng_high, rng_low = range_lvls["pdh"], range_lvls["pdl"]
            if sw_lvls and sw_lvls["swing_high"] < rng_high:
                rng_high = sw_lvls["swing_high"]
            if sw_lvls and sw_lvls["swing_low"] > rng_low:
                rng_low = sw_lvls["swing_low"]
        elif sw_lvls:
            rng_high, rng_low = sw_lvls["swing_high"], sw_lvls["swing_low"]
        rng_pos = ind.range_position(price, rng_high, rng_low) if (rng_high and rng_low) else None

        regime = ind.classify_pair_regime(c4hr) if len(c4hr) >= 50 else "neutral"

        lq_bull = bool(lq_enabled and lq["bullish"])
        lq_bear = bool(lq_enabled and lq["bearish"])
        cs_bull_ok = bool(cs["bullish_signals"]) and not cs["bear_marubozu"]
        cs_bear_ok = bool(cs["bearish_signals"]) and not cs["bull_marubozu"]
        cs_bull_str = f"+cs({','.join(cs['bullish_signals'])})" if cs["bullish_signals"] else ""
        cs_bear_str = f"+cs({','.join(cs['bearish_signals'])})" if cs["bearish_signals"] else ""

        direction = None
        note = ""

        # (1) range-extreme override
        override = False
        if rng_pos is not None and rng_high and rng_low and (rng_high - rng_low) > 0:
            if (rng_pos >= (1.0 - sw_entry_pct) and rsi_15m > 70
                    and not bo["breakout"] and not cs["bull_marubozu"]):
                note = f"range_extreme_short({rng_pos:.0%} rsi={rsi_15m:.0f}){cs_bear_str}"
                direction, override = "short", True
            elif (rng_pos <= sw_entry_pct and rsi_15m < 30
                    and not bo["breakdown"] and not cs["bear_marubozu"]):
                note = f"range_extreme_long({rng_pos:.0%} rsi={rsi_15m:.0f}){cs_bull_str}"
                direction, override = "long", True

        # (2) regime branches
        if not override:
            if regime == "bull":
                thr = bull_cfg.get("long_threshold", 35)
                if in_session:
                    thr = min(45, thr + sb_rsi_relax)
                if bo["breakout"] and trend == "uptrend" and not cs["bear_marubozu"]:
                    note, direction = f"breakout(res={bo['resistance']:.6g}){cs_bull_str}", "long"
                elif rsi_15m < thr and trend == "uptrend" and (cs_bull_ok or lq_bull):
                    note, direction = cs_bull_str, "long"
                elif not bo["breakout"]:
                    if bo["false_breakout"] and cs_bear_ok:
                        note, direction = f"false_breakout(res={bo['resistance']:.6g}){cs_bear_str}", "short"
                    elif rsi_div["bearish"] and cs_bear_ok:
                        note, direction = f"rsi_div_bearish_15m{cs_bear_str}", "short"
                    elif bull_cfg.get("short_on_lq_only", True) and lq_bear and cs_bear_ok:
                        note, direction = f"lq_grab_bear(wick={lq['wick_pct']:.3%}){cs_bear_str}", "short"
            elif regime == "bear":
                thr = bear_cfg.get("short_threshold", 60)
                if in_session:
                    thr = max(55, thr - sb_rsi_relax)
                if bo["breakdown"] and trend == "downtrend" and not cs["bull_marubozu"]:
                    note, direction = f"breakdown(sup={bo['support']:.6g}){cs_bear_str}", "short"
                elif rsi_15m > thr and trend == "downtrend" and (cs_bear_ok or lq_bear):
                    note, direction = cs_bear_str, "short"
                elif not bo["breakdown"]:
                    if bo["false_breakdown"] and cs_bull_ok:
                        note, direction = f"false_breakdown(sup={bo['support']:.6g}){cs_bull_str}", "long"
                    elif rsi_div["bullish"] and cs_bull_ok:
                        note, direction = f"rsi_div_bullish_15m{cs_bull_str}", "long"
                    elif bear_cfg.get("long_on_lq_only", True) and lq_bull and cs_bull_ok:
                        note, direction = f"lq_grab_bull(wick={lq['wick_pct']:.3%}){cs_bull_str}", "long"
            elif regime == "sideways":
                if rng_pos is not None and rng_high and rng_low and (rng_high - rng_low) > 0:
                    if rng_pos <= sw_entry_pct and (cs_bull_ok or lq_bull):
                        note, direction = f"range_bottom({rng_pos:.1%}){cs_bull_str}", "long"
                    elif rng_pos >= (1.0 - sw_entry_pct) and (cs_bear_ok or lq_bear):
                        note, direction = f"range_top({rng_pos:.1%}){cs_bear_str}", "short"
            else:
                if (rsi_div["bullish"] or (rsi_15m < 30 and (trend == "uptrend" or lq_bull))) and cs_bull_ok:
                    if rsi_div["bullish"]:
                        note = f"rsi_div_bullish_15m{cs_bull_str}"
                    elif lq_bull and trend != "uptrend":
                        note = f"lq_grab(wick={lq['wick_pct']:.3%}){cs_bull_str}"
                    direction = "long"
                elif (rsi_div["bearish"] or (rsi_15m > 70 and (trend == "downtrend" or lq_bear))) and cs_bear_ok:
                    if rsi_div["bearish"]:
                        note = f"rsi_div_bearish_15m{cs_bear_str}"
                    elif lq_bear and trend != "downtrend":
                        note = f"lq_grab(wick={lq['wick_pct']:.3%}){cs_bear_str}"
                    direction = "short"

        if direction is None:
            return None
        self._count("candidate")

        # HTF context (pure functions, so computing them after the branch is equivalent)
        patterns_4h = ind.chart_patterns(c4hr) if len(c4hr) >= 30 else _EMPTY_PAT
        patterns_1h = ind.chart_patterns(c1hr) if len(c1hr) >= 30 else _EMPTY_PAT
        bb_1h = ind.bb_squeeze(c1h) if len(c1h) >= 70 else _BB_EMPTY
        vwap_15m = ind.vwap(c15r) if len(c15r) >= 5 else None
        htf_fn = TradingLoop._htf_signals_long if direction == "long" else TradingLoop._htf_signals_short
        _, htf_reasons = htf_fn(None, candles, patterns_4h, patterns_1h, bb_1h, vwap_15m)

        # dynamic SL/TP
        dyn = None
        try:
            dyn = ind.dynamic_levels(
                direction=direction, entry_price=price,
                candles_15m=c15r, candles_1h=c1hr, rng_high=rng_high, rng_low=rng_low,
                min_rr=1.8, max_sl_pct=0.025, min_sl_pct=0.003, sl_buffer_pct=0.003,
                patterns_1h=patterns_1h, patterns_4h=patterns_4h,
            )
            if dyn and not dyn["valid"]:
                self._count("block_rr")
                return None
        except Exception:
            dyn = None

        # BB gate
        if bb["squeeze"] and not bb["expanding"] and regime != "sideways":
            self._count("block_bb_squeeze")
            return None
        if bb["expanding"] and bb["expansion_dir"]:
            if ((direction == "long" and bb["expansion_dir"] == "down")
                    or (direction == "short" and bb["expansion_dir"] == "up")):
                self._count("block_bb_dir")
                return None

        # opposing strong chart pattern
        pat_bull = patterns_4h["bullish_patterns"] + patterns_1h["bullish_patterns"]
        pat_bear = patterns_4h["bearish_patterns"] + patterns_1h["bearish_patterns"]
        if direction == "short" and (set(pat_bull) & _BULL_CONT) and not rsi_15m > 75:
            self._count("block_pattern")
            return None
        if direction == "long" and (set(pat_bear) & _BEAR_CONT) and not rsi_15m < 25:
            self._count("block_pattern")
            return None

        # MTF gate
        if regime == "sideways":
            mtf_require = 0
        if mtf_require > 0 and "lq_grab" not in note and not in_session:
            if len(htf_reasons) < mtf_require:
                self._count("block_mtf")
                return None

        # conviction gate
        sl_pct_frac = float(s.get("stop_loss_pct", 1.8)) / 100.0
        tp_pct_frac = float(s.get("take_profit_pct", 3.0)) / 100.0
        lev_cfg = s.get("leverage", {})
        leverage = min(float(lev_cfg.get("normal", 1.5)), float(lev_cfg.get("max", 3.0)))
        _, conv = TradingLoop._conviction_capital(
            None, s, htf_reasons, note, rsi_15m,
            pat_bull if direction == "long" else pat_bear, direction,
            sl_pct=(dyn["sl_pct"] / 100.0) if dyn else sl_pct_frac, leverage=leverage)
        if conv < int(s.get("entry_gates", {}).get("min_conviction", 2)):
            self._count("block_conviction")
            return None

        if dyn:
            sl, tp = float(dyn["sl_price"]), float(dyn["tp_price"])
            slm, tpm = str(dyn.get("sl_method", "")), str(dyn.get("tp_method", ""))
        else:
            sgn = 1 if direction == "long" else -1
            sl, tp = price * (1 - sgn * sl_pct_frac), price * (1 + sgn * tp_pct_frac)
            slm = tpm = "pct_fallback"
        self._count("signal")
        return Signal(direction, price, sl, tp, note, list(htf_reasons), int(conv), regime,
                      slm, tpm, in_session)

    # ── exit / trailing ──────────────────────────────────────────────────────
    def manage(self, pos: Position, bar: dict, atr: float | None):
        """Advance an open position over one closed 15m bar.

        Returns ``(reason, exit_price)`` or ``None``. Conservative ordering: the stop in
        force at the bar's start is checked first (SL wins a same-bar SL/TP tie), then TP,
        then the trail is ratcheted from the bar's extreme. If the bar closes through the
        freshly ratcheted stop, the stop was necessarily hit after the extreme → exit there.
        With a tick (open=high=low=close) this reduces to the live order in loop.py.
        """
        trail_cfg = self.cfg.get("trailing_sl", {})
        atr_mult = float(trail_cfg.get("atr_mult", 1.5))
        trail_pct = float(trail_cfg.get("trail_pct", 0.70))
        long = pos.direction == "long"
        o, h, l, c = bar["open"], bar["high"], bar["low"], bar["close"]
        stop_reason = "trail" if pos.trailed else "sl"

        if long:
            if o <= pos.sl:
                return stop_reason, o
            if l <= pos.sl:
                return stop_reason, pos.sl
            if h >= pos.tp:
                return "tp", max(o, pos.tp)
        else:
            if o >= pos.sl:
                return stop_reason, o
            if h >= pos.sl:
                return stop_reason, pos.sl
            if l <= pos.tp:
                return "tp", min(o, pos.tp)

        if not trail_cfg.get("enabled", True) or pos.sl_dist <= 0:
            return None
        if long and h >= pos.entry + 1.5 * pos.sl_dist:
            pos.peak = max(pos.peak or h, h)
            trail = pos.peak - atr_mult * atr if atr else pos.peak - trail_pct * (pos.peak - pos.entry)
            new_sl = max(trail, pos.entry * (1 + 2 * COMMISSION_PCT), pos.sl)
            if new_sl > pos.sl:
                pos.sl, pos.trailed = new_sl, True
                if c <= new_sl:
                    return "trail", new_sl
        elif not long and l <= pos.entry - 1.5 * pos.sl_dist:
            pos.peak = min(pos.peak or l, l)
            trail = pos.peak + atr_mult * atr if atr else pos.peak + trail_pct * (pos.entry - pos.peak)
            new_sl = min(trail, pos.entry * (1 - 2 * COMMISSION_PCT), pos.sl)
            if new_sl < pos.sl:
                pos.sl, pos.trailed = new_sl, True
                if c >= new_sl:
                    return "trail", new_sl
        return None
