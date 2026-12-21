"""
Decision pointers for the rare moment a higher-timeframe pullback reaches its EMA (Andrew, 21 Dec).

When the 12H (or 8H / Daily) trend's pullback has reached its EMA zone, the pullback can end. The 4H is then
trending against the bigger trend, so the bot stops treating it as a trade and instead says what would show the
4H turning back with the bigger trend: an early trigger, a stronger confirmation, the candle to wait for,
the TP, what cancels the idea, and the main caution from the timeframes above.
Only added to these alerts; routine alerts are unchanged.
"""
import numpy as np
import pandas as pd
import trendcore as T

HTF = ("8H", "12H", "1D")
ZONE = 0.3          # half-width of the EMA zone, in ATR (same as the chart)
NAMES = {"8H": "8H", "12H": "12H", "1D": "Daily", "1W": "Weekly"}


def applies(r):
    """Only when a higher-timeframe pullback has actually reached its EMA zone (the ±0.3 ATR band on the chart)
    and no entry has fired yet."""
    if r.get("tf") not in HTF or r.get("trigger"): return False
    return r.get("state") == "at EMA" or (r.get("state") == "near EMA" and r.get("gap", 9) <= ZONE)


def ltf_levels(h4, ext_time, d):
    """4H structure inside the pullback, mirrored so longs and shorts share the code.
    early  = the last 4H lower high (a candle high above both neighbours): first sign the 4H move is ending
    strong = the last 4H high at least 1 ATR above that: taking it out is a clear 4H change of structure"""
    a4 = T.atr(h4).to_numpy()
    seg = h4[h4.index >= ext_time] if ext_time is not None else h4.tail(30)
    a4 = a4[-len(seg):]
    hi = (seg.high if d == 1 else -seg.low).to_numpy()
    lo = (seg.low if d == 1 else -seg.high).to_numpy()
    s0 = int(hi[:4].argmax())                   # the 4H candle that made the higher-timeframe extreme
    hi, lo, a4 = hi[s0:], lo[s0:], a4[s0:]
    if len(hi) < 4: return None
    fr = [i for i in range(1, len(hi) - 1) if hi[i] >= hi[i - 1] and hi[i] >= hi[i + 1]]
    j = fr[-1] if fr else len(hi) - 1 - int(hi[-3:][::-1].argmax())
    early = hi[j]
    strong = None
    for i in range(j - 1, 0, -1):
        if hi[i] >= early + a4[j]:
            strong = hi[i]; break
    s = 1 if d == 1 else -1
    return dict(early=early * s, strong=strong * s if strong is not None else None, low=lo.min() * s)


def tf_bias(df):
    """'up' / 'down' / 'flat' for a higher timeframe: EMA slope over 5 candles plus close vs the EMA."""
    if df is None or len(df) < 55: return None, None
    e = T.ema(df.close); a = T.atr(df)
    c, en, ep, an = df.close.iloc[-1], e.iloc[-1], e.iloc[-6], a.iloc[-1]
    slope = (en - ep) / an
    if abs(c - en) < 0.5 * an or abs(slope) < 0.3: return "flat", float(en)
    if c > en and slope > 0: return "up", float(en)
    if c < en and slope < 0: return "down", float(en)
    return "flat", float(en)


def build(sym, r, h1, fmt):
    """The pointer lines for the alert, or None when this isn't the rare case."""
    if not applies(r): return None
    d = r["dir"]; tf = r["tf"]; name = NAMES[tf]
    h4 = T.resample(h1, "4h")
    lv = ltf_levels(h4, r.get("ext_time"), d)
    if lv is None: return None
    above, below = ("above", "below") if d == 1 else ("below", "above")
    side = "buy" if d == 1 else "sell"
    candle = "bullish engulfing or pin bar" if d == 1 else "bearish engulfing or pin bar"
    z0, z1 = sorted((r["ema"] - 0.3 * r["atr"], r["ema"] + 0.3 * r["atr"]))
    tp = r["ext"] - 0.1 * r["atr"] * d
    cancel = r["ema"] - 0.6 * r["atr"] * d

    lines = [f"Early sign: 4H close {above} {fmt(sym, lv['early'])}"]
    if lv["strong"] is not None:
        lines.append(f"Stronger: 4H close {above} {fmt(sym, lv['strong'])} (4H change of structure)")
    lines.append(f"Wait for: a 4H {candle} at {fmt(sym, z0)}–{fmt(sym, z1)}")
    lines.append(f"TP: {fmt(sym, tp)} ({name} {'high' if d == 1 else 'low'} {fmt(sym, r['ext'])})")
    lines.append(f"Cancel: {name} close {below} {fmt(sym, cancel)}, or a break of {fmt(sym, r['prev_pull'])}")

    # caution from the timeframes above the trend timeframe
    daily = T.resample(h1, "1D")
    frames = [] if tf == "1D" else [("1D", daily)]
    weekly = daily.resample("W-SUN", label="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    frames.append(("1W", weekly))
    caution = None
    for k, df in frames:
        b, e = tf_bias(df)
        if b is None: continue
        if b == "flat":
            caution = f"{NAMES[k]} is undecided at its EMA ({fmt(sym, e)})"; break
        if (b == "up") != (d == 1):
            caution = f"{NAMES[k]} trend is {b}, against this {side}"; break
    lines.append("Caution: " + (caution or "none, the higher timeframes agree"))
    lines.append(f"Until then: no 1H–4H {'sells' if d == 1 else 'buys'}, the {name} pullback may be over")
    return lines
