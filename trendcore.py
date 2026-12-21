"""
Andrew's swing setup, coded.

Clear trend on a timeframe =
  * the last 2 completed pullbacks each touched the EMA 50 and rejected
    (wick reached the EMA zone, no deep cross, closed back on the trend side), and
  * structure intact: higher highs + higher lows (longs) / lower highs + lower lows (shorts).
The trend timeframe is whichever of 1H..12H or Daily shows this (lowest 1H).
A setup = the current pullback is heading to / at the EMA on that timeframe.
Trigger = structure shift on the entry timeframe (H1 for 3H+, M15 for 1H/2H).
"""
import numpy as np
import pandas as pd

TFS = {"1H": "1h", "2H": "2h", "3H": "3h", "4H": "4h", "6H": "6h", "8H": "8h", "12H": "12h", "1D": "1D"}
P = dict(zz_atr=2.0,          # a swing needs a move of this many ATR to count
         touch_above=0.03,    # wick must actually reach the EMA (0.03 ATR ≈ 1 pip allowance for feed differences)
         touch_below=1.0,     # ... and may poke through it by at most this many ATR
         close_below=0.25,    # candle must close no further than this past the EMA
         sep_atr=2.0,         # between two counted touches price must move this far from the EMA ...
         sep_bars=6,          # ... and the touches must be at least this many bars apart
         pull_close=0.1,      # counted touches: candle may close at most this far past the EMA (Round 3)
         cur_wick=1.0,        # current pullback: wicks may poke at most this far past the EMA (Round 3, tested 0.5-1.5)
         max_pull_bars=12,    # Round 3: the pullback must reach the EMA within this many candles of the last extreme (no dragging/consolidation)
         min_slope=1.0,       # Round 3: EMA must have moved at least this many ATR in the trend direction over 20 candles (not flat)
         max_ext_step=4.0,    # Round 3: the last extreme may not overshoot the previous one by more than this many ATR (stretched = reversal look)
         need=2,              # pullbacks in a row that must have respected the EMA
         near_atr=0.6)        # "heading to EMA" alert distance


def ema(s, n=50):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


FRESH_BARS = 2      # closed candles after a swing extreme before it counts as made


def turned(hi, lo, c, ext_i, n, d):
    """The pullback has started (Andrew, 11 Dec): a closed candle after the swing extreme closes back past
    the extreme candle's body (e.g. a bullish engulfing after the swing low). Open is approximated by the prior close."""
    if n - ext_i < 1 or ext_i < 1: return False
    if d == 1: return (c[ext_i + 1:n + 1] < min(c[ext_i], c[ext_i - 1])).any()
    return (c[ext_i + 1:n + 1] > max(c[ext_i], c[ext_i - 1])).any()


def major_structure(piv, leg, lo, hi, c, e, a, p):
    """Trend from MAJOR swings (Andrew, 11 Dec): trend extremes are the swings that make a new high (low);
    the pullback between two of them is the deepest opposite swing in between. Small swings inside a pullback
    don't break the trend. Returns (d, extremes, pullbacks) for the direction with the most recent new extreme.
    First pass: every pullback in the window must be a higher low / lower high. Only if neither direction passes,
    a trend that restarted after an older break (new extreme, then a higher low) is accepted (USDJPY 2H, 11 Dec)."""
    cand = {}
    for d in (1, -1):
        X = [x for x in piv if x[2] == d]; Y = [x for x in piv if x[2] == -d]
        if leg[2] == d and X and (leg[1] - X[-1][1]) * d > 0: X = X + [(leg[0], leg[1], d)]
        if len(X) < 2 or len(Y) < 1: continue
        T = [X[0]]
        for x in X[1:]:
            if (x[1] - T[-1][1]) * d > 0: T.append(x)
        pulls = []
        for (i0, _, _), (i1, _, _) in zip(T, T[1:]):
            seg = [y for y in Y if i0 < y[0] < i1]
            if not seg: continue
            y = min(seg, key=lambda v: v[1] * d)            # deepest pullback swing between two new extremes
            tj = y[0]
            if p.get("seg_touch", False) and not touched(y[0], d, lo, hi, c, e, a, p):
                tc = [j for j in range(i0 + 1, i1) if touched(j, d, lo, hi, c, e, a, p)]
                if tc: tj = min(tc, key=lambda j: abs(j - y[0]))     # the touching candle nearest the swing
            pulls.append((tj, y[1], -d))
        if pulls: cand[d] = (T, pulls)
    def pick(strict):
        best = None
        for d, (T, pulls) in cand.items():
            k = len(pulls) - 1
            while k > 0 and (pulls[k][1] - pulls[k - 1][1]) * d > 0: k -= 1
            if strict and k > 0: continue
            if best is None or T[-1][0] > best[1][-1][0]: best = (d, T, pulls[k:])
        return best
    m = p.get("ms_mode", "fallback")
    return pick(True) if m == "strict" else (pick(False) if m == "loose" else (pick(True) or pick(False)))


DAILY_HIST = {}     # sym -> longer daily history; an H1 frame points to it with h1.attrs["sym"]


def daily(df):
    """Daily candles at UTC midnight; the short Sunday-evening session is folded into Monday."""
    k = df.index.normalize()
    k = k.where(df.index.dayofweek != 6, k + pd.Timedelta(days=1))
    return df.groupby(k).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def resample(h1, rule):
    if rule == "1h": return h1
    if rule == "1D":
        d = daily(h1)
        old = DAILY_HIST.get(h1.attrs.get("sym"))   # longer daily history (the live bot only has ~100 days of H1)
        if old is not None and len(old):
            old = daily(old); d = pd.concat([old[old.index < d.index[0]], d])
        return d
    return h1.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def zigzag(hi, lo, a, k):
    """Pivots [(index, price, +1 high / -1 low)], confirmed once price reverses k*ATR. Also returns the running leg."""
    piv = []; d = 0; ei = 0; ev = None
    for i in range(len(hi)):
        if np.isnan(a[i]): continue
        if d == 0:
            ev = hi[i]; ei = i; d = 1; lo_i, lo_v = i, lo[i]; continue
        if d == 1:                      # looking for a high
            if hi[i] >= ev: ev, ei = hi[i], i
            elif ev - lo[i] >= k * a[i]:
                piv.append((ei, ev, 1)); d = -1; ev, ei = lo[i], i
        else:
            if lo[i] <= ev: ev, ei = lo[i], i
            elif hi[i] - ev >= k * a[i]:
                piv.append((ei, ev, -1)); d = 1; ev, ei = hi[i], i
    return piv, (ei, ev, d)


def touched(j, d, lo, hi, c, e, a, p=P):
    if d == 1:
        g = (lo[j] - e[j]) / a[j]; cl = (c[j] - e[j]) / a[j]
    else:
        g = (e[j] - hi[j]) / a[j]; cl = (e[j] - c[j]) / a[j]
    return -p["touch_below"] <= g <= p["touch_above"] and cl >= -p["close_below"]


def analyse_tf(df, p=P):
    """State of one timeframe at its last bar, or None if no clear trend."""
    if len(df) < 120: return None
    e = ema(df.close).to_numpy(); a = atr(df).to_numpy()
    hi, lo, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    piv, leg = zigzag(hi, lo, a, p["zz_atr"])
    if len(piv) < 5: return None
    return analyse_core(e, a, hi, lo, c, piv[-12:], leg, len(df) - 1, df.index, p)


def analyse_core(e, a, hi, lo, c, piv, leg, n, index, p=P):
    """The trend test at bar n, given the swing pivots confirmed by then (shared by the bot and the backtest)."""
    major = p.get("struct", "old") == "major"
    if major:
        ms = major_structure(piv, leg, lo, hi, c, e, a, p)
        if ms is None: return None
        d, ext_list, done = ms; pull_list = done
    else:
        H = [x for x in piv if x[2] == 1]; L = [x for x in piv if x[2] == -1]
        if len(H) < 2 or len(L) < 2: return None
        # running leg counts as the newest extreme if it already went beyond the last one
        if leg[2] == 1 and leg[1] > H[-1][1]: H = H + [(leg[0], leg[1], 1)]
        if leg[2] == -1 and leg[1] < L[-1][1]: L = L + [(leg[0], leg[1], -1)]
        if H[-1][1] > H[-2][1] and L[-1][1] > L[-2][1]: d = 1
        elif H[-1][1] < H[-2][1] and L[-1][1] < L[-2][1]: d = -1
        else: return None
        ext_list, pull_list = (H, L) if d == 1 else (L, H)
        # completed pullbacks = pullback pivots that come before the latest extreme
        last_ext_i = ext_list[-1][0]
        done = [x for x in pull_list if x[0] < last_ext_i]
    need = int(p["need"])
    if len(done) < need: return None
    pulls = done[-need:]
    for j, _, _ in pulls:
        if not touched(j, d, lo, hi, c, e, a, p): return None
        cl = ((e[j] - c[j]) if d == 1 else (c[j] - e[j])) / a[j]
        if cl > p.get("pull_close", 9): return None
    # two touches close together count as one: there must be a real swing away from the EMA between them
    for (j0, _, _), (j1, _, _) in zip(pulls, pulls[1:]):
        if j1 - j0 < p["sep_bars"]: return None
        away = ((hi[j0:j1] - e[j0:j1]) if d == 1 else (e[j0:j1] - lo[j0:j1])) / a[j0:j1]
        if away.max() < p["sep_atr"]: return None
    ext_i, ext = ext_list[-1][0], ext_list[-1][1]
    # Andrew (11 Dec): only once a NEW swing extreme has formed and price is already pulling back from it
    if p.get("fresh_ext", True):
        if not major and any(x[0] > ext_i for x in pull_list): return None   # (old swings) a pullback already finished
        if not turned(hi, lo, c, ext_i, n, d): return None           # price must have started turning from it
    since = lo[ext_i:n + 1] if d == 1 else hi[ext_i:n + 1]
    leg_ext = since.min() if d == 1 else since.max()
    # broken: current pullback went through the last pullback extreme, or closed well past the EMA
    if d == 1 and (leg_ext < pulls[-1][1] or c[n] < e[n] - 0.6 * a[n]): return None
    if d == -1 and (leg_ext > pulls[-1][1] or c[n] > e[n] + 0.6 * a[n]): return None
    gap = ((lo[n] - e[n]) if d == 1 else (e[n] - hi[n])) / a[n]
    touch_k = None
    for j in range(max(ext_i + 1, n - 4), n + 1):
        if touched(j, d, lo, hi, c, e, a, p): touch_k = j
    # Round 3: a pullback that breaks well through the EMA is not a clean touch
    beyond = ((e[ext_i + 1:n + 1] - lo[ext_i + 1:n + 1]) if d == 1 else (hi[ext_i + 1:n + 1] - e[ext_i + 1:n + 1])) / a[ext_i + 1:n + 1]
    if len(beyond) and beyond.max() > p.get("cur_wick", 9): return None
    # Round 3: consolidation and stretched-swing filters
    t_end = touch_k if touch_k is not None else n
    if t_end - ext_i > p.get("max_pull_bars", 9999): return None
    if n >= 20 and (e[n] - e[n - 20]) * d / a[n] < p.get("min_slope", -99): return None
    if len(ext_list) >= 2 and (ext_list[-1][1] - ext_list[-2][1]) * d / a[ext_list[-1][0]] > p.get("max_ext_step", 99): return None
    if touch_k is not None: state = "at EMA"
    elif gap <= p["near_atr"]: state = "near EMA"
    else: state = "waiting"
    return dict(dir=d, state=state, gap=round(float(gap), 2), ema=float(e[n]), atr=float(a[n]), ext=float(ext),
                prev_pull=float(pulls[-1][1]), pulls=[index[j] for j, _, _ in pulls], ext_time=index[ext_i],
                touch_time=index[touch_k] if touch_k is not None else None, last=index[n])


# Watch tier: looser continuation for alerts Andrew judges himself (one clean touch, no Round-3 shape filters)
P_WATCH = dict(P, need=1, pull_close=0.25, max_pull_bars=9999, min_slope=-99, max_ext_step=99, struct="major", seg_touch=True, ms_mode="loose")


def analyse_flip(e, a, hi, lo, c, piv, leg, n, index, p=P):
    """Flip: the old trend's last swing is broken, and price makes its FIRST pullback to the EMA in the new direction."""
    H = [x for x in piv if x[2] == 1]; L = [x for x in piv if x[2] == -1]
    if leg[2] == 1 and H and leg[1] > H[-1][1]: H = H + [(leg[0], leg[1], 1)]
    if leg[2] == -1 and L and leg[1] < L[-1][1]: L = L + [(leg[0], leg[1], -1)]
    for d in (1, -1):
        X, Y = (H, L) if d == 1 else (L, H)          # X = extremes in the new direction, Y = the swings against it
        if len(X) < 3 or len(Y) < 2: continue
        s = lambda v: v * d
        # old trend: X[-3] -> X[-2] stepped against d; new: X[-1] broke beyond X[-2]
        if not (s(X[-2][1]) < s(X[-3][1]) and s(X[-1][1]) > s(X[-2][1])): continue
        ext_i, ext = X[-1][0], X[-1][1]
        base = [y for y in Y if y[0] < ext_i]
        if not base: continue
        b_i, b_v = base[-1][0], base[-1][1]
        if b_i < X[-2][0]: continue                     # the base low must be the swing between the broken high and the break
        if any(y[0] > ext_i for y in Y): continue        # only the FIRST pullback after the break
        if p.get("fresh_ext", True) and not turned(hi, lo, c, ext_i, n, d): continue
        # the break must close on the new side of the EMA
        if not any(s(c[j] - e[j]) > 0.3 * a[j] for j in range(b_i, ext_i + 1)): continue
        since = lo[ext_i:n + 1] if d == 1 else hi[ext_i:n + 1]
        leg_ext = since.min() if d == 1 else since.max()
        if s(leg_ext) < s(b_v): continue                 # pullback went back through the base: failed
        if s(c[n] - e[n]) < -0.6 * a[n]: continue
        beyond = (s(e[ext_i + 1:n + 1] - (lo if d == 1 else hi)[ext_i + 1:n + 1])) / a[ext_i + 1:n + 1]
        if len(beyond) and beyond.max() > p.get("cur_wick", 9): continue
        touch_k = None
        for j in range(max(ext_i + 1, n - 4), n + 1):
            if touched(j, d, lo, hi, c, e, a, p): touch_k = j
        gap = ((lo[n] - e[n]) if d == 1 else (e[n] - hi[n])) / a[n]
        state = "at EMA" if touch_k is not None else ("near EMA" if gap <= p["near_atr"] else "waiting")
        return dict(dir=d, state=state, gap=round(float(gap), 2), ema=float(e[n]), atr=float(a[n]), ext=float(ext),
                    prev_pull=float(b_v), pulls=[index[b_i]], broken=float(X[-2][1]), ext_time=index[ext_i],
                    touch_time=index[touch_k] if touch_k is not None else None, last=index[n], setup="flip")
    return None


def ltf_shift(E, since, d):
    """Entry-TF structure shift since the touch: a higher low then a close above the pullback's last swing (long)."""
    seg = E[E.index >= since]
    if len(seg) < 4: return None
    h, l, c = seg.high.to_numpy(), seg.low.to_numpy(), seg.close.to_numpy()
    if d == -1: h, l, c = -l, -h, -c
    k = int(l.argmin())
    if len(l) - k < 3: return None
    m = k + 1 + int(l[k + 1:].argmin())
    pre = E[E.index < since].tail(12)
    ph = (-pre.low if d == -1 else pre.high).to_numpy()
    lvl = max(np.r_[ph, h[:k + 1]][-8:].max(), h[k:m + 1].max())
    for q in range(m + 1, len(c)):
        if c[q] > lvl and l[m] > l[k]:
            stop = l[k]
            step = seg.index[1] - seg.index[0]
            return dict(time=seg.index[q] + step, entry=float(c[q] * (1 if d == 1 else -1)), sl=float(stop * (1 if d == 1 else -1)))
    return None


DAILY_TOUCH = 0.5   # 🔵 Daily: a wick within 0.5 ATR of the EMA counts as a touch (Andrew, 9 Dec). 🟣 keeps the strict rule.
FLIP_TFS = ("3H", "4H", "6H")   # flips were pure noise on 1H/2H and 8H/12H in the backtest


def analyse_tiers(df, tf, p=P):
    """A-setup (strict, backtested) first; else Watch continuation; else Watch flip."""
    if len(df) < 120: return None
    e = ema(df.close).to_numpy(); a = atr(df).to_numpy()
    hi, lo, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    piv, leg = zigzag(hi, lo, a, p["zz_atr"])
    if len(piv) < 5: return None
    pv, n = piv[-12:], len(df) - 1
    r = analyse_core(e, a, hi, lo, c, pv, leg, n, df.index, p)
    if r: r.update(tier="A", setup="continuation"); return r
    pw = dict(P_WATCH, touch_above=DAILY_TOUCH) if tf == "1D" else P_WATCH
    r = analyse_core(e, a, hi, lo, c, pv, leg, n, df.index, pw)
    if r: r.update(tier="W", setup="continuation"); return r
    if tf in FLIP_TFS:
        r = analyse_flip(e, a, hi, lo, c, pv, leg, n, df.index, p)
        if r: r.update(tier="W"); return r
    return None


def scan_symbol(h1, m15=None, p=P):
    out = []
    for tf, rule in TFS.items():
        r = analyse_tiers(resample(h1, rule), tf, p)
        if r is None: continue
        r["tf"] = tf; out.append(r)
    if not out: return None
    # A-setups first; then the pullback closest to the EMA; on a tie, the lower timeframe
    order = {"at EMA": 0, "near EMA": 1, "waiting": 2}
    out.sort(key=lambda r: (r["tier"] != "A", order[r["state"]], -list(TFS).index(r["tf"])))   # bigger timeframe wins (Andrew, 11 Dec)
    best = out[0]
    best["etf"] = "M15" if best["tf"] in ("1H", "2H") else "H1"
    best["trigger"] = None
    if best["state"] == "at EMA":
        E = h1 if best["etf"] == "H1" else m15
        if E is not None: best["trigger"] = ltf_shift(E, best["touch_time"], best["dir"])
    best["others"] = [r["tf"] for r in out[1:]]
    return best


def explain(df, tf, p=None):
    """Plain-language reason why a timeframe is / isn't a setup (for the 'check' mode). Mirrors analyse_core."""
    p = p or (dict(P_WATCH, touch_above=DAILY_TOUCH) if tf == "1D" else P_WATCH)
    if len(df) < 120: return "too few candles"
    e = ema(df.close).to_numpy(); a = atr(df).to_numpy()
    hi, lo, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    piv, leg = zigzag(hi, lo, a, p["zz_atr"]); piv = piv[-12:]; n = len(df) - 1; ix = df.index
    ms = major_structure(piv, leg, lo, hi, c, e, a, p)
    if ms is None: return "no trend structure (no run of new highs with higher lows, or new lows with lower highs)"
    d, T_, pulls = ms; side = "up" if d == 1 else "down"; ext_i = T_[-1][0]
    def gap(j): return (((lo[j] - e[j]) if d == 1 else (e[j] - hi[j])) / a[j])
    pp = ", ".join(f"{ix[j]:%d %b %H:%M} {gap(j):+.2f} ATR{' ✓' if touched(j, d, lo, hi, c, e, a, p) else ''}" for j, _, _ in pulls[-3:])
    s = f"{side}trend; pullbacks vs EMA: {pp}; last extreme {ix[ext_i]:%d %b %H:%M} {T_[-1][1]:.5g}"
    if not turned(hi, lo, c, ext_i, n, d): s += " | BLOCK: price hasn't turned from the extreme yet"
    s += f" | now {gap(n):+.2f} ATR from EMA"
    return s
