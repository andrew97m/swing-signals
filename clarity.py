"""Clarity score for blue (loose) setups: how much a setup looks like the trades Andrew takes.
A logistic model trained on his 100 round-3 Take/Skip reviews (clarity_model.json). It copies his eye
(CV AUC ~0.73); in backtests it did not change profit, so it is a noise filter, not an edge."""
import os, json
import numpy as np
import pandas as pd
import trendcore as T

_M = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "clarity_model.json")))


def features(df, tf, d, n=None):
    """Features at bar n (default: last bar) of a timeframe frame, for direction d (1 long, -1 short)."""
    n = len(df) - 1 if n is None else n
    if n < 120: return None
    s0 = n - 400 if n > 400 else 0
    hi, lo, c = df.high.to_numpy()[s0:n + 1], df.low.to_numpy()[s0:n + 1], df.close.to_numpy()[s0:n + 1]
    E = T.ema(df.close).to_numpy(); A = T.atr(df).to_numpy()
    e, a = E[s0:n + 1], A[s0:n + 1]; m = len(c) - 1
    piv, leg = T.zigzag(hi, lo, a, 2.0)
    X = [p for p in piv if p[2] == d]; V = [p for p in piv if p[2] == -d]
    if len(X) < 3 or len(V) < 2: return None
    beyond = lambda v, j: ((v - e[j]) if d == 1 else (e[j] - v)) / a[j]
    ext = [beyond(v, j) for j, v, _ in X[-3:]]
    pv = [beyond(v, j) for j, v, _ in V[-3:]]
    hh = [(X[-k][1] - X[-k - 1][1]) * d / a[X[-k][0]] for k in (1, 2)]
    hl = [(V[-k][1] - V[-k - 1][1]) * d / a[V[-k][0]] for k in (1, 2) if len(V) > k]
    last_x = X[-1][0]; cur = range(last_x, m + 1)
    w = slice(m - 40, m + 1)
    eff = abs(c[m] - c[m - 40]) / np.abs(np.diff(c[m - 40:m + 1])).sum() * np.sign((c[m] - c[m - 40]) * d)
    imp = [abs(X[-k][1] - [v for v in V if v[0] < X[-k][0]][-1][1]) / a[X[-k][0]]
           for k in (1, 2, 3) if [v for v in V if v[0] < X[-k][0]]]
    return dict(ext_last=ext[-1], ext_ratio=ext[-1] / max(np.mean(ext[:-1]), 0.2), hh_last=hh[0], hh_min=min(hh),
                hl_min=min(hl) if hl else np.nan, pull_touch_err=np.mean(np.abs(pv[-2:])), pull_max=max(pv[-2:]),
                cur_close=max(-beyond(c[j], j) for j in cur), cur_wick=max(-beyond(lo[j] if d == 1 else hi[j], j) for j in cur),
                side40=float(np.mean(np.sign(c[w] - e[w]) * d > 0)), cross40=int((np.diff(np.sign(c[w] - e[w])) != 0).sum()),
                eff40=eff, slope20=(e[m] - e[m - 20]) * d / a[m],
                slope_ratio=((e[m] - e[m - 10]) / max(abs(e[m - 10] - e[m - 30]) / 2, 1e-9)) * d,
                pull_bars=m - last_x, imp_ratio=imp[0] / np.mean(imp[1:]) if len(imp) > 1 else np.nan,
                dist_ext_now=(X[-1][1] - c[m]) * d / a[m], tf_h=pd.Timedelta(T.TFS[tf]).total_seconds() / 3600)


def score(f):
    if f is None: return None
    x = np.array([f.get(k, np.nan) for k in _M["features"]], float)
    x = np.where(np.isfinite(x), x, _M["median"])
    z = (x - np.array(_M["mean"])) / np.array(_M["scale"])
    return float(1 / (1 + np.exp(-(z @ np.array(_M["coef"]) + _M["intercept"]))))


def passes(r, df):
    """🟣 A always passes. Others: below threshold dropped, below threshold_b -> 🟡 tier C, else 🔵 tier B."""
    s = score(features(df, r["tf"], r["dir"]))
    r["clarity"] = s
    if r.get("tier") == "A" or s is None: return True
    if s < _M["threshold"]: return False
    if s < _M.get("threshold_b", 0.5): r["tier"] = "C"       # 🟡 tier C: weaker blue setups (Andrew, 11 Dec)
    return True
