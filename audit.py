"""One-off audit (14 Dec): how often do the LIVE tier A rules fire on past data?
Replays trendcore's strict tier A test bar by bar on every timeframe, with no look-ahead,
and counts setups (heading to / at the EMA) and entries (H1 shift, >= 1.5R), the same funnel the bot alerts on.
Run from the 'audit' workflow; results are printed to the log."""
import json, sys, time
import numpy as np
import pandas as pd
import trendcore as T
import signal_bot as B

WIN = 800          # bars of history handed to the rule at each step (EMA 50 / zigzag settle well inside this)
syms = sys.argv[1].split(",") if len(sys.argv) > 1 else B.WATCHLIST


def td(sym, interval, n):
    # stay well under the free plan's 8 calls a minute so the live scan keeps working while this runs
    for k in range(3):
        time.sleep(16)
        try: return B.twelvedata(sym, interval, n)
        except Exception as ex:
            print("retry", sym, interval, ex); time.sleep(60)
    raise RuntimeError(f"{sym} {interval} failed")


def h1_hist(sym):
    if sym == "NAS100": return B.yahoo(sym, "1h", "729d")
    return td(sym, "1h", 5000)


def d1_hist(sym):
    if sym == "NAS100": return B.yahoo(sym, "1d", "10y")
    return td(sym, "1day", 2000)


rows = []
t0 = time.time()
for sym in syms:
    try:
        h1 = h1_hist(sym); d1 = d1_hist(sym)
    except Exception as ex:
        print("data failed", sym, ex); continue
    start = h1.index[0] + pd.Timedelta(days=60)
    for tf, rule in T.TFS.items():
        df = T.daily(d1) if tf == "1D" else T.resample(h1, rule)
        e_all = None
        seen = {}
        for k in range(150, len(df)):
            t = df.index[k]
            if t < start: continue
            w = df.iloc[max(0, k - WIN + 1):k + 1]
            e = T.ema(w.close).to_numpy(); a = T.atr(w).to_numpy()
            hi, lo, c = w.high.to_numpy(), w.low.to_numpy(), w.close.to_numpy()
            piv, leg = T.zigzag(hi, lo, a, T.P["zz_atr"])
            if len(piv) < 5: continue
            r = T.analyse_core(e, a, hi, lo, c, piv[-12:], leg, len(w) - 1, w.index, T.P)
            if r is None or r["state"] == "waiting": continue
            key = (r["dir"], str(r["pulls"][-1]))
            s = seen.setdefault(key, dict(sym=sym, tf=tf, dir=r["dir"], first=str(t), level=r["state"], entry=None))
            if r["state"] == "at EMA" and s["level"] != "at EMA": s["level"] = "at EMA"
            if r["state"] == "at EMA" and s["entry"] is None and r["touch_time"] is not None:
                h = h1[h1.index <= t + (pd.Timedelta(days=1) if tf == "1D" else pd.Timedelta(rule)) - pd.Timedelta("1h")]
                trg = T.ltf_shift(h, r["touch_time"], r["dir"])
                if trg:
                    d = r["dir"]; sl = trg["sl"] - 0.15 * r["atr"] * d; tp = r["ext"] - 0.1 * r["atr"] * d
                    risk = (trg["entry"] - sl) * d
                    if risk > 0 and (tp - trg["entry"]) * d / risk >= B.MIN_R: s["entry"] = str(trg["time"])
        rows += list(seen.values())
    print(f"{sym} done, {len(rows)} setups so far, {time.time() - t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
R["first"] = pd.to_datetime(R["first"])
print("\n==== AUDIT RESULT ====")
span = (R["first"].max() - R["first"].min()).days
print(json.dumps(dict(markets=len(set(R.sym)), from_=str(R["first"].min()), to=str(R["first"].max()), days=span,
                      setups=len(R), entries=int(R.entry.notna().sum())), default=str))
print("\nby timeframe (setups / entries):")
print(R.groupby("tf").agg(setups=("sym", "size"), entries=("entry", lambda x: x.notna().sum())).to_string())
R["month"] = R["first"].dt.to_period("M")
print("\nby month (setups / entries):")
print(R.groupby("month").agg(setups=("sym", "size"), entries=("entry", lambda x: x.notna().sum())).to_string())
wk = R[(R["first"] >= "2026-12-08") & (R["first"] < "2026-12-12")]
print("\n8-11 Dec replay (compare with live):")
print(wk[["sym", "tf", "dir", "first", "level", "entry"]].to_string())
R.to_csv("audit_setups.csv", index=False)
