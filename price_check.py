"""
On-demand price check: fetches recent candles for one or more symbols and adds the 50 EMA (close),
so Claude can read live prices from GitHub when Andrew asks "check EURUSD".
Run by .github/workflows/price-check.yml. One Twelve Data call per symbol (NAS100 uses Yahoo, no key).

  python price_check.py EURUSD,XAUUSD 4h 200
Writes out/<SYM>_<TF>.csv (datetime UTC, open, high, low, close, ema50) and out/summary.json.
"""
import json, os, sys
from datetime import datetime, timezone
import signal_bot as B
import trendcore as T

TF = {"5min": "5min", "m5": "5min", "15min": "15min", "m15": "15min", "30min": "30min", "m30": "30min",
      "1h": "1h", "h1": "1h", "2h": "2h", "h2": "2h", "4h": "4h", "h4": "4h", "12h": "12h", "h12": "12h",
      "1day": "1day", "d1": "1day", "1d": "1day", "daily": "1day", "1week": "1week", "w1": "1week"}
YF = {"5min": ("5m", "30d"), "15min": ("15m", "30d"), "30min": ("30m", "30d"), "1h": ("1h", "200d"),
      "1day": ("1d", "5y"), "1week": ("1wk", "10y")}
WARMUP = 150        # extra bars so the 50 EMA is settled on the first bar returned
MAX_SYMBOLS = 6     # keep the free plan's daily calls for the scan bot


BUILT = {"12h": ("4h", 3)}   # not on Twelve Data: built from 4H candles (UTC-midnight boundaries, like the bot)


def fetch(sym, tf, n):
    if tf in BUILT:
        base, k = BUILT[tf]
        return T.resample(fetch(sym, base, n * k + WARMUP * (k - 1)), tf)
    if sym == "NAS100":
        if tf not in YF: raise RuntimeError(f"NAS100: {tf} not available (Yahoo has 5min/15min/30min/1h/1day/1week)")
        return B.yahoo(sym, *YF[tf])
    return B.twelvedata(sym, tf, min(n + WARMUP, 5000))


def main():
    syms = [s.strip().upper().replace("/", "") for s in sys.argv[1].split(",") if s.strip()][:MAX_SYMBOLS]
    tf = TF.get(sys.argv[2].strip().lower())
    if not tf: sys.exit(f"unknown timeframe {sys.argv[2]!r}; use one of {sorted(set(TF.values()))}")
    n = max(10, min(int(sys.argv[3]), 4800))
    os.makedirs("out", exist_ok=True)
    summary = {"fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), "timeframe": tf, "symbols": {}}
    for sym in syms:
        try:
            df = fetch(sym, tf, n)
            df["ema50"] = T.ema(df["close"], 50)
            df = df.tail(n)
            df.round(6).to_csv(f"out/{sym}_{tf}.csv", index_label="datetime")
            last = df.iloc[-1]
            summary["symbols"][sym] = {
                "last_bar_utc": str(df.index[-1]), "close": round(float(last.close), 6),
                "ema50": round(float(last.ema50), 6), "close_vs_ema": "above" if last.close > last.ema50 else "below",
                "bars": len(df)}
            print(f"{sym} {tf}: {len(df)} bars, last {df.index[-1]} close {last.close} ema50 {last.ema50:.5f}")
        except Exception as e:
            summary["symbols"][sym] = {"error": str(e)}
            print(f"{sym} {tf}: ERROR {e}")
    with open("out/summary.json", "w") as f: json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    if not any("error" not in v for v in summary["symbols"].values()): sys.exit(1)


if __name__ == "__main__":
    main()
