"""
Swing signal bot: scans the watchlist with Andrew's rules and sends Telegram alerts.
Runs on GitHub Actions every hour (see .github/workflows/scan.yml).

Secrets (GitHub > Settings > Secrets and variables > Actions):
  TELEGRAM_TOKEN    bot token from @BotFather
  TELEGRAM_CHAT_ID  your chat id (the setup guide shows how to find it)
  TWELVEDATA_KEY    free key from twelvedata.com
"""
import json, os, sys, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import trendcore as T
import chart

FOREX = ["AUDCAD", "AUDCHF", "AUDJPY", "AUDNZD", "AUDUSD", "CADCHF", "CADJPY", "CHFJPY", "EURAUD", "EURCAD",
         "EURCHF", "EURGBP", "EURJPY", "EURNZD", "EURUSD", "GBPAUD", "GBPCAD", "GBPCHF", "GBPJPY", "GBPNZD",
         "GBPUSD", "USDCAD", "USDCHF", "USDJPY"]
OTHER = ["XAUUSD", "BTCUSD", "NAS100"]
WATCHLIST = FOREX + OTHER
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")
LUSAKA = pd.Timedelta(hours=2)
DRY = os.environ.get("DRY_RUN") == "1"
MIN_R = 1.5        # skip entries with less room than this to the target
MAX_AGE_H = 999    # no age limit for now (Andrew: allow late entries, tighten later)


# ----------------------------------------------------------------------------- data
def td_symbol(sym):
    return sym[:3] + "/" + sym[3:]          # EURUSD -> EUR/USD, XAUUSD -> XAU/USD, BTCUSD -> BTC/USD


_last_call = [0.0]


def twelvedata(sym, interval, n):
    # free plan: 8 requests a minute
    wait = 8.2 - (time.time() - _last_call[0])
    if wait > 0: time.sleep(wait)
    _last_call[0] = time.time()
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params=dict(
        symbol=td_symbol(sym), interval=interval, outputsize=n, timezone="UTC", order="ASC",
        apikey=os.environ["TWELVEDATA_KEY"]))
    j = r.json()
    if j.get("status") != "ok": raise RuntimeError(f"{sym} {interval}: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df.index = pd.to_datetime(df.pop("datetime"))
    return df[["open", "high", "low", "close"]].astype(float)


def yahoo(sym, interval, period):
    import yfinance as yf                    # NAS100 is not on Twelve Data's free plan: use Nasdaq-100 futures
    t = {"NAS100": "NQ=F"}[sym]
    df = yf.download(t, interval=interval, period=period, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(None)
    return df


def get_h1(sym):
    if sym == "NAS100": return yahoo(sym, "1h", "200d")
    return twelvedata(sym, "1h", 2500)


def get_m15(sym):
    if sym == "NAS100": return yahoo(sym, "15m", "10d")
    return twelvedata(sym, "15min", 400)


def closed_only(df, bar):
    """Drop the candle that is still forming."""
    now = pd.Timestamp.now(tz="UTC").tz_convert(None)
    return df[df.index + bar <= now]


# ----------------------------------------------------------------------------- helpers
def fmt(sym, x):
    if sym in ("NAS100", "BTCUSD"): return f"{x:,.0f}"
    if sym == "XAUUSD": return f"{x:,.2f}"
    return f"{x:.3f}" if "JPY" in sym else f"{x:.5f}"


def pip(sym):
    if sym in ("NAS100", "BTCUSD"): return 1.0
    if sym == "XAUUSD": return 0.1
    return 0.01 if "JPY" in sym else 0.0001


def daily_trend(h1):
    d = (h1.close.shift(freq="2h")).resample("1D").last().dropna()   # day ends 22:00 UTC like the broker
    if len(d) < 55: return 0
    e = T.ema(d)
    if e.iloc[-1] > e.iloc[-6] and d.iloc[-1] > e.iloc[-1]: return 1
    if e.iloc[-1] < e.iloc[-6] and d.iloc[-1] < e.iloc[-1]: return -1
    return 0


def send(text):
    if DRY:
        print("---- TELEGRAM ----\n" + text); return
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendMessage", timeout=30,
                      data=dict(chat_id=os.environ["TELEGRAM_CHAT_ID"], text=text, parse_mode="HTML",
                                disable_web_page_preview=True))
    if not r.ok: print("Telegram error:", r.text)


def send_photo(png, caption):
    if DRY:
        fn = f"/tmp/alert_{int(time.time()*1000)}.png"
        with open(fn, "wb") as f: f.write(png)
        print("---- TELEGRAM PHOTO", fn, "----\n" + caption); return
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/sendPhoto", timeout=60,
                      data=dict(chat_id=os.environ["TELEGRAM_CHAT_ID"], caption=caption[:1024], parse_mode="HTML"),
                      files=dict(photo=("chart.png", png, "image/png")))
    if not r.ok:
        print("Telegram photo error:", r.text); send(caption)


def alert(sym, r):
    """Send the alert with a chart; fall back to text if the chart fails."""
    text = build(sym, r, r["daily"])
    try:
        d = r["dir"]; tp = r["ext"] - 0.1 * r["atr"] * d
        levels = dict(zone=r["ema"], zone_w=0.3 * r["atr"], tp=tp)
        if r.get("trigger"):
            t = r["trigger"]
            levels.update(entry=t["entry"], sl=t["sl"] - 0.15 * r["atr"] * d)
        E = r["_h1"] if r["etf"] == "H1" else (r.get("_m15") if r.get("_m15") is not None
                                                else closed_only(get_m15(sym), pd.Timedelta("15min")))
        send_photo(chart.make(sym, r, r["_h1"], E, levels), text)
    except Exception as ex:
        print("chart failed", sym, ex); send(text)


def load_state():
    try:
        with open(STATE_FILE) as f: return json.load(f)
    except Exception: return {}


def save_state(s):
    # keep the last 14 days only
    cut = time.time() - 14 * 86400
    s = {k: v for k, v in s.items() if v.get("t", 0) > cut}
    with open(STATE_FILE, "w") as f: json.dump(s, f, indent=1, sort_keys=True)


# ----------------------------------------------------------------------------- main scan
def build(sym, r, dd):
    d = r["dir"]; side = "LONG" if d == 1 else "SHORT"
    arrow = "🟢" if d == 1 else "🔴"
    daily = "with" if dd == d else ("against" if dd == -d else "flat")
    tp = r["ext"] - 0.1 * r["atr"] * d
    lines = [f"{arrow} <b>{sym} {r['tf']} {side}</b>",
             f"Trend: last 2 pullbacks respected the {r['tf']} EMA · daily trend: {daily}"]
    if r.get("others"): lines.append("Also clear on: " + ", ".join(r["others"]))
    if r.get("trigger"):
        t = r["trigger"]; buf = 0.15 * r["atr"]
        sl = t["sl"] - buf * d; entry = t["entry"]
        risk = (entry - sl) * d; R = (tp - entry) * d / risk if risk > 0 else float("nan")
        lines[0] = "✅ " + lines[0] + " — ENTRY SIGNAL"
        age = (pd.Timestamp.now(tz="UTC").tz_convert(None) - t["time"]).total_seconds() / 3600
        late = f" ({age:.1f}h ago — check price hasn't run)" if age > 1.5 else ""
        lines += [f"{r['etf']} structure shift confirmed at {(t['time'] + LUSAKA):%H:%M} Lusaka{late}",
                  f"Entry ~{fmt(sym, entry)} · SL {fmt(sym, sl)} ({risk / pip(sym):.0f} pips/pts)",
                  f"TP {fmt(sym, tp)} (just before the last {'high' if d == 1 else 'low'}) · {R:.1f}R",
                  "Stop to −0.5R at +1R. Risk 2%."]
    elif r["state"] == "at EMA":
        lines[0] = "📍 " + lines[0] + " — AT THE EMA"
        lines += [f"Price has touched the EMA zone ({fmt(sym, r['ema'])}).",
                  f"Wait for a {r['etf']} structure shift. Target ~{fmt(sym, tp)}."]
    else:
        lines[0] = "👀 " + lines[0] + " — HEADING TO THE EMA"
        lines += [f"EMA zone {fmt(sym, r['ema'])} ({r['gap']:.1f} ATR away).",
                  f"Then wait for a {r['etf']} shift. Target ~{fmt(sym, tp)}."]
    return "\n".join(lines)


def run(test=False, summary=False):
    state = load_state(); now = time.time()
    found, errors = [], []
    for sym in WATCHLIST:
        try:
            h1 = closed_only(get_h1(sym), pd.Timedelta("1h"))
            if len(h1) < 600: raise RuntimeError(f"only {len(h1)} H1 bars")
            r = T.scan_symbol(h1, None)
            if r is None: continue
            r["_h1"] = h1
            if r["state"] == "at EMA" and r["etf"] == "M15":
                m15 = closed_only(get_m15(sym), pd.Timedelta("15min"))
                r["_m15"] = m15
                r["trigger"] = T.ltf_shift(m15, r["touch_time"], r["dir"])
            r["daily"] = daily_trend(h1)
            found.append((sym, r))
        except Exception as ex:
            errors.append(f"{sym}: {ex}"); print("ERROR", sym, ex)

    sent = 0
    for sym, r in found:
        if r["state"] == "waiting": continue
        if r.get("trigger"):
            # only a real entry if it is fresh and there is room to the target
            t = r["trigger"]; d = r["dir"]
            sl = t["sl"] - 0.15 * r["atr"] * d; tp = r["ext"] - 0.1 * r["atr"] * d
            risk = (t["entry"] - sl) * d; R = (tp - t["entry"]) * d / risk if risk > 0 else 0
            age_h = (pd.Timestamp.now(tz="UTC").tz_convert(None) - t["time"]).total_seconds() / 3600
            if R < MIN_R or age_h > MAX_AGE_H:
                print(f"skip entry {sym} {r['tf']}: R={R:.1f} age={age_h:.1f}h")
                r["trigger"] = None
        level = "entry" if r.get("trigger") else r["state"]
        key = f"{sym}|{r['tf']}|{r['dir']}|{r['pulls'][-1]}"     # one setup = one pullback
        rank = {"near EMA": 1, "at EMA": 2, "entry": 3}[level]
        if state.get(key, {}).get("rank", 0) >= rank: continue    # already told you
        alert(sym, r)
        state[key] = dict(rank=rank, t=now); sent += 1

    if summary or test:
        rows = [f"{'🟢' if r['dir'] == 1 else '🔴'} {s} {r['tf']} — {r['state']} ({r['gap']:.1f} ATR)" for s, r in found]
        head = "🤖 Bot test — working ✅" if test else f"☀️ Clear trends this morning ({len(found)})"
        send(head + "\n" + ("\n".join(rows) if rows else "No clear trends right now.")
             + (f"\n\n⚠️ Data errors: {len(errors)}\n" + "\n".join(errors[:5]) if errors else ""))
    save_state(state)
    print(f"scanned {len(WATCHLIST)}, clear trends {len(found)}, alerts sent {sent}, errors {len(errors)}")


if __name__ == "__main__":
    hour = datetime.now(timezone.utc).hour
    run(test="--test" in sys.argv, summary=("--summary" in sys.argv) or hour == 4)
