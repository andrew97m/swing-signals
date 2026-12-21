"""
Swing signal bot: scans the watchlist with Andrew's rules and sends Telegram alerts.
Runs on GitHub Actions every hour (see .github/workflows/scan.yml).

Secrets (GitHub > Settings > Secrets and variables > Actions):
  TELEGRAM_TOKEN    bot token from @BotFather
  TELEGRAM_CHAT_ID  your chat id (the setup guide shows how to find it)
  TWELVEDATA_KEY    free key from twelvedata.com
"""
import hashlib, json, os, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import trendcore as T
import chart
import clarity
import pointers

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
CALLS = [0]


def twelvedata(sym, interval, n):
    # free plan: 8 requests a minute
    wait = 8.2 - (time.time() - _last_call[0])
    if wait > 0: time.sleep(wait)
    _last_call[0] = time.time(); CALLS[0] += 1
    r = requests.get("https://api.twelvedata.com/time_series", timeout=30, params=dict(
        symbol=td_symbol(sym), interval=interval, outputsize=n, timezone="UTC", order="ASC",
        apikey=os.environ["TWELVEDATA_KEY"]))
    j = r.json()
    if j.get("status") != "ok": raise RuntimeError(f"{sym} {interval}: {j.get('message', j)}")
    df = pd.DataFrame(j["values"])
    df.index = pd.to_datetime(df.pop("datetime"))
    return no_weekend(sym, df[["open", "high", "low", "close"]].astype(float))


def no_weekend(sym, df):
    """Twelve Data quotes forex (and some gold) through the weekend, and its Sunday-open candles can spike
    (EURAUD 2H, 14 Dec: a 1.6482 wick the OANDA/MT5 charts don't have). Drop Fri 22:00 UTC - Sun 24:00 UTC
    (daily: Sat and Sun bars) so the bot sees the same candles as Andrew's chart and the backtest. BTC trades all week."""
    if sym == "BTCUSD" or df.empty: return df
    ix = df.index; dow = ix.dayofweek
    if len(ix) > 1 and (ix[1:] - ix[:-1]).min() >= pd.Timedelta(days=1):
        return df[dow < 5]
    return df[~((dow == 5) | (dow == 6) | ((dow == 4) & (ix.hour >= 22)))]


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


RESEND = "--resend" in sys.argv     # one-off: send current setups again, ignoring what was already sent
if RESEND and sys.argv.index("--resend") + 1 < len(sys.argv) and not sys.argv[sys.argv.index("--resend") + 1].startswith("--"):
    WATCHLIST = [x for x in WATCHLIST if x in sys.argv[sys.argv.index("--resend") + 1].split(",")]   # resend:SYM,SYM


def icon(r):
    return {"A": "🟣", "C": "🟡"}.get(r.get("tier"), "🔵")


def get_d1(sym):
    """~400 daily candles for the Daily timeframe. Fetched once a day and kept in cache/ (27 data calls a day)."""
    path = os.path.join(CACHE_DIR, f"{sym}_D1.csv")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        with open(path) as f: fresh = f.readline().strip() == f"#{today}"
    except Exception:
        fresh = False
    if fresh:
        return no_weekend(sym, pd.read_csv(path, index_col=0, parse_dates=True, comment="#"))
    d = yahoo(sym, "1d", "2y") if sym == "NAS100" else twelvedata(sym, "1day", 400)
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"#{today}\n"); d.to_csv(f)
    return d


def with_daily(sym, h1):
    try:
        T.DAILY_HIST[sym] = get_d1(sym); h1.attrs["sym"] = sym
    except Exception as ex:
        print("daily history unavailable", sym, ex)    # Daily then uses the ~100 days in the H1 data (usually too few)
    return h1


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


def send(text, aid=None):
    if DRY:
        print("---- TELEGRAM ----\n" + text); return None
    data = dict(chat_id=os.environ["TELEGRAM_CHAT_ID"], text=text, parse_mode="HTML", disable_web_page_preview=True)
    if aid: data["reply_markup"] = buttons(aid)
    res = tg("sendMessage", data=data)
    return res.get("message_id") if res else None


def buttons(aid, chosen=None):
    t = "Take" + (" ✓" if chosen == "take" else "")
    s = "Skip" + (" ✓" if chosen == "skip" else "")
    return json.dumps({"inline_keyboard": [[{"text": t, "callback_data": f"T:{aid}", "style": "success"},
                                            {"text": s, "callback_data": f"S:{aid}", "style": "danger"}]]})


def tg(method, **data):
    for k in range(4):   # Telegram sometimes drops the connection: try again before giving up
        try:
            r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_TOKEN']}/{method}", timeout=90, **data)
            break
        except requests.RequestException as ex:
            print("Telegram connection problem:", method, ex)
            if k == 3: return None
            time.sleep(5 * (k + 1))
    j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if not j.get("ok"): print("Telegram error:", method, r.text[:300])
    return j.get("result")


def send_photo(png, caption, aid=None):
    if DRY:
        fn = f"/tmp/alert_{int(time.time()*1000)}.png"
        with open(fn, "wb") as f: f.write(png)
        print("---- TELEGRAM PHOTO", fn, "----\n" + caption); return None
    data = dict(chat_id=os.environ["TELEGRAM_CHAT_ID"], caption=caption[:1024], parse_mode="HTML")
    if aid: data["reply_markup"] = buttons(aid)
    res = tg("sendPhoto", data=data, files=dict(photo=("chart.png", png, "image/png")))
    if res is None:
        return send(caption, aid)
    return res.get("message_id")


# ----------------------------------------------------------------------------- your Take / Skip answers
LABELS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.json")


def load_labels():
    try:
        with open(LABELS_FILE) as f: return json.load(f)
    except Exception: return {"offset": 0, "alerts": {}, "notes": []}


def save_labels(L):
    with open(LABELS_FILE, "w") as f: json.dump(L, f, indent=1, sort_keys=True, default=str)


TAPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "taps.json")


def collect():
    """Copy the Take/Skip taps and replies saved by listen.py (taps.json) into labels.json."""
    try:
        with open(TAPS_FILE) as f: T = json.load(f)
    except Exception: return
    L = load_labels(); by_msg = {str(v.get("msg")): k for k, v in L["alerts"].items() if v.get("msg")}
    n = 0
    for aid, t in T.get("taps", {}).items():
        if aid in L["alerts"] and L["alerts"][aid].get("answered") != t["at"]:
            L["alerts"][aid].update(take=t["take"], answered=t["at"]); n += 1
    seen = {(x.get("at"), x.get("text")) for x in L["notes"]}
    for x in T.get("notes", []):
        rep = str(x.get("reply_to"))
        if rep in by_msg:
            a = L["alerts"][by_msg[rep]]
            if x["text"] not in a.get("note", ""):
                a["note"] = (a.get("note", "") + " | " if a.get("note") else "") + x["text"]; n += 1
        elif (x["at"], x["text"]) not in seen:
            L["notes"].append(dict(text=x["text"], at=x["at"])); n += 1
    save_labels(L)
    print(f"merged {n} taps/notes from taps.json")


def make_png(sym, r):
    """Chart for a setup, with the planned position box. Returns (png or None, levels, tp)."""
    d = r["dir"]; tp = r["ext"] - 0.1 * r["atr"] * d; levels = {}
    try:
        levels = dict(zone=r["ema"], zone_w=0.3 * r["atr"], tp=tp)
        if r.get("setup") == "flip" and r.get("broken") is not None: levels["broken"] = r["broken"]
        if r.get("trigger"):
            t = r["trigger"]
            levels.update(entry=t["entry"], sl=t["sl"] - 0.15 * r["atr"] * d)
        else:
            # planned trade: entry around the EMA, stop just beyond the pullback (or half an ATR past the EMA)
            en, bars = chart.meet_point(sym, r)
            h = r["_h1"].iloc[-12:]
            ext_now = float(h.low.min() if d == 1 else h.high.max())
            # real stops in the backtest sat a median 1.13 ATR (trend TF) from entry: plan for that, or beyond the recent extreme
            sl = min(ext_now - 0.15 * r["atr"], en - 1.15 * r["atr"]) if d == 1 else max(ext_now + 0.15 * r["atr"], en + 1.15 * r["atr"])
            levels.update(entry=en, sl=sl, planned=True, meet_bars=bars, ema_now=r["ema"])
        E = r["_h1"] if r["etf"] == "H1" else (r.get("_m15") if r.get("_m15") is not None
                                                else closed_only(get_m15(sym), pd.Timedelta("15min")))
        png = chart.make(sym, r, r["_h1"], E, levels)
    except Exception as ex:
        print("chart failed", sym, ex); png = None
    return png, levels, tp


def alert(sym, r, demo=False):
    """Send the alert with a chart; fall back to text if the chart fails."""
    text = build(sym, r, r["daily"])
    if demo: text = "<i>DEMO, not a live signal</i>\n" + text
    if RESEND: text = "<i>Re-sent with the new 🔵/🟡 split</i>\n" + text
    level = "entry" if r.get("trigger") else r["state"]
    aid = hashlib.md5(f"{sym}|{r['tf']}|{r['dir']}|{r['pulls'][-1]}|{level}".encode()).hexdigest()[:10]
    if demo: aid = "demo" + aid[:6]
    png, levels, tp = make_png(sym, r)
    mid = send_photo(png, text, aid) if png else send(text, aid)
    if demo: return
    try:
        L = load_labels()
        L["alerts"][aid] = dict(sym=sym, tf=r["tf"], dir=r["dir"], level=level, msg=mid, tier=r.get("tier"), setup=r.get("setup"),
                                sent=datetime.now(timezone.utc).isoformat(), ema=r["ema"], atr=r["atr"],
                                tp=tp, daily=r.get("daily"), pulls=[str(p) for p in r["pulls"]],
                                entry=levels.get("entry"), sl=levels.get("sl"), clarity=r.get("clarity"))
        save_labels(L)
    except Exception as ex:
        print("saving alert failed", sym, ex)


HERE = os.path.dirname(os.path.abspath(__file__))
WATCH_FILE = os.path.join(HERE, "watch.json")
CACHE_DIR = os.path.join(HERE, "cache")
MAX_WATCH = 4           # quick checks cover at most this many markets
DAILY_BUDGET = 760      # stay under Twelve Data's 800 requests a day


def load_watch():
    try:
        with open(WATCH_FILE) as f: w = json.load(f)
    except Exception: w = {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if w.get("day") != today: w["day"], w["calls"] = today, 0
    w.setdefault("items", [])
    return w


def save_watch(w):
    w["calls"] = w.get("calls", 0) + CALLS[0]; CALLS[0] = 0
    with open(WATCH_FILE, "w") as f: json.dump(w, f, indent=1, default=str)


def to_json(sym, r):
    keep = ("dir", "state", "gap", "ema", "atr", "ext", "prev_pull", "tf", "etf", "daily", "others", "tier", "setup", "broken")
    j = {k: r[k] for k in keep if k in r}
    j["sym"] = sym; j["touch_time"] = str(r["touch_time"]) if r.get("touch_time") is not None else None
    j["pulls"] = [str(p) for p in r["pulls"]]
    return j


def from_json(j):
    r = dict(j); r["pulls"] = [pd.Timestamp(p) for p in j["pulls"]]
    r["touch_time"] = pd.Timestamp(j["touch_time"]) if j.get("touch_time") else None
    return r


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
PIP_USD = {"USD": 10.0, "JPY": 6.7, "CHF": 12.5, "CAD": 7.2, "AUD": 6.6, "NZD": 5.8, "GBP": 13.0, "EUR": 11.6}


def pip_value_per_lot(sym):
    """Approximate $ value of one pip/point for 1.00 lot (Exness standard contracts)."""
    if sym == "XAUUSD": return 10.0      # 100 oz, pip = 0.10
    if sym == "BTCUSD": return 1.0       # 1 BTC, point = 1.00
    if sym == "NAS100": return 1.0       # 1 contract, point = 1.00
    return PIP_USD.get(sym[3:6], 10.0)


def build(sym, r, dd):
    """Alert text. Short labelled lines so it reads at a glance on the phone (Andrew, 11 Dec)."""
    d = r["dir"]; side = "LONG" if d == 1 else "SHORT"
    daily = "with trend" if dd == d else ("against trend" if dd == -d else "flat")
    flip = r.get("setup") == "flip"
    grade = icon(r)
    if flip: why = "flip, 1st pullback after the break"
    elif r.get("tier") == "A": why = "2 clean EMA touches"
    elif r["tf"] == "1D": why = "1 EMA touch (within 0.5 ATR)"
    else: why = "1 clean EMA touch"

    stage = "🟢 <b>ENTRY</b>" if r.get("trigger") else ("<b>AT THE EMA</b>" if r["state"] == "at EMA" else "<b>HEADING TO EMA</b>")
    head = f"{grade} <b>{sym} {r['tf']} · {side}</b>\n{stage}"

    info = [f"Trend: {why}", f"Daily: {daily}"]
    if r.get("tier") != "A" and r.get("clarity") is not None: info.append(f"Clarity: {r['clarity'] * 100:.0f}%")
    if r.get("others"): info.append("Also on: " + ", ".join(r["others"]))

    # levels and trade management are left to Andrew's chart / position tool (11 Dec)
    if r.get("trigger"):
        t = r["trigger"]
        age = (pd.Timestamp.now(tz="UTC").tz_convert(None) - t["time"]).total_seconds() / 3600
        plan = [f"{r['etf']} shift confirmed at {(t['time'] + LUSAKA):%H:%M}"]
        if age > 1.5: plan.append(f"⚠️ {age:.1f}h ago, check price hasn't run")
    elif r["state"] == "at EMA":
        plan = [f"EMA: {fmt(sym, r['ema'])}", f"Next: wait for {r['etf']} shift"]
    else:
        plan = [f"EMA: {fmt(sym, r['ema'])} ({r['gap']:.1f} ATR away)", f"Next: wait for {r['etf']} shift"]
    # rare case: a higher-timeframe pullback has reached its EMA zone, so add decision pointers (Andrew, 21 Dec)
    try:
        pts = pointers.build(sym, r, r["_h1"], fmt) if r.get("_h1") is not None else None
    except Exception as ex:
        print("pointers failed", sym, ex); pts = None
    if pts: plan += ["", "<b>Decision pointers</b>"] + pts
    return head + "\n\n" + "\n".join("• " + x for x in info) + "\n\n" + "\n".join(("• " + x) if x and not x.startswith("<b>") else x for x in plan)


def run(test=False, summary=False):
    state = load_state(); now = time.time()
    found, errors = [], []
    for sym in WATCHLIST:
        try:
            h1 = closed_only(get_h1(sym), pd.Timedelta("1h"))
            if len(h1) < 600: raise RuntimeError(f"only {len(h1)} H1 bars")
            h1 = with_daily(sym, h1)
            r = T.scan_symbol(h1, None)
            if r is None: continue
            if not clarity.passes(r, T.resample(h1, T.TFS[r["tf"]])):
                print(f"unclear, skipped: {sym} {r['tf']} (clarity {r['clarity']:.2f})"); continue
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
        if r.get("tier") == "C" and level == "near EMA": continue     # 🟡 only alerts at the EMA or on entry
        key = f"{sym}|{r['tf']}|{r['dir']}|{r['pulls'][-1]}"     # one setup = one pullback
        rank = {"near EMA": 1, "at EMA": 2, "entry": 3}[level]
        if not RESEND and state.get(key, {}).get("rank", 0) >= rank: continue    # already told you
        alert(sym, r)
        if not RESEND: state[key] = dict(rank=rank, t=now)
        sent += 1

    if summary or test:
        fmt = lambda s, r: f"{icon(r)} {s} {r['tf']} {'long' if r['dir'] == 1 else 'short'}{' flip' if r.get('setup') == 'flip' else ''} — {r['state']} ({r['gap']:.1f} ATR)"
        strict = [(s, r) for s, r in found if r.get("tier") == "A"]
        loose = [(s, r) for s, r in found if r.get("tier") != "A"]
        rows = [fmt(s, r) for s, r in (found if test else strict)]
        if not test and loose:
            nb = sum(1 for _, r in loose if r.get("tier") != "C"); nc = len(loose) - nb
            rows.append(f"\n🔵 {nb} and 🟡 {nc} looser setups are also being watched. They alert when price reaches the EMA.")
        head = "Bot test — working" if test else f"Clear trends this morning ({len(strict)})"
        if test:
            # show one chart so you can see the images work
            live = [(s, r) for s, r in found if r["state"] != "waiting"] or found
            if live:
                s, r = sorted(live, key=lambda x: abs(x[1]["gap"]))[0]
                try: alert(s, r)
                except Exception as ex: send(f"Chart test failed: {ex}")
        send(head + "\n" + ("\n".join(rows) if (rows and (test or strict)) else "No clear trends right now." + ("\n" + rows[-1] if rows else ""))
             + (f"\n\nData errors: {len(errors)}\n" + "\n".join(errors[:5]) if errors else ""))
        if not test:
            # one chart per 🟣 setup in the summary (14 Dec, Andrew's request); no buttons, not logged as an alert
            for sym, r in strict:
                try:
                    png, _, _ = make_png(sym, r)
                    cap = "<i>Morning summary chart</i>\n" + build(sym, r, r["daily"])
                    if png: send_photo(png, cap)
                except Exception as ex: print("summary chart failed", sym, ex)
    # markets at the EMA with an M15 trigger get re-checked every 15 minutes
    w = load_watch(); os.makedirs(CACHE_DIR, exist_ok=True)
    watch = [(s, r) for s, r in found if r["state"] == "at EMA" and r["etf"] == "M15"][:MAX_WATCH]
    w["items"] = [to_json(s, r) for s, r in watch]
    for f in os.listdir(CACHE_DIR):
        if f.endswith("_H1.csv"): os.remove(os.path.join(CACHE_DIR, f))     # keep the daily (D1) cache
    for s, r in watch: r["_h1"].tail(1500).to_csv(os.path.join(CACHE_DIR, f"{s}_H1.csv"))
    save_watch(w)
    save_state(state)
    print(f"scanned {len(WATCHLIST)}, clear trends {len(found)}, alerts sent {sent}, errors {len(errors)}")


def demo():
    """Send one example of every alert type, built on today's real charts."""
    found = []
    for sym in WATCHLIST:
        if len(found) >= 4: break
        try:
            h1 = with_daily(sym, closed_only(get_h1(sym), pd.Timedelta("1h")))
            r = T.scan_symbol(h1, None)
            if r: r.update(_h1=h1, daily=daily_trend(h1)); found.append((sym, r))
        except Exception as ex: print("demo skip", sym, ex)
    if not found: send("Demo: no clear trends right now to build examples from."); return
    send(f"<b>Alert examples</b> ({len(found)} markets from today's charts). Prices are real, but these are not signals.")
    pick = lambda k: found[k % len(found)]
    def fake_entry(sym, r):
        h1 = r["_h1"]; d = r["dir"]; last = h1.iloc[-8:]
        en = float(h1.close.iloc[-1]); ext = float(last.low.min() if d == 1 else last.high.max())
        return dict(entry=en, sl=ext, time=h1.index[-1] + pd.Timedelta("1h"))
    # real setups only: no relabelling, so the circles and wording match what the bot really saw
    # real setups in their real state; one is also shown as an entry with a pretend trigger at the current price
    for sym, r in found[:3]:
        alert(sym, dict(r, trigger=None), demo=True)
    for sym, r in found:
        t = fake_entry(sym, r); d = r["dir"]; risk = (t["entry"] - (t["sl"] - 0.15 * r["atr"] * d)) * d
        if risk > 0 and (r["ext"] - 0.1 * r["atr"] * d - t["entry"]) * d / risk >= 1.5:
            alert(sym, dict(r, state="at EMA", trigger=t), demo=True); break
    rows = [f"{icon(r)} {s} {r['tf']} {'long' if r['dir'] == 1 else 'short'}{' flip' if r.get('setup') == 'flip' else ''} — {r['state']} ({r['gap']:.1f} ATR)" for s, r in found]
    send("<i>DEMO</i>\nClear trends this morning (" + str(len(found)) + ")\n" + "\n".join(rows))


def quick():
    """15-minute check: only markets already at the EMA, looking for the M15 shift."""
    w = load_watch()
    if not w["items"]: print("quick: nothing to watch"); return
    if w["calls"] + len(w["items"]) > DAILY_BUDGET: print("quick: daily data budget used up"); return
    state = load_state(); now = time.time(); sent = 0
    for j in w["items"]:
        sym = j["sym"]; r = from_json(j)
        key = f"{sym}|{r['tf']}|{r['dir']}|{r['pulls'][-1]}"
        if state.get(key, {}).get("rank", 0) >= 3: continue          # entry already sent
        try:
            m15 = closed_only(get_m15(sym), pd.Timedelta("15min"))
            h1 = pd.read_csv(os.path.join(CACHE_DIR, f"{sym}_H1.csv"), index_col=0, parse_dates=True)
            t = T.ltf_shift(m15, r["touch_time"], r["dir"])
            if t is None: continue
            d = r["dir"]; sl = t["sl"] - 0.15 * r["atr"] * d; tp = r["ext"] - 0.1 * r["atr"] * d
            risk = (t["entry"] - sl) * d; R = (tp - t["entry"]) * d / risk if risk > 0 else 0
            # trend broken since the hourly scan? (price through the last pullback extreme)
            broke = (m15.low.iloc[-8:].min() < r["prev_pull"]) if d == 1 else (m15.high.iloc[-8:].max() > r["prev_pull"])
            if R < MIN_R or broke: print(f"quick skip {sym}: R={R:.1f} broke={broke}"); continue
            r.update(trigger=t, _h1=h1, _m15=m15)
            alert(sym, r); state[key] = dict(rank=3, t=now); sent += 1
        except Exception as ex:
            print("quick ERROR", sym, ex)
    save_watch(w); save_state(state)
    print(f"quick: watched {len(w['items'])}, entries sent {sent}")


def check(syms):
    """Print what the bot sees on every timeframe for the given markets (workflow mode 'check:SYM,SYM')."""
    for sym in syms:
        try:
            h1 = with_daily(sym, closed_only(get_h1(sym), pd.Timedelta("1h")))
        except Exception as ex:
            print(f"== {sym}: data error {ex}"); continue
        print(f"== {sym}  last H1 close {h1.index[-1]:%d %b %H:%M} UTC  price {h1.close.iloc[-1]:.5g}")
        os.makedirs(os.path.join(HERE, "check"), exist_ok=True)
        h1.to_csv(os.path.join(HERE, "check", f"{sym}_H1.csv"))
        for tf, rule in T.TFS.items():
            df = T.resample(h1, rule)
            r = T.analyse_tiers(df, tf)
            if r:
                clar = clarity.score(clarity.features(df, tf, r["dir"]))
                if r["tier"] != "A" and clar is not None and clar < clarity._M.get("threshold_b", 0.5): r["tier"] = "C"
                tag = f"{icon(r)}{' flip' if r.get('setup') == 'flip' else ''} {r['state']} gap {r['gap']:+.2f}"
                tag += f" clarity {clar:.2f}" if clar is not None else ""
                if r["tier"] != "A" and clar is not None and clar < clarity._M["threshold"]: tag += " (BLOCKED by clarity)"
            else:
                tag = "no setup"
            print(f"  {tf:>3}: {tag} — {T.explain(df, tf)}")
        r = T.scan_symbol(h1, None)
        if r: clarity.passes(r, T.resample(h1, T.TFS[r["tf"]]))
        print(f"  bot picks: {r['tf'] + ' ' + icon(r) if r else 'nothing'}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check(sys.argv[sys.argv.index("--check") + 1].split(",")); sys.exit()
    if "--auto" in sys.argv:
        # one outside timer every 15 minutes: decide here what this run should do (Lusaka time)
        lt = datetime.now(timezone.utc) + timedelta(hours=2)
        if lt.weekday() >= 5:
            sys.argv.append("--collect")
        elif not (5 <= lt.hour <= 23):
            print("outside trading hours"); sys.exit()
        elif lt.minute < 15:
            pass                                  # full hourly scan
        else:
            sys.argv.append("--quick")
    try: collect()
    except Exception as ex: print("collect failed", ex)
    if "--collect" in sys.argv: sys.exit()
    if "--demo" in sys.argv:
        demo(); sys.exit()
    # if two timers both start the bot (GitHub schedule + cron-job.org), only the first run in a slot does the work
    w = load_watch(); now_ts = time.time()
    slot = "last_quick" if "--quick" in sys.argv else "last_full"
    gap = 8 * 60 if slot == "last_quick" else 40 * 60
    if "--test" in sys.argv or "--collect" in sys.argv or "--demo" in sys.argv or RESEND: slot = None
    if slot and now_ts - w.get(slot, 0) < gap:
        print(f"skipped: another {slot[5:]} run {int((now_ts - w[slot]) / 60)} min ago"); sys.exit()
    if slot: w[slot] = now_ts; CALLS[0] = 0; save_watch(w)
    if "--quick" in sys.argv:
        quick(); sys.exit()
    hour = datetime.now(timezone.utc).hour
    run(test="--test" in sys.argv, summary=("--summary" in sys.argv) or hour == 4)
