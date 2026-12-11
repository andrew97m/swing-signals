"""Chart image for a Telegram alert: trend timeframe on top, entry timeframe below."""
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse
import trendcore as T
from trendcore import resample, ema, TFS

BG = "#e3e8f0"; UP = "#8a8f97"; DN = "#111418"; EMA_C = "#2f6fdf"
LUSAKA = pd.Timedelta(hours=2)


def _panel(ax, df, title, lv, n, marks=None, d=1):
    e = T.ema(df.close).iloc[-n:]; df = df.iloc[-n:]
    x = np.arange(len(df)); o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    for i in x:
        col = UP if c[i] >= o[i] else DN
        ax.vlines(i, l[i], h[i], color=col, lw=0.9, zorder=2)
        b0, b1 = min(o[i], c[i]), max(o[i], c[i])
        ax.add_patch(Rectangle((i - 0.31, b0), 0.62, max(b1 - b0, (h[i] - l[i]) * 0.02 + 1e-12), color=col, zorder=3))
    ax.plot(x, e.to_numpy(), color=EMA_C, lw=1.4, zorder=4)
    x0, x1 = len(df) - 0.5, len(df) + max(8, n * 0.15)
    if lv.get("planned") and lv.get("meet_bars"):
        # place the planned position where price and the EMA are expected to meet, a few candles ahead
        shift = min(float(lv["meet_bars"]), n * 0.25); x0 += shift; x1 += shift
    lo, hi = l.min(), h.max()
    if lv.get("entry") is not None:
        en, sl, tp = lv["entry"], lv["sl"], lv["tp"]
        al = 0.22 if lv.get("planned") else 0.4
        ax.add_patch(Rectangle((x0, min(en, tp)), x1 - x0, abs(tp - en), color="#5cc28a", alpha=al, zorder=1))
        ax.add_patch(Rectangle((x0, min(en, sl)), x1 - x0, abs(en - sl), color="#e0606a", alpha=al, zorder=1))
        if lv.get("planned"):
            ax.text((x0 + x1) / 2, en, "planned", fontsize=7.5, ha="center", va="bottom", color="#333", zorder=6)
            if lv.get("ema_now") is not None:
                ax.plot([len(df) - 1, x0], [lv["ema_now"], en], color=EMA_C, lw=1.2, ls=":", zorder=4)
        ax.hlines(en, x0, x1, color="#333", lw=0.8, zorder=5)
        ax.text(x1 + 0.4, sl, "SL", fontsize=8, va="center", color="#b42318", fontweight="bold")
        lo, hi = min(lo, sl, tp), max(hi, sl, tp)
    if lv.get("broken") is not None:
        ax.hlines(lv["broken"], 0, x1, color="#7b3fbf", lw=1.0, ls="--", zorder=5)
        ax.text(x1 + 0.4, lv["broken"], "broken", fontsize=8, va="center", color="#7b3fbf", fontweight="bold")
        lo, hi = min(lo, lv["broken"]), max(hi, lv["broken"])
    if lv.get("tp") is not None:
        ax.hlines(lv["tp"], 0, x1, color="#1e7a46", lw=0.8, ls="--", zorder=5)
        ax.text(x1 + 0.4, lv["tp"], "TP", fontsize=8, va="center", color="#1e7a46", fontweight="bold")
        lo, hi = min(lo, lv["tp"]), max(hi, lv["tp"])
    if marks:
        rng = hi - lo
        for k, m in enumerate(marks):
            if m not in df.index: continue
            i = df.index.get_loc(m); y = h[i] if d == -1 else l[i]
            ax.add_patch(Ellipse((i, y), max(3, n * 0.045), rng * 0.07, fill=False, ec="#d62728", lw=2.2, zorder=6))
            ax.text(i, y + (rng * 0.07 if d == -1 else -rng * 0.07), f"{k + 1}", ha="center",
                    va="bottom" if d == -1 else "top", fontsize=8.5, color="#d62728", fontweight="bold", zorder=6)
    ax.set_xlim(-1, x1 + 2); pad = (hi - lo) * 0.06; ax.set_ylim(lo - pad, hi + pad)
    ax.set_facecolor(BG); ax.grid(alpha=0.25, lw=0.5); ax.yaxis.tick_right(); ax.tick_params(labelsize=8, colors="#333")
    idx = df.index + LUSAKA; t = np.linspace(0, len(df) - 1, 5).astype(int)
    fmt_t = "%d %b %Y" if len(df) > 1 and (df.index[-1] - df.index[-2]) >= pd.Timedelta("20h") else "%d %b %H:%M"
    ax.set_xticks(t); ax.set_xticklabels([(df.index[k] if fmt_t.endswith("%Y") else idx[k]).strftime(fmt_t) for k in t], fontsize=7.5)
    ax.text(0.01, 0.97, title, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", color="#222",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=3))


def meet_point(sym, r, h1=None):
    """Where price and the EMA are likely to meet: the EMA keeps moving toward price (2/51 of the gap per candle)
    while the pullback moves toward the EMA at its recent speed. Returns (price level, candles from now)."""
    big = resample(r["_h1"] if h1 is None else h1, TFS[r["tf"]])
    e = ema(big.close); c = big.close
    E, Pc = float(e.iloc[-1]), float(c.iloc[-1]); d = r["dir"]
    gap = (Pc - E) * d                                   # >0 while price is still away from the EMA on the trend side
    if gap <= 0: return E, 0
    speed = float((c.iloc[-4] - c.iloc[-1]) * d / 3)     # how fast the pullback is coming back toward the EMA, per candle
    if speed <= 0: speed = gap / 8                       # stalled: assume it gets there in about 8 candles
    a = 2 / 51; t = 0; P, Em = Pc, E
    while (P - Em) * d > 0 and t < 30:                   # step candle by candle until they meet
        P -= speed * d; Em += a * (P - Em); t += 1
    return float(Em), t


BANNER_AT = "top"   # stage banner position: "top" or "bottom"
BANNER_SCALE = 1.0  # 1 = thin strip; ~2.9 = the original big banner


def make(sym, r, h1, etf_df, levels):
    big = T.resample(h1, T.TFS[r["tf"]])
    # heads-ups (heading / at the EMA): only the trend chart
    two = bool(r.get("trigger"))          # only entries get the lower-timeframe chart
    if two:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 9.6), gridspec_kw={"height_ratios": [1.5, 1.2]})
    else:
        fig, a1 = plt.subplots(1, 1, figsize=(10, 5.8))
    marks = [pd.Timestamp(p) for p in r.get("pulls", [])]
    n = 180
    if marks and marks[0] in big.index:   # widen the window so both counted touches are visible
        n = min(320, max(180, len(big) - big.index.get_loc(marks[0]) + 20))
    if r.get("setup") == "flip": marks = []          # a flip has no EMA touches yet: the dashed line shows the broken swing
    what = "flip: dashed line = the swing that was broken" if r.get("setup") == "flip" else (
        "red circles = the EMA touches counted" if len(marks) > 1 else "red circle = the EMA touch counted")
    _panel(a1, big, f"{sym} · {r['tf']} (trend) — {what}", levels, n, marks, r["dir"])
    drop = ("zone", "broken") + (("entry", "sl", "planned") if levels.get("planned") else ())
    lv2 = {k: v for k, v in levels.items() if k not in drop}
    if two: _panel(a2, etf_df, f"{sym} · {r['etf']} (entry)", lv2, 120)
    plt.tight_layout(h_pad=1.0)
    side = "LONG" if r["dir"] == 1 else "SHORT"
    if two: banner = (f"ENTRY · {side}", "#1e9e4a", "white")                  # green (Andrew, 11 Dec)
    elif r.get("state") == "at EMA": banner = (f"AT THE EMA · {side}", "#f5c518", "#222222")   # yellow
    else: banner = None
    if banner:   # Telegram text can't be coloured, so the stage goes on the chart as a banner
        h = (0.026 if two else 0.042) * BANNER_SCALE    # banner height as a share of the figure
        at_bottom = BANNER_AT == "bottom"
        if at_bottom: fig.subplots_adjust(bottom=fig.subplotpars.bottom + h + (0.012 if two else 0.02))
        else: fig.subplots_adjust(top=1 - h - (0.02 if two else 0.032))
        y0 = 0 if at_bottom else 1 - h
        from matplotlib.patches import Rectangle
        fig.patches.append(Rectangle((0, y0), 1, h, transform=fig.transFigure, color=banner[1], zorder=0))
        fig.text(0.5, y0 + h / 2, banner[0], ha="center", va="center", fontsize=13 * BANNER_SCALE ** 0.85, fontweight="bold", color=banner[2])
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=80, facecolor="white"); plt.close(fig)
    return buf.getvalue()
