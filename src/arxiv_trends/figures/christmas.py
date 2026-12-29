"""Figure 27: this Christmas against the others."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from . import style as st
from .descriptive import Context
from ..christmas import START

PCT = mticker.PercentFormatter(decimals=0)


def fig_christmas(res: dict, ctx: Context, shape: str = "wide"):
    t, days, g, h, last = res["years"], res["days"], res["growth"], res["test"].loc["holidays"], res["last"]
    now = int(t.index[-1])
    fig, ax = st.figure(shape, mosaic=[["a", "b", "c"]] if shape != "square" else [["a", "a"], ["b", "c"]])
    a, b, c = ax["a"], ax["b"], ax["c"]
    old = days[days["year"] < now].groupby("day")[["papers", "ordinary"]].sum()
    new = days[days["year"] == now].set_index("day")
    usual = old["papers"] / old["ordinary"]
    chance = 1.96 * np.sqrt(h["scatter"] / (usual * new["ordinary"]))
    a.fill_between(usual.index, 100 * usual * np.exp(-chance), 100 * usual * np.exp(chance), color=st.CONTEXT, alpha=0.45, lw=0, label="range by chance")
    a.plot(usual.index, 100 * usual, color=st.INK, lw=1.6, ls=(0, (4, 3)), label=f"{t.index[0]} to {now - 1}")
    a.plot(new.index, 100 * new["papers"] / new["ordinary"], "-o", color=st.ACCENT, lw=2.2, ms=5, label=str(now))
    a.axhline(100, color=st.AXIS, lw=0.8)
    a.axvline(START - 0.5, color=st.EVENT, lw=0.9, ls=(0, (4, 3)))
    a.set_ylim(0, None)
    a.set_xticks(range(10, last + 1, 3 if shape != "square" else 1))
    a.set_xlabel("December")
    a.set_ylabel("Same weekday, ordinary = 100%" if shape != "square" else "Ordinary = 100%")
    a.legend(loc="lower left", frameon=False, ncols=1 if shape != "square" else 3, fontsize=None if shape != "square" else 9)
    a.set_title("Day by day")
    err = 196 * t["holidays_level"] * np.sqrt(1 / t["papers"].clip(lower=1) + 1 / t["autumn"])
    is_now = t.index == now
    b.axhspan(100 * h["lo"], 100 * h["hi"], color=st.CONTEXT, alpha=0.45, lw=0)
    b.axhline(100 * h["usual"], color=st.INK, lw=1.6, ls=(0, (4, 3)))
    for sel, col in ((~is_now, st.OBSERVED), (is_now, st.ACCENT)):
        b.errorbar(t.index[sel], 100 * t["holidays_level"][sel], yerr=err[sel], fmt="o", ms=5.5, color=col, elinewidth=1.2)
    b.set_ylim(0, None)
    b.xaxis.set_major_locator(mticker.MaxNLocator(4, integer=True))
    b.set_title(f"{START}\u2013{last} December, every year")
    x = np.arange(g.shape[1])
    past = g.iloc[-6:-1]
    c.plot(x, past.mean(), "o", color=st.OBSERVED, ms=7, label=f"{past.index[0]} to {past.index[-1]}, mean")
    c.plot(x, g.loc[now], "o", color=st.ACCENT, ms=8, label=str(now))
    c.vlines(x, past.mean(), g.loc[now], color=st.ACCENT, lw=1.4, zorder=1)
    c.axhline(0, color=st.AXIS, lw=0.8)
    c.set_xticks(x, [k.replace("-", "\u2013") for k in g.columns], rotation=40, ha="right")
    c.set_ylim(min(-10, 1.1 * past.mean().min()), 1.35 * g.loc[now].max())
    c.set_title("Growth over one year")
    c.legend(loc="upper left", frameon=False)
    for q in (a, b, c):
        q.yaxis.set_major_formatter(PCT)
    span = f"{START}\u2013{last} December"
    if h["p"] < 0.05:
        title = (f"{ctx.category}: Christmas {now} was {'busier' if h['level'] > h['usual'] else 'quieter'} than usual: {100 * h['level']:.0f}% "
                 f"of the ordinary pace, not {100 * h['usual']:.0f}%")
    else:
        title = f"{ctx.category}: Christmas {now} was like the others, at {100 * h['level']:.0f}% of the ordinary pace"
    p = f"p = {h['p']:.3f}" if h["p"] >= 0.001 else "p < 0.001"
    s = res["test"].reindex(["holidays, same calendar"]).iloc[0]
    same = "" if np.isnan(s["p"]) else (f" Against only the {s['years']:.0f} years with Christmas on the same weekday, {s['expected']:.0f} were expected "
                                        f"(p = {max(s['p'], 0.001):.3f}).")
    st.headline(fig, title, f"Ordinary pace: 3 November to 15 December of the same year, weekday by weekday. On {span} {h['papers']:.0f} papers came and "
                f"{h['expected']:.0f} were expected ({p}).{same} Grey bands: where {now} would fall 95% of the time if it were like the years before. "
                "Bars: 95% intervals from counting.")
    st.footer(fig, ctx.source())
    return fig


def make_all(out: Path, ctx: Context, res: dict, shapes=None) -> list[Path]:
    written = []
    for shape in shapes or st.shapes():
        fig = fig_christmas(res, ctx, shape)
        written += st.save(fig, Path(out) / "figures" / f"27_christmas{'' if shape in ('wide', 'paper') else '_' + shape}")
        plt.close(fig)
    return written
