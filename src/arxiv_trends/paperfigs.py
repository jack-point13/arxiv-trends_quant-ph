"""Figures of the written paper: a set of its own, separate from the numbered
figures the program draws for every run.

Drawn at true size for the two-column quantumarticle class (3.21 in and
6.69 in), without titles or explanations: those live in the LaTeX captions.
Everything is read from the tables of a finished run (``--paper``), so the
set can be redrawn without repeating the analysis:

    python -m arxiv_trends.paperfigs RUN_FOLDER
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from .experiments import FOUND

log = logging.getLogger(__name__)

COL, WIDE = 3.21, 6.69                       # inches: \columnwidth and \textwidth
INK, MUTED, AXIS, GRID = "#191919", "#5c5c5c", "#9e9e9e", "#ececec"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"          # validated categorical order
RAMP = ["#84b9f3", "#338ced", "#0e3d7e"]     # ordered groups, light to dark
GREY = "#b3b3b3"
WATER = "#1f4fa8"
CHATGPT, CAP = pd.Timestamp("2022-11-30"), pd.Timestamp("2026-10-01")
RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
      "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
      "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
      "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED,
      "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.major.size": 2.5,
      "ytick.major.size": 0, "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "legend.frameon": False,
      "legend.fontsize": 7.5, "legend.handlelength": 1.4, "pdf.fonttype": 42, "savefig.dpi": 300}


class Run:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    def table(self, name: str, **kw) -> pd.DataFrame:
        return pd.read_csv(self.folder / "tables" / f"{name}.csv", **kw)

    def paper(self, name: str, **kw) -> pd.DataFrame:
        kw.setdefault("index_col", 0)
        return pd.read_csv(self.folder / "paper" / "tables" / f"{name}.csv", **kw)

    @property
    def daily(self) -> pd.Series:
        s = pd.read_csv(self.folder / "paper" / "tables" / "daily.csv", index_col=0, parse_dates=True).iloc[:, 0]
        return s.astype(float)


def _fig(w, h, *a, **kw):
    return plt.subplots(*a, figsize=(w, h), layout="constrained", **kw)


def _letters(axes):
    for i, a in enumerate(axes):
        a.set_title(f"({chr(97 + i)})", loc="left", fontsize=8.5, fontweight="bold", pad=4)


def _plain(ax, ticks=None):
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    if ticks:
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))


def _pct(ax, axis="y"):
    getattr(ax, f"{axis}axis").set_major_formatter(mticker.FuncFormatter(
        lambda v, _: f"{v:g}%".replace("-", "\u2212")))


def _say(ax, x, y, text, color=INK, dx=4, dy=0, ha="left", va="center", size=7.5, **kw):
    if isinstance(x, pd.Timestamp):
        x = mdates.date2num(x)
    return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=size,
                       color=color, **kw)


def _range(run):
    w = run.table("growth_regime_onset_weights", parse_dates=["onset"])
    w = w[w["series"] == "all papers"]
    q = lambda p: w["onset"].iloc[int(np.searchsorted(w["cumulative"], p))]
    return w, (q(.25), q(.75)), (q(.025), q(.975))


# --- main text ------------------------------------------------------------ #

def flow(run):
    """Papers per day, all days and weekdays; growth over the previous year."""
    s = run.daily
    wk = s[s.index.dayofweek < 5]
    m = lambda x: x.groupby(x.index.to_period("M")).mean().to_timestamp()
    fig, (a, b) = _fig(COL, 3.05, 2, 1, sharex=True)
    for x, c, name, dy in ((m(wk), ORANGE, "weekdays", 6), (m(s), BLUE, "all days", -7)):
        x = x["1995":]
        a.plot(x.index, x, color=c, lw=0.5, alpha=0.4)
        y = x.rolling(5, center=True, min_periods=3).mean()
        a.plot(y.index, y, color=c)
        _say(a, pd.Timestamp("2008-06-01"), y["2008-06"].iloc[0], name, c, dx=0, dy=dy * 1.8, ha="center")
    a.set_yscale("log")
    _plain(a, [1, 3, 10, 30, 100])
    a.set_ylabel("Papers per day")
    r = s.rolling(365).sum()
    g = 100 * (r / r.shift(365) - 1)
    g = g[g.index >= s.index[0] + pd.Timedelta(days=1100)]
    b.plot(g.index, g, color=INK, lw=1.1)
    b.axhline(0, color=AXIS, lw=0.6)
    b.set_ylabel("Growth over\nprevious year")
    _pct(b)
    _, (lo, hi), _ = _range(run)
    for ax in (a, b):
        ax.axvspan(lo, hi, color=GREY, alpha=0.35, lw=0)
        ax.axvline(CHATGPT, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    _say(b, CHATGPT, 0.97, "ChatGPT", MUTED, dx=-3, ha="right", va="top", size=7,
         xycoords=("data", "axes fraction"))
    b.set_xlim(pd.Timestamp("1994-10-01"), pd.Timestamp("2027-06-01"))
    _letters((a, b))
    return fig


def _engine(run, ax):
    """What the growth is made of, by era: signed parts of the yearly rate."""
    e = run.paper("engine_loose_names")
    last = int(e.index[-1])
    eras = [(1996, 2000), (2000, 2006), (2006, 2016), (2016, 2023), (2023, last - 1), (last - 1, last)]
    L = np.log(e[["people", "papers_per_person", "team"]])
    parts = pd.DataFrame([(L.loc[b] - L.loc[a]) / (b - a) for a, b in eras]) * [100, 100, -100]
    x = np.arange(len(eras))
    up, down = np.zeros(len(x)), np.zeros(len(x))
    for c, col, name in zip(parts, (BLUE, GREEN, ORANGE), ("more people", "more papers each", "smaller teams")):
        v = parts[c].to_numpy()
        base = np.where(v >= 0, up, down)
        ax.bar(x, v, 0.62, bottom=base, color=col, label=name, edgecolor="white", linewidth=0.8)
        up, down = up + np.clip(v, 0, None), down + np.clip(v, None, 0)
    ax.plot(x, parts.sum(axis=1), "D", ms=4, color=INK, mec="white", mew=0.6, label="total", zorder=4)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(x, [f"{a}\u2013{str(b)[2:]}" for a, b in eras])
    ax.set_ylabel("Growth per year (log points)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    ax.legend(loc="upper center", ncols=2, columnspacing=1)
    ax.set_ylim(top=max(up) * 1.28)


def ledger(run):
    """The bookkeeping: its three quantities, the share of solo papers, and what the growth of each era was made of."""
    e, st, z = run.paper("engine_loose_names"), run.paper("engine_strict_names"), run.paper("sizes")
    fig = plt.figure(figsize=(WIDE, 2.55), layout="constrained")
    m = fig.subplot_mosaic([["a", "b", "e"], ["c", "d", "e"]], width_ratios=[1, 1, 1.9])
    a, b, c, d = axes = [m[k] for k in "abcd"]
    _engine(run, m["e"])
    for ax, k in ((a, "people"), (b, "papers_per_person")):
        ax.plot(st.index[2:], st[k].iloc[2:], color=GREY)
        ax.plot(e.index[2:], e[k].iloc[2:], color=BLUE if ax is a else GREEN)
    a.set_yscale("log")
    a.set_yticks([500, 2000, 10000, 30000], ["500", "2\u2009000", "10\u2009000", "30\u2009000"])
    a.yaxis.set_minor_locator(mticker.NullLocator())
    a.set_ylabel("People")
    b.set_ylim(0, 3)
    b.set_ylabel("Papers per person")
    c.plot(e.index[2:], e["team"].iloc[2:], color=ORANGE)
    c.set_ylim(0, 5)
    c.set_ylabel("Authors per paper")
    d.plot(z.index[2:], z["1"].iloc[2:], color=INK)
    d.set_ylim(0, None)
    d.set_ylabel("Papers by one author")
    _pct(d)
    for ax, s in ((a, e["people"]), (b, e["papers_per_person"]), (c, e["team"]), (d, z["1"])):
        ax.plot(s.index[-1], s.iloc[-1], "o", ms=3.2, color=INK)
        ax.set_xticks([2000, 2010, 2020])
    _letters([*axes, m["e"]])
    return fig


SHORT = {"OpenAI o1-preview": "o1-preview", "OpenAI deep research": "deep research",
         "International Year of Quantum": "Year of Quantum", "Claude Code preview": "Claude Code",
         "Nobel Prize in Physics 2025": "Nobel Prize 2025", "Nobel Prize in Physics 2022": "Nobel Prize 2022",
         "arXiv submission cap": "arXiv cap", "Claude 4 and Claude Code GA": "Claude 4",
         "arXiv policy on generative AI tools": "arXiv policy on AI", "COVID-19 declared a pandemic": "pandemic",
         "Claude Fable 5 and Mythos 5": "Claude Fable 5"}


def _events(ax, ev, top, gap, foot=0.0):
    """Names of events above ``top``, spread at least ``gap`` days apart, each led to its date."""
    ev = ev.sort_values("date")
    x, pos = mdates.date2num(ev["date"]), []
    for q in x:
        pos.append(max(q, pos[-1] + gap) if pos else q)
    pos = np.array(pos)
    for k in np.split(np.arange(len(pos)), np.flatnonzero(np.diff(pos) > gap + 1e-6) + 1):
        pos[k] += np.mean(x[k]) - np.mean(pos[k])          # centre each crowded block on its dates
    for q, p, (_, e) in zip(x, pos, ev.iterrows()):
        near = bool(e["in_50_range"])
        col = ORANGE if e["kind"] == "field" else INK if near else MUTED
        ax.plot([q, q, p, p], [foot, top * 1.08, top * 1.18, top * 1.24], color=col, lw=0.6 if near else 0.4,
                alpha=0.9 if near else 0.6, zorder=0.5)
        ax.text(p, top * 1.27, SHORT.get(e["name"], e["name"]), rotation=90, ha="center", va="bottom", fontsize=7, color=col)


def onset(run):
    """When growth changed pace, against the dates of possible causes."""
    w, (lo, hi), (lo95, hi95) = _range(run)
    c = run.table("growth_regime_curves", parse_dates=["mid"])
    c = c[(c["series"] == "all papers") & (c["mid"] >= "2020-01-01")]
    ev = run.paper("onset_events", index_col=None, parse_dates=["date"])
    fig = plt.figure(figsize=(WIDE, 2.7), layout="constrained")
    ax = fig.subplot_mosaic([["a", "c"], ["b", "c"]], width_ratios=[1, 1.45], height_ratios=[1.25, 1])
    a, g, b = ax["a"], ax["b"], ax["c"]
    a.sharex(g)
    a.tick_params(labelbottom=False)
    a.plot(c["mid"], c["observed"], color=GREY, lw=0.6)
    after = c["mid"] >= lo95
    a.plot(c["mid"][after], c["baseline"][after], color=INK, lw=1.1, ls=(0, (4, 2)))
    a.plot(c["mid"], c["fitted"], color=BLUE, lw=1.6)
    a.set_yscale("log")
    _plain(a, [15, 20, 30, 40, 60, 80])
    a.set_ylabel("Papers per day")
    _say(a, c["mid"].iloc[-1], c["baseline"].iloc[-1], "old pace", INK, dx=2, dy=-11, ha="right", va="top")
    _say(a, pd.Timestamp("2025-06-01"), c.loc[c["mid"] >= "2025-06-01", "fitted"].iloc[0], "fitted", BLUE, dx=-28, dy=20,
         ha="right")
    g.fill_between(c["mid"], c["growth_lo"], c["growth_hi"], color=BLUE, alpha=0.14, lw=0)
    g.fill_between(c["mid"], c["growth_q25"], c["growth_q75"], color=BLUE, alpha=0.28, lw=0)
    g.plot(c["mid"], c["growth_pct"], color=BLUE, lw=1.3)
    g.set_ylim(0, 120)
    g.set_yticks([0, 40, 80, 120])
    _pct(g)
    g.set_ylabel("Growth per year")
    g.xaxis.set_major_locator(mdates.YearLocator(2))
    g.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    d0, d1 = pd.Timestamp("2022-07-01"), pd.Timestamp("2026-12-31")
    v = w[w["onset"] >= d0]
    mid = v["onset"] + pd.Timedelta(days=15)
    b.bar(mid, 100 * v["weight"], 25, color=np.where(v["onset"].between(lo, hi), BLUE, RAMP[0]), align="center")
    top = 100 * v["weight"].max()
    b.set_ylim(0, top * 2.2)
    b.set_yticks([q for q in (0, 5, 10, 15, 20) if q <= top * 1.05])
    _pct(b)
    b.set_ylabel("Weight of each month", loc="bottom")
    skip = {"arXiv policy on generative AI tools", "Nobel Prize in Physics 2022", "Claude 3.5 Sonnet", "Claude 3"}
    _events(b, ev[(ev["date"] >= d0) & ~ev["name"].isin(skip)], top, 47.0)
    b.set_xlim(d0, d1)
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _letters((a, g, b))
    return fig


def halves(run):
    """Fewer names: by how much each size of team exceeds its own trend, and
    how often strangers still meet."""
    fig, (a, b) = _fig(COL, 3.2, 2, 1)
    _gradient(run, a)
    _meetings(run, b)
    _letters((a, b))
    return fig


def _writers(run, ax):
    rows = [("team_established", "Teams, all known"), ("team_some_new", "Teams, some new"),
            ("team_all_new", "Teams, all new"), ("solo_established", "Alone, after teams"),
            ("solo_later_debutant", "Alone, as before"), ("solo_debut", "Alone, all new")]
    v = []
    for t in ("strict", "loose"):
        e = run.paper(f"entrants_{t}_names")
        d = e.iloc[-1] - e.loc[e.index[-1] - 2]
        v.append([100 * d[k] / d["papers"] for k, _ in rows])
    v = np.array(v)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, v.mean(axis=0), 0.6, color=[RAMP[1]] * 3 + [RAMP[2]] * 3)
    ax.hlines(y, v.min(axis=0), v.max(axis=0), color=INK, lw=0.9)
    ax.set_yticks(y, [n for _, n in rows])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=7.5)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("Share of the added papers")
    _pct(ax, "x")


def _gradient(run, ax):
    d = run.paper("excess_by_size", index_col=None)
    d["pct"] = 100 * (d["papers"] / d["expected"] - 1)
    t = d.pivot(index="group", columns="window", values="pct").loc[["1", "2", "3-5", "6+"]]
    x = np.arange(len(t))
    for j, (w, c) in enumerate(zip(t, RAMP)):
        ax.bar(x + 0.26 * (j - 1), t[w], 0.24, color=c, label=str(w))
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(x, ["1", "2", "3\u20135", "6+"])
    ax.set_xlabel("Authors on the paper")
    ax.set_ylabel("Above own trend")
    _pct(ax)
    ax.legend(loc="upper right")


def _meetings(run, ax):
    p = run.paper("pairings").loc[2003:]
    ax.plot(p.index, 100 * p["share_fixed_mix"], color=GREY)
    ax.plot(p.index, 100 * p["share"], color=INK)
    ax.text(2003, 74.3, "fixed team sizes", color=MUTED, fontsize=7.5, ha="left", va="center")
    _say(ax, 2012, 100 * p["share"][2012], "as published", INK, dx=6, dy=-8)
    ax.set_ylabel("Papers with a new pair")
    _pct(ax)
    ax.set_ylim(55, 80)


# --- once the submitter and the record are known ---------------------------- #

def _months(ax):
    ax.axvline(CAP, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _monthly(run, name, since="2024-01"):
    t = run.paper(name)
    t.index = pd.PeriodIndex(t.index, freq="M").to_timestamp()
    return t[since:]


def cap(run):
    """The submission cap: obeyed, almost never in the way."""
    t, m = _monthly(run, "test_pile_up"), _monthly(run, "cap_months")
    g = run.paper("cap_under_growth_submitters")
    fig, (a, b, c) = _fig(WIDE, 2.65, 1, 3, width_ratios=[1, 1, 1.1])
    for k, col in (("exactly_two", BLUE), ("three_plus", ORANGE)):
        e, se = t[f"{k}_expected"], t[f"{k}_se"]
        on = se.notna()
        a.plot(t.index, t[k], color=col)
        a.plot(e.index[on], e[on], color=INK, lw=1.1, ls=(0, (2, 1.2)))
        a.fill_between(e.index[on], (e - 1.96 * se)[on].clip(lower=0), (e + 1.96 * se)[on], color=col, alpha=0.25, lw=0)
    a.set_ylabel("Submitters per month")
    a.set_ylim(0, None)
    _say(a, t.index[0], t["exactly_two"].max() * .52, "exactly two", BLUE, dx=0)
    _say(a, t.index[0], t["exactly_two"].max() * .15, "three or more", ORANGE, dx=0)
    b.plot(m.index, m["per_author_pct"], color=GREY)
    b.plot(t.index, t["primary_above_pct"], color=INK)
    _say(b, m.index[0], m["per_author_pct"].iloc[:-6].max() + 0.6, "if every author counted", MUTED, dx=0)
    _say(b, m.index[0], t["primary_above_pct"].iloc[:14].max() + 1.0, "by submitter", INK, dx=0)
    b.set_ylim(0, None)
    b.set_ylabel("Papers above the cap")
    for ax in (a, b):
        _months(ax)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _pct(b)
    for r, col, name, at, dy in (("solo_only", ORANGE, "the same few, alone", 5.0, -9), ("same_people", GREEN, "the same people", 10, 6),
                             ("as_now", BLUE, "as today", 10, 5)):
        q = g[g["route"] == r]["submitter_pct"]
        c.plot(q.index, q, color=col)
        _say(c, at, np.interp(at, q.index, q), name, col, dx=5 if at < 10 else 0, dy=dy, ha="left" if at < 10 else "right")
    c.set_xlabel("Size of the flood (today = 1)")
    c.set_ylabel("Papers above the cap")
    c.set_xticks([1, 2, 4, 6, 8, 10])
    _pct(c)
    _letters((a, b, c))
    return fig


def expectations(run):
    """All tests on one scale: where each falls between its usual limits."""
    t = run.paper("tests")
    short = {"three_plus": "three or more a month", "exactly_two": "exactly two a month", "own_share": "own submissions, if above the cap",
             "signed": "papers signed", "submitted": "papers submitted", "alone": "papers written alone", "per_submitter": "papers per submitter",
             "pages": "pages", "spread": "spread of abstract lengths", "revised": "revised within 30 days"}
    v, lo, hi = (t[k].astype(float) for k in ("value", "lo", "hi"))
    z = (v - (lo + hi) / 2) / ((hi - lo) / 2)
    y = np.arange(len(t))[::-1]
    fig, ax = _fig(COL, 2.45)
    ax.axvspan(-1, 1, color=GRID, lw=0)
    ax.axvline(0, color=AXIS, lw=0.6)
    for i, k in zip(y, t.index):
        found, side = t.loc[k, "reading"] in FOUND, t.loc[k, "expected"]
        if side != "either":
            ax.plot(4.3 if side == "up" else -4.3, i, marker=">" if side == "up" else "<", ms=3.5, color=MUTED, mec="none")
        if np.isfinite(z[k]):
            ax.plot([0, z[k].clip(-4, 4)], [i, i], color=BLUE if found else GREY, lw=1.1)
            ax.plot(z[k].clip(-4, 4), i, "o", ms=4.5, color=BLUE if found else "white", mec=BLUE if found else MUTED, mew=0.8)
        else:
            _say(ax, 0, i, "too few cases", MUTED, dx=0, ha="center")
    ax.set_yticks(y, [short[k] for k in t.index])
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xticks([0], ["usual"])
    ax.grid(False)
    return fig


def hands(run):
    """Who writes more: the added papers by author, papers per submitter, and
    the same people against earlier generations."""
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 1.95), layout="constrained", width_ratios=[1.05, 1, 1, 1])
    a, b, c, d = axes
    _writers(run, a)
    t = run.paper("test_pens").loc[2005:]
    b.plot(t.index, t["per_submitter"], color=GREEN)
    b.plot(t.index[-1], t["per_submitter"].iloc[-1], "o", ms=3.2, color=GREEN)
    b.set_ylabel("Papers per submitter")
    b.set_ylim(1.2, 1.7)
    b.set_xticks([2010, 2020])
    t = run.paper("test_same_person")
    now = int(t.index[t["present"]][0])
    for ax, k, name in ((c, "signed", "Signed"), (d, "alone", "Written alone")):
        q = t[t["what"] == k]
        for _, g in q[~q["present"]].groupby(level=0):
            ax.plot(g["year"], g["ratio"], color=GREY, lw=0.7)
        g = q[q["present"]]
        ax.fill_between(g["year"], g["lo"], g["hi"], color=BLUE, alpha=0.2, lw=0)
        ax.plot(g["year"], g["ratio"], color=BLUE, marker="o", ms=2.6)
        ax.axvline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
        ax.axhline(1, color=AXIS, lw=0.6)
        ax.set_ylim(0, 1.6)
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.set_ylabel(f"{name}, own past = 1")
        ax.set_xticks([-2, 0, 1, 3], ["1", "3", "4", "6"])
        ax.set_xlabel("Year")
    _say(c, 3, q["ratio"].max(), f"{now - 2}\u2013{now % 100}", BLUE, dx=2, dy=0, ha="right")
    _say(c, 3, 0.68, "earlier", MUTED, dx=2, ha="right")
    _letters(axes)
    return fig


def pens(run):
    """One paper, one submitter: how much the busiest send in, and who submits."""
    t = run.paper("test_pens").loc[2005:]
    fig, (a, b) = _fig(COL, 1.6, 1, 2)
    a.plot(t.index, t["top_1pct"], color=INK)
    a.plot(t.index[-1], t["top_1pct"].iloc[-1], "o", ms=3.2, color=INK)
    a.set_ylabel("Papers of the busiest 1%")
    a.set_ylim(0, 1.15 * t["top_1pct"].max())
    for k, col, name in (("first", BLUE, "first author"), ("last", ORANGE, "last"), ("between", GREY, "in between")):
        b.plot(t.index, t[k], color=col)
        _say(b, t.index[0], t[k].iloc[0], name, MUTED if col == GREY else col, dx=0, dy=7 if k != "between" else -7)
    b.set_ylabel("Submitted by")
    b.set_ylim(0, 80)
    for ax in (a, b):
        _pct(ax)
        ax.set_xticks([2010, 2020])
    _letters((a, b))
    return fig


def buckets(run):
    """The paper itself: length, abstract, spread, revisions, against the old trend.
    Grey: the papers of other categories, for the two quantities predicted there."""
    t = run.paper("test_buckets")
    o = run.paper("test_elsewhere").reindex(t.index)[["pages", "words"]].add_suffix("_other")
    t = t.join(o)
    t.index = pd.PeriodIndex(t.index, freq="Q").to_timestamp(how="start") + pd.Timedelta(days=45)
    t = t["2010":]
    fig, axes = _fig(COL, 2.45, 2, 2, sharex=True)
    axes = axes.ravel()
    for ax, k, name in zip(axes, ("pages", "words", "spread", "revised"),
                           ("Pages", "Words in the abstract", "Spread of abstracts", "Revised in 30 days")):
        if f"{k}_other" in t:
            ax.plot(t.index, t[f"{k}_other"], color=GREY, lw=0.9)
        ax.plot(t.index, t[k], color=BLUE, lw=1.1)
        ax.plot(t.index, t[f"{k}_trend"], color=INK, lw=0.9, ls=(0, (3, 1.5)))
        ax.axvline(CHATGPT, color=MUTED, lw=0.7, ls=(0, (3, 2)))
        ax.set_ylabel(name)
        both = t[[c for c in (k, f"{k}_trend", f"{k}_other") if c in t]]
        lo, hi = both.min().min(), both.max().max()
        ax.set_ylim(lo - .25 * (hi - lo), hi + .25 * (hi - lo))
        ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2010, 2020)], ["2010", "2020"])
    _pct(axes[3])
    _say(axes[0], CHATGPT, 0.98, "ChatGPT", MUTED, dx=-3, ha="right", va="top", size=7, xycoords=("data", "axes fraction"))
    _letters(axes)
    return fig


# Draft captions of the figures above, written next to them as captions.tex.
CAPTIONS = {
    "cap": r"The cap. (a)~People who submitted exactly two papers, and three or more, in a calendar month. Dashed lines are what "
           r"the number of papers would suggest without a cap, with 95\% ranges. (b)~Papers above the cap, as submitted, and under a "
           r"stricter rule that counts a paper against everyone who signs it. (c)~The same share, as submitted, in a simulated month "
           r"with a larger flood.",
    "expectations": r"Ten tests. Each line shows how far a quantity lies from its usual value; the grey band holds 95\% of the "
                    r"values expected from calm years. Triangles mark the direction expected in advance, if any, and filled dots a change that "
                    r"remains significant after the correction for ten tests.",
    "hands": r"Who writes more. (a)~Who wrote the papers added in the last two years. (b)~Papers per submitter. (c, d)~Everybody who "
             r"signed at least three papers in three years, followed for three more: papers signed and papers written alone, relative "
             r"to the average of the first three years. Blue is the present generation, grey lines are earlier ones.",
    "pens": r"One paper, one submitter. (a)~Share of all papers submitted by the most active one per cent. (b)~Place of the "
            r"submitter on papers with two or more authors.",
    "buckets": r"The paper itself, by quarter. (a)~Typical number of pages, where authors state it. (b)~Typical length of the "
               r"abstract. (c)~Ratio of the upper to the lower quartile of that length; it falls when abstracts become more "
               r"alike. (d)~Papers revised within thirty days. The mixture of team sizes is held fixed. Dashed lines continue "
               r"the trend of 2018--2024, and the vertical line marks the release of ChatGPT.",
}


def calibration(folder):
    """How often the tests speak in invented worlds, and how well a known date is found."""
    from .experiments import EXPECTED
    folder = Path(folder)
    worlds, dates = folder / "worlds.csv", folder / "onset.csv"
    label = {"three_plus": "three or more", "exactly_two": "exactly two", "own_share": "own share", "signed": "signed",
             "submitted": "submitted", "alone": "alone", "per_submitter": "per submitter", "pages": "pages",
             "spread": "spread", "revised": "revised"}
    with plt.rc_context(RC):
        fig, (a, b, c) = _fig(WIDE, 2.5, 1, 3, width_ratios=[1.25, 1, 1])
        if worlds.exists():
            w = pd.read_csv(worlds)
            w["speaks"] = w["reading"].isin(FOUND)
            y = np.arange(len(EXPECTED))[::-1]
            for k, col, d in (("calm", GREY, .24), ("tools", ORANGE, 0), ("cap", BLUE, -.24)):
                v = 100 * w[w["world"] == k].groupby("quantity")["speaks"].mean().reindex(EXPECTED)
                a.barh(y + d, v, 0.22, color=col, label=k)
            a.set_yticks(y, [label[k] for k in EXPECTED])
            a.tick_params(axis="y", labelcolor=INK)
            a.set_xlim(0, 100)
            a.grid(axis="x")
            a.grid(False, axis="y")
            a.set_xlabel("Worlds with a finding")
            _pct(a, "x")
            a.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncols=3, columnspacing=1, borderaxespad=0.1)
            # p-values where nothing was planted should follow the diagonal.
            cap = w["quantity"].isin([k for k, v in EXPECTED.items() if v[0] == "cap"])
            for q, col, name in ((w[(w["world"] == "calm") & ~cap], INK, "calm, no change"), (w[(w["world"] == "tools") & cap], ORANGE, "tools, no cap")):
                p = np.sort(q["p"].dropna())
                b.step(p, (np.arange(len(p)) + 1) / max(len(p), 1), color=col, where="post", label=name)
            b.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)))
            b.set_xlabel("p-value")
            b.set_ylabel("Share of tests below it")
            b.set_xlim(0, 1)
            b.set_ylim(0, 1)
            b.legend(loc="lower right")
        if dates.exists():
            d = pd.read_csv(dates)
            y = np.arange(len(d))[::-1]
            col = np.where(d["curve"] == "bend", BLUE, ORANGE)
            c.hlines(y, d["error_q25"], d["error_q75"], color=col, lw=2)
            c.scatter(d["median_error_months"], y, s=14, color=col, edgecolor="white", linewidth=0.5, zorder=3)
            c.axvline(0, color=INK, lw=0.7)
            c.set_yticks(y, [f"{r.curve}, {r.width_months}" for r in d.itertuples()])
            c.tick_params(axis="y", labelcolor=INK)
            c.grid(axis="x")
            c.grid(False, axis="y")
            c.set_xlabel("Error of the date, in months")
        _letters((a, b, c))
        a.set_title("(a)", loc="left", fontsize=8.5, fontweight="bold", pad=4, x=-0.32)
        path = folder / "calibration.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def load(run):
    """Papers per active author: what each of us would have to read."""
    fig, ax = _fig(COL, 1.75)
    for t, col, name, dy in (("loose", INK, "initials", 9), ("strict", GREY, "full names", -10)):
        e = run.paper(f"engine_{t}_names").loc[1996:]
        r = e["papers"] / e["people"]
        ax.plot(r.index, r, color=col)
        ax.plot(r.index[-1], r.iloc[-1], "o", ms=3.5, color=col)
        _say(ax, 2012, r[2012], name, INK if col == INK else MUTED, dx=0, dy=dy, ha="center")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Papers per author")
    return fig


def mornings(run):
    """Papers in a typical announcement, and three ways on."""
    an = run.paper("announcements", parse_dates=True)["listed"]
    h = an.groupby(pd.Grouper(freq="QS")).median()["1996":]
    f = run.paper("mornings", parse_dates=True)[:"2032-01-01"]
    fig, ax = _fig(COL, 2.2)
    ax.plot(h.index, h, color=INK, lw=1.1)
    for k, col, name, dy in (("wrong", ORANGE, "wrong\nword", 0), ("fills_up", GREY, "levels off", 7),
                             ("right", BLUE, "right\nword", -7)):
        ax.plot(f.index, f[k], color=col, ls=(0, (4, 1.5)))
        _say(ax, f.index[-1], f[k].iloc[-1], name, MUTED if col == GREY else col, dy=dy, linespacing=0.95)
    ax.set_yscale("log")
    _plain(ax, [2, 5, 10, 20, 60, 120, 480])
    for y, name in ((20, "a cup of coffee"), (60, "an hour of abstracts"), (480, "a working day of abstracts")):
        ax.axhline(y, color=AXIS, lw=0.6, ls=(0, (1, 2)), zorder=1)
        _say(ax, pd.Timestamp("1995-12-01"), y, name, MUTED, dx=0, dy=1.5, va="bottom", size=7)
    ax.set_ylabel("Papers in a typical announcement\n= minutes on abstracts alone")
    ax.set_xlim(pd.Timestamp("1995-07-01"), pd.Timestamp("2038-06-01"))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (2000, 2010, 2020, 2030)], ["2000", "2010", "2020", "2030"])
    return fig


# --- appendices ----------------------------------------------------------- #

def christmas(run):
    d = run.paper("christmas", index_col=None)
    bands = list(dict.fromkeys(d["band"]))
    fig, (ax, b) = _fig(COL, 2.4, 2, 1, gridspec_kw={"height_ratios": [1.3, 1]})
    for j, ((era, g), c) in enumerate(zip(d.groupby("era", sort=True), RAMP)):
        x = np.array([bands.index(b) for b in g["band"]]) + 0.2 * (j - 1)
        ax.vlines(x, 100 * g["lo"], 100 * g["hi"], color=c, lw=1)
        ax.plot(x, 100 * g["level"], "o", ms=3.5, color=c, label=era.replace("-", "\u2013"))
    ax.axhline(100, color=INK, lw=0.7)
    ax.set_xticks(range(len(bands)), [b.replace("-", "\u2013").replace(" ", "\n") for b in bands], fontsize=7)
    ax.set_ylabel("Weekdays")
    ax.set_ylim(30, 185)
    _pct(ax)
    ax.legend(loc="upper right", ncols=3, columnspacing=0.8, handletextpad=0.2)
    res = _last_christmas(run)
    t, h = res["years"], res["test"].loc["holidays"]
    err = 196 * t["holidays_level"] * np.sqrt(1 / t["papers"] + 1 / t["autumn"])
    b.axhspan(100 * h["lo"], 100 * h["hi"], color="#e6e6e6", lw=0)
    b.axhline(100 * h["usual"], color=INK, lw=0.7, ls=(0, (4, 3)))
    b.vlines(t.index, 100 * t["holidays_level"] - err, 100 * t["holidays_level"] + err, color=[GREY] * (len(t) - 1) + [BLUE], lw=1)
    b.scatter(t.index, 100 * t["holidays_level"], s=12, color=[GREY] * (len(t) - 1) + [BLUE], zorder=3)
    b.set_ylim(0, 110)
    b.set_ylabel(f"24\u2013{res['last']} December")
    _pct(b)
    _letters([ax, b])
    return fig


def _christmas_numbers(run) -> dict:
    t = _last_christmas(run)["test"]
    h, r, s = (t.loc[k] for k in ("holidays", "rush", "holidays, same calendar"))
    pc = lambda v: f"{100 * v:.0f}\\%"
    return {"Level": pc(h["level"]), "Usual": pc(h["usual"]), "P": f"{h['p']:.3f}", "Papers": f"{h['papers']:.0f}", "Due": f"{h['expected']:.0f}",
            "Rush": pc(r["level"]), "RushUsual": pc(r["usual"]), "SameUsual": pc(s["usual"]), "SameP": f"{s['p']:.2f}"}


def _last_christmas(run):
    from .christmas import run as christmas_years
    return christmas_years(run.daily)


def robustness(run):
    d = run.paper("onset_robustness", index_col=None,
                  parse_dates=["onset", "lo95", "hi95", "lo50", "hi50"]).dropna(subset=["onset"])[::-1]
    names = {"headline": "main result", "data to 2025-12-31": "data to end of 2025",
             "data to 2026-06-30": "data to June 2026", "no QIP terms": "no conference terms",
             "no COVID or cap terms": "no pandemic or cap terms",
             "centre allowed up to the end": "centre up to the last day", "last year not searched": "centre a year before the end"}
    fig, ax = _fig(COL, 1.8)
    y = np.arange(len(d))
    ax.hlines(y, d["lo95"], d["hi95"], color=RAMP[0], lw=1.2)
    ax.hlines(y, d["lo50"], d["hi50"], color=BLUE, lw=3.2)
    ax.plot(d["onset"], y, "o", ms=4, color=INK, mec="white", mew=0.6)
    ax.axvline(CHATGPT, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    _say(ax, CHATGPT, 1.0, "ChatGPT", MUTED, dx=0, dy=2, ha="center", va="bottom", size=7, xycoords=("data", "axes fraction"))
    ax.set_yticks(y, [names.get(n, n) for n in d["run"]])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return fig


def hindcast(run):
    d = run.paper("hindcast", index_col=None)
    fig, ax = _fig(COL, 1.4)
    for h, g in d.groupby("horizon"):
        x = {1: 0, 2: 1, 3: 2, 5: 3, 10: 4}[h]
        j = np.linspace(-0.22, 0.22, len(g))
        ax.scatter(x + j, g["last"], s=7, color=BLUE, alpha=0.75, lw=0)
        ax.hlines(g["last"].median(), x - 0.3, x + 0.3, color=INK, lw=1.2)
    ax.axhline(1, color=AXIS, lw=0.7)
    ax.set_yscale("log")
    _plain(ax, [0.5, 0.7, 1, 1.5, 2])
    ax.set_xticks(range(5), [1, 2, 3, 5, 10])
    ax.set_xlabel("Years ahead")
    ax.set_ylabel("Came / foretold")
    return fig


def shapes(run):
    """The two smooth curves of the growth rate, and how they were weighed."""
    from .models.acceleration import _event_growth
    p = run.table("growth_regime_profiles", parse_dates=["onset"])
    p = p[p["series"] == "all papers"].copy()
    c = run.table("growth_regime_curves", parse_dates=["mid"])
    c = c[c["series"] == "all papers"]
    fig, (a, b, d) = _fig(WIDE, 2.15, 1, 3)
    u = np.linspace(-2, 2.4, 400)
    for k, col, scale in (("sigmoid", ORANGE, 1.0), ("bend", BLUE, 0.5)):
        for w, lw, al in ((6, 0.7, 0.45), (18, 1.5, 1.0), (36, 0.7, 0.45)):
            a.plot(u, scale * _event_growth(u, 0.0, k, w), color=col, lw=lw, alpha=al)
        q = p[p["shape"] == k].groupby("onset")["delta_ic"].min()
        b.plot(q.index, q, color=col)
    a.set_yticks([0], ["old\npace"])
    a.set_xticks([-2, -1, 0, 1, 2])
    a.set_xlabel("Years from the centre")
    a.set_ylabel("Growth")
    _say(a, -0.35, 0.80, "sigmoid", ORANGE, dx=0, ha="right")
    _say(a, 1.55, 0.50, "bend", BLUE, dx=0, ha="left")
    b.axhline(0, color=INK, lw=0.7)
    b.set_ylabel("Criterion, against no change")
    b.set_xlabel("Centre of the change")
    b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace("-", "\u2212")))
    b.xaxis.set_major_locator(mdates.YearLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    w = np.exp(-(p["ic"] - p["ic"].min()) / 2)
    t = (100 * w / w.sum()).groupby([p["width"], p["shape"]]).sum().unstack()
    x = np.arange(len(t))
    d.bar(x, t["bend"], 0.66, color=BLUE, edgecolor="white", linewidth=0.6)
    d.bar(x, t["sigmoid"], 0.66, bottom=t["bend"], color=ORANGE, edgecolor="white", linewidth=0.6)
    d.set_xticks(x, [f"{q:.0f}" for q in t.index])
    d.set_xlabel("Width of the change, in months")
    d.set_ylabel("Weight")
    _pct(d)
    _letters((a, b, d))
    return fig


def timeline(run):
    """Every event on one line of time. The line swells where the change of
    pace most likely fell; artificial intelligence above it, the rest below."""
    from matplotlib.textpath import TextPath
    w, (lo, hi), _ = _range(run)
    ev = run.paper("onset_events", index_col=None, parse_dates=["date"])
    d0, d1 = pd.Timestamp("2022-08-01"), pd.Timestamp("2026-12-31")
    ev = ev[ev["date"] >= d0].sort_values("date")
    H = 2.45
    fig = plt.figure(figsize=(WIDE, H))
    ax = fig.add_axes((0.0, 0.0, 1, 1))
    ax.set_axis_off()
    # Units: points on both axes, so that text can be placed without overlaps.
    W_, H_ = WIDE * 72, H * 72
    ax.set_xlim(0, W_)
    ax.set_ylim(0, H_)
    n0, n1 = mdates.date2num(d0), mdates.date2num(d1)
    X = lambda d: 14 + (W_ - 28) * (np.asarray(mdates.date2num(d), float) - n0) / (n1 - n0)
    y0 = 66.0
    v = w[w["onset"] >= d0]
    xs = np.linspace(X(d0), X(d1), 900)
    dens = np.interp(xs, X(v["onset"] + pd.Timedelta(days=15)), v["weight"] / v["weight"].max())
    k = np.hanning(41)
    dens = np.convolve(dens, k / k.sum(), mode="same")
    half = 1.1 + 7.4 * dens
    inside = (xs >= X(lo)) & (xs <= X(hi + pd.offsets.MonthEnd(0)))
    ax.fill_between(xs, y0 - half, y0 + half, color=RAMP[0], lw=0, zorder=2)
    ax.fill_between(xs, y0 - half, y0 + half, where=inside, color=BLUE, lw=0, zorder=2.1)
    for y in range(d0.year + 1, d1.year + 1):
        x = float(X(pd.Timestamp(y, 1, 1)))
        ax.plot([x, x], [y0 - 13, y0 - 17], color=AXIS, lw=0.6)
        ax.text(x + 2.5, y0 - 13.5, str(y), fontsize=8, color=MUTED, va="top", ha="left", zorder=4,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    span = lambda t, z: TextPath((0, 0), t, size=z, prop=matplotlib.font_manager.FontProperties(family="STIXGeneral")).get_extents().width
    for up in (True, False):
        g = ev[ev["kind"].str.startswith("ai_") & ~ev["name"].str.contains("arXiv") if up else
               ~ev["kind"].str.startswith("ai_") | ev["name"].str.contains("arXiv")]
        step, base = (13.2, y0 + 24) if up else (-14.5, y0 - 34)
        done: list = []                                    # (x, from, to, level)
        # Names on the rising side of the bulge are written to the left and placed from the left,
        # the others to the right and from the right. Each stands higher than the stems it passes
        # over, so the two sides climb towards the middle and no stem crosses a name.
        calm = float(X(pd.Timestamp("2023-09-01")))
        rows = [(float(X(e["date"])), e) for _, e in g.iterrows()]
        rise = [q for q in rows if calm < q[0] < X(lo)] if up else []
        rest = [q for q in rows if not any(q[1] is z_[1] for z_ in rise)]
        for x, e in rise + rest[::-1]:
            name = SHORT.get(e["name"], e["name"])
            z = 8
            wide = max(span(name, z), 20) * (1.08 if e["in_50_range"] else 1.0) + 5
            left = any(e is q[1] for q in rise) or x + wide + 4 > W_ - 4
            a_, b_ = (x - wide, x + 2) if left else (x - 2, x + wide)
            lev = max([q[3] + 1 for q in done if a_ - 3 < q[0] < b_ + 3], default=0)
            while any(q[3] == lev and a_ < q[2] + 3 and b_ > q[1] - 3 for q in done):
                lev += 1
            done.append((x, a_, b_, lev))
            y = base + step * lev
            near = bool(e["in_50_range"])
            col = INK if near else MUTED
            ax.plot([x, x], [y0, y + (5 if up else -1)], color=BLUE if near and up else AXIS, lw=0.8 if near else 0.5, zorder=1.5)
            ax.plot(x, y0, "o", ms=3.6 if near else 2.8, color="white", mec=INK if near else MUTED, mew=0.8, zorder=3)
            ax.text(x - 3 if left else x + 3, y, name, fontsize=z, color=col, ha="right" if left else "left", va="center",
                    fontweight="bold" if near else "normal", zorder=4)
    ax.text(X(d1), H_ - 8, "artificial intelligence", fontsize=8, style="italic", color=MUTED, ha="right", va="top")
    ax.text(X(d1), 6, "quantum physics and arXiv", fontsize=8, style="italic", color=MUTED, ha="right", va="bottom")
    return fig


def turns(run):
    """The opening image, *Thirty-three turns*."""
    from .figures.style import _install_fonts
    from .paperimages import spiral
    _install_fonts()
    _, (lo, hi), _ = _range(run)
    w = run.table("growth_regimes", parse_dates=["onset"]).iloc[0]
    fig = plt.figure(figsize=(4.9, 4.9))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    spiral(ax, run.daily, (w["onset"], lo, hi), 150.0, "#16161A", "#D23F27")
    ax.set_xlim(-168, 168)
    ax.set_ylim(-167, 169)
    return fig


def water(run):
    """The closing image, *Rising water*. Every line is one year, from January
    to December, as high as the number of papers a day. Two doorways hold the
    same past and the two ends of the story; the wrong word leaves the sheet."""
    from .paperimages import doorway
    from .projections import tides
    f = run.paper("mornings", parse_dates=True)
    pace = lambda k: (f[k].iloc[-1] / f[k].iloc[1]) ** (365.25 / (f.index[-1] - f.index[1]).days) - 1
    d = tides(run.daily, pace("right"), pace("wrong"))
    H = 3.08
    fig = plt.figure(figsize=(WIDE, H))
    top, gut = 135.0, 0.078                          # papers a day at the edge of the sheet; the wall between the doors
    wide = (1 - gut) / 2
    for side, x0 in (("right", 0.0), ("wrong", 1 - wide)):
        ax = fig.add_axes((x0, 0.012, wide, 0.988))
        doorway(ax, d, side, top, INK, WATER, "#ffffff", 0.62)
    # The wall carries the marks: a year stands at the level its water reached on average.
    wall = fig.add_axes((wide, 0.012, gut, 0.988))
    wall.set_xlim(0, 1)
    wall.set_ylim(0, top)
    wall.set_axis_off()
    for y in (2012, 2020, 2024, 2025, 2026):
        v = np.nanmean(d["past"][y])
        wall.text(0.5, v, str(y), fontsize=8, style="italic", color=INK, ha="center", va="center")
    for side, x, ha in (("right", 0.04, "left"), ("wrong", 0.96, "right")):
        for y in ((2031,) if side == "right" else (2027, 2028)):
            wall.text(x, np.mean(d[side][y]), str(y), fontsize=8, style="italic", color=WATER, ha=ha, va="center")
    return fig


ALL = {"turns": turns, "flow": flow, "ledger": ledger, "onset": onset, "halves": halves,
       "cap": cap, "load": load, "mornings": mornings, "water": water,
       "christmas": christmas, "shapes": shapes, "timeline": timeline, "robustness": robustness, "hindcast": hindcast,
       "expectations": expectations, "hands": hands, "pens": pens, "buckets": buckets}


def record_numbers(run) -> dict:
    """The numbers that need the submitters and the records."""
    c = lambda n: f"{int(round(n)):,}".replace(",", "\\,")
    pc = lambda x, d=0: f"{x:.{d}f}\\%"
    t, s, w, b = (run.paper(k) for k in ("test_pile_up", "test_same_person", "test_breadth", "test_buckets"))
    u, m, h, tests = run.paper("test_pens"), run.paper("cap_months"), run.paper("test_handover"), run.paper("tests")
    flood = run.paper("cap_under_growth_submitters")
    Y, k = int(u.index[-1]), str(CAP.to_period("M"))
    M = lambda i: str(CAP.to_period("M") + i)
    now, before, year = t.loc[M(0):M(2)], t.loc[M(-3):M(-1)], t.loc[M(-12):M(-1)]
    # Papers above the cap among primary ones, over several months together.
    share = lambda q: 100 * (q["primary_above_pct"] / 100 * m["papers"].reindex(q.index)).sum() / m["papers"].reindex(q.index).sum()
    late = lambda what, col: (lambda q: (q[q["present"]][col].iloc[0], q[~q["present"]][col]))(s[(s["what"] == what) & (s["year"] == 3)])
    part = lambda i, j: 100 * np.log(u["submitters"][j] / u["submitters"][i]) / np.log(u["papers"][j] / u["papers"][i])
    own = lambda q, who: 100 * q[f"{who}_own"].sum() / q[f"{who}_habit"].sum()
    added = w["papers"][Y] - w["papers"][Y - 1]
    sim = lambda route, z: flood[(flood["route"] == route) & (flood.index == z)]["submitter_pct"].iloc[0]
    out = {
        "manyBefore": int(before["three_plus"].sum()), "manyAfter": int(now["three_plus"].sum()), "manyExpected": c(now["three_plus_expected"].sum()),
        "pairAfter": c(now["exactly_two"].sum()), "pairRevised": c(now["two_and_revised"].sum()), "pairExpected": c(now["exactly_two_expected"].sum()),
        "aboveYear": pc(share(year), 1), "aboveBusiest": pc(t["primary_above_pct"][M(-1)], 1), "aboveNow": pc(share(now), 1),
        "ownOver": pc(own(h.loc[M(0):M(2)], "over")), "ownOverPrev": pc(own(h.loc[M(-3):M(-1)], "over")),
        "ownOthers": pc(own(h.loc[M(0):M(2)], "others")), "ownCases": int(h.loc[M(0):M(2), "people_over"].sum()),
        "subTen": pc(sim("as_now", 10)), "subTenSame": pc(sim("same_people", 10)), "subTenSolo": pc(sim("solo_only", 10)),
        "subOne": pc(sim("as_now", 1), 1),
        "perSubPrev": f"{u['per_submitter'][Y - 1]:.2f}", "perSubNow": f"{u['per_submitter'][Y]:.2f}",
        "perSubThen": f"{u['per_submitter'][2005]:.2f}", "perSubLow": f"{u['per_submitter'].min():.2f}", "perSubLowYear": int(u["per_submitter"].idxmin()),
        "perSubSince": int(u.index[(u["per_submitter"] >= u["per_submitter"][Y]) & (u.index < Y)].max()),
        "submUp": pc(100 * (u["submitters"][Y] / u["submitters"][Y - 1] - 1)), "submShare": pc(part(Y - 1, Y)), "submRest": pc(100 - part(Y - 1, Y)),
        "topPrev": pc(u["top_1pct"][Y - 1], 1), "topNow": pc(u["top_1pct"][Y], 1),
        "sendPrev": pc(100 * w["submitters"][Y - 1] / w["signers"][Y - 1], 1), "sendNow": pc(100 * w["submitters"][Y] / w["signers"][Y], 1),
        "onePrev": pc(w["one_pct"][Y - 1]), "oneNow": pc(w["one_pct"][Y]), "fivePrev": pc(w["five_pct"][Y - 1], 1), "fiveNow": pc(w["five_pct"][Y], 1),
        "addedFive": pc(100 * (w["papers_of_five"][Y] - w["papers_of_five"][Y - 1]) / added),
        "addedReturn": pc(100 * (w["papers_returning"][Y] - w["papers_returning"][Y - 1]) / added),
        "addedNew": pc(100 * (w["papers_new"][Y] - w["papers_new"][Y - 1]) / added),
        "wordsSame": pc(w["words_change_pct"][Y], 1), "wordsSameUsual": pc(w["words_change_pct"].loc[2010:Y - 1].median(), 1),
        "wordsUp": pc(100 * (b["words"].iloc[-1] / b["words_trend"].iloc[-1] - 1)), "pagesUp": pc(100 * (b["pages"].iloc[-1] / b["pages_trend"].iloc[-1] - 1)),
        "genPeople": c(s[s["present"]]["people"].iloc[0]), "testsFound": int(tests["reading"].isin(FOUND).sum()),
        "testsRead": int(tests["p"].notna().sum()), "spreadP": f"{tests.loc['spread', 'p_corrected']:.3f}", "spreadDown": pc(100 * (1 - (b["spread"] / b["spread_trend"]).iloc[-4:].mean())), "pWorst": f"{tests.loc[tests['reading'] == 'as expected', 'p_corrected'].max():.3f}",
    }
    o, other = run.paper("test_predicted"), run.paper("test_elsewhere")
    out |= {"otherPapers": c(round(other["papers"].sum(), -3)),
            **{f"other{k.title()}{q}": f(o.loc[k, col]) for k in ("pages", "words")
               for q, col, f in (("", "value", lambda x: pc(x, 1)), ("Usual", "usual", lambda x: pc(x, 1)), ("P", "p_corrected", lambda x: f"{x:.2f}"))}}
    for what in ("signed", "submitted", "alone"):
        x, old = late(what, "ratio")
        out |= {f"gen{what.title()}": f"{x:.2f}", f"gen{what.title()}Old": f"{old.mean():.2f}"}
    x, old = late("signed", "above_pct")
    out |= {"genAbove": pc(x), "genAboveLo": pc(old.min()), "genAboveHi": pc(old.max())}
    x, old = late("signed", "without_top5")
    out |= {"genRest": f"{x:.2f}", "genRestLo": f"{old.min():.2f}", "genRestHi": f"{old.max():.2f}",
            **{f"genAloneAbove{q}": pc(f(late("alone", "above_pct")), 1) for q, f in (("", lambda v: v[0]), ("Lo", lambda v: v[1].min()), ("Hi", lambda v: v[1].max()))},
            **{f"genAloneRest{q}": f"{f(late('alone', 'without_top5')):.2f}" for q, f in (("", lambda v: v[0]), ("Lo", lambda v: v[1].min()), ("Hi", lambda v: v[1].max()))},
            "genNext": f"{s[(s['what'] == 'signed') & s['present'] & (s['year'] == 2)]['ratio'].iloc[0]:.2f}"}
    path = run.folder / "data" / "control_daily.csv"
    if path.exists():                                                  # only if a control category was asked for
        d = pd.read_csv(path, index_col=0, parse_dates=True)["papers"]
        g = run.table("growth_regimes").set_index("series")
        rel = g[g.index.str.contains("relative")].iloc[0]
        out |= {"controlGrowth": pc(100 * (d.iloc[-365:].sum() / d.iloc[-730:-365].sum() - 1)), "controlP": f"{rel['false_alarm']:.3f}"}
    return out


def numbers(run) -> dict:
    """Every number the text or a caption quotes, as LaTeX macros (``\\nName``)."""
    from .paperstats import ONE_OFF_GAIN
    y, e, es = run.paper("yearly"), run.paper("engine_loose_names"), run.paper("engine_strict_names")
    era, st = run.paper("engine_eras_loose_names", index_col=None), run.paper("engine_eras_strict_names", index_col=None)
    z, p, pr, ex = run.paper("sizes"), run.paper("prolific"), run.paper("pairings"), run.paper("excess_by_size", index_col=None)
    a = run.paper("announcements", parse_dates=True)
    ev, m = run.paper("onset_events", index_col="name"), run.paper("cap_months")
    g, f, h = run.paper("cap_under_growth"), run.paper("mornings", parse_dates=True), run.paper("hindcast", index_col=None)
    w, (lo, hi), (lo95, hi95) = _range(run)
    Y = int(e.index[-1])
    c = lambda n: f"{int(round(n)):,}".replace(",", "\\,")
    pc = lambda x, d=0: f"{x:.{d}f}\\%"
    mon = lambda t: f"{t:%B %Y}"
    G = lambda i, j: era[(era["from"] == i) & (era["to"] == j)].iloc[0]
    L, S = G(Y - 1, Y), st[st["to"] == Y].iloc[-1]
    up = lambda k: 100 * (e[k][Y] / e[k][Y - 1] - 1)
    med = a["listed"].groupby(a.index.year).median()
    x = a[f"{Y}-12-14":f"{Y}-12-24"]
    cap_m = str(CAP.to_period("M") - 1)
    route = lambda r, s, k: g[(g["route"] == r) & (g.index == s)][f"{k}_pct"].iloc[0]
    q3 = m.loc[str(CAP.to_period("M") - 3):cap_m]
    q4 = m.loc[str(CAP.to_period("M")):str(CAP.to_period("M") + 2)]
    five = h[h["horizon"] == 5]["last"]
    shp = run.table("growth_regime_onsets_by_shape")
    shp = shp[shp["series"] == "all papers"].set_index("shape")
    reg = run.table("growth_regimes").set_index("series").loc["all papers"]
    rob = run.paper("onset_robustness", parse_dates=["onset"])["onset"].dropna()
    pro = run.table("growth_regime_profiles")
    pro = pro[pro["series"] == "all papers"]
    pw = np.exp(-(pro["ic"] - pro["ic"].min()) / 2)
    pw = (pw / pw.sum()).groupby(pro["width"]).sum()
    # The excess over the old trend, recovered from the line that approaches the one-off gain.
    excess = ONE_OFF_GAIN / (f["fills_up"].iloc[-1] / f["right"].iloc[-1])
    wrong = f.index[int(np.argmax(f["wrong"].to_numpy() >= 480))]
    horizon = pd.Timestamp(f"{Y + 5}-12-01")
    return {
        "icGain": f"{-reg['delta_ic']:.0f}",
        "papersAll": c(run.daily.sum()), "lastDay": f"{run.daily.index[-1].day} {run.daily.index[-1]:%B %Y}",
        "perDayNow": f"{y.per_day[Y]:.0f}", "perWeekdayNow": f"{y.per_weekday[Y]:.0f}",
        "listFirst": f"{med[1996]:.0f}", "listTwelve": f"{med[2012]:.0f}", "listNow": f"{med[Y]:.0f}", "listEighteen": f"{med[2018]:.0f}",
        "newEighteen": f"{a['primary'].groupby(a.index.year).median()[2018]:.0f}",
        **{f"xmas{q}": f for q, f in _christmas_numbers(run).items()},
        "xmasListed": int((x.listed > 100).sum()), "xmasBatches": len(x),
        "growthInfl": pc(G(1996, 2000).growth_pct_per_year), "growthNow": pc(L.growth_pct_per_year),
        "peopleUp": pc(up("people")), "pppUp": pc(up("papers_per_person")), "teamDown": pc(-up("team")),
        "sharePeople": pc(L.people_pct), "sharePpp": pc(L.papers_per_person_pct), "shareTeam": pc(L.smaller_teams_pct),
        "sharePeopleS": pc(S.people_pct), "sharePppS": pc(S.papers_per_person_pct), "shareTeamS": pc(S.smaller_teams_pct),
        "teamFirst": f"{e.team[1996]:.1f}", "teamPrev": f"{e.team[Y - 1]:.1f}", "teamNow": f"{e.team[Y]:.1f}",
        "soloThen": pc(z["1"][Y - 2]), "soloNow": pc(z["1"][Y]),
        "soloManyThen": int(p.solo_5plus[Y - 2]), "soloManyNow": int(p.solo_5plus[Y]),
        "newPairThen": pc(100 * pr.share[Y - 1]), "newPairNow": pc(100 * pr.share[Y]),
        "onset": mon(pd.to_datetime(run.table("growth_regimes")["onset"].iloc[0])), "onsetLo": mon(lo), "onsetHi": mon(hi),
        "onsetLoW": mon(lo95), "onsetHiW": mon(hi95), "wChat": pc(100 * ev.weight_onset_before["ChatGPT"], 1),
        "capBest": pc(m.coordinated_pct[cap_m], 1), "capFirst": pc(m.first_author_pct[cap_m], 1), "capEvery": pc(m.per_author_pct[cap_m]),
        "capPeople": c(m.people[cap_m]), "capPapers": c(m.papers[cap_m]), "capRoom": f"{2 * m.people[cap_m] / m.papers[cap_m]:.0f}",
        "threeBefore": int(q3.solo_three_plus.sum()), "threeAfter": int(q4.solo_three_plus.sum()),
        "twoBefore": int(q3.solo_exactly_two.sum()), "twoAfter": int(q4.solo_exactly_two.sum()),
        "tenNowLo": pc(route("as_now", 10, "coordinated")), "tenNowHi": pc(route("as_now", 10, "first_author")),
        "tenSameHi": pc(route("same_people", 10, "first_author")), "tenSoloHi": pc(route("solo_only", 10, "first_author")),
        "simFirst": pc(route("as_now", 1, "first_author"), 1),
        "realFirst": pc(100 * m.loc[str(CAP.to_period("M") - 12):cap_m, "first_author"].sum() / m.loc[str(CAP.to_period("M") - 12):cap_m, "papers"].sum(), 1),
        "oldPace": pc(reg["growth_before_pct"]), "endMid": pc(reg["growth_end_pct"]), "endLo": pc(reg["growth_end_lo_pct"]),
        "endHi": pc(reg["growth_end_hi_pct"]), "bendWeight": pc(100 * shp["weight"]["bend"]), "abrupt": pc(100 * pw.iloc[0]),
        "widthTop": f"{pw.idxmax():.0f}", "secondP": f"{reg['second_turn_p']:.1f}", "robFirst": mon(rob.min()), "robLast": mon(rob.max()),
        "wOone": pc(100 * ev.weight_onset_before["OpenAI o1-preview"]), "wGptFour": pc(100 * ev.weight_onset_before["GPT-4"], 1),
        "wSonnet": pc(100 * ev.weight_onset_before["Claude 3.5 Sonnet"]),
        "excessNow": f"{excess:.2f}",
        "oneOff": pc(100 * (ONE_OFF_GAIN - 1)), "listedNow": f"{f['right'].iloc[0]:.0f}",
        "wrongYear": wrong.year, "wrongDate": mon(wrong), "rightThen": f"{f['right'][horizon]:.0f}", "fillsThen": f"{f['fills_up'][horizon]:.0f}",
        "wrongThen": f"{f['wrong'][horizon]:.0f}", "horizonYear": horizon.year,
        "growthRight": pc(100 * (f['right'].iloc[-1] / f['right'].iloc[-13] - 1)), "growthWrong": pc(100 * (f['wrong'].iloc[-1] / f['wrong'].iloc[-13] - 1)),
        "soloAbove": pc(100 * (ex[(ex.window == Y) & (ex.group == "1")].eval("papers / expected - 1").iloc[0])),
        "sixAbove": pc(100 * (ex[(ex.window == Y) & (ex.group == "6+")].eval("papers / expected - 1").iloc[0])),
        "backFive": pc(100 * (np.exp(np.log(five).abs().median()) - 1)), "backLo": f"{five.min():.1f}", "backHi": f"{five.max():.1f}",
    }


def write_numbers(run) -> Path:
    path = run.folder / "paper" / "numbers.tex"
    values = numbers(run)
    if (run.folder / "paper" / "tables" / "test_pens.csv").exists():
        try:
            values |= record_numbers(run)
        except (KeyError, IndexError, FileNotFoundError) as e:         # records do not reach far enough
            log.warning("Numbers that need the records skipped: %s", e)
    path.write_text("% Generated by arxiv_trends.paperfigs from the analysis tables. Do not edit by hand.\n" + "".join(
        f"\\newcommand{{\\n{k[0].upper() + k[1:]}}}{{{v}}}\n" for k, v in values.items()), encoding="utf-8")
    return path


def make_all(folder: Path, only=None) -> list[Path]:
    run = Run(folder)
    out = run.folder / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for name, f in ALL.items():
        if only and name not in only:
            continue
        with plt.rc_context(RC):
            try:
                fig = f(run)
            except (FileNotFoundError, KeyError, IndexError) as e:
                log.warning("Paper figure %s skipped: %s", name, "needs the records, not fetched yet" if name in CAPTIONS else e)
                plt.close("all")
                continue
            # Thousands of hairlines at every angle: viewers snap the upright ones, so this one is an image.
            path = out / (f"{name}.png" if name == "turns" else f"{name}.pdf")
            fig.savefig(path, dpi=600)
            plt.close(fig)
        done.append(path)
    new = [n for n in CAPTIONS if (out / f"{n}.pdf") in done]
    if new:
        (out.parent / "captions.tex").write_text("% Draft captions; check them against the real figures.\n" + "\n".join(
            f"\\figwide{{{n}}}{{{CAPTIONS[n]}}}{{{n}}}\n" for n in new), encoding="utf-8")
    if not only:
        try:
            done.append(write_numbers(run))
        except (FileNotFoundError, KeyError, IndexError) as e:
            log.warning("Numbers for the text skipped: %s", e)
    log.info("Paper figures: %d in %s", len(done), out)
    return done


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    make_all(Path(sys.argv[1]), sys.argv[2:] or None)
