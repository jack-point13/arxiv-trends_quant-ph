"""Stage-3 figures: team size (heatmap, percentile fan, shares, growth by
size), the people x productivity x team-size breakdown, community and
cohorts, concentration and network."""

from __future__ import annotations

from pathlib import Path

import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

from ..authors import COLLAB, COARSE_GROUPS, SIZE_GROUPS, AuthorshipResult
from . import style as st
from .descriptive import Context, _blues_cmap, _date_axis, _end_label, _events

COARSE = [g[2] for g in COARSE_GROUPS]
# One set of team-size groups in every figure: 1, 2, 3-5, 6-10, 11+ authors.
# Papers that name a collaboration are counted with 11+ (the percentiles in
# figure 8 leave them out). The smallest group is "single author".
NAME = {"Solo": "single author", "2": "2", "3-5": "3\u20135", "6-10": "6\u201310", "11+": "11+",
        "2-5": "2\u20135", "6+": "6+"}
COLLAB_NOTE = "papers naming a collaboration counted with 11+"
COARSE_COLORS = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # ordered: light = small teams
PCT = mticker.FuncFormatter(lambda v, _: f"{100 * v:.0f}%")
SIGNED_PCT = mticker.FuncFormatter(lambda v, _: st.minus(f"{v:+.0f}%") if v else "0")


def _annual(series: pd.Series) -> pd.Series:
    """December value of each year (complete trailing windows only)."""
    s = series.dropna()
    s = s[s.index.month == 12]
    s.index = s.index.year
    return s


def _ratio_title(first: float, last: float, what: str, unit: str = "", fmt: str = "{:.1f}") -> str:
    a, b = fmt.format(first), fmt.format(last)
    verb = "rose" if last > first * 1.02 else "fell" if last < first * 0.98 else "held at"
    if verb == "held at":
        return f"{what} held at {b}{unit}"
    return f"{what} {verb} from {a} to {b}{unit}"


# --------------------------------------------------------------------------- #
# 07 heatmap of team-size distribution
# --------------------------------------------------------------------------- #

def _canonical_shares(res: AuthorshipResult) -> pd.DataFrame:
    sh = res.coarse_shares.copy()
    if COLLAB in sh:
        sh["11+"] = sh["11+"] + sh.pop(COLLAB)
    return sh[COARSE]


def fig_heatmap(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    sh = _canonical_shares(res)
    data = sh.T.to_numpy()
    im = ax.imshow(data, aspect="auto", origin="lower", cmap=_blues_cmap(), interpolation="nearest",
                   vmin=0, vmax=max(0.05, float(np.nanmax(data))))
    ax.set_yticks(range(sh.shape[1]), [NAME[c] for c in sh.columns])
    years = sh.index.year
    step = 5 if years.max() - years.min() > 20 else 2 if years.max() - years.min() > 8 else 1
    ticks = [i for i, (y, q) in enumerate(zip(years, sh.index.quarter)) if q == 1 and y % step == 0]
    ax.set_xticks(ticks, [str(years[i]) for i in ticks])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylabel("Authors per paper")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, format=PCT)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, length=0)
    cb.set_label("Share of the quarter's papers", fontsize=8.5, color=st.INK_2)
    first, last = sh.iloc[:4].mean(), sh.iloc[-4:].mean()
    g0, g1 = first.idxmax(), last.idxmax()
    if g0 != g1:
        title = (f"The commonest team grew from {1 if g0 == 'Solo' else NAME[g0]} to {NAME[g1]} authors: "
                 f"{100 * last[g1]:.0f}% of papers now")
    else:
        title = (f"{NAME[g1].capitalize() if g1 == 'Solo' else NAME[g1] + '-author'} papers are the commonest: "
                 f"{100 * first[g1]:.0f}% in {sh.index[0].year}, {100 * last[g1]:.0f}% now")
    st.headline(fig, title, f"{ctx.category}: share of each quarter's papers by number of authors; {COLLAB_NOTE}")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 08 fan chart
# --------------------------------------------------------------------------- #

def fig_fan(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    q = res.quantiles
    if q is not None and len(q):
        ax.fill_between(q.index, q["q10"], q["q90"], step="mid", color=st.CONTEXT_LIGHT, alpha=0.55, lw=0)
        ax.fill_between(q.index, q["q25"], q["q75"], step="mid", color=st.CONTEXT, alpha=0.55, lw=0)
        ax.step(q.index, q["q50"], where="mid", color=st.EVENT, lw=1.4)
        st.end_labels(ax, [(q.index[-1], q["q50"].iloc[-1], "Median", st.INK_2),
                           (q.index[-1], (q["q75"].iloc[-1] * q["q90"].iloc[-1]) ** 0.5, "10th\u201390th pct.", st.INK_2),
                           (q.index[-1], (q["q25"].iloc[-1] * q["q75"].iloc[-1]) ** 0.5 * 1.08, "middle half", st.INK_2)])
    if res.team_model is not None:
        g = res.team_model.grid
        ax.fill_between(g.index, g["mean_team_lo"], g["mean_team_hi"], color=st.ACCENT, alpha=st.BAND_ALPHA, lw=0)
        ax.plot(g.index, g["mean_team"], color=st.ACCENT, lw=2.2)
        _end_label(ax, g["mean_team"], "Mean (model)", st.ACCENT, dy=14)
        tail = g.index[-1] - pd.Timedelta(days=183)
        ax.axvspan(tail, g.index[-1], color=st.SURFACE, alpha=0.45, lw=0, zorder=4)
        ax.annotate("last 6 months: the mean falls as single-author\npapers rise (figure 9); end of the model, less certain", (st._num(tail), 0.04), xycoords=("data", "axes fraction"),
                    xytext=(-4, 0), textcoords="offset points", ha="right", va="bottom", fontsize=8, color=st.INK_2)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.FixedLocator([1, 2, 3, 4, 6, 8, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylabel("Authors per paper (log scale)")
    basis = q if q is not None and len(q) else (res.team_model.grid if res.team_model is not None else None)
    if basis is not None:
        _date_axis(ax, basis.index)
    ax.set_ylim(0.9, None)
    title = "Authors per paper"
    if q is not None and len(q):
        med = int(q["q50"].iloc[-1])
        first = int(q["q50"].iloc[0])
        since = q.index[(q["q50"] < med).to_numpy()].max() if (q["q50"] < med).any() else None
        if med > first and since is not None:
            title = f"Since {since.year + 1}, half of all papers have {med} or more authors (before: {first})"
        else:
            title = f"Half of all papers have {med} or more authors"
    st.headline(fig, title, "Percentiles over trailing 12 months (bands: middle half and 10th\u201390th "
                            "percentiles), with the modelled mean and its 95% band")
    st.footer(fig, ctx.source() + " · papers naming a collaboration excluded")
    return fig


# --------------------------------------------------------------------------- #
# 09 shares by coarse group
# --------------------------------------------------------------------------- #

def fig_shares(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    sh = _canonical_shares(res).rolling(4, min_periods=1).mean()
    ys = np.cumsum(sh.to_numpy(), axis=1)
    lower = np.zeros(len(sh))
    for i, g in enumerate(COARSE):
        ax.fill_between(sh.index, lower, ys[:, i], color=COARSE_COLORS[i], lw=0)
        ax.plot(sh.index, ys[:, i], color=st.SURFACE, lw=1.2)
        mid = (lower[-1] + ys[-1, i]) / 2
        if ys[-1, i] - lower[-1] > 0.035:
            st.direct_label(ax, sh.index[-1], mid, NAME[g], color=st.INK, dx=6)
        lower = ys[:, i]
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Share of papers")
    _date_axis(ax, sh.index)
    ax.grid(False)
    ax.margins(x=0)
    solo = sh["Solo"] * 100
    s0, s1 = float(solo.iloc[0]), float(solo.iloc[-1])
    low_d = solo.idxmin()
    low = float(solo.min())
    for d_, v_ in ((solo.index[0], s0), (low_d, low), (solo.index[-1], s1)):
        ax.plot([d_], [v_ / 100], "o", ms=5, color=st.INK, mec=st.SURFACE, mew=1, zorder=5)
        ax.annotate(f"{v_:.0f}%", (st._num(d_), v_ / 100), xytext=(0, 6), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5, color=st.INK, zorder=6)
    if s1 - low >= 3 and low_d < solo.index[-1] - pd.Timedelta(days=200):
        title = (f"Single-author papers fell from {s0:.0f}% ({solo.index[0].year}) to {low:.0f}% "
                 f"({low_d.year}), then rose to {s1:.0f}%")
    else:
        title = f"Single-author papers fell from {s0:.0f}% ({solo.index[0].year}) to {s1:.0f}% ({solo.index[-1].year})"
    st.headline(fig, title, f"{ctx.category}: share of papers by number of authors, 4-quarter moving average; "
                            f"{COLLAB_NOTE}")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 10 growth by team size
# --------------------------------------------------------------------------- #

def _year_ticks(ax) -> None:
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=10))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))


def _stacked_signed(ax, df: pd.DataFrame, colors, hatch_last: bool = False) -> None:
    pos = np.zeros(len(df))
    neg = np.zeros(len(df))
    for c, col in zip(df.columns, colors):
        v = df[c].to_numpy()
        base = np.where(v >= 0, pos, neg)
        bars = ax.bar(df.index, v, bottom=base, color=col, width=0.78, lw=0.6, edgecolor=st.SURFACE)
        if hatch_last and len(bars):
            bars[-1].set_hatch("////")
            bars[-1].set_edgecolor(st.SURFACE)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)


def fig_growth_by_size(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    yc = res.yearly_groups.copy()
    if COLLAB in yc:
        yc["11+"] = yc["11+"] + yc.pop(COLLAB)
    yc = yc[COARSE].astype(float)
    full = _full_years(res)
    part, frac = _partial_year(res)
    keep = [y for y in yc.index if y in full or y == part]
    yc = yc.loc[keep]
    if part in yc.index:
        yc.loc[part] = yc.loc[part] / frac          # scaled to a full year
    ch = yc.diff().dropna()
    if ch.empty:
        ax.text(0.5, 0.5, "Needs at least two complete years", ha="center", transform=ax.transAxes, color=st.INK_2)
        st.headline(fig, "Growth by team size")
        st.footer(fig, ctx.source())
        return fig
    _stacked_signed(ax, ch, COARSE_COLORS, hatch_last=part in ch.index)
    ax.plot(ch.index, ch.sum(axis=1), color=st.INK, lw=1.6, marker="o", ms=3.5)
    ax.axhline(0, color=st.AXIS, lw=0.8)
    _year_ticks(ax)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: st.minus(f"{v:,.0f}")))
    ax.set_ylabel("Change in papers vs previous year")
    if part in ch.index:
        ax.annotate(f"{part}: to {res.papers['day'].max():%d %b},\nscaled to a full year (hatched)", (part - 0.5, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(-4, -2), textcoords="offset points", ha="right",
                    va="top", fontsize=8, color=st.INK_2)
    recent5 = ch.iloc[-5:]
    ax.axvspan(recent5.index[0] - 0.5, recent5.index[-1] + 0.5, color=st.CONTEXT_LIGHT, alpha=0.25, lw=0, zorder=0)
    handles = [Patch(color=c, label=NAME[g]) for c, g in zip(COARSE_COLORS, COARSE)]
    handles.append(Line2D([], [], color=st.INK, marker="o", ms=3.5, label="Total"))
    ax.legend(handles=handles, ncol=6, loc="upper left", bbox_to_anchor=(0, 1.08), handlelength=1.2,
              columnspacing=1.2, title="Authors per paper", title_fontsize=9, alignment="left")
    recent = ch.iloc[-5:].sum()
    top = recent.idxmax()
    share = recent[top] / recent[recent > 0].sum() if (recent > 0).any() else np.nan
    title = (f"Papers with {NAME[top]} authors brought {100 * share:.0f}% of the growth since {recent5.index[0] - 1}"
             if top != "Solo" else f"Single-author papers brought {100 * share:.0f}% of the growth since {recent5.index[0] - 1}"
             ) if np.isfinite(share) else "Growth by team size"
    st.headline(fig, title, f"Year-on-year change in {ctx.category} papers, split by number of authors; shaded: the "
                            f"last 5 years, over which the share is summed; {COLLAB_NOTE}")
    st.footer(fig, ctx.source())
    return fig


def _partial_year(res: AuthorshipResult) -> tuple[int | None, float]:
    """The last calendar year when it is incomplete but at least eleven months
    long, with the fraction of the year it covers."""
    d = res.papers["day"].max()
    if (d.month, d.day) >= (12, 28) or d.month < 12:
        return None, 1.0
    return d.year, d.dayofyear / (366 if d.is_leap_year else 365)


def _full_years(res: AuthorshipResult) -> set[int]:
    d = res.papers["day"]
    first = d.min().year + (0 if (d.min().month, d.min().day) <= (1, 3) else 1)
    last = d.max().year - (0 if (d.max().month, d.max().day) >= (12, 28) else 1)
    return set(range(first, last + 1))


# --------------------------------------------------------------------------- #
# 11 people x productivity x team size
# --------------------------------------------------------------------------- #

def fig_breakdown(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    m = res.monthly
    parts = pd.DataFrame({
        "More people": _annual(m["dlog_people"]),
        "More papers per person": _annual(m["dlog_papers_per_person"]),
        "Smaller teams": _annual(m["dlog_team_size_contribution"]),
    }).dropna() * 100
    total = _annual(m["dlog_papers"]).reindex(parts.index) * 100
    colors = [st.ACCENT, "#8a6fc2", st.THIRD]
    if parts.empty:
        ax.text(0.5, 0.5, "Needs at least two years", ha="center", transform=ax.transAxes, color=st.INK_2)
    else:
        part, _ = _partial_year(res)
        _stacked_signed(ax, parts, colors, hatch_last=part in parts.index)
        if part in parts.index:
            ax.annotate(f"{part}: to {res.papers['day'].max():%d %b}", (part, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=8, color=st.INK_2)
        ax.plot(parts.index, total, color=st.INK, lw=1.6, marker="o", ms=3.5)
        ax.axhline(0, color=st.AXIS, lw=0.8)
        _year_ticks(ax)
        ax.yaxis.set_major_formatter(SIGNED_PCT)
        handles = [Patch(color=c, label=l) for c, l in zip(colors, parts.columns)]
        handles.append(Line2D([], [], color=st.INK, marker="o", ms=3.5, label="Papers (total)"))
        ax.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.08), handlelength=1.2)
    ax.set_ylabel("Contribution to annual growth\n(log points \u2248 %)")
    title = "Where paper growth comes from"
    if len(parts) >= 3:
        recent = parts.iloc[-10:].sum()
        lead = recent.abs().idxmax()
        title = {"More people": "Paper growth comes mainly from more people writing",
                 "More papers per person": "Paper growth comes mainly from each person writing more",
                 "Smaller teams": "Smaller teams drive paper growth"}[lead]
        last = parts.iloc[-1]
        top_last = last.idxmax()
        if top_last != lead and last[top_last] > 0:
            title += f"; in {parts.index[-1]}, {top_last.lower()} added most"
    st.headline(fig, title, "Exact split of year-on-year growth in papers (12 months to December): people \u00d7 papers "
                            "per person \u00f7 authors per paper; \"smaller teams\" is positive when papers have fewer "
                            "authors")
    st.footer(fig, ctx.source() + " · authors matched by initial + surname")
    return fig


# --------------------------------------------------------------------------- #
# 12 community and cohorts
# --------------------------------------------------------------------------- #

def fig_community(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    mosaic = [["active", "new"], ["ppa", "cohort"]]
    fig, axd = st.figure(shape, mosaic=mosaic)
    m = res.monthly
    a = axd["active"]
    a.plot(m.index, m["active_authors_12m"], color=st.ACCENT, lw=2)
    if res.monthly_strict is not None:
        a.plot(m.index, res.monthly_strict["active_authors_12m"], color=st.OBSERVED, lw=1.0, ls=(0, (3, 2)))
    a.set_yscale("log")
    a.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
    a.yaxis.set_minor_locator(mticker.NullLocator())
    a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    act0 = m["active_authors_12m"].dropna()
    if len(act0):
        for d_, v_ in ((act0.index[0], act0.iloc[0]), (act0.index[-1], act0.iloc[-1])):
            a.plot([d_], [v_], "o", ms=4.5, color=st.INK, mec=st.SURFACE, mew=1, zorder=5)
            a.annotate(f"{v_:,.0f}", (st._num(d_), v_), xytext=(4, 6) if d_ == act0.index[0] else (-4, 6),
                       textcoords="offset points", ha="left" if d_ == act0.index[0] else "right", va="bottom",
                       fontsize=8.5, color=st.INK)
    a.set_title("Active authors, log scale (dashed: full first names)", fontsize=10.5, pad=6)
    _date_axis(a, m.index, compact=True)
    n = axd["new"]
    share = m["newcomer_share_12m"]
    n.plot(m.index, share, color=st.ACCENT, lw=2)
    n.yaxis.set_major_formatter(PCT)
    n.set_title("Newcomers (% of active authors)", fontsize=10.5, pad=6)
    _date_axis(n, m.index, compact=True)
    p = axd["ppa"]
    p.plot(m.index, m["papers_per_author_12m"], color=st.ACCENT, lw=2)
    p.set_title("Papers per active author per year", fontsize=10.5, pad=6)
    ppa = m["papers_per_author_12m"].dropna()
    if len(ppa):
        p.annotate(f"{ppa.iloc[-1]:.2f}", (st._num(ppa.index[-1]), ppa.iloc[-1]), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=8.5, color=st.INK)
    _date_axis(p, m.index, compact=True)
    c = axd["cohort"]
    coh = res.cohorts
    if coh is not None and len(coh):
        ages = [1, 3, 5, 10]
        cols = [f"active_after_{x}y" for x in ages]
        picks = coh.index[::max(1, len(coh) // 6)]
        shades = np.linspace(0, len(st.BLUES) - 1, len(picks)).round().astype(int)
        for cy, k in zip(picks, shades):
            vals = coh.loc[cy, cols].to_numpy(dtype=float)
            ok = np.isfinite(vals)
            if ok.sum() >= 2:
                c.plot(np.array(ages)[ok], vals[ok], color=st.BLUES[k], lw=1.6, marker="o", ms=3)
                c.annotate(str(cy), (np.array(ages)[ok][-1], vals[ok][-1]), xytext=(5, 0),
                           textcoords="offset points", fontsize=8, color=st.INK_2, va="center")
        c.set_xticks(ages)
        c.set_xlabel("Years since first paper")
        c.yaxis.set_major_formatter(PCT)
        c.set_xlim(0.5, 11.5)
        c.set_title("Cohort retention (by year of first paper)", fontsize=10.5, pad=6)
    else:
        c.set_axis_off()
    act = m["active_authors_12m"].dropna()
    title = (f"{act.iloc[-1]:,.0f} people published in {ctx.category} in the last year"
             + (f", {act.iloc[-1] / act.iloc[0]:.0f}\u00d7 the {act.index[0].year} count" if act.iloc[0] > 0 else ""))
    st.headline(fig, title, "Authors matched by initial + surname (dashed: by full first name, stricter); "
                            "newcomers shown after a 3-year warm-up; papers per author counts every author of a paper")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 13 concentration, network, weekends
# --------------------------------------------------------------------------- #

def fig_structure(res: AuthorshipResult, ctx: Context, shape: str = "wide"):
    mosaic = [["top", "gini", "co"], ["group", "pairs", "weekend"]] if shape == "wide" else \
        [["top", "gini"], ["co", "group"], ["pairs", "weekend"]]
    fig, axd = st.figure(shape, mosaic=mosaic)
    q = res.quarterly
    specs = [("top", "top1pct_share", "Papers with a top-1% author", PCT),
             ("gini", "gini", "Inequality of output (Gini)", None),
             ("co", "coauthors_per_author", "Distinct co-authors per author", None),
             ("group", "largest_group_share", "Share of authors in the largest connected group", PCT)]
    for key, col, label, fmt in specs:
        ax = axd[key]
        if col in q and q[col].notna().any():
            ax.plot(q.index, q[col], color=st.ACCENT, lw=1.8)
            if fmt:
                ax.yaxis.set_major_formatter(fmt)
            _date_axis(ax, q.index, compact=True)
        ax.set_title(label, fontsize=10, pad=6)
    pr = res.pairs
    ax = axd["pairs"]
    if len(pr):
        ax.plot(pr.index, pr["new_pair_share_12m"], color=st.ACCENT, lw=1.8)
        if pr["burn_in"].any():
            ax.axvspan(pr.index[0], pr.index[pr["burn_in"].to_numpy()].max(), color=st.CONTEXT_LIGHT, alpha=0.4, lw=0)
        ax.yaxis.set_major_formatter(PCT)
        _date_axis(ax, pr.index, compact=True)
    ax.set_title("Papers with a new author pairing", fontsize=10, pad=6)
    ax = axd["weekend"]
    we = res.weekend
    if we is not None and len(we.dropna(how="all")):
        cols = [c for c in ("Solo", "2-5", "6+") if c in we]
        labels = []
        for c, col in zip(cols, (COARSE_COLORS[1], COARSE_COLORS[2], COARSE_COLORS[4])):   # ordered: light = small
            s = we[c].rolling(3, min_periods=1, center=True).mean().dropna()
            ax.plot(s.index, s, color=col, lw=1.6)
            if len(s):
                labels.append((s.index[-1], s.iloc[-1], NAME.get(c, c), st.INK))
        st.end_labels(ax, labels)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=4))
        ax.yaxis.set_major_formatter(PCT)
        ax.set_title("Weekend share of submissions, by authors\n(1, 2\u20135, 6+: coarser groups)", fontsize=10, pad=6)
    else:
        ax.set_axis_off()
    top = q["top1pct_share"].dropna() if "top1pct_share" in q else pd.Series(dtype=float)
    title = (f"The most prolific 1% of authors appear on {100 * top.iloc[-1]:.0f}% of papers" if len(top)
             else "Concentration and collaboration")
    st.headline(fig, title, "Trailing 12-month windows; network measures exclude papers with more than 50 authors; "
                            "shaded: warm-up of the 5-year pairing memory")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #

def make_all(out: Path, ctx: Context, res: AuthorshipResult, shapes=None) -> list[Path]:
    figs = out / "figures"
    written = []
    for shape in shapes or st.shapes():
        sfx = "" if shape in ("wide", "paper") else f"_{shape}"
        for stem, fn in (("07_team_size_heatmap", fig_heatmap), ("08_team_size_percentiles", fig_fan),
                         ("09_team_size_shares", fig_shares), ("10_growth_by_team_size", fig_growth_by_size),
                         ("11_growth_breakdown", fig_breakdown), ("12_community", fig_community),
                         ("13_concentration_network", fig_structure)):
            written += st.save(fn(res, ctx, shape), figs / f"{stem}{sfx}")
    return written
