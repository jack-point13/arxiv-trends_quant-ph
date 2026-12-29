"""Stage-2 figures: headline trends, weekly rhythm, seasonal decomposition,
calendar effects, adjusted history with growth, and model diagnostics.

Every function takes ``shape`` ("wide", "square", or the paper
canvas in paper mode) and adapts its axes to the range. In report mode titles
state the finding, computed from the data; in paper mode they become captions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import textwrap

import numpy as np
from matplotlib.patches import Rectangle
import pandas as pd

from . import style as st

SIGNED = mticker.FuncFormatter(lambda v, _: st.minus(f"{v:+.0f}%") if v else "0")


def default_events() -> tuple:
    from ..models.eventspec import DEFAULT_EVENTS
    return tuple((e.short, e.date, e.shape) for e in DEFAULT_EVENTS if e.date)


@dataclass
class Context:
    category: str
    listing: str
    day: str
    start: str
    end: str
    retrieved: str
    source_override: str | None = None     # e.g. for simulated data
    events: tuple = ()                     # (label, date[, shape]); empty = built-in defaults

    def source(self) -> str:
        if self.source_override:
            return self.source_override
        day = {"et": "US Eastern dates", "utc": "UTC dates", "arxiv-cycle": "arXiv submission cycles"}[self.day]
        return (f"Source: arXiv API \u00b7 {self.category}, {self.listing} listings \u00b7 {day} \u00b7 "
                f"retrieved {self.retrieved} \u00b7 arxiv-trends")

    def markers(self) -> tuple:
        return self.events or default_events()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _date_axis(ax, index: pd.DatetimeIndex, compact: bool = False) -> None:
    """One rule everywhere: ticks every year up to 3 years, every 2 up to 10,
    every 5 beyond; compact panels use half the density."""
    years = (index[-1] - index[0]).days / 365.25
    if years > 3:
        step = 1 if years <= 3 else 2 if years <= 10 else 5
        if compact:
            step *= 2
        major, minor, fmt = mdates.YearLocator(step), mdates.YearLocator(1), "%Y"
    elif years > 0.6:
        major = mdates.MonthLocator((1, 7) if compact else (1, 4, 7, 10))
        minor, fmt = mdates.MonthLocator(), "%b %Y"
    else:
        major, minor, fmt = mdates.MonthLocator(), mdates.WeekdayLocator(0), "%b %Y"
    ax.xaxis.set_major_locator(major)
    ax.xaxis.set_minor_locator(minor)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    pad = pd.Timedelta(days=max(3, int((index[-1] - index[0]).days * 0.01)))
    ax.set_xlim(index[0] - pad, index[-1] + pad)


def _plain_log_axis(ax, label: str | None = None) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    if label:
        ax.set_ylabel(f"{label} (log scale)")


def _doubling_years(series: pd.Series) -> float:
    s = series.dropna()
    s = s[s > 0]
    if len(s) < 2:
        return float("nan")
    span = (s.index[-1] - s.index[0]).days / 365.25
    g = np.log(s.iloc[-1] / s.iloc[0]) / max(span, 1e-9)
    return float(np.log(2) / g) if g > 0 else float("nan")


def _events(axes, index, label_ax=None, events=None) -> None:
    st.event_strip(axes, index, events or default_events(), label_ax=label_ax)


def _low_information(ax, comp: pd.DataFrame, threshold: float = 5.0) -> None:
    low = comp["trend"] < threshold
    if not low.any() or low.all():
        return
    end = comp.index[low.to_numpy()].max()
    ax.axvspan(comp.index[0], end, color=st.CONTEXT_LIGHT, alpha=0.35, lw=0, zorder=0)
    ax.annotate(f"fewer than {threshold:g}\npapers a day", (mdates.date2num(comp.index[0]), 0.97), xycoords=("data", "axes fraction"),
                xytext=(4, 0), textcoords="offset points", va="top", fontsize=8.5, color=st.INK_2, style="italic")


def _end_label(ax, series: pd.Series, text: str, color: str, dy: float = 0) -> None:
    s = series.dropna()
    if len(s):
        st.direct_label(ax, s.index[-1], s.iloc[-1], text, color=color, dy=dy)


def _ends(items) -> list:
    """(series, text, colour) -> end-label tuples, skipping empty series."""
    out = []
    for series, text, color in items:
        s = series.dropna()
        if len(s):
            out.append((s.index[-1], s.iloc[-1], text, color))
    return out


def _fold(n: float) -> str:
    return f"{n:.1f}" if n < 3 else f"{n:.0f}"


# --------------------------------------------------------------------------- #
# Figure 1: headline trends
# --------------------------------------------------------------------------- #

def fig_headline(comp: pd.DataFrame, ctx: Context, shape: str = "wide"):
    fig, (top, bot) = st.figure(shape, 2, 1, height_ratios=[2.3, 1], sharex=True)
    idx = comp.index
    raw30 = comp["papers"].rolling(30, min_periods=30).mean()
    trend = comp["trend"]
    log = trend.max() / max(trend.min(), 1e-9) > 8
    top.plot(idx, raw30, color=st.OBSERVED, lw=0.9, zorder=2)
    if "trend_lo" in comp:
        top.fill_between(idx, comp["trend_lo"], comp["trend_hi"], color=st.ACCENT, alpha=st.BAND_ALPHA, lw=0, zorder=2)
    top.plot(idx, trend, color=st.ACCENT, lw=2.2, zorder=3)
    if log:
        _plain_log_axis(top, "Papers per day")
    else:
        top.set_ylabel("Papers per day")
    _low_information(top, comp)
    n = min(len(trend), 365)
    first = trend.iloc[:n].mean()
    last = trend.iloc[-n:].mean()
    # The two values the title compares, drawn where they are measured.
    for xs, v, side in ((idx[: n], first, "first"), (idx[-n:], last, "last")):
        mid = xs[len(xs) // 2]
        top.plot([mid], [v], "o", ms=6, color=st.INK, mec=st.SURFACE, mew=1.2, zorder=5)
        top.annotate(f"{v:.1f}/day\n({'first' if side == 'first' else 'last'} 12 months)" if v < 10
                     else f"{v:.0f}/day\n(last 12 months)", (st._num(mid), v),
                     xytext=(8, -4) if side == "first" else (-40, -46), textcoords="offset points",
                     ha="left" if side == "first" else "right", va="top",
                     arrowprops=None if side == "first" else dict(arrowstyle="-", color=st.INK_2, lw=0.6,
                                                                  shrinkA=0, shrinkB=4),
                     fontsize=8.5, color=st.INK, zorder=6)
    st.end_labels(top, _ends([(trend, "Trend", st.ACCENT), (raw30, "30-day average", st.INK_2)]))

    adj365 = comp["adjusted"].rolling(365, min_periods=360).sum()
    yoy = (adj365 / adj365.shift(365) - 1) * 100
    monthly = yoy.resample("MS").first().dropna()
    if len(monthly) <= 120:
        colors = [st.ACCENT if v >= 0 else st.SECOND for v in monthly]
        bot.bar(monthly.index, monthly.to_numpy(), width=24, color=colors, lw=0, zorder=2)
    else:
        v = monthly.to_numpy()
        bot.fill_between(monthly.index, v, 0, where=v >= 0, step="mid", color=st.ACCENT, lw=0, zorder=2)
        bot.fill_between(monthly.index, v, 0, where=v < 0, step="mid", color=st.SECOND, lw=0, zorder=2)
    bot.axhline(0, color=st.AXIS, lw=0.8)
    if len(monthly):
        bot.set_ylim(min(-5.0, float(monthly.min()) * 1.15), max(10.0, float(monthly.max()) * 1.12))
        lastv = float(monthly.iloc[-1])
        bot.annotate(f"{lastv:+.0f}%", (st._num(monthly.index[-1]), lastv), xytext=(6, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=9.5, color=st.INK)
        if (monthly < 0).any():
            neg = monthly[monthly < 0]
            bot.annotate("decline", (st._num(neg.idxmin()), float(neg.min())), xytext=(0, -3),
                         textcoords="offset points", ha="center", va="top", fontsize=8, color=st.SECOND)
    bot.set_ylabel("Last 12 months vs\nthe 12 before (%)")
    bot.yaxis.set_major_formatter(SIGNED)
    _date_axis(bot, idx)
    _events([top, bot], idx, events=ctx.markers())
    for ax in (top, bot):
        ax.margins(x=0)

    ratio = last / max(first, 1e-9)
    y0 = idx[0].year
    if ratio >= 1.8:
        title = f"{ctx.category} submissions grew {_fold(ratio)}-fold since {y0}"
    elif ratio >= 1.02:
        title = f"{ctx.category} submissions rose {100 * (ratio - 1):.0f}% since {y0}"
    elif ratio <= 0.98:
        title = f"{ctx.category} submissions fell {100 * (1 - ratio):.0f}% since {y0}"
    else:
        title = f"{ctx.category} submissions held steady since {y0}"
    st.headline(fig, title, f"Papers per day, {ctx.start} to {ctx.end}: seasonally neutral trend with 95% band, "
                            "first and last 12 months marked; lower panel: seasonally adjusted papers in the last "
                            "12 months against the 12 before (first value after two full years)")
    st.footer(fig, ctx.source())
    return fig


def fig_headline_raw(daily: pd.DataFrame, ctx: Context, shape: str = "wide"):
    """Fallback when the seasonal model could not run (short ranges)."""
    fig, ax = st.figure(shape)
    idx = daily.index
    ax.bar(idx, daily["papers"], width=0.8, color=st.CONTEXT_LIGHT, lw=0, zorder=1)
    w = 7 if len(daily) >= 7 else 1
    m = daily["papers"].rolling(w, min_periods=w).mean()
    ax.plot(idx, m, color=st.ACCENT, lw=2.0, zorder=3)
    _end_label(ax, m, f"{w}-day average", st.ACCENT)
    ax.set_ylabel("Papers per day")
    _date_axis(ax, idx)
    st.headline(fig, f"{st.fmt_int(daily['papers'].sum())} {ctx.category} papers in {len(daily)} days",
                f"Papers per day, {ctx.start} to {ctx.end} (range too short for the seasonal model)")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# Figure 2: weekly rhythm
# --------------------------------------------------------------------------- #

def fig_weekdays(ws: pd.DataFrame, profile: pd.DataFrame, ctx: Context, shape: str = "wide"):
    has_ratio = ws is not None and "weekend_to_weekday" in ws and ws["weekend_to_weekday"].notna().any()
    if shape == "wide" or st.MODE == "paper":
        mosaic, wr, hr = [["ratio", "bell"]], [1.6, 1], None
    else:
        mosaic, wr, hr = [["ratio"], ["bell"]], None, [1, 1.1]
    fig, axd = st.figure(shape, mosaic=mosaic, width_ratios=wr, height_ratios=hr)
    ax, bx = axd["ratio"], axd["bell"]
    title = "Submissions by weekday"
    if has_ratio:
        r = ws["weekend_to_weekday"].dropna()
        smooth = r.rolling(26, min_periods=8, center=True).median()
        ax.plot(r.index, r * 100, color=st.OBSERVED, lw=0.7)
        ax.plot(smooth.index, smooth * 100, color=st.ACCENT, lw=2.0)
        ax.set_ylabel("Weekend day as % of a weekday")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        _date_axis(ax, ws.index)
        latest = float(r.iloc[-52:].median())
        title = f"A weekend day brings {100 * latest:.0f}% of a weekday's submissions"
        ax.set_title("Weekend versus weekday: weekly values and 26-week median (holiday weeks excluded)", fontsize=10.5)
    else:
        ax.set_axis_off()
    # Dumbbell: weekday factors, first five years versus last five.
    years = profile.index
    early = profile[years <= years.min() + 4].mean()
    late = profile[years >= years.max() - 4].mean()
    y = np.arange(len(early))[::-1]
    bx.hlines(y, np.minimum(early, late), np.maximum(early, late), color=st.CONTEXT, lw=2.2, zorder=1)
    bx.scatter(early, y, s=90, facecolor="none", edgecolor=st.OBSERVED, linewidth=1.6, zorder=3, label=f"{years.min()}\u2013{min(years.min() + 4, years.max())}")
    bx.scatter(late, y, s=48, color=st.ACCENT, zorder=4, label=f"{max(years.max() - 4, years.min())}\u2013{years.max()}")
    bx.axvline(1, color=st.AXIS, lw=0.8, ls=(0, (2, 2)))
    bx.set_yticks(y, list(early.index))
    bx.grid(axis="y", visible=False)
    bx.grid(axis="x", color=st.GRID)
    bx.set_xlabel("Factor (1 = average day)")
    bx.legend(loc="lower right", fontsize=9, handletextpad=0.2)
    bx.set_title("Weekday factors (model), early versus recent", fontsize=10.5)
    st.headline(fig, title, f"{ctx.category}, {ctx.start} to {ctx.end}")
    st.footer(fig, ctx.source())
    return fig


def _blues_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


# --------------------------------------------------------------------------- #
# Figure 3: seasonal decomposition
# --------------------------------------------------------------------------- #

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fig_decomposition(comp: pd.DataFrame, annual: pd.DataFrame, wprof: pd.DataFrame, ctx: Context,
                      shape: str = "wide"):
    fig, axd = st.figure(shape, mosaic=[["level"], ["annual"]], height_ratios=[1.4, 1])
    ax = axd["level"]
    idx = comp.index
    ax.plot(idx, comp["papers_mean_30d"], color=st.CONTEXT_LIGHT, lw=0.8)
    ax.plot(idx, comp["adjusted_mean_30d"], color=st.OBSERVED, lw=1.1)
    ax.plot(idx, comp["trend"], color=st.ACCENT, lw=2.0)
    if comp["trend"].max() / max(comp["trend"].min(), 1e-9) > 8:
        _plain_log_axis(ax, "Papers per day, 30-day mean")
    else:
        ax.set_ylabel("Papers per day, 30-day mean")
    st.end_labels(ax, _ends([(comp["trend"], "Trend", st.ACCENT),
                             (comp["adjusted_mean_30d"], "Seasonally adjusted", st.INK_2),
                             (comp["papers_mean_30d"], "Raw", st.OBSERVED)]))
    _date_axis(ax, idx)
    ax.set_title("Raw, seasonally adjusted and trend", fontsize=10.5)

    an = axd["annual"]
    title = "Seasonal decomposition"
    if annual is not None and len(annual):
        cols = list(annual.columns)
        colors = st.ordinal(len(cols))
        for c, col in zip(cols, colors):
            an.plot(annual.index, (annual[c] - 1) * 100, color=col, lw=1.8 if c == cols[-1] else 1.1)
        ends = [(annual.index[-1], (annual[c].iloc[-1] - 1) * 100, str(c).replace("-", "\u2013"),
                 col if c != cols[-1] else st.INK)
                for c, col in zip(cols, colors)]
        st.end_labels(an, ends, dx=4, min_gap_pt=10.5)
        an.axhline(0, color=st.AXIS, lw=0.8)
        starts = pd.date_range("2001-01-01", periods=12, freq="MS").dayofyear
        if shape == "square":
            an.set_xticks(starts[::2], MONTHS[::2])
        else:
            an.set_xticks(starts, MONTHS)
        an.set_xlim(1, 400 if shape != "square" else 430)
        an.yaxis.set_major_formatter(SIGNED)
        an.set_ylabel("Effect vs an\naverage day (%)")
        an.set_title("Annual cycle by period (darker = more recent; daily values)", fontsize=10.5)
        latest = annual[cols[-1]]
        month = pd.Series(latest.to_numpy(), index=pd.to_datetime("2001-01-01") + pd.to_timedelta(latest.index - 1, "D"))
        mm = month.groupby(month.index.month).mean()
        lo_m, hi_m = MONTHS[int(mm.idxmin()) - 1], MONTHS[int(mm.idxmax()) - 1]
        title = (f"In {str(cols[-1]).replace('-', chr(8211))}, {lo_m} runs {100 * (1 - mm.min()):.0f}% below an average month "
                 f"and {hi_m} {100 * (mm.max() - 1):.0f}% above")
    else:
        an.text(0.5, 0.5, "No annual cycle fitted\n(range under three years)", ha="center", va="center",
                color=st.INK_2, transform=an.transAxes)
        an.set_axis_off()
    st.headline(fig, title, f"{ctx.category}, {ctx.start} to {ctx.end}: negative-binomial decomposition")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# Figure 4: calendar effects
# --------------------------------------------------------------------------- #

def fig_calendar(effects: pd.DataFrame, ctx: Context, shape: str = "wide"):
    xmas = effects[effects["term"].str.startswith("xmas:")].reset_index(drop=True)
    other = effects[~effects["term"].str.startswith("xmas:")].reset_index(drop=True)
    fig, axd = st.figure(shape, mosaic=[["strip"], ["other"]], height_ratios=[1, 1.5])
    title = "Calendar effects"
    s = axd["strip"]
    if len(xmas):
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
        cmap = LinearSegmentedColormap.from_list("div", [st.DIVERGING[0], st.DIVERGING[1], st.DIVERGING[2]])
        pcts = 100 * (xmas["factor"].to_numpy() - 1)
        span = max(10.0, float(np.nanmax(np.abs(pcts))))
        norm = TwoSlopeNorm(0, -span, span)
        for i, (term, pct) in enumerate(zip(xmas["term"], pcts)):
            s.add_patch(Rectangle((i, 0), 0.94, 1, color=cmap(norm(pct)), lw=0))
            strong = abs(pct) / span > 0.45
            s.text(i + 0.47, 0.5, st.minus(f"{pct:+.0f}") if abs(pct) >= 0.5 else "0", ha="center",
                   va="center", fontsize=8.5 if shape == "wide" else 7.5, color="white" if strong else st.INK)
            day = term.split(":", 1)[1]
            s.text(i + 0.47, -0.12, day.split()[0], ha="center", va="top", fontsize=8, color=st.INK_2)
            if day.startswith(("20 Dec", "01 Jan")):
                s.text(i + 0.02, 1.08, day.split()[1], ha="left", va="bottom", fontsize=8.5, color=st.INK_2)
        s.set_xlim(-0.1, len(xmas))
        s.set_ylim(-0.45, 1.3)
        s.set_axis_off()
        s.set_title("Christmas and New Year: change on each day versus an ordinary day (%: blue above, orange below)",
                    fontsize=10.5)
        title = f"Christmas cuts daily submissions by up to {100 * (1 - xmas['factor'].min()):.0f}%"
    else:
        s.set_axis_off()
    ax = axd["other"]
    if len(other):
        x = np.arange(len(other))
        f = (other["factor"].to_numpy() - 1) * 100
        ax.vlines(x, (other["lo"].to_numpy() - 1) * 100, (other["hi"].to_numpy() - 1) * 100, color=st.ACCENT, lw=1.6,
                  alpha=0.55)
        ax.scatter(x, f, s=34, color=st.ACCENT, edgecolor=st.SURFACE, linewidth=1.2, zorder=3)
        ax.axhline(0, color=st.AXIS, lw=0.8)
        labels = [t.split(":", 1)[1].replace("2nd week before", "2 weeks before") for t in other["term"]]
        labels = [textwrap.fill(l, 12) for l in labels]
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.yaxis.set_major_formatter(SIGNED)
        ax.set_ylabel("Change vs an\nordinary day (%)")
        kinds = ["Deadlines" if t.startswith("deadline:") else "Easter" for t in other["term"]]
        for k in ("Easter", "Deadlines"):
            pos = [i for i, kk in enumerate(kinds) if kk == k]
            if pos:
                ax.annotate(k if k == "Easter" else "Conference deadlines (dates in the events file)",
                            ((min(pos) + max(pos)) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=9, color=st.INK_2)
        cuts = [i for i in range(1, len(kinds)) if kinds[i] != kinds[i - 1]]
        for c_ in cuts:
            ax.axvline(c_ - 0.5, color=st.GRID, lw=1.2)
        ax.set_xlim(-0.6, len(other) - 0.4)
        ax.set_title("Easter and conference deadlines, with 95% intervals", fontsize=10.5, pad=18)
    else:
        ax.set_axis_off()
    st.headline(fig, title, f"{ctx.category}, {ctx.start} to {ctx.end}: negative-binomial model of daily counts; "
                            "each effect relative to an ordinary day of the same weekday and season")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# Figure 5: adjusted history and growth
# --------------------------------------------------------------------------- #

def fig_growth(comp: pd.DataFrame, ctx: Context, shape: str = "wide"):
    fig, (top, bot) = st.figure(shape, 2, 1, height_ratios=[1.5, 1], sharex=True)
    idx = comp.index
    top.plot(idx, comp["adjusted_mean_30d"], color=st.OBSERVED, lw=0.9)
    if "trend_lo" in comp:
        top.fill_between(idx, comp["trend_lo"], comp["trend_hi"], color=st.ACCENT, alpha=st.BAND_ALPHA, lw=0)
    top.plot(idx, comp["trend"], color=st.ACCENT, lw=2.2)
    if comp["trend"].max() / max(comp["trend"].min(), 1e-9) > 8:
        _plain_log_axis(top, "Papers per day")
    else:
        top.set_ylabel("Papers per day")
    st.end_labels(top, _ends([(comp["trend"], "Trend", st.ACCENT),
                              (comp["adjusted_mean_30d"], "Seasonally adjusted", st.INK_2)]))
    # Growth over the preceding twelve months of the trend: the same horizon
    # as figure 1's lower panel. The instantaneous slope of a smooth trend is
    # unstable at the end of the data, so it is not shown.
    tr = comp["trend"]
    g = (tr / tr.shift(365) - 1) * 100
    g = g.dropna()
    bot.plot(g.index, g, color=st.ACCENT, lw=2.0)
    bot.axhline(0, color=st.AXIS, lw=0.8)
    if len(g):
        lo_y, hi_y = float(g.min()), float(g.max())
        bot.set_ylim(min(-5.0, lo_y * 1.15), max(10.0, hi_y * 1.12))
    bot.set_ylabel("Trend growth over\n12 months (%)")
    bot.yaxis.set_major_formatter(SIGNED)
    _end_label(bot, g, f"{g.iloc[-1]:+.0f}%" if len(g) else "", st.INK)
    _date_axis(bot, idx)
    _events([top, bot], idx, events=ctx.markers())
    gl = float(g.iloc[-1]) if len(g) else float("nan")
    recent = g[g.index >= g.index[-1] - pd.Timedelta(days=10 * 365)] if len(g) else g
    low_v, low_d = (float(recent.min()), recent.idxmin()) if len(recent) else (np.nan, None)
    years = np.log(2) / np.log1p(gl / 100) if gl > 0.5 else None
    if gl > 0.5 and low_d is not None and gl - low_v > 5:
        title = f"Trend growth rose from {low_v:.0f}% a year in {low_d.year} to {gl:.0f}% in the last 12 months"
    elif gl > 0.5:
        title = f"The trend grew {gl:.0f}% in the last 12 months" + (
            f": doubling every {years:.0f} years at that pace" if years and years < 60 else "")
    else:
        title = f"The trend changed {gl:+.1f}% in the last 12 months"
    band = (f"; at that pace it doubles every {years:.1f} years" if years and years < 60 else "")
    adj = comp["adjusted"].rolling(365, min_periods=360).sum() if "adjusted" in comp else None
    if adj is not None and adj.notna().sum() > 400:
        tot = float((adj.iloc[-1] / adj.iloc[-366] - 1) * 100)
        band += (f". Figure 1 compares 12-month totals ({tot:+.0f}%), which trail the trend by about six months")
    st.headline(fig, title, f"Seasonally adjusted submissions and their trend; lower panel: the trend now against "
                            f"12 months earlier{band}. Figure 18 gives the growth rate with intervals")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# Figure 6: diagnostics (appendix)
# --------------------------------------------------------------------------- #

def fig_diagnostics(comp: pd.DataFrame, ctx: Context, shape: str = "wide"):
    from scipy import stats
    mosaic = [["time", "time", "acf"], ["qq", "doy", "disp"]] if shape != "square" else \
        [["time", "time"], ["acf", "qq"], ["doy", "disp"]]
    fig, axd = st.figure(shape, mosaic=mosaic)
    r = comp["quantile_residual"]
    ax = axd["time"]
    ax.scatter(r.index, r, s=1.2, color=st.CONTEXT, lw=0, rasterized=True)
    ax.plot(r.index, r.rolling(91, center=True, min_periods=30).mean() * 5, color=st.ACCENT, lw=1.6)
    ax.axhline(0, color=st.AXIS, lw=0.8)
    for v in (-4, 4):
        ax.axhline(v, color=st.COMPARE, lw=0.8, ls=(0, (2, 3)))
    ax.set_ylim(-6, 6)
    ax.set_ylabel("Residual (SD units)")
    ax.set_title("Residuals over time (blue: 91-day mean, magnified 5\u00d7; dashed: outlier threshold \u00b14)",
                 fontsize=10)
    _date_axis(ax, r.index)
    n = len(r)
    lags = np.arange(1, min(60, n // 4))
    rc = r - r.mean()
    acf = np.array([np.sum(rc[l:].to_numpy() * rc[:-l].to_numpy()) for l in lags]) / np.sum(rc.to_numpy() ** 2)
    a = axd["acf"]
    a.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color=st.CONTEXT_LIGHT, alpha=0.5, lw=0, zorder=0)
    a.bar(lags, acf, color=st.ACCENT, width=0.7, lw=0, zorder=2)
    a.axhline(0, color=st.AXIS, lw=0.8)
    a.set_title("Autocorrelation by lag in days\n(grey: 95% white-noise band)", fontsize=10)
    a.set_ylabel("Autocorrelation")
    q = axd["qq"]
    osm, osr = stats.probplot(r.to_numpy(), dist="norm", fit=False)
    q.scatter(osm, osr, s=3, color=st.ACCENT, lw=0, rasterized=True)
    lim = max(4, float(np.nanmax(np.abs(osr))))
    q.plot([-lim, lim], [-lim, lim], color=st.AXIS, lw=0.8)
    q.set_title("Quantiles versus normal", fontsize=10)
    q.set_xlabel("Normal quantile")
    q.set_ylabel("Residual")
    dd = axd["doy"]
    by = r.groupby(np.minimum(r.index.dayofyear, 365)).mean()
    dd.plot(by.index, by.rolling(7, center=True, min_periods=1).mean(), color=st.ACCENT, lw=1.4)
    dd.axhline(0, color=st.AXIS, lw=0.8)
    dd.set_xticks(pd.date_range("2001-01-01", periods=12, freq="MS").dayofyear[::3], MONTHS[::3])
    years_n = max(1, len(set(r.index.year)))
    se = 2 / np.sqrt(years_n * 7)
    dd.axhspan(-se, se, color=st.CONTEXT_LIGHT, alpha=0.5, lw=0, zorder=0)
    dd.set_title("Mean residual by date of year (grey: \u00b12 SE)", fontsize=10)
    dp = axd["disp"]
    dp.plot(comp.index, comp["alpha"], color=st.ACCENT, lw=1.6, drawstyle="steps-post")
    dp.set_ylim(0, max(0.05, float(comp["alpha"].max()) * 1.2))
    dp.set_title("Overdispersion over time (NB \u03b1)", fontsize=10)
    _date_axis(dp, comp.index, compact=True)
    sd, lag1 = float(r.std()), float(acf[0]) if len(acf) else 0.0
    ok = 0.9 <= sd <= 1.1 and abs(lag1) < 0.1
    band = 1.96 / np.sqrt(max(n, 1))
    out_lags = int(np.sum(np.abs(acf) > band)) if len(acf) else 0
    if ok:
        title = f"Model residuals are close to noise: SD {sd:.2f}, lag-1 autocorrelation {lag1:+.2f}"
    else:
        title = f"Model residuals keep some structure: SD {sd:.2f}, lag-1 autocorrelation {lag1:+.2f}"
    st.headline(fig, title,
                f"Randomised quantile residuals (ideal: SD 1, no autocorrelation); {out_lags} of {len(acf)} lags "
                "fall outside the white-noise band, so intervals elsewhere may be slightly too narrow")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def make_all(out: Path, ctx: Context, daily: pd.DataFrame, extras: dict, shapes=None) -> list[Path]:
    figs = out / "figures"
    written = []
    seasonal = extras.get("seasonal")
    ws = extras.get("weekday_structure")
    for shape in shapes or st.shapes():
        sfx = "" if shape in ("wide", "paper") else f"_{shape}"
        if seasonal is not None:
            comp = seasonal.components
            written += st.save(fig_headline(comp, ctx, shape), figs / f"01_headline{sfx}")
            written += st.save(fig_weekdays(ws if ws is not None else pd.DataFrame(), seasonal.weekday_profile, ctx, shape),
                               figs / f"02_weekdays{sfx}")
            written += st.save(fig_decomposition(comp, seasonal.annual_profile, seasonal.weekday_profile, ctx, shape),
                               figs / f"03_decomposition{sfx}")
            if len(seasonal.calendar_effects):
                written += st.save(fig_calendar(seasonal.calendar_effects, ctx, shape), figs / f"04_calendar{sfx}")
            written += st.save(fig_growth(comp, ctx, shape), figs / f"05_growth{sfx}")
            written += st.save(fig_diagnostics(comp, ctx, shape), figs / f"06_diagnostics{sfx}")
        else:
            written += st.save(fig_headline_raw(daily, ctx, shape), figs / f"01_headline{sfx}")
    return written
