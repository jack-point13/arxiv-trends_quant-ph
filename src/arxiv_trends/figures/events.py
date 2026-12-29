"""Stage-4 figures: what would have happened without each event (14), the
screen summary against placebo dates (15), data-chosen break dates (16) and
the specification curve (17)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..models.events import EventResult, VERDICTS
from . import style as st
from .descriptive import Context, _date_axis, _plain_log_axis

SIGNED = mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0")


def _screened(results):
    return [r for r in results if r.primary is not None and r.primary.curves is not None]


def _headline_from_verdicts(results) -> str:
    sc = [r for r in results if r.primary is not None]
    hits = [r.spec.short for r in sc if r.verdict == VERDICTS["unusual"]]
    if not sc:
        return "No event could be screened in this range"
    if not hits:
        return f"None of the {len(sc)} screened events stands out from ordinary variation"
    if len(hits) == len(sc):
        return "Every screened event stands out from ordinary variation"
    names = ", ".join(hits[:-1]) + (" and " if len(hits) > 1 else "") + hits[-1]
    return f"{names} stand{'s' if len(hits) == 1 else ''} out from ordinary variation; " \
           f"{len(sc) - len(hits)} other{'s' if len(sc) - len(hits) > 1 else ''} do{'es' if len(sc) - len(hits) == 1 else ''} not"


# --------------------------------------------------------------------------- #
# 14 counterfactuals
# --------------------------------------------------------------------------- #

def fig_counterfactuals(results: list[EventResult], ctx: Context, shape: str = "wide"):
    sc = _screened(results)
    n = max(1, len(sc))
    ncols = 2 if (shape == "square" or n > 2) else n
    nrows = int(np.ceil(n / ncols))
    fig, axes = st.figure(shape, nrows, ncols, squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_axis_off()
    for ax, r in zip(axes.flat, sc):
        c = r.primary.curves
        season = c["season"] if "season" in c else 1.0
        per_day = lambda col: c[col] / c["exposure"] / season
        fitted, cf = per_day("fitted"), per_day("counterfactual")
        ax.plot(c["mid"], per_day("observed"), color=st.CONTEXT, lw=0.9)
        fc = next((f for f in r.forecasts if f["pre_years"] == 5), r.forecasts[0] if r.forecasts else None)
        if fc is not None:
            pth = fc["path"]
            sp = np.interp(pd.to_datetime(pth["mid"]).astype("int64"), pd.to_datetime(c["mid"]).astype("int64"),
                           np.asarray(season, dtype=float) * np.ones(len(c)))
            ax.fill_between(pth["mid"], pth["lo"] / pth["exposure"] / sp, pth["hi"] / pth["exposure"] / sp,
                            color=st.COMPARE, alpha=0.12, lw=0)
        post = (c["mid"] >= r.date).to_numpy()
        ax.fill_between(c["mid"], cf, fitted, where=post, color=st.ACCENT, alpha=0.38, lw=0, interpolate=True)
        win = post & (c["mid"] < r.date + pd.DateOffset(months=int(r.spec.post_months))).to_numpy()
        if win.any() and r.primary is not None:
            xm = c["mid"][win].iloc[len(c["mid"][win]) // 2]
            ym = float(np.nanmax(np.r_[np.asarray(fitted)[win], np.asarray(cf)[win]]))
            ax.annotate(st.minus(f"{100 * r.primary.rel:+.1f}%"), (st._num(xm), ym), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=st.INK,
                        fontweight="semibold", bbox=dict(boxstyle="square,pad=0.1", fc=st.SURFACE, ec="none", alpha=0.8),
                        zorder=6)
        weeks_after = int(((c["mid"] >= r.date) & c["observed"].notna()).sum())
        if weeks_after < 26:
            ax.annotate(f"only {weeks_after} weeks of data after the event", (0.02, 0.96), xycoords="axes fraction",
                        ha="left", va="top", fontsize=8, color=st.INK_2, style="italic")
        ax.plot(c["mid"], cf, color=st.INK, lw=1.4, ls=(0, (4, 3)))
        ax.plot(c["mid"], fitted, color=st.ACCENT, lw=2.0)
        ax.axvline(r.date, color=st.EVENT, lw=0.9, ls=(0, (3, 3)))
        p = r.primary
        lo, hi = r.calibrated if r.calibrated else (p.lo, p.hi)
        rng_ = st.minus(f"{100 * p.rel:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        ax.set_title(f"{r.spec.short} ({r.date:%b %Y}, {st.SHAPE_NAME.get(p.shape, p.shape)})\n{rng_}",
                     fontsize=10, pad=6)
        ax.xaxis.set_major_locator(mdates.YearLocator(2 if (c["mid"].max() - c["mid"].min()).days > 5 * 365 else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_ylabel("Papers per day\n(seasonally adjusted)", fontsize=9)
    handles = [Line2D([], [], color=st.CONTEXT, lw=0.9, label="Observed (weekly)"),
               Line2D([], [], color=st.ACCENT, lw=2, label="Model with event"),
               Line2D([], [], color=st.INK, lw=1.4, ls=(0, (4, 3)), label="Same model without the event"),
               Line2D([], [], color=st.ACCENT, lw=6, alpha=0.35, label="Excess attributed to the event"),
               Line2D([], [], color=st.COMPARE, lw=6, alpha=0.25, label="Forecast from the 5 years before (90%)")]
    fig.legend(handles=handles, loc="lower center", ncol=5 if shape == "wide" else 2,
               bbox_to_anchor=(0.5, 0.42 / fig._arxiv_shape[1]), fontsize=9)
    w_in, h_in = fig._arxiv_shape
    bottom = (0.95 if shape == "wide" else 1.4) / h_in        # footer + legend
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    parts = st.minus(", ".join(f"{r.spec.short} {100 * r.primary.rel:+.1f}%" for r in sc))
    st.headline(fig, f"Each event's excess against the same model without it: {parts}",
                "Excess submissions over the post-event window, with calibrated 95% intervals; y-axes differ "
                "between panels. Figure 15 says whether any excess stands out")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 15 screen summary
# --------------------------------------------------------------------------- #

def fig_screen(results: list[EventResult], ctx: Context, shape: str = "wide"):
    fig, ax = st.figure(shape)
    rows = [r for r in results if r.primary is not None]
    other = [r for r in results if r.primary is None]
    rng = np.random.default_rng(0)
    labels = []
    flagged_by_forecast = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        if len(r.placebo):
            pe = r.placebo["excess_pct"].to_numpy()
            ax.scatter(pe, y + 0.34 + rng.uniform(-0.07, 0.07, len(pe)), s=6, color=st.CONTEXT, lw=0, zorder=1)
        p = r.primary
        lo, hi = r.calibrated if r.calibrated else (p.lo, p.hi)
        ax.hlines(y + 0.12, 100 * lo, 100 * hi, color=st.ACCENT, lw=2.2, zorder=3)
        ax.scatter([100 * p.rel], [y + 0.12], s=46, color=st.ACCENT, edgecolor=st.SURFACE, lw=1.2, zorder=4)
        fc = next((f for f in r.forecasts if f["pre_years"] == 5), None)
        if fc:
            ax.hlines(y - 0.14, fc["excess_lo_pct"], fc["excess_hi_pct"], color=st.COMPARE, lw=1.6, zorder=3)
            ax.scatter([fc["excess_pct"]], [y - 0.14], s=34, facecolor=st.SURFACE, edgecolor=st.COMPARE, lw=1.6, zorder=4)
            if r.verdict != VERDICTS["unusual"] and (fc["excess_lo_pct"] > 0 or fc["excess_hi_pct"] < 0):
                flagged_by_forecast.append(r.spec.short)
        verdict = "stands out" if r.verdict == VERDICTS["unusual"] else "not unusual"
        pp = f"p = {r.p_placebo:.3f}" if np.isfinite(r.p_placebo) else ""
        labels.append(f"{r.spec.short}\n{r.date:%b %Y} · {verdict} · {pp}")
    ax.axvline(0, color=st.AXIS, lw=0.8)
    ax.set_yticks(range(len(rows) - 1, -1, -1), labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(SIGNED)
    ax.set_xlabel("Excess submissions over the post-event window (%)")
    ax.grid(axis="x", color=st.GRID)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.5, len(rows) - 0.4)
    handles = [Line2D([], [], color=st.ACCENT, marker="o", lw=2.2, label="Before/after model (calibrated 95%)"),
               Line2D([], [], color=st.COMPARE, marker="o", mfc=st.SURFACE, lw=1.6, label="Forecast from 5 years before (90%)"),
               Line2D([], [], color=st.CONTEXT, marker="o", lw=0, ms=4, label="Placebo dates, same model (strip above)")]
    if shape == "wide":
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.1), ncol=3, fontsize=9)
    else:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=1, fontsize=9)
    sub = "Each event against the same statistic at dates with no event; p = share of placebo dates at least as extreme"
    if flagged_by_forecast:
        sub += (f". The simpler forecast excludes zero for {', '.join(flagged_by_forecast)}, but ordinary variation "
                "at placebo dates is as large")
    if other:
        sub += " · not screened: " + ", ".join(f"{r.spec.short} ({r.verdict})" for r in other)
    st.headline(fig, _headline_from_verdicts(results) + ", once placebo dates are taken into account", sub)
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 16 data-chosen breaks
# --------------------------------------------------------------------------- #

def fig_breaks(daily: pd.DataFrame, breaks: pd.DataFrame, results: list[EventResult], ctx: Context,
               shape: str = "wide"):
    search = [r for r in results if r.search_profile is not None and len(r.search_profile)]
    fig, axd = st.figure(shape, mosaic=[["series"], ["profile"]] if search else [["series"]],
                         height_ratios=[2, 1] if search else None)
    ax = axd["series"]
    m = daily["papers"].resample("MS").mean()
    ax.plot(m.index, m, color=st.ACCENT, lw=1.6)
    if m.max() / max(m[m > 0].min(), 1e-9) > 8:
        _plain_log_axis(ax)
    ax.set_ylabel("Papers per day (monthly mean)")
    bl = breaks.sort_values("date") if len(breaks) else breaks
    for k, (_, b) in enumerate(bl.iterrows(), start=1):
        a0, a1 = pd.Timestamp(b["interval_start"]), pd.Timestamp(b["interval_end"]) + pd.Timedelta(days=27)
        ax.axvspan(a0, a1, color=st.COMPARE, alpha=0.12, lw=0)
        ax.axvline(pd.Timestamp(b["date"]), color=st.COMPARE, lw=1.4)
        ax.annotate(str(k), (st._num(pd.Timestamp(b["date"])), 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=st.SURFACE,
                    fontweight="semibold", annotation_clip=False,
                    bbox=dict(boxstyle="circle,pad=0.2", fc=st.COMPARE, ec="none"))
    st.event_strip([ax], m.index, [(r.spec.short, r.date) for r in results if r.date is not None])
    _date_axis(ax, m.index)
    ax.set_title("Numbered: breaks chosen by the data (shaded: interval); dashed: listed events", fontsize=10, pad=18)
    if search:
        pr = axd["profile"]
        for r, col in zip(search, (st.ACCENT, st.COMPARE, st.THIRD)):
            p = r.search_profile
            pr.plot(p["date"], p["delta"], color=col, lw=1.8, marker="o", ms=3)
            pr.annotate(r.spec.short, (st._num(p["date"].iloc[-1]), float(p["delta"].iloc[-1])), xytext=(4, 0),
                        textcoords="offset points", fontsize=9, va="center")
        pr.axhline(2, color=st.AXIS, lw=0.8, ls=(0, (2, 3)))
        pr.set_ylabel("Fit penalty vs best date")
        pr.set_title("Estimated event dates: profile (dates below the dotted line form the interval)",
                     fontsize=10, pad=6)
        pr.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    if len(bl):
        def _desc(b):
            if b["type"] == "kink":
                return st.minus(f"growth {b['estimate']:+.0f} pts/yr")
            return st.minus(f"level {b['estimate']:+.0f}%")
        items = "; ".join(f"({k}) {pd.Timestamp(b['date']):%b %Y}: {_desc(b)}" for k, (_, b) in
                          enumerate(bl.iterrows(), start=1))
        dates = [pd.Timestamp(d) for d in bl["date"]]
        gpt = next((r.date for r in results if r.date is not None and "chatgpt" in r.spec.short.lower()), None)
        near = gpt is not None and any(abs((d - gpt).days) < 183 for d in dates)
        lst = ", ".join(f"{d:%b %Y}" for d in dates[:-1]) + (" and " if len(dates) > 1 else "") + f"{dates[-1]:%b %Y}"
        title = f"The data place breaks in {lst}" + ("" if near or gpt is None else ", none at ChatGPT")
        sub = items + ". "
    else:
        title, sub = "The data place no break in this range", ""
    st.headline(fig, title, sub + "Forward selection of growth changes and level steps on monthly totals, penalised "
                "for correlated data; a different method from figure 18, which fits one smooth change")
    st.footer(fig, ctx.source())
    return fig


# --------------------------------------------------------------------------- #
# 17 specification curve
# --------------------------------------------------------------------------- #

BASELINE = {"listing": "primary", "day": "et", "aggregation": "weekly", "outliers": "kept",
            "pre_years": 5.0, "trend": "quadratic", "shift_months": 0}


CHOICES = [("shift_months", "Date shift (months)"), ("aggregation", "Aggregation"), ("pre_years", "Years before"),
           ("trend", "Trend"), ("outliers", "Outliers"), ("listing", "Listing"), ("day", "Day definition")]


def _fmt_choice(k, v) -> str:
    if k == "shift_months":
        return st.minus(f"{int(v):+d}") if v else "0"
    if k == "pre_years":
        return f"{v:g}"
    return {"et": "US Eastern", "utc": "UTC", "primary": "primary only", "all": "with cross-lists"}.get(str(v), str(v))


def fig_spec_curve(r: EventResult, ctx: Context, shape: str = "wide"):
    """Specification curve for one event: sorted estimates with intervals
    (top) over a grid showing which analytic choice produced each (bottom)."""
    d = r.robustness.sort_values("excess_pct").reset_index(drop=True)
    rows = []
    for k, label in CHOICES:
        if k in d and d[k].nunique() > 1:
            for v in sorted(d[k].unique(), key=lambda v: (str(type(v)), v)):
                rows.append((k, v, label))
    fig, axd = st.figure(shape, mosaic=[["curve"], ["grid"]], height_ratios=[1.2, max(1.0, 0.11 * len(rows))],
                         sharex=True)
    ax, gx = axd["curve"], axd["grid"]
    excl = ((d["excess_lo_pct"] > 0) | (d["excess_hi_pct"] < 0)).to_numpy()
    x = np.arange(len(d))
    cols = np.where(excl, st.ACCENT, st.CONTEXT)
    ax.vlines(x, d["excess_lo_pct"], d["excess_hi_pct"], color=cols, lw=1.1, alpha=0.8)
    ax.scatter(x, d["excess_pct"], s=12, color=cols, zorder=3, lw=0)
    if "is_baseline" in d:
        base = d["is_baseline"].fillna(False).astype(bool).to_numpy()
    else:
        base = np.logical_and.reduce([d[k] == v for k, v in BASELINE.items() if k in d]) if len(d) else np.array([])
    if base.any():
        bx_, by_ = x[base][0], float(d.loc[base, "excess_pct"].iloc[0])
        ax.scatter([bx_], [by_], s=70, facecolor="none", edgecolor=st.INK, lw=1.3, zorder=4)
        ax.axvline(bx_, color=st.INK, lw=0.6, alpha=0.5, zorder=0)
        ax.annotate(st.minus(f"headline specification: {by_:+.1f}%"), (bx_, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center" if 0.15 < bx_ / max(len(d), 1) < 0.85 else ("left" if bx_ < len(d) / 2 else "right"),
                    va="bottom", fontsize=8.5, color=st.INK, annotation_clip=False)
    ax.axhline(0, color=st.AXIS, lw=0.8)
    ax.yaxis.set_major_formatter(SIGNED)
    ax.set_ylabel("Excess submissions (%)")
    ax.grid(axis="x", visible=False)
    # Choice grid.
    ylabels = []
    for j, (k, v, label) in enumerate(rows):
        y = len(rows) - 1 - j
        on = (d[k] == v).to_numpy()
        gx.scatter(x[on], np.full(on.sum(), y), s=16, marker="s", color=np.where(excl[on], st.ACCENT, st.OBSERVED), lw=0)
        ylabels.append(_fmt_choice(k, v))
        first = j == 0 or rows[j - 1][0] != k
        if first:
            gx.annotate(label, (0, y), xycoords=("axes fraction", "data"), xytext=(-78, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=st.INK, fontweight="semibold")
            if j:
                gx.axhline(y + 0.5, color=st.GRID, lw=0.8)
    gx.set_yticks(range(len(rows) - 1, -1, -1), ylabels, fontsize=8)
    gx.set_ylim(-0.7, len(rows) - 0.3)
    gx.tick_params(axis="y", length=0)
    gx.set_xticks([])
    gx.grid(False)
    for sp in ("left", "bottom"):
        gx.spines[sp].set_visible(False)
    gx.set_xlabel(f"{len(d)} specifications, sorted by estimate", fontsize=9, color=st.INK_2)
    share = float(excl.mean()) if len(d) else 0.0
    lo_e, hi_e = (float(d["excess_pct"].min()), float(d["excess_pct"].max())) if len(d) else (np.nan, np.nan)
    verdict = "stands out" if r.verdict == VERDICTS["unusual"] else "does not stand out"
    title = st.minus(f"{r.spec.short}: estimates run from {lo_e:+.0f}% to {hi_e:+.0f}% across {len(d)} specifications")
    shifts = set(d["shift_months"]) if "shift_months" in d else set()
    note = "; +3 months is missing where the data end too soon" if shifts and 3 not in shifts else ""
    st.headline(fig, title,
                f"Nominal 95% intervals (not calibrated) exclude zero in {100 * share:.0f}% of them (blue). "
                f"Calibrated against placebo dates, the headline estimate {verdict} (figure 15). Each column is one "
                f"combination of the choices below; circle = the headline fit, its shape parameter chosen by the data{note}")
    st.footer(fig, ctx.source())
    return fig


def _slug(text: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:24] or "event"


def make_all(out: Path, ctx: Context, results, breaks, daily, shapes=None) -> list[Path]:
    figs = out / "figures"
    written = []
    for shape in shapes or st.shapes():
        sfx = "" if shape in ("wide", "paper") else f"_{shape}"
        if _screened(results):
            written += st.save(fig_counterfactuals(results, ctx, shape), figs / f"14_event_counterfactuals{sfx}")
            written += st.save(fig_screen(results, ctx, shape), figs / f"15_event_screen{sfx}")
        written += st.save(fig_breaks(daily, breaks, results, ctx, shape), figs / f"16_break_dates{sfx}")
        for r in results:
            if len(r.robustness):
                written += st.save(fig_spec_curve(r, ctx, shape),
                                   figs / f"17_specification_curve_{_slug(r.spec.short)}{sfx}")
    return written
