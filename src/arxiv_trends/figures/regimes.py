"""Figures 18-21: when growth changed (18), which groups moved first (19),
topics (21), and, only when a control category is given, the contrast with
it (20, written to a separate folder so the category's own set stays as it
is)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from . import style as st
from .descriptive import Context, _date_axis, _plain_log_axis
from ..models.acceleration import VERDICT

PCT = mticker.FuncFormatter(lambda v, _: st.minus(f"{v:+.0f}%") if v else "0")


def _dash(name: str) -> str:
    return name.replace("2-5", "2\u20135")


def _range_text(f) -> str:
    return f"{f.onset_lo:%b %Y}\u2013{f.onset_hi:%b %Y}"


def _join(xs) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _false_alarm_text(f) -> str:
    if not np.isfinite(f.false_alarm):
        return ""
    if f.false_alarm == 0:
        return "No simulated series without a change came this close."
    return f"Simulated series without a change came this close in {100 * f.false_alarm:.0f}% of cases."


def _shape_word(f) -> str:
    return {"bend": "began to rise", "sigmoid": "rose towards a faster rate"}.get(f.shape, "changed")


def _candidate_ticks(ax, f, cands, category, lo, hi, topic=None):
    """Faint ticks for candidate dates; those inside the onset range are named."""
    if not cands:
        return
    inside_names = {c.name for c in f.candidates_inside} if f.onset_lo is not None else set()
    shown = [c for c in cands if lo <= c.date <= hi and
             (c.applies_to(category) or (topic is not None and c.applies_to(category, topic)))]
    named = [c for c in shown if c.name in inside_names]
    for c in shown:
        ax.plot([st._num(c.date)] * 2, [0, 0.035], transform=ax.get_xaxis_transform(),
                color=st.EVENT if c.name in inside_names else st.CONTEXT, lw=0.9, clip_on=False, zorder=4)
    return named


def fig_growth_regime(f, ctx: Context, cands=None, shape: str = "wide", subject: str | None = None,
                      growth_ylim=None):
    c = f.curves
    if c is None or not len(c):
        return None
    subject = subject or ctx.category
    fig, (top, bot) = st.figure(shape, 2, 1, height_ratios=[1.6, 1], sharex=True)
    mid = pd.to_datetime(c["mid"])
    changed = f.verdict == VERDICT["change"]
    if changed:
        top.axvspan(f.onset_lo, f.onset_hi, color=st.ACCENT, alpha=0.07, lw=0, zorder=0)
        bot.axvspan(f.onset_lo, f.onset_hi, color=st.ACCENT, alpha=0.07, lw=0, zorder=0)
    top.plot(mid, c["observed"], color=st.CONTEXT, lw=0.8, zorder=1)
    if changed:
        after = mid >= f.onset_lo
        top.plot(mid[after], c["baseline"][after], color=st.INK, lw=1.4, ls=(0, (4, 3)), zorder=2)
    top.plot(mid, c["fitted"], color=st.ACCENT, lw=2.4, zorder=3)
    _plain_log_axis(top, "Papers per day")
    ends = [(mid.iloc[-1], c["fitted"].iloc[-1], "Fitted" if not changed else "With the change", st.ACCENT)]
    if changed:
        ends.append((mid.iloc[-1], c["baseline"].iloc[-1], "Earlier growth continued", st.INK))
    st.end_labels(top, ends)
    if changed:
        top.annotate("onset, plausible range", (st._num(f.onset_lo), 0.97), xycoords=("data", "axes fraction"),
                     xytext=(4, 0), textcoords="offset points", va="top", fontsize=8.5, color=st.INK_2,
                     style="italic")
    named = _candidate_ticks(top, f, cands, ctx.category, mid.iloc[0], mid.iloc[-1]) or []
    if "growth_lo" in c and changed:
        bot.fill_between(mid, c["growth_lo"], c["growth_hi"], color=st.ACCENT, alpha=st.BAND_ALPHA, lw=0)
        bot.set_ylim(min(0, c["growth_lo"].min()) - 3, max(1.35 * c["growth_pct"].max(), 25))
    bot.plot(mid, c["growth_pct"], color=st.ACCENT, lw=2.0)
    if changed and np.isfinite(f.growth_end_lo) and np.isfinite(f.growth_end_hi):
        xe = st._num(mid.iloc[-1])
        bot.plot([xe, xe], [f.growth_end_lo, f.growth_end_hi], color=st.ACCENT, lw=6, alpha=0.25,
                 solid_capstyle="butt", zorder=2)
        bot.annotate(st.minus(f"95%: {f.growth_end_lo:+.0f}\nto {f.growth_end_hi:+.0f}%"), (xe, f.growth_end_lo),
                     xytext=(8, -2), textcoords="offset points", ha="left", va="top", fontsize=8, color=st.INK_2)
    if growth_ylim is not None:
        bot.set_ylim(*growth_ylim)
    bot.axhline(0, color=st.AXIS, lw=0.8)
    bot.yaxis.set_major_formatter(PCT)
    bot.set_ylabel("Growth rate\n(% per year)")
    st.direct_label(bot, mid.iloc[-1], c["growth_pct"].iloc[-1], st.minus(f"{c['growth_pct'].iloc[-1]:+.0f}%"),
                    color=st.INK)
    if changed:
        st.direct_label(bot, mid.iloc[0], c["growth_pct"].iloc[0], st.minus(f"{c['growth_pct'].iloc[0]:+.0f}%"),
                        color=st.INK_2, dx=2, dy=10, ha="left")
    _date_axis(bot, pd.DatetimeIndex(mid))
    if changed:
        title = f"{subject}: growth {_shape_word(f)} around {f.onset:%B %Y}"
        sub = st.minus(f"Shaded: plausible onset, {_range_text(f)}. Growth {f.growth_before:+.0f}% a year before, "
                       f"{f.growth_end:+.0f}% at the end of the data. " + _false_alarm_text(f) +
                       f" Ticks on the axis: candidate dates; {len(named)} fall in the range (dark; listed in the "
                       "report)")
    else:
        title = f"{subject}: no change in growth beyond ordinary variation"
        sub = st.minus(f"Steady growth of {f.growth_before:+.0f}% a year over the analysed window. "
                       "Ticks on the axis: candidate dates")
    st.headline(fig, title, sub)
    st.footer(fig, ctx.source())
    return fig


def fig_mechanisms(res, ctx: Context, shape: str = "wide", ppa: pd.Series | None = None):
    if not res.groups:
        return None
    mosaic = [["groups", "onsets"], ["perauthor", "onsets"]] if shape != "square" else \
        [["groups"], ["onsets"], ["perauthor"]]
    fig, axd = st.figure(shape, mosaic=mosaic, width_ratios=[1, 1.15] if shape != "square" else None,
                         height_ratios=None if shape != "square" else [1, 1.3, 0.8])
    # (a) team-size groups, quarterly, indexed.
    q = res.group_counts.copy()
    q = q.iloc[:-1] if len(q) > 1 else q                                   # last quarter may be partial
    base_end = res.main.onset_lo if res.main.onset_lo is not None else q.index[-1] - pd.DateOffset(years=2)
    base = q[(q.index < base_end) & (q.index >= base_end - pd.DateOffset(years=1))].mean()
    idx = (q / base.replace(0, np.nan) * 100).loc[q.index >= base_end - pd.DateOffset(years=2)]
    order = [c for c in ("single author", "2-5 authors", "6+ authors", "collaborations") if c in idx]
    colors = dict(zip(order, ["#0e3d7e", "#338ced", "#84b9f3", st.CONTEXT]))
    ax = axd["groups"]
    for k in order:
        ax.plot(idx.index + pd.Timedelta(days=45), idx[k], color=colors[k], lw=2.0 if k == "single author" else 1.5)
    ax.axhline(100, color=st.AXIS, lw=0.8)
    st.end_labels(ax, [(idx.index[-1] + pd.Timedelta(days=45), idx[k].iloc[-1], _dash(k), st.INK) for k in order])
    b0 = base_end - pd.DateOffset(years=1)
    ax.set_title(f"Papers per quarter by team size ({b0:%b %Y}\u2013{base_end - pd.Timedelta(days=1):%b %Y} = 100)",
                 fontsize=10.5)
    x_lo = pd.Timestamp(year=idx.index[0].year, month=1, day=1)
    x_hi = pd.Timestamp(year=idx.index[-1].year + 2, month=1, day=1)
    ax.set_xlim(x_lo, x_hi)
    ax.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in range(x_lo.year, x_hi.year + 1)],
                  [str(y) if (y - x_lo.year) % 2 == 0 else "" for y in range(x_lo.year, x_hi.year + 1)])
    ax.set_xlim(idx.index[0] - pd.Timedelta(days=20),
                idx.index[-1] + (idx.index[-1] - idx.index[0]) * 0.35)
    last = st._num(idx.index[-1] + pd.Timedelta(days=60))
    ax.set_xticks([t for t in ax.get_xticks() if t <= last])
    # (b) onsets: every series with a plausible range.
    bx = axd["onsets"]
    fits = [res.main, *res.groups]
    y = np.arange(len(fits))[::-1]
    lo_x, hi_x = None, None
    for yy, f in zip(y, fits):
        if f.verdict == VERDICT["change"]:
            col = st.ACCENT if f is res.main else "#338ced"
            bx.plot([f.onset_lo, f.onset_hi], [yy, yy], color=col, lw=4, alpha=0.35, solid_capstyle="round")
            bx.plot([f.onset], [yy], "o", color=col, ms=6.5, mec=st.SURFACE, mew=1.2)
            lo_x = min(lo_x or f.onset_lo, f.onset_lo)
            hi_x = max(hi_x or f.onset_hi, f.onset_hi)
        else:
            bx.annotate("no change in growth" if f.verdict == VERDICT["none"] else "unclear", (0.03, yy),
                        xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=8.5,
                        color=st.INK_2, style="italic")
    labels = [_dash(f.name) + (f"  ({st.SHAPE_NAME.get(f.shape, f.shape)})" if f.verdict == VERDICT["change"] else "")
              for f in fits]
    bx.set_yticks(y, labels, fontsize=8.5)
    bx.grid(axis="y", visible=False)
    bx.axhline(len(fits) - 1.5, color=st.GRID, lw=1)
    bx.set_title("When growth changed: onset and plausible range", fontsize=10.5)
    bx.set_ylim(-0.6, len(fits) - 0.4)
    if lo_x is not None:
        a = min(pd.Timestamp(year=(lo_x - pd.DateOffset(months=4)).year, month=1, day=1), x_lo)
        b = max(pd.Timestamp(year=(hi_x + pd.DateOffset(months=4)).year + 1, month=1, day=1), x_hi)
        bx.set_xlim(a, b)
        bx.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in range(a.year, b.year + 1)],
                      [str(y) for y in range(a.year, b.year + 1)])
        ax.set_xlim(a, b)
        ax.set_xticks([pd.Timestamp(year=y, month=1, day=1) for y in range(a.year, b.year + 1)],
                      [str(y) if (y - a.year) % 2 == 0 else "" for y in range(a.year, b.year + 1)])
    # (c) papers per active author.
    cx = axd["perauthor"]
    series = None
    if ppa is not None and ppa.notna().sum() > 24:
        s_ = ppa.dropna()
        series = s_[s_.index.month == 12]
        series.index = series.index.year
        if s_.index[-1].month != 12:
            series.loc[s_.index[-1].year] = s_.iloc[-1]
    elif res.productivity is not None and len(res.productivity) > 2:
        series = res.productivity["authorships_per_author"].iloc[1:]
    if series is not None and len(series) > 2:
        cx.plot(series.index, series.to_numpy(), color=st.ACCENT, lw=2.0)
        cx.set_title("Papers per active author per year, as in figure 12\n(12 months to December; axis does not "
                     "start at zero)", fontsize=10)
        cx.xaxis.set_major_locator(mticker.MultipleLocator(10 if series.index[-1] - series.index[0] > 20 else 5))
        cx.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
        st.direct_label(cx, series.index[-1], series.iloc[-1], f"{series.iloc[-1]:.2f}", color=st.INK, dx=6)
    else:
        cx.set_axis_off()
    led = [f.name for f in res.groups if f.verdict == VERDICT["change"]]
    still = [f.name for f in res.groups if f.verdict != VERDICT["change"]]
    def _adj(n):
        n = _dash(n).replace(" authors", "").replace(" author", "")
        return "single-author" if n == "single" else f"{n}-author"
    if led and still:
        def _with(n):
            n = _dash(n).replace(" authors", "").replace(" author", "")
            return "a single author" if n == "single" else n
        title = (f"{_join([_adj(n) for n in led]).capitalize()} papers accelerated; papers with "
                 f"{_join([_with(n) for n in still])} authors did not")
    elif led:
        title = f"Growth accelerated for every team size ({_join([_dash(n) for n in led])})"
    else:
        title = "No team-size group changed its growth"
    st.headline(fig, title, "Growth-regime analysis repeated on team-size groups counted in people (coarser than "
                            "figures 7\u201310 so each group has enough papers; collaborations apart); bars: plausible "
                            "onset ranges")
    st.footer(fig, ctx.source())
    return fig


def fig_topics(res, ctx: Context, shape: str = "wide"):
    q = res.topic_counts
    if q is None or q.shape[1] < 3:
        return None
    q = q.iloc[:-1]
    names = [c for c in q.columns if c != "all papers"]
    share = q[names].div(q["all papers"].replace(0, np.nan), axis=0) * 100
    recent, early = share.iloc[-4:].mean(), share.iloc[:4].mean()
    order = (recent - early).sort_values(ascending=False).index.tolist()
    n = len(order)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axs = st.figure(shape, rows, cols, sharex=True)
    axs = np.atleast_1d(axs).ravel()
    for ax, name in zip(axs, order):
        s = share[name]
        ax.fill_between(s.index, 0, s, color=st.CONTEXT_LIGHT, lw=0)
        ax.plot(s.index, s, color=st.ACCENT, lw=1.6)
        ax.set_title(name, fontsize=9.5, loc="left")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax.tick_params(labelsize=8)
        ax.set_ylim(0, max(float(s.max()) * 1.2, 1))
        d = recent[name] - early[name]
        ax.annotate(f"{d:+.1f} pts", (0.98, 0.92), xycoords="axes fraction", ha="right", va="top", fontsize=8.5,
                    color=st.INK if abs(d) >= 1 else st.INK_2)
        _date_axis(ax, share.index)
    for ax in axs[n:]:
        ax.set_axis_off()
    st.headline(fig, f"Topics: {order[0]} gained the most share of titles",
                "Share of each quarter's papers whose title matches the topic's keywords (a paper can match "
                "several); change between the first and last four quarters in percentage points")
    st.footer(fig, ctx.source())
    return fig


def fig_contrast(res, ctx: Context, daily: pd.DataFrame, control_daily: pd.DataFrame, shape: str = "wide"):
    f = res.contrast
    if f is None or f.curves is None or not len(f.curves):
        return None
    fig, (top, bot) = st.figure(shape, 2, 1, height_ratios=[1.3, 1], sharex=True)
    a = daily["papers"].rolling(91, min_periods=60, center=True).mean()
    b = control_daily["papers"].reindex(daily.index).rolling(91, min_periods=60, center=True).mean()
    start = pd.Timestamp(f.curves["mid"].iloc[0])
    a, b = a.loc[start:], b.loc[start:]
    ia, ib = a / a.dropna().iloc[0] * 100, b / b.dropna().iloc[0] * 100
    top.plot(ia.index, ia, color=st.ACCENT, lw=2.0)
    top.plot(ib.index, ib, color=st.COMPARE, lw=1.8)
    _plain_log_axis(top)
    top.yaxis.set_major_locator(mticker.FixedLocator([25, 50, 75, 100, 150, 200, 300, 400, 600]))
    top.set_ylabel(f"Papers per day, 91-day mean\n({start:%b %Y} = 100, log scale)")
    st.end_labels(top, [(ia.dropna().index[-1], ia.dropna().iloc[-1], ctx.category, st.ACCENT),
                        (ib.dropna().index[-1], ib.dropna().iloc[-1], res.control_name, st.COMPARE)])
    c = f.curves
    mid = pd.to_datetime(c["mid"])
    bot.plot(mid, c["observed"], color=st.CONTEXT, lw=0.8)
    bot.plot(mid, c["fitted"], color=st.INK, lw=1.8)
    if f.verdict == VERDICT["change"]:
        bot.axvspan(f.onset_lo, f.onset_hi, color=st.ACCENT, alpha=0.07, lw=0)
        bot.annotate("plausible onset of the contrast", (st._num(f.onset_lo), 0.97), xycoords=("data", "axes fraction"),
                     xytext=(4, 0), textcoords="offset points", va="top", fontsize=8.5, color=st.INK_2, style="italic")
    _plain_log_axis(bot)
    bot.set_ylabel(f"{ctx.category} \u00f7 {res.control_name}\n(log scale)")
    _date_axis(bot, pd.DatetimeIndex(mid))
    if f.verdict == VERDICT["change"]:
        title = f"{ctx.category} pulled away from {res.control_name} from about {f.onset:%B %Y}"
    else:
        title = f"{ctx.category} and {res.control_name}: no change in their relative growth"
    m, k = res.main, res.control
    sub = ((f"Relative to {res.control_name} the change starts about {f.onset:%b %Y}; {ctx.category} on its own, "
            f"about {m.onset:%b %Y} (figure 18). " if f.verdict == VERDICT["change"] and m.onset is not None else "") +
           f"{res.control_name}: {k.verdict}" + (f" ({k.onset:%b %Y})" if k.onset is not None else "") +
           ". A contrast, not a causal estimate: no category is untouched by the same tools" +
           ("; the control's small weekly counts make the ratio noisy" if
            control_daily["papers"].tail(365).sum() / 52 < 40 else ""))
    st.headline(fig, title, sub)
    st.footer(fig, ctx.source().replace(f"{ctx.category}, ", f"{ctx.category} and {res.control_name}, "))
    return fig


def make_all(out: Path, ctx: Context, res, cands, daily, extras, shapes=None) -> list[Path]:
    figs = out / "figures"
    written = []
    for shape in shapes or st.shapes():
        sfx = "" if shape in ("wide", "paper") else f"_{shape}"
        auth = extras.get("authorship")
        ppa = auth.monthly["papers_per_author_12m"] if auth is not None and "papers_per_author_12m" in auth.monthly else None
        gm = res.main.curves["growth_pct"] if res.main.curves is not None and len(res.main.curves) else None
        hi_e = res.main.growth_end_hi if np.isfinite(getattr(res.main, "growth_end_hi", np.nan)) else None
        ylim = None
        if gm is not None:
            top_ = max(float(gm.max()), hi_e or 0.0) * 1.1
            ylim = (min(0.0, float(gm.min()) * 1.1), max(top_, 10.0))
        for name, fig in (("18_growth_regime", fig_growth_regime(res.main, ctx, cands, shape, growth_ylim=ylim)),
                          ("19_mechanisms", fig_mechanisms(res, ctx, shape, ppa=ppa)),
                          ("21_topics", fig_topics(res, ctx, shape) if res.topics else None)):
            if fig is not None:
                written += st.save(fig, figs / f"{name}{sfx}")
        if res.control is not None and "control" in extras:
            cname, cdaily, _ = extras["control"]
            cdir = out / "control" / cname / "figures"
            cctx = Context(**{**ctx.__dict__, "category": cname})
            fig = fig_growth_regime(res.control, cctx, cands, shape, subject=cname, growth_ylim=ylim)
            if fig is not None:
                written += st.save(fig, cdir / f"18_growth_regime_{cname}{sfx}")
            fig = fig_contrast(res, ctx, daily, cdaily, shape)
            if fig is not None:
                written += st.save(fig, cdir / f"20_contrast{sfx}")
    return written
