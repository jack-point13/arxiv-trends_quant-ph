"""Figures 22-26: what the submitter and the record of each paper add. The cap
(22), the same people over time (23), growth by submitter (24), the paper
itself (25), and all tests on one scale (26). Each stands on its own: the title
says what was found, the subtitle how to read it."""

from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from . import style as st
from .descriptive import Context
from ..experiments import FOUND
from ..projections import CAP_START

log = logging.getLogger(__name__)
PCT = mticker.PercentFormatter(decimals=0)
CHATGPT = pd.Timestamp("2022-11-30")


def _read(tests: dict, *keys: str) -> dict[str, str]:
    t = tests["tests"]
    return {k: (t.loc[k, "reading"] if k in t.index else "not enough data") for k in keys}


def _gap(tests: dict) -> str:
    c = tests["coverage"]["known_pct"].iloc[-36:]
    late = c.index[c < 95]
    if not len(late):
        return ""
    name = lambda m: f"{pd.Period(m, 'M').to_timestamp():%B %Y}"
    return f" Records are missing from {name(late[0])} on, so later months are left out."


def _dated(t: pd.DataFrame, freq: str = "M") -> pd.DataFrame:
    return t.set_axis(pd.PeriodIndex(t.index, freq=freq).to_timestamp())


def _vline(ax, x, text: str = "") -> None:
    ax.axvline(x, color=st.EVENT, lw=0.9, ls=(0, (4, 3)), zorder=1)
    if text:
        ax.annotate(text, (st._num(x) if isinstance(x, pd.Timestamp) else x, 0.98), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="top", fontsize=8.5, color=st.INK_2)


def _change(row, unit: str = "%") -> str:
    return st.minus(f"{row['value']:+.0f}{unit}")


def _yearly_ticks(ax, lo: int, hi: int, step: int) -> None:
    ys = range(lo, hi + 1, step)
    ax.set_xticks([pd.Timestamp(y, 1, 1) for y in ys], [str(y) for y in ys])


def fig_cap(tests: dict, ctx: Context, shape: str = "wide"):
    if "test_pile_up" not in tests:
        return None
    u, h = _dated(tests["test_pile_up"]), _dated(tests["test_handover"]) if "test_handover" in tests else None
    fig, ax = st.figure(shape, mosaic=[["a", "b", "c"]] if shape != "square" else [["a", "a"], ["b", "c"]])
    a, b, c = ax["a"], ax["b"], ax["c"]
    q = u["2023":]
    seen = q.index.max() >= CAP_START
    for k, col, name in (("exactly_two", st.ACCENT, "exactly two"), ("three_plus", st.SECOND, "three or more")):
        a.plot(q.index, q[k], color=col, lw=2, label=name)
        if f"{k}_se" in q and q[f"{k}_se"].notna().any():
            e = q[q[f"{k}_se"].notna()]
            a.plot(e.index, e[f"{k}_expected"], color=st.INK, lw=1.4, ls=(0, (4, 3)), label="expected without a cap" if k == "three_plus" else None)
            a.fill_between(e.index, (e[f"{k}_expected"] - 1.96 * e[f"{k}_se"]).clip(lower=0), e[f"{k}_expected"] + 1.96 * e[f"{k}_se"],
                           color=col, alpha=st.BAND_ALPHA, lw=0)
    a.set_ylim(0, 1.35 * q[["exactly_two", "three_plus"]].max().max())
    a.legend(loc="upper left", frameon=False)
    a.set_title("People by papers submitted in a month")
    a.set_ylabel("People")
    v = u["2010":]
    b.plot(v.index, v["primary_above_pct"], color=st.CONTEXT, lw=0.9)
    b.plot(v.index, v["primary_above_pct"].rolling(12, min_periods=12).mean(), color=st.ACCENT, lw=2.4)
    b.set_ylim(0, None)
    b.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=1))
    b.set_title("Papers beyond a person's second in a month")
    b.set_ylabel("Share of papers (blue: 12-month mean)")
    if h is not None:
        z = h["2019":]
        s3 = lambda k: 100 * z[f"{k}_own"].rolling(6, min_periods=6).sum() / z[f"{k}_habit"].rolling(6, min_periods=6).sum()
        c.plot(z.index, s3("others"), color=st.OBSERVED, lw=2, label="everybody else")
        c.plot(z.index, s3("over"), color=st.ACCENT, lw=2, label="above the cap by habit")
        c.axhline(100, color=st.AXIS, lw=0.8)
        c.set_ylim(0, 165)
        c.yaxis.set_major_formatter(PCT)
        c.legend(loc="upper left", frameon=False)
        c.set_ylabel("Own submissions (six months, habit = 100%)")
    c.set_title("Do they still submit their own papers?")
    for x in (a, b, c):
        lo, hi = x.get_xlim()
        span = (hi - lo) / 365
        x.xaxis.set_major_locator(mdates.YearLocator(1 if span < 5 else 2 if span < 9 else 5))
        x.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    if seen:
        for x in (a, b, c):
            _vline(x, CAP_START, "cap" if x is a else "")
    r = _read(tests, "three_plus", "exactly_two", "own_share")
    recent = v["primary_above_pct"].iloc[-12:].mean()
    if r["three_plus"] == "as expected":
        row = tests["tests"].loc["three_plus"]
        title = f"{ctx.category}: under the cap, {abs(row['value']):.0f}% fewer people submit three or more papers a month than expected"
    elif r["three_plus"] == "not enough data":
        title = f"{ctx.category}: about {recent:.1f}% of papers go beyond two per person and month; the effect of the cap cannot be judged yet"
    else:
        title = f"{ctx.category}: no clear change yet in how many people submit three or more papers a month"
    st.headline(fig, title, "Since 1 October 2026 a person may submit two new papers per calendar month (UTC). Left: people at and above that number, cross-listed "
                "papers included. Middle: papers that go beyond it. Right: papers people submit themselves, compared with their habit in the year "
                "before; a fall for the blue line alone would mean that co-authors now submit for them." + _gap(tests))
    st.footer(fig, ctx.source())
    return fig


def fig_same_people(tests: dict, ctx: Context, shape: str = "wide"):
    if "test_same_person" not in tests:
        return None
    t = tests["test_same_person"]
    kinds = [(k, n) for k, n in (("signed", "Papers signed"), ("submitted", "Papers submitted"), ("alone", "Papers written alone")) if (t["what"] == k).any()]
    now = int(t.index[t["present"].astype(bool)][0])
    fig, axes = st.figure(shape, mosaic=[["a", "b", "c"]] if shape != "square" else [["a", "a"], ["b", "c"]])
    for key, (k, name) in zip("abc", kinds):
        ax, q = axes[key], t[t["what"] == k]
        old, new = q[~q["present"].astype(bool)], q[q["present"].astype(bool)]
        for i, (_, g) in enumerate(old.groupby(level=0)):
            ax.plot(g["year"], g["ratio"], color=st.CONTEXT, lw=1, label="earlier generations" if i == 0 else None)
        ax.fill_between(new["year"], new["lo"], new["hi"], color=st.ACCENT, alpha=st.BAND_ALPHA, lw=0)
        ax.plot(new["year"], new["ratio"], color=st.ACCENT, lw=2.4, marker="o", ms=5, label=f"active in {now - 2}\u2013{now}")
        ax.axhline(1, color=st.AXIS, lw=0.8)
        _vline(ax, 0.5)
        ax.set_title(name)
        ax.set_ylim(0, 1.2 * np.nanmax(q[["ratio", "hi"]].to_numpy(float)))
        ax.set_xticks(range(-2, 4), ["1st", "2nd", "3rd", "4th", "5th", "6th"])
        ax.set_xlabel("Year of observation")
        last = new[new["ratio"].notna()].iloc[-1]
        st.direct_label(ax, last["year"], last["ratio"], f"{last['ratio']:.2f}", color=st.ACCENT, dx=0, dy=11, ha="center")
        if new["ratio"].isna().any():
            ax.annotate("records incomplete", (0.98, 0.04), xycoords="axes fraction", ha="right", fontsize=8.5, color=st.INK_2)
    axes["a"].set_ylabel("Own first three years = 1" if shape == "square" else "Papers per person (own first three years = 1)")
    axes["a"].legend(loc="lower left", frameon=False)
    for key in "abc"[len(kinds):]:
        axes[key].set_visible(False)
    s = t[(t["what"] == "signed") & (t["year"] == 3)]
    a0, a1 = s.loc[s["present"].astype(bool), "ratio"].iloc[0], s.loc[~s["present"].astype(bool), "ratio"].mean()
    r = _read(tests, "signed")["signed"]
    title = (f"The same people: {a0:.2f} times their earlier output after three years, where earlier generations stood at {a1:.2f}"
             + ("" if r in FOUND else " (not significant after correction)"))
    n = int(s.loc[s["present"].astype(bool), "people"].iloc[0])
    st.headline(fig, title, f"Everybody who signed at least three {ctx.category} papers in three years is followed for three more, including those who stop. Blue: "
                f"the {st.fmt_int(n)} people of {now - 2}\u2013{now}, so the sixth year is {now + 3}. Grey: earlier generations, none followed beyond "
                f"{now}. People with very common surnames are left out." + _gap(tests))
    st.footer(fig, ctx.source())
    return fig


def fig_submitters(tests: dict, ctx: Context, shape: str = "wide"):
    t = tests.get("test_pens")
    if t is None or len(t) < 3:
        return None
    t = t.loc[2000:]
    fig, ((a, b), (c, d)) = st.figure(shape, 2, 2)
    x, y1 = t.index, int(t.index[-1])
    a.plot(x, t["papers"] / t["papers"].iloc[0], color=st.INK, lw=2, label="papers")
    a.plot(x, t["submitters"] / t["submitters"].iloc[0], color=st.ACCENT, lw=2, label="submitters")
    a.set_yscale("log")
    a.yaxis.set_major_locator(mticker.FixedLocator([1, 2, 3, 5, 10, 20, 50]))
    a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"\u00d7{v:g}"))
    a.yaxis.set_minor_locator(mticker.NullLocator())
    a.legend(loc="upper left", frameon=False)
    a.set_title(f"Papers and the people who submit them ({x[0]} = 1)")
    b.plot(x, t["per_submitter"], color=st.THIRD, lw=2.4)
    b.set_title("Papers per submitter and year")
    st.direct_label(b, x[-1], t["per_submitter"].iloc[-1], f"{t['per_submitter'].iloc[-1]:.2f}")
    c.plot(x, t["top_1pct"], color=st.ACCENT, lw=2.4)
    c.set_ylim(0, None)
    c.yaxis.set_major_formatter(PCT)
    c.set_title("Share of papers from the busiest 1% of submitters")
    for k, col, name in (("first", st.ACCENT, "first author"), ("last", st.SECOND, "last author"), ("between", st.OBSERVED, "in between")):
        d.plot(x, t[k], color=col, lw=2)
    d.set_ylim(0, 85)
    st.end_labels(d, [(x[-1], t[k].iloc[-1], n, st.INK) for k, n in (("first", "first author"), ("last", "last author"), ("between", "in between"))], min_gap_pt=13.5)
    d.yaxis.set_major_formatter(PCT)
    for ax in (a, b, c, d):
        ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
    d.set_title("Who submits, on papers with two or more authors")
    def share(y0: int, y: int) -> float:
        """Part of the growth between two years that more submitters account for, in percent."""
        g = np.log(t["papers"].loc[y] / t["papers"].loc[y0])
        return 100 * np.log(t["submitters"].loc[y] / t["submitters"].loc[y0]) / g if g > 0 else np.nan
    y0 = max(int(x[0]), y1 - 10)
    before, last = share(y0, y1 - 1), share(y1 - 1, y1)
    if before > 90 and last < 85:                                       # the last year broke the pattern
        title = f"{ctx.category}: growth used to come from more submitters; in {y1}, {100 - last:.0f}% of it came from each submitting more"
    else:
        part = share(y0, y1)
        title = f"{ctx.category}, {y0}\u2013{y1}: " + (f"growth comes from more submitters, each submitting {'fewer' if part > 100 else 'slightly more'} papers"
                                                 if part > 85 else f"{100 - part:.0f}% of the growth comes from more papers per submitter")
    st.headline(fig, title,
                "Every paper has exactly one submitter, so no paper is counted twice, as it is when authors are counted. Years are twelve-month "
                "windows that end on the last day of the data." + _gap(tests))
    st.footer(fig, ctx.source())
    return fig


def fig_paper_itself(tests: dict, ctx: Context, shape: str = "wide"):
    if "test_buckets" not in tests:
        return None
    t = _dated(tests["test_buckets"], "Q")["2010":]
    t.index = t.index + pd.Timedelta(days=45)
    if not t["pages"].notna().any():
        return None
    fig, axes = st.figure(shape, 2, 2)
    for ax, k, name in zip(axes.ravel(), ("pages", "words", "spread", "revised"),
                           ("Pages, where authors state them", "Words in the abstract", "How much abstracts differ in length",
                            "Papers revised within 30 days")):
        ax.plot(t.index, t[k], color=st.ACCENT, lw=2)
        ax.plot(t.index, t[f"{k}_trend"], color=st.INK, lw=1.4, ls=(0, (4, 3)))
        ax.set_title(name)
        v = t[[k, f"{k}_trend"]].to_numpy(float)
        v = v[np.isfinite(v)]
        if not len(v):
            ax.annotate("not enough data", (0.5, 0.5), xycoords="axes fraction", ha="center", color=st.INK_2)
            continue
        pad = (v.max() - v.min()) or 1
        ax.set_ylim(v.min() - .2 * pad, v.max() + .3 * pad)
        _vline(ax, CHATGPT, "ChatGPT" if k == "pages" else "")
        _yearly_ticks(ax, 2010, t.index[-1].year, 5)
    axes.ravel()[2].set_ylabel("Upper / lower quartile")
    axes.ravel()[3].yaxis.set_major_formatter(PCT)
    r = _read(tests, "pages", "spread", "revised")
    word = {"pages": ("shorter", "longer"), "spread": ("more alike in length", "less alike in length"), "revised": ("revised sooner", "revised less soon")}
    v = tests["tests"]
    found = [word[k][int((v.loc[k, "value"] > v.loc[k, "usual"]) != (k == "revised"))] for k, x in r.items() if x in FOUND]
    if found:
        title = f"{ctx.category} papers or their abstracts have become " + " and ".join(found) + " than the trend suggests"
    elif set(r.values()) == {"not enough data"}:
        title = f"{ctx.category}: papers and their abstracts up to {pd.Period(t[t['pages'].notna()].index[-1], 'Q').strftime('%B %Y')}, against the earlier trend"
    else:
        title = f"{ctx.category}: no clear break in pages, in how much abstracts differ, or in how soon papers are revised"
    off = 100 * np.log(t["words"] / t["words_trend"]).dropna()          # looked at, but not one of the tests
    if len(off) > 12 and abs(off.iloc[-1]) > 3 * off.iloc[:-6].std():
        title += f"; but abstracts are {abs(100 * np.expm1(off.iloc[-1] / 100)):.0f}% {'longer' if off.iloc[-1] > 0 else 'shorter'} than their trend"
    st.headline(fig, title, "By quarter, with the mixture of team sizes held at that of 2018\u20132022, so that smaller teams alone change nothing. Dashed: "
                "the trend of 2018\u20132024, continued. If the same tools write many abstracts, their lengths should become more alike. "
                "Haste should make papers longer. Revisions are only watched." + _gap(tests))
    st.footer(fig, ctx.source())
    return fig


def fig_all_tests(tests: dict, ctx: Context, shape: str = "wide"):
    t = tests["tests"]
    fig, ax = st.figure(shape)
    y = np.arange(len(t))[::-1]
    half = (t["hi"] - t["lo"]).astype(float) / 2
    mid = (t["hi"] + t["lo"]).astype(float) / 2
    z = ((t["value"].astype(float) - mid) / half)
    show = z.clip(-3.4, 3.4)
    ax.axvspan(-1, 1, color=st.CONTEXT, alpha=0.25, lw=0)
    ax.axvline(0, color=st.AXIS, lw=0.8)
    for i, (k, r) in zip(y, t.iterrows()):
        ok = np.isfinite(z[k])
        if r["expected"] != "either":
            up = r["expected"] == "up"
            ax.plot(3.75 if up else -3.75, i, marker=">" if up else "<", ms=6, color=st.OBSERVED, mec="none")
        if ok:
            found = r["reading"] in FOUND
            ax.plot([0, show[k]], [i, i], color=st.ACCENT if found else st.CONTEXT, lw=2)
            ax.plot(show[k], i, "o", ms=9, color=st.ACCENT if found else "white", mec=st.ACCENT if found else st.INK_2, mew=1.4)
        unit = "%" if r["unit"] == "%" else " points"
        text = st.minus(f"{r['value']:+.0f}{unit} (usually {r['usual']:+.0f})" if r["unit"] == "%" else
                        f"{r['value']:+.1f}{unit} (usually {r['usual']:+.1f})") + f"\n{r['reading']}" if ok else "not enough data"
        ax.annotate(text, (4.1, i), ha="left", va="center", fontsize=8.5 if shape == "square" else 9.5, color=st.INK if ok else st.INK_2, annotation_clip=False)
    ax.set_yticks(y, ["\n".join(textwrap.wrap(w[0].upper() + w[1:], 26 if shape == "square" else 60)) for w in t["what"]])
    ax.set_xlim(-4, 4)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3], ["", "", "low", "usual", "high", "", ""])
    ax.grid(False, axis="y")
    n_ok, n_found = int(np.isfinite(z).sum()), int(t["reading"].isin(FOUND).sum())
    wait = len(t) - n_ok
    title = (f"{n_found} of {n_ok} tests find a change beyond ordinary variation"
             + (f"; {wait} cannot be judged yet" if wait else "") if n_ok else "The tests need more complete records")
    st.headline(fig, title, "Each quantity is compared with the same quantity in earlier, uneventful periods. Grey band, from low to high: where it falls "
                "95% of the time when nothing special happens. Arrow: the direction expected, if any. Filled: significant after correction for the number "
                "of tests." + _gap(tests))
    st.footer(fig, ctx.source())
    return fig


def make_all(out: Path, ctx: Context, tests: dict, shapes=None) -> list[Path]:
    written = []
    for shape in shapes or st.shapes():
        sfx = "" if shape in ("wide", "paper") else f"_{shape}"
        for name, f in (("22_cap_by_submitter", fig_cap), ("23_same_people", fig_same_people), ("24_submitters", fig_submitters),
                        ("25_paper_itself", fig_paper_itself), ("26_all_tests", fig_all_tests)):
            try:
                fig = f(tests, ctx, shape)
            except Exception as e:                                     # one figure must not take the others with it
                log.warning("Figure %s skipped: %s", name, e)
                plt.close("all")
                continue
            if fig is not None:
                written += st.save(fig, Path(out) / "figures" / f"{name}{sfx}")
                plt.close(fig)
    return written
