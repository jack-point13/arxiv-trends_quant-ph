"""How far the tests can be trusted: they are run on invented data.

Two things are calibrated.

1. The *tests* of :mod:`experiments`, on whole invented archives (``World``):
   people with careers and unequal output, who write in groups and submit. A
   test is good if it stays silent where nothing was planted and speaks where
   something was.
2. The *date* at which growth changed (:mod:`models.acceleration`), on series
   of daily counts with a change of known date, shape and width.

Everything that is assumed stands in the dataclasses ``Assumptions``,
``Planted`` and ``OnsetSetting``, and nowhere else; the report prints them with
their explanations. Every world is reproducible from its kind and seed.

    python -m arxiv_trends calibrate --worlds 20 --onset-sims 400 --out calibration

No real paper is used. The numbers in ``Assumptions`` were set by hand so that
an invented archive has about the size, team sizes and number of busy people of
the real one; the effects in ``Planted`` are examples and not estimates.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

START, END = pd.Timestamp("2005-01-01"), pd.Timestamp("2026-12-23")
KINDS = {"calm": "nothing changes: growth goes on at the old pace, and there is no cap",
         "tools": "from 2025 people and papers change as in Planted, but there is no cap",
         "cap": "the same, and from 1 October 2026 the cap is in force"}


def _p(default, text):
    """A parameter with its explanation, which the report prints."""
    return field(default_factory=(lambda: default), metadata={"text": text})


@dataclass(frozen=True)
class Assumptions:
    """What every invented archive has in common."""
    per_day: tuple = _p((7.8, 8.1, 8.3, 8.4, 9.1, 9.2, 9.8, 10.3, 11.1, 11.9, 12.5, 13.0, 13.7, 14.2, 15.2, 17.2, 20.0, 21.4, 23.6, 27.3, 32.6, 47.5),
                        "papers per day in each year from 2005 to 2026 (rounded from the archive; the calm world leaves this path after 2024)")
    calm_growth: float = _p(0.10, "growth per year after 2024 in the calm world")
    weekday: tuple = _p((1.31, 1.25, 1.27, 1.27, 1.04, 0.38, 0.49), "weight of each day of the week, Monday to Sunday (average of 2015 to 2024 in the archive)")
    day_noise: float = _p(0.05, "spread of the daily rate, on a logarithmic scale, on top of Poisson noise")
    people: int = _p(90_000, "people who may ever write, most of whom never do")
    entry_growth: float = _p(0.085, "growth per year of the number of people who start")
    stayers: float = _p(0.28, "share of people with a long career (Gamma distributed, mean 18 years); the others stay 2.4 years on average")
    inequality: float = _p(1.15, "spread of how much people write, on a logarithmic scale")
    busy: tuple = _p((0.004, 17.0), "share of exceptionally busy people, and how many times more they write; set so that about 0.9% of the papers of the year before the cap would be above it if first authors submitted, as in the archive")
    group_size: int = _p(12, "people in a group, from which co-authors are drawn first")
    solo: float = _p(0.10, "share of papers with one author at the end of 2024, after a steady fall from 0.29 in 2005 that goes on in the calm world")
    team: tuple = _p((3.3, 4.9), "mean size of a team with two or more authors in 2005 and in 2025")
    lead_last: float = _p(0.5, "chance that the person who leads a paper stands last and not first")
    habit: tuple = _p((2.2, 1.2), "Beta distribution of how readily a person submits; among the authors one submits with probability proportional to its square")
    pages: tuple = _p((8.0, 0.22, 0.25, 0.55), "pages of a paper: level in 2005, added per year, added per author, and spread on a logarithmic scale")
    words: tuple = _p((120.0, 1.6, 0.38), "words of an abstract: level in 2005, added per year, and spread on a logarithmic scale")
    pages_stated: float = _p(0.62, "share of papers whose authors state the number of pages")
    revised: tuple = _p((0.17, 0.002), "share of papers revised within thirty days: level in 2005 and added per year")


@dataclass(frozen=True)
class Planted:
    """The effects put into the worlds ``tools`` and ``cap``. All begin on
    1 January 2025 and reach their full size at the end of 2026."""
    output: float = _p(0.35, "people who started before mid-2023 write this much more per year of the effect, up to one and a half years, relative to newer people")
    solo: float = _p(0.17, "share of papers with one author at the end")
    team: float = _p(0.45, "authors per team lost per year, over 1.3 years")
    pages: float = _p(0.18, "rise of the number of pages, on a logarithmic scale")
    words: float = _p(0.09, "rise of the length of abstracts, on a logarithmic scale")
    words_spread: float = _p(0.22, "fall of the spread of abstract lengths, as a share")
    revised: float = _p(0.05, "added share of papers revised within thirty days")
    obey: float = _p(0.93, "chance that a submission above the cap is passed on to a co-author with a place left")


@dataclass(frozen=True)
class OnsetSetting:
    """Series of daily counts for the calibration of the date."""
    level: float = _p(12.6, "papers per day at the start of 2018")
    growth: float = _p(0.11, "growth per year of the logarithm before the change")
    week_noise: float = _p(0.10, "spread of the weekly rate, on a logarithmic scale")
    week_memory: float = _p(0.18, "correlation of neighbouring weeks")
    weekday: tuple = _p((1.31, 1.25, 1.27, 1.27, 1.04, 0.38, 0.49), "weight of each day of the week, Monday to Sunday")
    cases: tuple = _p((("sigmoid", "2024-06-01", 6, .30), ("sigmoid", "2024-06-01", 24, .35), ("sigmoid", "2025-06-01", 18, .35),
                       ("sigmoid", "2025-12-01", 24, .45), ("bend", "2024-01-01", 12, .15), ("bend", "2024-10-01", 24, .25),
                       ("bend", "2025-06-01", 12, .40), ("bend", "2025-06-01", 36, .40)),
                      "the changes: curve, centre, width in months, and strength (added growth per year; for a bend, added per year and year)")


# --- an invented archive ---------------------------------------------------- #

_SYLLABLES = [a + b for a in "bcdfghjklmnprstvwz" for b in "aeiou"]


def _names(n: int, rng) -> np.ndarray:
    pick = lambda m: np.array(["".join(x).capitalize() for x in rng.choice(_SYLLABLES, (m, 3))])
    return np.char.add(np.char.add(rng.choice(pick(3000), n), " "), rng.choice(pick(60000), n))


def _days(kind: str, a: Assumptions, rng) -> np.ndarray:
    day = pd.date_range(START, END)
    mid = np.arange(len(a.per_day)) + 0.5
    year = (day - START).days.to_numpy() / 365.25
    rate = np.log(a.per_day)
    if kind == "calm":
        rate = np.where(mid < 20, rate, rate[19] + a.calm_growth * (mid - 19.5))
    lam = np.exp(np.interp(year, mid, rate) + rng.normal(0, a.day_noise, len(day))) * np.array(a.weekday)[day.dayofweek]
    return np.repeat(day.to_numpy(), rng.poisson(lam))


def world(kind: str, seed: int, a: Assumptions = Assumptions(), b: Planted = Planted()) -> pd.DataFrame:
    """One invented archive, in the form the tests expect. In this order:
    days of submission; people and their careers; who leads each paper; its
    other authors; who submits it; the cap; length, abstract and revisions."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of world: {kind}")
    rng, changed = np.random.default_rng([seed, list(KINDS).index(kind)]), kind != "calm"
    days = _days(kind, a, rng)
    n, year = len(days), (days - START.to_numpy()).astype("timedelta64[D]").astype(float) / 365.25
    effect = np.clip(year - 20, 0, 2) / 2 * changed                       # 0 until the end of 2024, 1 at the end of 2026

    # People: the number who start grows; most leave soon; output is very unequal.
    grid = np.linspace(-15, 22, 3000)
    w = np.exp(a.entry_growth * grid)
    start = np.sort(rng.choice(grid, a.people, p=w / w.sum()))
    stay = rng.random(a.people) < a.stayers
    leave = start + np.where(stay, rng.gamma(3, 6, a.people), rng.gamma(1.5, 1.6, a.people))
    output = np.exp(rng.normal(0, a.inequality, a.people)) * np.where(stay, 1.6, 1) * np.where(rng.random(a.people) < a.busy[0], a.busy[1], 1)
    group = np.arange(a.people) // a.group_size + rng.integers(-3, 4, a.people)
    readiness = rng.beta(*a.habit, a.people) ** 2
    name = _names(a.people, rng)

    # Who leads: drawn quarter by quarter among those active, by output.
    lead, quarter = np.empty(n, int), (year * 4).astype(int)
    for k in np.unique(quarter):
        t, here = k / 4 + 0.1, np.flatnonzero(quarter == k)
        p = output * ((start <= t) & (leave >= t))
        if changed and t > 20:
            p = p * np.where(start < 18.5, 1 + b.output * min(t - 20, 1.5), 1)
        lead[here] = rng.choice(a.people, len(here), p=p / p.sum())

    # How many authors, and who: the group first, then others who write at the time.
    solo = np.interp(year, [0, 20, 22], [.29, a.solo, b.solo if changed else a.solo - 2 * (.29 - a.solo) / 20])
    team = a.team[0] + (a.team[1] - a.team[0]) * np.clip(year / 20, 0, 1) - b.team * np.clip(year - 20.7, 0, 1.3) * changed
    size = np.minimum(np.where(rng.random(n) < solo, 1, 2 + rng.poisson(np.clip(team - 1.7, 0.2, None))), 12)
    member: dict[int, list[int]] = {}
    for i, g in enumerate(group):
        member.setdefault(int(g), []).append(i)
    authors, submitter = [], np.empty(n, int)
    for i in range(n):
        who = [int(lead[i])]
        if size[i] > 1:
            near = [j for j in member[int(group[lead[i]])] if j != lead[i] and start[j] <= year[i] + .5 and leave[j] >= year[i] - 1]
            if near:
                who += [int(j) for j in rng.choice(near, min(len(near), size[i] - 1), replace=False)]
            while len(who) < size[i]:
                j = int(lead[rng.integers(max(0, i - 4000), i + 1)])
                if j not in who or i < 50:
                    who.append(j)
            if rng.random() < a.lead_last:
                who = who[1:] + who[:1]
        authors.append(who)
        r = readiness[who]
        submitter[i] = who[0] if len(who) == 1 else who[int(rng.choice(len(who), p=r / r.sum()))]

    stamp = pd.to_datetime(days) + pd.to_timedelta(rng.integers(0, 86_400, n), unit="s")
    order = np.argsort(stamp.to_numpy(), kind="stable")
    stamp, days, year, effect, submitter = stamp[order], days[order], year[order], effect[order], submitter[order]
    authors = [authors[i] for i in order]
    if kind == "cap":
        used: dict = {}
        for i in np.flatnonzero(stamp >= pd.Timestamp("2026-10-01")):
            at = lambda j: (stamp[i].month, int(j))
            if used.get(at(submitter[i]), 0) >= 2 and rng.random() < b.obey:
                free = [j for j in authors[i] if used.get(at(j), 0) < 2]
                if free:
                    submitter[i] = rng.choice(free)
            used[at(submitter[i])] = used.get(at(submitter[i]), 0) + 1

    count = np.array([len(x) for x in authors])
    pages = np.exp(np.log(a.pages[0] + a.pages[1] * year + a.pages[2] * np.minimum(count, 8)) + rng.normal(0, a.pages[3], n) + b.pages * effect)
    words = np.exp(np.log(a.words[0] + a.words[1] * year) + rng.normal(0, a.words[2], n) * (1 - b.words_spread * effect) + b.words * effect)
    soon = rng.random(n) < a.revised[0] + a.revised[1] * year + b.revised * effect
    return pd.DataFrame({
        "published": stamp.tz_localize("UTC"),
        "day": pd.to_datetime(days), "authors": [list(name[x]) for x in authors], "n_person_authors": count,
        "is_collaboration": False, "is_primary": True, "submitter": name[submitter],
        "n_pages": np.where(rng.random(n) < a.pages_stated, np.maximum(pages.round(), 1), np.nan), "abstract_words": words.round(),
        "days_to_v2": np.where(soon, rng.uniform(1, 30, n), np.where(rng.random(n) < .4, 30 + rng.gamma(2, 90, n), np.nan))})


OTHERS = 0.36                                      # cross-listed papers for each one of the category itself


def _one_world(job: tuple[str, int]) -> pd.DataFrame:
    from .experiments import elsewhere, prepare, run
    logging.disable(logging.INFO)
    kind, seed = job
    w = world(kind, seed)
    # A part as large as the papers of other categories, for the test of PREDICTIONS.md.
    part = w.sample(frac=OTHERS, random_state=seed).sort_index().assign(is_primary=False)
    other = elsewhere(prepare(part, END), END)[1].reset_index()
    other["quantity"] += " (other categories)"
    return pd.concat([run(w, END)["tests"].reset_index(), other]).assign(world=kind, seed=seed)


# --- the date --------------------------------------------------------------- #

def _one_case(job: tuple[int, int]) -> dict:
    from .models import acceleration as A
    logging.disable(logging.INFO)
    c, (case, sims) = OnsetSetting(), job
    shape, centre, width, strength = c.cases[case]
    days = pd.date_range("2018-01-01", END)
    t = np.arange(len(days)) / A.YEAR
    at = (pd.Timestamp(centre) - days[0]).days / A.YEAR
    mean = c.level * np.exp(c.growth * t + strength * A._event_x(t, at, shape, width)) * np.array(c.weekday)[days.dayofweek]
    true = days[0] + pd.Timedelta(days=float(A._crossing(at, shape == "sigmoid", A._scale(width), np.array(strength))) * A.YEAR)
    spec = A.AccelSpec(sims=0, nuisance=A.nuisance_for_category("quant-ph"))
    rng, week = np.random.default_rng([100, case]), np.arange(len(days)) // 7
    err, in95, in50 = [], 0, 0
    for _ in range(sims):
        z = rng.normal(0, c.week_noise * np.sqrt(1 - c.week_memory ** 2), week[-1] + 1)
        for j in range(1, len(z)):
            z[j] += c.week_memory * z[j - 1]
        f = A.fit_series(pd.Series(rng.poisson(mean * np.exp(z[week])), index=days), spec)
        if f.onset is None:
            continue
        q = lambda p: f.posterior["onset"].iloc[int(np.searchsorted(f.posterior["cumulative"], p))]
        month = pd.offsets.MonthEnd(1)                                     # an onset names a month
        in95 += q(.025) <= true <= q(.975) + month
        in50 += q(.25) <= true <= q(.75) + month
        err.append((q(.5) - true).days / 30.4 + 0.5)
    k = max(len(err), 1)
    lo, med, hi = np.percentile(err, [25, 50, 75]) if err else (np.nan,) * 3
    return {"curve": shape, "centre": centre, "width_months": width, "strength": strength, "true_date": true.date(), "series": sims,
            "found_pct": 100 * len(err) / sims, "in_95_range_pct": 100 * in95 / k, "in_50_range_pct": 100 * in50 / k,
            "median_error_months": med, "error_q25": lo, "error_q75": hi}


# --- summary and report ------------------------------------------------------ #

def summary(w: pd.DataFrame) -> pd.DataFrame:
    """Per kind of world and quantity: how often each reading was given."""
    g = w.groupby(["quantity", "world"], sort=False)
    pct = lambda what: 100 * g["reading"].apply(lambda r: (r == what).mean())
    return pd.DataFrame({"worlds": g.size(), "as_expected_pct": pct("as expected"), "opposite_pct": pct("the opposite"), "changed_pct": pct("changed"),
                         "not_enough_data_pct": pct("not enough data"), "p_below_5pct": 100 * g["p"].apply(lambda p: (p < .05).mean()),
                         "median_value": g["value"].median(), "median_usual": g["usual"].median()})


def _table(t: pd.DataFrame) -> str:
    t = t.reset_index() if t.index.names != [None] else t
    show = lambda v: f"{v:.1f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + " --- |" * len(t.columns),
                      *("| " + " | ".join("" if isinstance(v, float) and np.isnan(v) else show(v) for v in r) + " |" for r in t.itertuples(index=False))])


def _parameters(c) -> str:
    return _table(pd.DataFrame([{"parameter": f"`{f.name}`", "value": str(getattr(c, f.name)), "meaning": f.metadata["text"]} for f in fields(c)]))


# What each test should do in each world.
SHOULD = {"calm": "Every quantity should be silent.",
          "tools": "The quantities about people and papers should speak; the three about the cap should be silent.",
          "cap": "Everything should speak. How often it does is the power of the test for effects of this size."}


def report(out: Path, worlds: pd.DataFrame | None, onset: pd.DataFrame | None) -> Path:
    from . import __version__
    from .experiments import EXPECTED, FOUND
    text = [f"# Calibration\n\nWritten by arxiv-trends {__version__}. All data here are invented; no real paper is used.\n"]
    if worlds is not None:
        s = summary(worlds)
        any_false = worlds[worlds["world"] == "calm"].groupby("seed")["reading"].apply(lambda r: r.isin(FOUND).any())
        text += ["## The tests of the submitter and the record\n", world.__doc__.replace("\n    ", " ") + "\n",
                 "Kinds of world:\n", *(f"- **{k}**: {v}. {SHOULD[k]}" for k, v in KINDS.items()),
                 "\n### Assumptions common to all worlds\n", _parameters(Assumptions()),
                 "\n### Planted effects (`tools` and `cap`)\n", " ".join(Planted.__doc__.split()) + "\n", _parameters(Planted()),
                 "\n### Results\n", "Shares of worlds, in per cent, by the reading after the correction for the number of tests. "
                 "`p_below_5pct` is before that correction. Values are in the units of the test (per cent or points).\n",
                 _table(s), f"\nCalm worlds with at least one false finding: {int(any_false.sum())} of {len(any_false)}.\n",
                 "What was expected of each quantity: " + "; ".join(f"`{k}` ({v[1]}) { {1: 'up', -1: 'down', 0: 'in either direction'}[v[2]]}" for k, v in EXPECTED.items()) + ".\n",
                 "`worlds.csv` holds every test of every world. To look at one: "
                 "`from arxiv_trends.calibration import world; papers = world(\"cap\", 3)`.\n"]
    if onset is not None:
        text += ["## The date of the change of growth\n", "A series of daily counts is drawn from a known smooth curve with weekly noise, and "
                 "goes through the same analysis as the real one. The true date is where the known curve stands five percentage points a year above its "
                 "old rate, the same definition as in the analysis. An error below zero means that the date came out too early.\n",
                 _parameters(OnsetSetting()), "\n### Results\n", _table(onset), ""]
    text += ["## What this does not show\n",
             "- The worlds contain only what was put into them. Habits that real people have and the invented ones lack can still fool a test.\n"
             "- Planted effects were chosen to be sensible, not measured. The power for a weaker effect is lower.\n"
             "- Names are unique here more often than in reality, where different people share one.\n"
             "- The assumptions were adjusted while the tests were being written, and a test that raised false alarms was made to abstain when it has "
             "few cases. The worlds with these seeds are therefore not entirely fresh; other seeds can be tried by changing `--worlds`.\n"
             "- Authors, submitter and record are always known here. In reality pages, for example, are stated only by some, and perhaps not by typical ones.\n"]
    path = Path(out) / "README.md"
    path.write_text("\n".join(text), encoding="utf-8")
    return path


def run(out: Path, n_worlds: int = 20, onset_sims: int = 400, workers: int | None = None) -> Path:
    """Everything, on all processors. ``0`` skips a part and keeps the results of an earlier run."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        if n_worlds:
            jobs, parts = [(k, s) for s in range(1, n_worlds + 1) for k in KINDS], []
            for i, r in enumerate(pool.map(_one_world, jobs), 1):
                parts.append(r)
                log.info("[%d/%d] world %s, seed %d", i, len(jobs), *jobs[i - 1])
            w = pd.concat(parts, ignore_index=True)
            w.round(5).to_csv(out / "worlds.csv", index=False)
            summary(w).round(2).to_csv(out / "summary.csv")
        if onset_sims:
            rows = []
            for r in pool.map(_one_case, [(i, onset_sims) for i in range(len(OnsetSetting().cases))]):
                rows.append(r)
                log.info("Date, %s centred on %s, %d months wide: done", r["curve"], r["centre"], r["width_months"])
            pd.DataFrame(rows).round(2).to_csv(out / "onset.csv", index=False)
    read = lambda f: pd.read_csv(out / f) if (out / f).exists() else None
    from .paperfigs import calibration as figure
    figure(out)
    return report(out, read("worlds.csv"), read("onset.csv"))
