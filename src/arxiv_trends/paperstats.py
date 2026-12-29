"""The numbers behind the written paper.

Each function answers one question of the text and returns a table; ``run``
writes them to ``paper/tables``. All year-on-year comparisons use twelve-month
windows ending on the last day of the data, so a year cut before its end is
never compared with a full one.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .authors import name_key
from .records import yearly as records_yearly

log = logging.getLogger(__name__)

SIZES = (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6+", 6, 10 ** 9))
ERAS = ((1996, 2000), (2000, 2006), (2006, 2016), (2016, 2023), (2023, 2026))


def window_year(days: pd.Series, end: pd.Timestamp) -> pd.Series:
    """Label Y for the twelve months ending on the anniversary of ``end`` in year Y."""
    after = (days.dt.month > end.month) | ((days.dt.month == end.month) & (days.dt.day > end.day))
    return days.dt.year + after.astype(int)


def _keys(papers: pd.DataFrame, strict: bool) -> list[list[str]]:
    return [[k for k in dict.fromkeys(name_key(a, strict=strict) for a in au) if k] for au in papers["authors"]]


def _named(papers: pd.DataFrame) -> pd.DataFrame:
    return papers[~papers["is_collaboration"].astype(bool)].sort_values("day")


def engine(papers: pd.DataFrame, end: pd.Timestamp, strict: bool = False) -> pd.DataFrame:
    """papers = people x papers per person / people per paper, per window."""
    p = _named(papers)
    y = window_year(p["day"], end).to_numpy()
    keys = _keys(p, strict)
    slots, people = {}, {}
    for yy, ks in zip(y, keys):
        slots[yy] = slots.get(yy, 0) + len(ks)
        people.setdefault(yy, set()).update(ks)
    n = pd.Series(y).value_counts().sort_index()
    t = pd.DataFrame({"papers": n, "people": {k: len(v) for k, v in people.items()}, "slots": slots})
    t["papers_per_person"] = t["slots"] / t["people"]
    t["team"] = t["slots"] / t["papers"]
    t.index.name = "window"
    return t


def engine_eras(t: pd.DataFrame, eras=ERAS) -> pd.DataFrame:
    """Share of the log growth between two windows due to each factor (sums to 100)."""
    rows = []
    for a, b in [*eras, (int(t.index[-1]) - 1, int(t.index[-1]))]:
        if a not in t.index or b not in t.index or (a, b) in [(r["from"], r["to"]) for r in rows]:
            continue
        A, B = t.loc[a], t.loc[b]
        g = np.log(B["papers"] / A["papers"])
        rows.append({"from": a, "to": b, "papers_from": int(A["papers"]), "papers_to": int(B["papers"]),
                     "growth_pct_per_year": 100 * np.expm1(g / (b - a)),
                     "people_pct": 100 * np.log(B["people"] / A["people"]) / g,
                     "papers_per_person_pct": 100 * np.log(B["papers_per_person"] / A["papers_per_person"]) / g,
                     "smaller_teams_pct": -100 * np.log(B["team"] / A["team"]) / g})
    return pd.DataFrame(rows)


def entrants(papers: pd.DataFrame, end: pd.Timestamp, strict: bool = True) -> pd.DataFrame:
    """Papers per window by who wrote them. ``solo_debut``: a single-author
    paper by someone with no earlier paper in the data; ``solo_later_debutant``:
    a later one by someone whose first paper was single-author;
    ``solo_established``: by someone who first appeared with co-authors."""
    p = _named(papers)
    first: dict[str, bool] = {}
    out = []
    for y, n, ks in zip(window_year(p["day"], end), p["n_person_authors"], _keys(p, strict)):
        new = [k for k in ks if k not in first]
        if n == 1 and ks:
            cls = "solo_debut" if new else "solo_later_debutant" if first[ks[0]] else "solo_established"
        elif not ks:
            cls = "unreadable_names"
        else:
            cls = "team_all_new" if len(new) == len(ks) else "team_some_new" if new else "team_established"
        out.append((y, cls))
        for k in new:
            first[k] = n == 1
    t = pd.DataFrame(out, columns=["window", "cls"]).groupby(["window", "cls"]).size().unstack(fill_value=0)
    t["papers"] = t.sum(axis=1)
    return t


def excess_by_size(papers: pd.DataFrame, end: pd.Timestamp, base: tuple[int, int] = (2016, 2023)) -> pd.DataFrame:
    """Papers above each group's own exponential trend over the ``base`` windows."""
    y = window_year(papers["day"], end)
    n = papers["n_person_authors"].where(~papers["is_collaboration"].astype(bool), 10 ** 6)
    yr = np.arange(base[0], base[1] + 1)
    rows = []
    for name, lo, hi in SIZES:
        c = y[(n >= lo) & (n <= hi)].value_counts().sort_index()
        b = np.polyfit(yr, np.log(c.reindex(yr).astype(float)), 1)
        for w in range(base[1] + 1, int(c.index.max()) + 1):
            e = float(np.exp(np.polyval(b, w)))
            rows.append({"window": w, "group": name, "papers": int(c.get(w, 0)), "expected": e,
                         "excess": c.get(w, 0) - e})
    t = pd.DataFrame(rows)
    t["share_of_excess_pct"] = 100 * t["excess"] / t.groupby("window")["excess"].transform("sum")
    return t


def tail(papers: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """People with many papers in a window (strict name keys: fewer false merges)."""
    p = _named(papers)
    rows = [(y, k, n == 1) for y, n, ks in zip(window_year(p["day"], end), p["n_person_authors"], _keys(p, True))
            for k in ks]
    long = pd.DataFrame(rows, columns=["window", "k", "solo"])
    per = long.groupby(["window", "k"]).size()
    solo = long[long["solo"]].groupby(["window", "k"]).size()
    g = lambda s: s.groupby(level=0)
    return pd.DataFrame({"people": g(per).size(), "with_10plus": g(per[per >= 10]).size(),
                         "with_20plus": g(per[per >= 20]).size(), "solo_people": g(solo).size(),
                         "solo_per_solo_person": g(solo).mean(), "solo_5plus": g(solo[solo >= 5]).size(),
                         "papers_by_solo_5plus": g(solo[solo >= 5]).sum()}).fillna(0)


def pairings(papers: pd.DataFrame, end: pd.Timestamp, memory_years: int = 5, max_authors: int = 20,
             mix: tuple[int, int] = (2018, 2022)) -> pd.DataFrame:
    """New co-author pairs: numbers, the share of papers with one, and that
    share at the fixed team-size mix of the ``mix`` windows."""
    from itertools import combinations
    p = _named(papers)
    mem = pd.Timedelta(days=int(365.25 * memory_years))
    seen: dict = {}
    rows = []
    for d, y, ks in zip(p["day"], window_year(p["day"], end), _keys(p, False)):
        if not 2 <= len(ks) <= max_authors:
            continue
        pr = list(combinations(sorted(ks), 2))
        new = sum(1 for q in pr if q not in seen or d - seen[q] > mem)
        for q in pr:
            seen[q] = d
        rows.append((y, len(ks), new > 0, new))
    q = pd.DataFrame(rows, columns=["window", "k", "any", "new"])
    q["size"] = pd.cut(q["k"], [1, 2, 3, 5, 10, max_authors], labels=["2", "3", "4-5", "6-10", "11-20"])
    by = q.groupby(["window", "size"], observed=False)["any"].mean().unstack()
    w = q[q["window"].between(*mix)]["size"].value_counts(normalize=True).reindex(by.columns).to_numpy()
    out = pd.DataFrame({"papers": q.groupby("window").size(), "papers_with_new": q.groupby("window")["any"].sum(),
                        "new_pairs": q.groupby("window")["new"].sum(),
                        "share": q.groupby("window")["any"].mean(), "share_fixed_mix": (by * w).sum(axis=1)})
    return out.join(by.add_prefix("share_"))


def christmas(daily: pd.Series, eras=((2005, 2014), (2015, 2022), (2023, 2025)), boot: int = 2000,
              seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weekday submissions around Christmas against an ordinary weekday (mean of
    24 Nov - 12 Dec and 15 Jan - 10 Feb, interpolated; before only, when the
    data end inside the season)."""
    s = daily[daily.index.dayofweek < 5].astype(float)
    bands = (("15-19 Dec", (12, 15), (12, 19)), ("20-23 Dec", (12, 20), (12, 23)), ("24-26 Dec", (12, 24), (12, 26)),
             ("27-31 Dec", (12, 27), (12, 31)), ("1-5 Jan", (1, 1), (1, 5)), ("6-10 Jan", (1, 6), (1, 10)),
             ("11-15 Jan", (1, 11), (1, 15)), ("16-20 Jan", (1, 16), (1, 20)))
    rows = []
    for y in range(max(eras[0][0], daily.index[0].year + 1), daily.index[-1].year + 1):
        a = s[f"{y}-11-24":f"{y}-12-12"].mean()
        after = s[f"{y + 1}-01-15":f"{y + 1}-02-10"]
        b = after.mean() if len(after) >= 15 else a
        t0, t1 = pd.Timestamp(y, 12, 3), pd.Timestamp(y + 1, 1, 28)
        r = {"season": y, "complete": len(after) >= 15}
        for name, (m0, d0), (m1, d1) in bands:
            yy = y + (m0 == 1)
            x = s[pd.Timestamp(yy, m0, d0):pd.Timestamp(yy, m1, d1)]
            if len(x) and x.index[-1] <= daily.index[-1] and pd.Timestamp(yy, m1, d1) <= daily.index[-1]:
                f = ((x.index - t0) / (t1 - t0)).to_numpy()
                r[name] = float((x.to_numpy() / (a * (b / a) ** f)).mean())
        rows.append(r)
    t = pd.DataFrame(rows).set_index("season")
    rng = np.random.default_rng(seed)
    out = []
    for lo, hi in eras:
        e = t.loc[lo:hi]
        for name, *_ in bands:
            v = e[name].dropna().to_numpy() if name in e else np.array([])
            if len(v):
                m = rng.choice(v, (boot, len(v))).mean(axis=1)
                out.append({"era": f"{lo}-{hi}", "band": name, "level": v.mean(), "lo": np.quantile(m, .025),
                            "hi": np.quantile(m, .975), "seasons": len(v)})
    return t, pd.DataFrame(out)


def announcements(papers_all: pd.DataFrame) -> pd.DataFrame:
    """Papers per announcement, rebuilt from submission times: arXiv closes
    each batch at 14:00 US Eastern, Monday to Friday. Holidays and moderation
    delays are not modelled. ``primary`` and ``listed`` (with cross-lists)."""
    et = pd.to_datetime(papers_all["published"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    b = (et + pd.Timedelta(hours=10)).dt.normalize()
    b = b + pd.to_timedelta(b.dt.dayofweek.map({5: 2, 6: 1}).fillna(0), unit="D")
    prim = papers_all["is_primary"].astype(bool)
    return pd.DataFrame({"primary": b[prim].value_counts(), "listed": b.value_counts()}).fillna(0).astype(int)\
        .sort_index().rename_axis("closes")


def onset_events(fit, candidates, category: str) -> pd.DataFrame:
    """For every candidate date: the weight of onsets on or before it. Near 0,
    the turn came later than the event; near 1, it came earlier (an event
    cannot start a turn that precedes it)."""
    po = fit.posterior
    rows = []
    for c in candidates:
        if not c.applies_to(category):
            continue
        w = float(po.loc[po["onset"] <= c.date, "weight"].sum())
        rows.append({"date": c.date.date(), "name": c.name, "kind": c.kind, "weight_onset_before": w,
                     "in_95_range": bool(fit.onset_lo <= c.date <= fit.onset_hi),
                     "in_50_range": bool(0.25 <= w <= 0.75)})
    return pd.DataFrame(rows)


def onset_robustness(papers_all: pd.DataFrame, daily: pd.Series, category: str, spec=None) -> pd.DataFrame:
    """The onset under other data and settings."""
    from .models.acceleration import AccelSpec, fit_series, nuisance_for_category
    spec = spec or AccelSpec(sims=500, seed=1)
    spec = replace(spec, nuisance=nuisance_for_category(category))
    ix, end = daily.index, daily.index[-1]
    cnt = lambda p: p.groupby("day").size().reindex(ix, fill_value=0)
    prim = papers_all[papers_all["is_primary"].astype(bool)]
    runs = [("headline", daily, spec), ("with cross-lists", cnt(papers_all), spec),
            ("not cross-listed to cs", cnt(prim[~prim["has_cs_listing"].astype(bool)]), spec),
            ("2 years before the window", daily, replace(spec, pre_years=2)),
            ("5 years before the window", daily, replace(spec, pre_years=5)),
            ("one annual harmonic", daily, replace(spec, harmonics=1)),
            ("no COVID or cap terms", daily,
             replace(spec, nuisance=tuple(n for n in spec.nuisance if n.kind == "window"))),
            ("no QIP terms", daily, replace(spec, nuisance=tuple(n for n in spec.nuisance if n.kind != "window")))]
    runs += [("centre allowed up to the end", daily, replace(spec, tail_months=0)),
             ("last year not searched", daily, replace(spec, tail_months=12))]
    runs += [(f"data to {e}", daily[:e], spec) for e in ("2025-06-30", "2025-12-31", "2026-06-30")
             if pd.Timestamp(e) < end]
    rows = []
    for name, s, sp in runs:
        f = fit_series(s, sp, name)
        r = {"run": name, "verdict": f.verdict, "false_alarm": f.false_alarm, "growth_before_pct": f.growth_before}
        if f.onset is not None:
            q = f.posterior["cumulative"].to_numpy()
            g = f.posterior["onset"].to_list()
            r |= {"onset": f.onset.date(), "lo95": f.onset_lo.date(), "hi95": f.onset_hi.date(),
                  "lo50": g[int(np.searchsorted(q, .25))].date(), "hi50": g[int(np.searchsorted(q, .75))].date(),
                  "second_turn_p": f.second.get("p")}
            for _, o in f.shape_onsets.iterrows():
                r[f"onset_{o['shape']}"] = o["onset"].date()
                r[f"growth_end_{o['shape']}_pct"] = o["growth_end_pct"]
        rows.append(r)
    return pd.DataFrame(rows)


def sizes(papers: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Percentage of papers by number of authors, per window."""
    n = papers["n_person_authors"].where(~papers["is_collaboration"].astype(bool), 10 ** 6)
    g = pd.cut(n, [0, 1, 2, 5, 10 ** 9], labels=["1", "2", "3-5", "6+"])
    return 100 * pd.crosstab(window_year(papers["day"], end).rename("window"), g, normalize="index")


# Upper end of the gain in output reported for authors who adopt language
# models (Kusumegi et al., Science 390, 1240 (2025)): +89.3%.
ONE_OFF_GAIN = 1.893


def _covered(p: pd.DataFrame, end: pd.Timestamp) -> bool:
    year = p[(p["sent"] < end) & (p["sent"] >= end - pd.DateOffset(years=1))]
    return len(year) > 0 and float((year["submitter"] != "").mean()) > 0.95


def outlook(papers: pd.DataFrame, end: pd.Timestamp, res: dict) -> dict:
    """The submission cap now and under a larger flood; forecasts from past
    years; a typical announcement under three continuations."""
    from . import projections as pj
    from . import submitters as sub
    p = papers.assign(sent=sub.sent(papers))
    p = p[p["sent"] < end + pd.Timedelta(days=1)]
    p = p[~p["is_collaboration"].astype(bool)].sort_values("sent").reset_index(drop=True)
    keys = _keys(p, True)
    out = {"cap_months": pj.over_cap(p, keys)}
    if "submitter" in papers and (papers["submitter"] != "").any():
        out["records"] = records_yearly(papers)
    e = res["engine_eras_strict_names"]
    last = e[e["to"] == end.year].iloc[-1]
    if end >= pj.CAP_START and last["growth_pct_per_year"] > 0:
        shares = {"people": last["people_pct"] / 100, "output": last["papers_per_person_pct"] / 100,
                  "team": last["smaller_teams_pct"] / 100}
        if min(shares.values()) >= 0:
            out["cap_under_growth"] = pj.cap_under_growth(p, keys, shares)
            if "submitter" in p and _covered(p, pj.CAP_START):
                # With the submitter put first, "first_author" is the rule as arXiv applies it.
                out["cap_under_growth_submitters"] = pj.cap_under_growth(p, sub.lead_keys(p, keys), shares)[["route", "first_author_pct"]] \
                    .rename(columns={"first_author_pct": "submitter_pct"})
    y = res["engine_loose_names"]["papers"]
    if len(y) > 12:
        out["hindcast"] = pj.hindcast(y).set_index("from")
        a = res["announcements"]["listed"]
        w = lambda k: a[(a.index > end - pd.DateOffset(years=k + 1)) & (a.index <= end - pd.DateOffset(years=k))]
        # Growth before the turn: windows up to 2023; excess over that trend now.
        t = pd.Series({end.year - k: w(k).sum() for k in range(0, 11)}).sort_index()
        before = t[t.index <= 2023]
        b = np.polyfit(before.index, np.log(before.astype(float)), 1)
        # The windows are centred half a year back; both are carried to the last day.
        now = float(t.iloc[-1] / t.iloc[-2])
        excess = float(t.iloc[-1] / np.exp(np.polyval(b, t.index[-1]))) * (now / np.exp(b[0])) ** 0.5
        out["mornings"] = pj.mornings(level=float(w(0).median()) * now ** 0.5, start=end,
                                      before=float(np.expm1(b[0])), now=now - 1,
                                      excess=excess, ceiling=ONE_OFF_GAIN)
        log.info("Outlook: listed papers grew %.1f%% a year before, %.1f%% now, %.2f times the old trend",
                 100 * np.expm1(b[0]), 100 * (now - 1), excess)
    return out


def run(out: Path, category: str, papers_all: pd.DataFrame, daily: pd.DataFrame, regimes=None, candidates=None, tests=None) -> dict:
    """``papers_all``: every listing with a ``day`` column; ``daily``: the
    analysed (primary) daily counts."""
    tdir = Path(out) / "paper" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    s = daily["papers"] if isinstance(daily, pd.DataFrame) else daily
    end = s.index[-1]
    pa = papers_all[(papers_all["day"] >= s.index[0]) & (papers_all["day"] <= end)]
    p = pa[pa["is_primary"].astype(bool)]
    res: dict[str, pd.DataFrame] = {}
    wd, we = s[s.index.dayofweek < 5], s[s.index.dayofweek >= 5]
    yr = pd.DataFrame({"papers": s.groupby(s.index.year).sum(), "per_day": s.groupby(s.index.year).mean(),
                       "per_weekday": wd.groupby(wd.index.year).mean(), "per_weekend_day": we.groupby(we.index.year).mean(),
                       "busiest_day": s.groupby(s.index.year).max()})
    res["yearly"] = yr.rename_axis("year")
    for strict, tag in ((False, "loose_names"), (True, "strict_names")):
        e = engine(p, end, strict)
        res[f"engine_{tag}"] = e
        res[f"engine_eras_{tag}"] = engine_eras(e).set_index("from")
        res[f"entrants_{tag}"] = entrants(p, end, strict)
    res["excess_by_size"] = excess_by_size(p, end).set_index("window")
    res["prolific"] = tail(p, end)
    res["pairings"] = pairings(p, end)
    res["christmas_seasons"], ch = christmas(s)
    res["christmas"] = ch.set_index("era")
    res["announcements"] = announcements(papers_all)
    res["daily"] = s.rename("papers").to_frame()
    res["sizes"] = sizes(p, end)
    res |= outlook(p, end, res) | (tests or {})
    if candidates and regimes is not None and regimes.main.onset is not None:
        res["onset_events"] = onset_events(regimes.main, candidates, category).set_index("date")
        res["onset_robustness"] = onset_robustness(pa, s, category).set_index("run")
    for name, t in res.items():
        t.round(4).to_csv(tdir / f"{name}.csv")
    log.info("Paper tables: %d in %s", len(res), tdir)
    return res
