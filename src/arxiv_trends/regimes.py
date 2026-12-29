"""Growth regimes: when growth changed, in which groups, and how it compares
with a control category. Builds the outcome series from the paper table,
runs :mod:`models.acceleration` on each, and matches the estimated onset
ranges against the packaged candidate dates."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .authors import name_key
from .candidates import Candidate, Topic, inside, topic_flags
from .config import COLLABORATION_PATTERN
from .models.acceleration import AccelFit, AccelSpec, fit_series, nuisance_for_category, summary

log = logging.getLogger(__name__)

GROUPS = (("single author", 1, 1), ("2-5 authors", 2, 5), ("6+ authors", 6, 10 ** 6))
MIN_TOPIC_PAPERS_PER_YEAR = 150


@dataclass
class RegimeResult:
    main: AccelFit
    groups: list[AccelFit] = field(default_factory=list)
    topics: list[AccelFit] = field(default_factory=list)
    control: AccelFit | None = None
    contrast: AccelFit | None = None
    control_name: str | None = None
    productivity: pd.DataFrame | None = None
    topic_counts: pd.DataFrame | None = None
    group_counts: pd.DataFrame | None = None

    def all_fits(self) -> list[AccelFit]:
        out = [self.main, *self.groups, *self.topics]
        out += [f for f in (self.control, self.contrast) if f is not None]
        return out


def _daily(days: pd.Series, mask, index: pd.DatetimeIndex) -> pd.Series:
    return days[mask].value_counts().reindex(index, fill_value=0).sort_index()


def group_series(papers: pd.DataFrame, index: pd.DatetimeIndex) -> dict[str, pd.Series]:
    """Daily counts by team size, counted in people (collaboration-name
    papers form their own group)."""
    collab = papers["is_collaboration"].astype(bool)
    n = papers["n_person_authors"]
    out = {}
    for label, lo, hi in GROUPS:
        out[label] = _daily(papers["day"], (~collab) & (n >= lo) & (n <= hi), index)
    if collab.sum() >= 50:
        out["collaborations"] = _daily(papers["day"], collab, index)
    return out


def topic_series(papers: pd.DataFrame, topics: list[Topic], index: pd.DatetimeIndex
                 ) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    flags = topic_flags(papers["title"], topics)
    series_, quarterly = {}, {}
    years = max((index[-1] - index[0]).days / 365.25, 1e-9)
    for tp in topics:
        m = flags[tp.name].to_numpy()
        s = _daily(papers["day"], m, index)
        quarterly[tp.name] = s.resample("QS").sum()
        if s.sum() / years >= MIN_TOPIC_PAPERS_PER_YEAR:
            series_[tp.name] = s
    q = pd.DataFrame(quarterly)
    q["all papers"] = _daily(papers["day"], np.ones(len(papers), bool), index).resample("QS").sum()
    return series_, q


def productivity(papers: pd.DataFrame) -> pd.DataFrame:
    """Per calendar year: active people (strict name keys), newcomers (first
    paper in the data), papers per active author, prolific authors."""
    import re
    collab_re = re.compile(COLLABORATION_PATTERN, re.IGNORECASE)
    rows = []
    for day, auths in zip(papers["day"], papers["authors"]):
        for a in auths:
            if collab_re.search(a):
                continue
            k = name_key(a, strict=True)
            if k:
                rows.append((day.year, k))
    long = pd.DataFrame(rows, columns=["year", "key"])
    if long.empty:
        return pd.DataFrame()
    first = long.groupby("key")["year"].transform("min")
    long["new"] = long["year"] == first
    per = long.groupby(["year", "key"]).size()
    p = papers.assign(year=papers["day"].dt.year)
    solo = (p["n_person_authors"] == 1) & ~p["is_collaboration"].astype(bool)
    out = pd.DataFrame({
        "papers": p.groupby("year").size(),
        "active_authors": per.groupby(level=0).size(),
        "newcomers": long[long["new"]].groupby("year")["key"].nunique(),
        "authorships_per_author": per.groupby(level=0).mean(),
        "authors_10plus": per[per >= 10].groupby(level=0).size(),
        "authors_20plus": per[per >= 20].groupby(level=0).size(),
        "single_author_share_pct": 100 * solo.groupby(p["year"]).mean(),
        "mean_people_per_paper": p.loc[~p["is_collaboration"].astype(bool)].groupby("year")["n_person_authors"].mean(),
    }).fillna(0)
    out["newcomer_share_pct"] = 100 * out["newcomers"] / out["active_authors"].replace(0, np.nan)
    out.index.name = "year"
    # The first year of the data has everyone as a newcomer: not meaningful.
    out.loc[out.index.min(), ["newcomers", "newcomer_share_pct"]] = np.nan
    return out


def run(papers: pd.DataFrame, daily: pd.DataFrame, category: str, candidates: list[Candidate],
        topics: list[Topic] | None = None, spec: AccelSpec | None = None,
        control: tuple[str, pd.DataFrame] | None = None) -> RegimeResult:
    """``topics``: None (the default) skips the title-topic analysis."""
    from dataclasses import replace
    spec = spec or AccelSpec()
    spec = replace(spec, nuisance=nuisance_for_category(category, spec.nuisance))
    lite = replace(spec, sims=min(spec.sims, 100))       # secondary series: lighter calibration
    index = daily.index
    papers = papers[(papers["day"] >= index[0]) & (papers["day"] <= index[-1])]
    main = fit_series(daily["papers"], spec, "all papers")
    main.candidates_inside = _inside(main, candidates, category)
    groups = [fit_series(s, lite, name) for name, s in group_series(papers, index).items()]
    for g in groups:
        g.candidates_inside = _inside(g, candidates, category)
    tser, tq = topic_series(papers, topics, index) if topics else ({}, None)
    tfits = []
    for name, s in tser.items():
        f = fit_series(s, lite, name)
        f.candidates_inside = _inside(f, candidates, category, topic=name)
        tfits.append(f)
    res = RegimeResult(main, groups, tfits, productivity=productivity(papers), topic_counts=tq,
                       group_counts=pd.DataFrame({k: v.resample("QS").sum()
                                                  for k, v in group_series(papers, index).items()}))
    if control is not None:
        cname, cdaily = control
        # Days the control's data do not reach are missing, not empty: compare over the overlap.
        seen = cdaily.index[cdaily["papers"].to_numpy() > 0]
        last = min(index[-1], seen[-1] - pd.Timedelta(days=1)) if len(seen) else index[-1]
        cix = index[index <= last]
        cd = cdaily["papers"].reindex(cix, fill_value=0)
        res.control = fit_series(cd, replace(spec, nuisance=nuisance_for_category(cname, AccelSpec().nuisance)), cname)
        res.control.candidates_inside = _inside(res.control, candidates, cname)
        res.contrast = fit_series(daily["papers"].loc[cix], spec, f"{category} relative to {cname}", log_ratio_to=cd)
        res.contrast.candidates_inside = _inside(res.contrast, candidates, category)
        res.control_name = cname
    return res


def _inside(f: AccelFit, candidates: list[Candidate], category: str, topic: str | None = None) -> list[Candidate]:
    if f.onset_lo is None:
        return []
    lo, hi = f.onset_lo, f.onset_hi
    found = inside(candidates, lo, hi, category)
    if topic is not None:
        found += inside(candidates, lo, hi, category, topic=topic)
    return found


def tables(res: RegimeResult, candidates: list[Candidate], out_tables, prefix: str = "") -> None:
    from pathlib import Path
    from .candidates import candidates_table
    out_tables = Path(out_tables)
    out_tables.mkdir(parents=True, exist_ok=True)
    summary(res.all_fits()).to_csv(out_tables / f"{prefix}growth_regimes.csv", index=False)
    rows = []
    for f in res.all_fits():
        if f.curves is not None and len(f.curves):
            rows.append(f.curves.assign(series=f.name))
    if rows:
        pd.concat(rows).to_csv(out_tables / f"{prefix}growth_regime_curves.csv", index=False)
    so = [f.shape_onsets.round({"delta_ic": 2, "weight": 3, "growth_before_pct": 1, "growth_end_pct": 1}).assign(series=f.name) for f in res.all_fits() if len(f.shape_onsets)]
    if so:
        pd.concat(so).to_csv(out_tables / f"{prefix}growth_regime_onsets_by_shape.csv", index=False)
    po = [f.posterior.round({"weight": 5, "cumulative": 5}).assign(series=f.name) for f in res.all_fits() if len(f.posterior)]
    if po:
        pd.concat(po).to_csv(out_tables / f"{prefix}growth_regime_onset_weights.csv", index=False)
    second = [{"series": f.name, **f.second} for f in res.all_fits() if f.second]
    if second:
        pd.DataFrame(second).to_csv(out_tables / f"{prefix}growth_regime_second_turn.csv", index=False)
    prof = [f.profile.assign(series=f.name) for f in res.all_fits() if f.profile is not None and len(f.profile)]
    if prof:
        pd.concat(prof).to_csv(out_tables / f"{prefix}growth_regime_profiles.csv", index=False)
    if res.productivity is not None and len(res.productivity):
        res.productivity.round(3).to_csv(out_tables / f"{prefix}productivity_yearly.csv")
    if res.topic_counts is not None:
        res.topic_counts.to_csv(out_tables / f"{prefix}topics_quarterly.csv", index_label="quarter")
    if res.group_counts is not None:
        res.group_counts.to_csv(out_tables / f"{prefix}team_size_groups_quarterly.csv", index_label="quarter")
    candidates_table(candidates).to_csv(out_tables / "candidate_dates.csv", index=False)
