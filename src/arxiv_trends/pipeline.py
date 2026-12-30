"""Stage orchestration. Each stage reads what earlier stages wrote, so any
stage can be rerun alone on an existing output folder."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import addon, checks, series
from .config import (ARXIV_START, ARXIV_TZ, DEFAULT_CATEGORY, DEFAULT_CONTACT,
                     DEFAULT_PAGE_SIZE, IMPLEMENTED_STAGES, PIPELINE_STAGES,
                     PROVISIONAL_DAYS, ARXIV_API_URL, MIN_REQUEST_INTERVAL_S)
from .fetch import ArxivClient
from .manifest import write_manifest
from .records import OAI_START, OAI_URL, RecordCache, attach
from .store import MonthCache, latest_fetch, statuses_frame

log = logging.getLogger(__name__)


def last_complete_day(now: datetime | None = None) -> date:
    """Yesterday in US Eastern time: the latest day worth asking for. Which of
    the days received are really complete is read off the data, see
    :func:`last_full_day`."""
    now = now or datetime.now(timezone.utc)
    return pd.Timestamp(now).tz_convert(ARXIV_TZ).date() - timedelta(days=1)


def last_full_day(cache: MonthCache, end: date, settled: int = 10) -> date:
    """The last day up to ``end`` whose papers are all announced.

    arXiv shows a paper once it is announced, and every announcement ends at a
    14:00 US Eastern cut-off. So the day of the last visible paper is cut short,
    and all days before it are full, however few papers a holiday brings. Days that were
    ``settled`` days old when the data were fetched need no such care."""
    fetched = latest_fetch(cache, end.replace(day=1), end)
    if fetched is None or date.fromisoformat(fetched) - end > timedelta(days=settled):
        return end
    seen = cache.load_range(end - timedelta(days=30), date.fromisoformat(fetched))["published"].max()
    if pd.isna(seen):
        return end
    return min(end, seen.tz_convert(ARXIV_TZ).date() - timedelta(days=1))


@dataclass
class RunConfig:
    category: str = DEFAULT_CATEGORY
    start: date = ARXIV_START
    end: date = field(default_factory=last_complete_day)
    listing: str = "primary"
    day: str = "et"
    control: str | None = None
    window_days: int = 365
    stages: tuple[str, ...] = PIPELINE_STAGES
    offline: bool = False
    cache_dir: Path = Path("cache")
    out_dir: Path | None = None
    seed: int = 20261216
    contact: str = DEFAULT_CONTACT
    api_url: str = ARXIV_API_URL
    page_size: int = DEFAULT_PAGE_SIZE
    min_interval: float = MIN_REQUEST_INTERVAL_S
    bootstrap_n: int = 200
    max_harmonics: int = 6
    events_file: Path | None = None
    events_mode: str = "add"
    placebo_n: int = 200
    event_sims: int = 100
    event_robustness: bool = True
    figure_style: str = "report"       # "report" (wide + square, headline titles) or "paper" (captions)
    addons: tuple[str, ...] = ()       # outputs of a private folder, see addon.py
    paper: bool = False                # tables behind the written paper (paper/tables) and its own figures (paper/figures)
    candidates_file: Path | None = None        # extra (or replacement) candidate dates
    candidates_mode: str = "add"
    topics_file: Path | None = None
    topic_analysis: bool = False               # title topics (off by default)
    regime_search: tuple[str, str | None] = ("2021-01-01", None)
    regime_sims: int = 200
    oai_url: str = OAI_URL
    _allow_fast: bool = False          # tests only

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.out_dir = Path(self.out_dir) if self.out_dir is not None else None
        for f in ("candidates_file", "topics_file", "events_file"):
            v = getattr(self, f, None)
            if v is not None and not isinstance(v, Path):
                setattr(self, f, Path(v))
        self.stages = tuple(self.stages)

    def resolved_out_dir(self) -> Path:
        return self.out_dir or Path("output") / f"{self.category}_{self.start}_{self.end}"


@dataclass
class RunResult:
    out_dir: Path
    papers: pd.DataFrame
    daily: pd.DataFrame
    flags: pd.DataFrame
    stages_run: list[str]
    stages_skipped: dict[str, str]
    extras: dict = field(default_factory=dict)


def _client(cfg: RunConfig) -> ArxivClient | None:
    if cfg.offline:
        return None
    return ArxivClient(api_url=cfg.api_url, contact=cfg.contact,
                       min_interval=cfg.min_interval, allow_fast=cfg._allow_fast)


def _with_records(cfg: RunConfig, category: str, client, papers: pd.DataFrame, flags: list[dict], data_dir: Path):
    """The second source: submitter, versions, length and licence of each paper."""
    cache = RecordCache(cfg.cache_dir, category)
    cache.url = cfg.oai_url
    if "fetch" in cfg.stages and client is not None:
        status = statuses_frame(cache.ensure(max(cfg.start, OAI_START), datetime.now(timezone.utc).date(), client))
        status.to_csv(data_dir / "fetch_status_records.csv", index=False)
        flags += checks.check_months(status)
    papers = attach(papers, cache.table())
    known = 100 * float((papers["submitter"] != "").mean()) if len(papers) else 100.0
    log.info("Submitter known for %.1f%% of the papers", known)
    if known < 99:
        flags.append({"kind": "records-missing", "where": "fetch", "severity": "warning",
                      "detail": f"submitter known for {known:.1f}% of the papers"
                                + ("; run once without --offline to fetch the rest" if cfg.offline else "")})
    return papers


def _run_category(cfg: RunConfig, category: str, client, out: Path, tag: str):
    """fetch + series for one category; returns (papers, daily, flags)."""
    cache = MonthCache(cfg.cache_dir, category)
    flags: list[dict] = []
    data_dir = out / "data"
    if "fetch" in cfg.stages:
        status = statuses_frame(cache.ensure(cfg.start, cfg.end, client, offline=cfg.offline,
                                             page_size=cfg.page_size))
        status.to_csv(data_dir / f"{tag}fetch_status.csv", index=False)
        flags += checks.check_months(status)
    papers_all = cache.load_range(cfg.start, cfg.end)
    if not tag:                                    # not needed for the control category
        papers_all = _with_records(cfg, category, client, papers_all, flags, data_dir)
    papers = series.with_days(papers_all, cfg.day, cfg.start, cfg.end)
    flags += checks.check_papers(papers)
    ref = checks.reference_comparison(papers, category)
    if len(ref):
        ref.to_csv(data_dir / f"{tag}reference_totals.csv", index=False)
    selected = series.filter_listing(papers, cfg.listing)
    daily = series.daily_counts(selected, cfg.start, cfg.end, cfg.day)
    daily = series.add_rolling(daily, windows=sorted({7, 30, cfg.window_days}))
    daily = series.mark_provisional(daily, PROVISIONAL_DAYS)
    full = last_full_day(cache, cfg.end)
    if full < cfg.end:
        flags.append({"kind": "not-announced-yet", "where": "series", "severity": "info",
                      "detail": f"the data end on {full}: later days were not fully announced when fetched"})
        daily, selected = daily[:pd.Timestamp(full)], selected[selected["day"] <= pd.Timestamp(full)]
    if len(papers):
        first = selected["day"].min() if len(selected) else None
        log.info("%s: %d papers in range (%d with listing=%s); first paper on %s",
                 category, len(papers), len(selected), cfg.listing, first.date() if first is not None else "n/a")
    return papers, selected, daily, flags, ref


def run(cfg: RunConfig) -> RunResult:
    if cfg.end < cfg.start:
        raise ValueError("end date is before start date")
    unknown = set(cfg.stages) - set(PIPELINE_STAGES)
    if unknown:
        raise ValueError(f"unknown stages: {sorted(unknown)}")
    out = cfg.resolved_out_dir()
    for sub in ("data", "tables", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    client = _client(cfg)
    stages_run, skipped = [], {}
    papers, selected, daily, flags, ref = _run_category(cfg, cfg.category, client, out, "")
    stages_run += [s for s in ("fetch", "series") if s in cfg.stages]
    if "series" in cfg.stages or "fetch" in cfg.stages:
        # Paper table stored without the list columns flattened: parquet keeps lists.
        papers.to_parquet(out / "data" / "papers.parquet", index=False)
        daily.to_csv(out / "data" / "daily.csv", index_label="day")
        series.monthly_counts(papers).to_csv(out / "data" / "monthly_by_listing.csv", index_label="month")

    extras: dict = {}
    if cfg.control:
        c_papers, c_sel, c_daily, c_flags, _ = _run_category(cfg, cfg.control, client, out, "control_")
        c_daily.to_csv(out / "data" / "control_daily.csv", index_label="day")
        flags += [{**f, "where": f"{cfg.control}: {f['where']}"} for f in c_flags]
        extras["control"] = (cfg.control, c_daily, c_sel)

    daily = trim_leading_zeros(daily)
    selected = selected[(selected["day"] >= daily.index[0]) & (selected["day"] <= daily.index[-1])] \
        if len(daily) else selected
    if "describe" in cfg.stages:
        _stage("describe", lambda: _describe(cfg, daily, out, extras), stages_run, skipped, flags)
    if "seasonal" in cfg.stages:
        _stage("seasonal", lambda: _seasonal(cfg, daily, selected, out, extras, flags),
               stages_run, skipped, flags)
    if "authors" in cfg.stages:
        _stage("authors", lambda: _authors(cfg, selected, out, extras, flags), stages_run, skipped, flags)
    if "regimes" in cfg.stages:
        _stage("regimes", lambda: _regimes(cfg, daily, selected, out, extras, flags), stages_run, skipped, flags)
    if "events" in cfg.stages:
        _stage("events", lambda: _events(cfg, daily, papers, out, extras, flags), stages_run, skipped, flags)

    if "authors" in cfg.stages and "submitter" in papers and (papers["submitter"] != "").any() and len(daily):
        def _tests():
            from .experiments import run as run_tests
            known = (papers["submitter"] != "").groupby(papers["day"]).mean()       # the records may reach less far
            end = min(daily.index[-1], known.index[known >= 0.95][-1])
            extras["tests"] = run_tests(papers[papers["day"] >= daily.index[0]], end)
            for name, t in extras["tests"].items():
                t.round(4).to_csv(out / "tables" / f"{name if name.startswith('test') else 'record_' + name}.csv")
        _stage("tests", _tests, stages_run, skipped, flags)

    if cfg.paper:
        def _paper():
            from .paperstats import run as paper_run
            extras["paper"] = paper_run(out, cfg.category, papers, daily, extras.get("regimes"), extras.get("candidates"),
                                        extras.get("tests"))
            from .paperfigs import make_all as paper_figures
            paper_figures(out)
        _stage("paper", _paper, stages_run, skipped, flags)

    if "regimes" in extras and extras["regimes"].main.onset is not None:
        m = extras["regimes"].main
        if "event_markers" not in extras:
            from .figures.descriptive import default_events
            extras["event_markers"] = list(default_events())
        extras["event_markers"] = list(extras["event_markers"]) + [("Growth turns", m.onset, m.shape)]

    if {"describe", "seasonal", "authors", "regimes", "events"} & set(stages_run):
        from .figures import style as st
        st.set_mode(cfg.figure_style)
        try:
            from .figures.descriptive import Context, make_all
            ctx = Context(cfg.category, cfg.listing, cfg.day, str(cfg.start if len(daily) == 0 else daily.index[0].date()),
                          str(cfg.end if len(daily) == 0 else daily.index[-1].date()), latest_fetch(MonthCache(cfg.cache_dir, cfg.category), cfg.start, cfg.end)
                          or date.today().isoformat(), events=tuple(extras.get("event_markers", ())))
            extras["figures"], fctx, fdaily, fextras = make_figures(out, ctx, daily, extras)
            log.info("Wrote %d figure files", len(extras["figures"]))
            made = extras["addons"] = {}
            for name in cfg.addons:
                try:
                    made[name] = addon.load().OUTPUTS[name](out, {
                        "ctx": ctx, "daily": daily, "papers": selected, "extras": extras,
                        "shown_ctx": fctx, "shown_daily": fdaily, "shown_extras": fextras})
                    log.info("Wrote %d %s files", len(made[name]), name)
                except Exception as exc:
                    log.exception("%s output failed", name)
                    flags.append({"kind": f"{name}-failed", "where": name, "detail": str(exc), "severity": "error"})
        except Exception as exc:
            log.exception("Figures failed")
            flags.append({"kind": "figures-failed", "where": "figures", "detail": str(exc), "severity": "error"})
        finally:
            st.set_mode("report")

    if "report" in cfg.stages and len(daily):
        def _report():
            from .report import build
            extras["report"] = build(out, cfg, daily, selected, extras, flags, stages_run, skipped)
        _stage("report", _report, stages_run, skipped, flags)

    for stage in cfg.stages:
        if stage not in IMPLEMENTED_STAGES:
            skipped[stage] = "not implemented yet (later development stage)"
    for s, why in skipped.items():
        log.info("Stage %s skipped: %s", s, why)

    flags_df = pd.DataFrame(flags, columns=["kind", "where", "detail", "severity"])
    flags_df.to_csv(out / "flags.csv", index=False)
    args = {k: (str(v) if isinstance(v, (Path, date)) else v) for k, v in asdict(cfg).items()
            if not k.startswith("_")}
    write_manifest(out / "run_manifest.json", args, papers, stages_run, skipped,
                   extra={"api_requests": client.requests_made if client else 0})
    log.info("Run complete -> %s (%d flags)", out, len(flags_df))
    return RunResult(out, selected, daily, flags_df, stages_run, skipped, extras)


def trim_leading_zeros(daily: pd.DataFrame, min_gap: int = 60) -> pd.DataFrame:
    """Drop a leading stretch of empty days longer than ``min_gap`` (the range
    starts before the category's first paper, e.g. ``--start archive``)."""
    nz = np.flatnonzero(daily["papers"].to_numpy() > 0)
    if len(nz) and nz[0] > min_gap:
        log.info("Analysis starts at the first paper, %s (%d empty days before it dropped)",
                 daily.index[nz[0]].date(), nz[0])
        return daily.iloc[nz[0]:]
    return daily


def make_figures(out, ctx, daily, extras):
    """All report figures, drawn from a view that starts where the series has
    settled (see figures.display). Returns (files, ctx, daily, extras) of the view."""
    from dataclasses import replace
    from .figures.descriptive import make_all
    from .figures.display import figure_view
    fdaily, fextras, d0 = figure_view(daily, extras)
    fctx = replace(ctx, start=str(fdaily.index[0].date())) if len(fdaily) else ctx
    files = make_all(out, fctx, fdaily, fextras)
    if "authorship" in fextras:
        from .figures.authorship import make_all as make_authorship
        files += make_authorship(out, fctx, fextras["authorship"])
    if "regimes" in fextras:
        from .figures.regimes import make_all as make_regimes
        files += make_regimes(out, fctx, fextras["regimes"], fextras.get("candidates"), fdaily, fextras)
    if "event_results" in fextras:
        from .figures.events import make_all as make_events
        files += make_events(out, fctx, fextras["event_results"], fextras["breaks"], fdaily)
    if extras.get("christmas"):
        from .figures.christmas import make_all as make_christmas
        files += make_christmas(out, fctx, extras["christmas"])
    if extras.get("tests"):
        from .figures.tests import make_all as make_tests
        files += make_tests(out, fctx, extras["tests"])
    if d0 > daily.index[0]:
        extras["display_start"] = d0
    return files, fctx, fdaily, fextras


class StageSkipped(Exception):
    """Raised by a stage that cannot run on this range; the message says why."""


def _stage(name, fn, stages_run, skipped, flags) -> None:
    try:
        fn()
        stages_run.append(name)
    except StageSkipped as exc:
        skipped[name] = str(exc)
    except Exception as exc:                       # degrade gracefully, keep the run going
        log.exception("Stage %s failed", name)
        skipped[name] = f"failed: {exc}"
        flags.append({"kind": "stage-failed", "where": name, "detail": str(exc), "severity": "error"})


def _describe(cfg: RunConfig, daily: pd.DataFrame, out: Path, extras: dict) -> None:
    from .describe import weekday_structure
    if len(daily) < 7 * 9:
        raise StageSkipped(f"weekday structure needs at least 9 weeks; range has {len(daily)} days")
    ws = weekday_structure(daily)
    ws.to_csv(out / "tables" / "weekday_structure.csv")
    extras["weekday_structure"] = ws
    from . import christmas
    extras["christmas"] = res = christmas.run(daily["papers"])
    for name in ("years", "days", "growth", "test") if res else ():
        res[name].round(4).to_csv(out / "tables" / f"christmas_{name}.csv", index=name != "days")


def _seasonal(cfg: RunConfig, daily: pd.DataFrame, papers: pd.DataFrame, out: Path,
              extras: dict, flags: list) -> None:
    import json
    from .describe import mstl_check
    from .models.seasonal import MIN_DAYS, fit_seasonal, is_business
    from .outliers import catalogue, recurring
    if len(daily) < MIN_DAYS:
        raise StageSkipped(f"seasonal model needs at least {MIN_DAYS} days; range has {len(daily)}")
    res = fit_seasonal(daily, max_harmonics=cfg.max_harmonics, n_boot=cfg.bootstrap_n, seed=cfg.seed)
    t = out / "tables"
    comp = res.components
    mdf, mstl = mstl_check(daily, comp["trend"], is_business(daily.index))
    if len(mdf):
        comp["mstl_trend"] = mdf.get("mstl_trend_rescaled", mdf["mstl_trend"])
    res.summary["mstl_check"] = mstl
    comp.to_csv(t / "seasonal_components.csv", index_label="day")
    res.selection.to_csv(t / "model_selection.csv", index=False)
    res.weekday_profile.to_csv(t / "weekday_profile.csv")
    if len(res.annual_profile):
        res.annual_profile.to_csv(t / "annual_profile.csv", index_label="day_of_year")
    res.calendar_effects.to_csv(t / "calendar_effects.csv", index=False)
    cat = catalogue(comp, papers)
    cat.to_csv(t / "outliers.csv", index=False)
    rec = recurring(cat)
    rec.to_csv(t / "recurring_anomalies.csv", index=False)
    (t / "seasonal_summary.json").write_text(json.dumps(res.summary, indent=2, default=_json_default),
                                             encoding="utf-8")
    s = res.summary
    if not s["seasonal_factor_mean_ok"]:
        flags.append({"kind": "model-check", "where": "seasonal",
                      "detail": f"seasonal factors deviate from a yearly mean of 1 by {s['seasonal_factor_mean_max_dev_pct']:.2f}%",
                      "severity": "warning"})
    if not s["adjusted_vs_raw_ok"]:
        flags.append({"kind": "model-check", "where": "seasonal",
                      "detail": f"adjusted vs raw yearly totals differ by {s['adjusted_vs_raw_max_abs_z']:.1f} noise SDs "
                                f"(threshold {s['adjusted_vs_raw_z_threshold']:.1f}); see seasonal_summary.json",
                      "severity": "info"})
    if mstl.get("comparable") and not mstl.get("agrees"):
        flags.append({"kind": "model-check", "where": "seasonal",
                      "detail": f"MSTL trend differs from model trend by {mstl['p95_abs_diff_pct']:.1f}% (95th pct)",
                      "severity": "warning"})
    for _, r in cat[cat["tier"] == "strong"].head(25).iterrows():
        flags.append({"kind": "outlier-episode", "where": f"{r['start']}..{r['end']}",
                      "detail": f"{r['sign']}: observed {r['observed']} vs expected {r['expected']}; {r['title_words']}",
                      "severity": "info"})
    for note in s["capabilities"]["notes"]:
        flags.append({"kind": "model-scope", "where": "seasonal", "detail": note, "severity": "info"})
    extras.update(seasonal=res, outliers=cat, recurring=rec)


def _authors(cfg: RunConfig, papers: pd.DataFrame, out: Path, extras: dict, flags: list) -> None:
    import json
    from .authors import run_authorship
    if len(papers) < 200:
        raise StageSkipped(f"authorship analysis needs at least 200 papers; range has {len(papers)}")
    span_months = (papers["day"].max().to_period("M") - papers["day"].min().to_period("M")).n + 1
    if span_months < 12:
        raise StageSkipped(f"authorship analysis needs at least 12 months; range has {span_months}")
    res = run_authorship(papers, weekends=cfg.day != "arxiv-cycle", seed=cfg.seed)
    t = out / "tables"
    res.monthly.to_csv(t / "authorship_monthly.csv")
    res.monthly_strict.to_csv(t / "authorship_monthly_strict_names.csv")
    if len(res.quarterly):
        res.quarterly.to_csv(t / "authorship_quarterly.csv")
    res.pairs.to_csv(t / "new_pairings_monthly.csv")
    if len(res.cohorts):
        res.cohorts.to_csv(t / "author_cohorts.csv")
    if res.team_model is not None:
        res.team_model.grid.to_csv(t / "team_size_model.csv")
    if res.quantiles is not None:
        res.quantiles.to_csv(t / "team_size_percentiles.csv")
    res.group_shares.to_csv(t / "team_size_shares_quarterly.csv")
    res.yearly_groups.to_csv(t / "papers_by_team_size_yearly.csv")
    if res.cohort_stream is not None:
        res.cohort_stream.to_csv(t / "active_authors_by_generation.csv")
    if res.weekend is not None:
        res.weekend.to_csv(t / "weekend_share_by_team_size.csv")
    (t / "authorship_summary.json").write_text(json.dumps(res.summary, indent=2, default=_json_default),
                                               encoding="utf-8")
    if not res.summary["name_matching_robust"]:
        g = res.summary["active_author_growth_per_year"]
        flags.append({"kind": "name-matching", "where": "authors",
                      "detail": f"active-author growth differs between loose ({g['loose']:.3f}/yr) and strict "
                                f"({g['strict']:.3f}/yr) name matching; read community measures with care",
                      "severity": "warning"})
    for note in res.summary["notes"]:
        flags.append({"kind": "method-note", "where": "authors", "detail": note, "severity": "info"})
    extras["authorship"] = res


def _regimes(cfg: RunConfig, daily: pd.DataFrame, papers: pd.DataFrame, out: Path, extras: dict,
             flags: list) -> None:
    from dataclasses import replace
    from . import regimes
    from .candidates import load_candidates, load_topics
    from .models.acceleration import AccelSpec, VERDICT
    from .models.events import Nuisance as EventNuisance
    if len(daily) < 4 * 365:
        raise StageSkipped(f"the growth-regime analysis needs at least four years; range has {len(daily)} days")
    cands = load_candidates(cfg.candidates_file, cfg.candidates_mode)
    topics = load_topics(cfg.topics_file) if (cfg.topic_analysis or cfg.topics_file) else None
    spec = AccelSpec(search_start=cfg.regime_search[0], search_end=cfg.regime_search[1],
                     sims=cfg.regime_sims, seed=cfg.seed)
    if pd.Timestamp(spec.search_start) - pd.DateOffset(years=2) < daily.index[0]:
        spec = replace(spec, search_start=str((daily.index[0] + pd.DateOffset(years=2)).date()))
    control = None
    if "control" in extras:
        name, cdaily, _ = extras["control"]
        control = (name, cdaily)
    res = regimes.run(papers, daily, cfg.category, cands, topics, spec, control)
    extras["regimes"] = res
    extras["candidates"] = cands
    regimes.tables(res, cands, out / "tables")
    m = res.main
    if m.verdict == VERDICT["change"]:
        extras["regime_nuisance"] = [EventNuisance(m.best_onset, m.shape, m.width_months)]
    log.info("Growth regimes: %s (%s, onset %s)", m.verdict, m.shape, m.onset.date() if m.onset is not None else "-")


def _events(cfg: RunConfig, daily: pd.DataFrame, papers: pd.DataFrame, out: Path, extras: dict,
            flags: list) -> None:
    import json
    from .models.events import ScreenConfig, screen_events, summary_table
    from .models.eventspec import resolve_events, to_dict
    if len(daily) < 2 * 365:
        raise StageSkipped(f"event screening needs at least two years; range has {len(daily)} days")
    events = resolve_events(cfg.events_file, cfg.events_mode)
    cache: dict = {}

    def variant_daily(listing: str, day: str | None) -> pd.DataFrame:
        key = (listing, day or cfg.day)
        if key not in cache:
            p = series.with_days(papers, key[1], cfg.start, cfg.end)
            d = series.daily_counts(series.filter_listing(p, listing), cfg.start, cfg.end, key[1])
            cache[key] = trim_leading_zeros(d)
        return cache[key]

    outlier_days = set()
    cat = extras.get("outliers")
    if cat is not None and len(cat):
        for _, r in cat[cat["tier"] == "strong"].iterrows():
            outlier_days.update(pd.date_range(r["start"], r["end"], freq="D"))
    scfg = ScreenConfig(placebo_n=cfg.placebo_n, sims=cfg.event_sims, robustness=cfg.event_robustness,
                        seed=cfg.seed)
    results, breaks = screen_events(daily, events, scfg, variant_daily, outlier_days,
                                    extra_nuisance=extras.get("regime_nuisance"))
    t = out / "tables"
    summ = summary_table(results)
    summ.to_csv(t / "events_summary.csv", index=False)

    def stack(attr, extra=None):
        frames = []
        for r in results:
            df = getattr(r, attr) if extra is None else extra(r)
            if df is not None and len(df):
                frames.append(df.assign(event=r.spec.name))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    stack("shapes").to_csv(t / "event_shapes.csv", index=False)
    stack("placebo").to_csv(t / "event_placebos.csv", index=False)
    stack("secondary").to_csv(t / "event_secondary_outcomes.csv", index=False)
    stack("robustness").to_csv(t / "event_robustness.csv", index=False)
    stack(None, lambda r: pd.DataFrame([{k: v for k, v in f.items() if k != "path"} for f in r.forecasts])
          ).to_csv(t / "event_forecasts.csv", index=False)
    stack(None, lambda r: pd.DataFrame(r.sensitivity)).to_csv(t / "event_sensitivity_dates.csv", index=False)
    stack("search_profile").to_csv(t / "event_date_search.csv", index=False)
    breaks.to_csv(t / "break_dates.csv", index=False)
    (t / "events_summary.json").write_text(json.dumps({
        "events": [to_dict(e) for e in events],
        "results": summ.to_dict(orient="records"),
        "smallest_detectable": {r.spec.name: r.mde for r in results if r.mde},
        "method": {"placebo_n": cfg.placebo_n, "simulations": cfg.event_sims,
                   "robustness": cfg.event_robustness}}, indent=2, default=_json_default), encoding="utf-8")
    for _, r in summ.iterrows():
        flags.append({"kind": "event-verdict", "where": r["event"],
                      "detail": f"{r['verdict']}" + (f": {r['excess_pct']:+.1f}% "
                                                    f"[{r['excess_lo_pct']:+.1f}, {r['excess_hi_pct']:+.1f}], "
                                                    f"placebo p = {r['p_placebo']:.3f}" if pd.notna(r["excess_pct"]) else "")
                      + (f" ({r['reason']})" if r["reason"] else ""), "severity": "info"})
        if pd.notna(r["false_alarm_rate"]) and r["false_alarm_rate"] > 0.10:
            flags.append({"kind": "event-calibration", "where": r["event"],
                          "detail": f"model z-values give {100 * r['false_alarm_rate']:.0f}% false alarms on simulated "
                                    f"null data; rely on the placebo p-value", "severity": "info"})
    extras["event_results"], extras["breaks"] = results, breaks
    extras["event_markers"] = [(r.spec.short, r.date, r.primary.shape if r.primary is not None else r.spec.shape)
                               for r in results
                               if r.date is not None and r.status == "screened"]


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
