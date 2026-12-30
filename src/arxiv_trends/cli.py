"""Command line: ``run`` (the default command), ``selftest --live``,
``cache-info``.

Works the same whichever way it is started: ``python run_arxiv_trends.py``,
``python arxiv-trends.pyz``, ``python -m arxiv_trends`` or an installed
``arxiv-trends`` command. Heavy libraries are imported only after the
dependency check, so a missing package gives an install hint, not a traceback.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from . import __version__, addon
from ._deps import CORE, STAGE_DEPS, check_python, require
from .config import (ARXIV_API_URL, ARXIV_START, DAY_DEFINITIONS, DEFAULT_CATEGORY,
                     DEFAULT_CONTACT, DEFAULT_PAGE_SIZE, IMPLEMENTED_STAGES, LISTINGS,
                     MAX_PAGE_SIZE, OAI_URL, PIPELINE_STAGES)

COMMANDS = ("run", "selftest", "cache-info", "calibrate")


def _date(text: str) -> date:
    if text == "archive":
        return ARXIV_START
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not an ISO date (YYYY-MM-DD) or 'archive': {text}") from exc


def _stages(text: str) -> tuple[str, ...]:
    if text == "all":
        return PIPELINE_STAGES
    parts = tuple(p.strip() for p in text.split(",") if p.strip())
    bad = [p for p in parts if p not in PIPELINE_STAGES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown stage(s) {bad}; choose from {PIPELINE_STAGES}")
    return tuple(s for s in PIPELINE_STAGES if s in parts)   # always in pipeline order


def _page_size(text: str) -> int:
    n = int(text)
    if not 1 <= n <= MAX_PAGE_SIZE:
        raise argparse.ArgumentTypeError(f"page size must be 1..{MAX_PAGE_SIZE}")
    return n


def _setup_logging(level: str, logfile: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if logfile:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logfile, encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper()), handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    # Font subsetting in PDF output is chatty at INFO; keep it to warnings.
    for noisy in ("fontTools", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, logging.getLogger().level))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arxiv-trends", description=__doc__)
    p.add_argument("--version", action="version", version=f"arxiv-trends {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run the automated pipeline")
    r.add_argument("--category", default=DEFAULT_CATEGORY)
    r.add_argument("--start", type=_date, default=ARXIV_START,
                   help="ISO date or 'archive' (default: archive, i.e. the category's first paper)")
    r.add_argument("--end", type=_date, default=None, help="ISO date (default: last complete day, US Eastern)")
    r.add_argument("--listing", choices=LISTINGS, default="primary")
    r.add_argument("--day", choices=DAY_DEFINITIONS, default="et", help="day boundary definition")
    r.add_argument("--control", default=None, help="optional control category, e.g. hep-ex")
    r.add_argument("--window-days", type=int, default=365)
    r.add_argument("--stages", type=_stages, default=PIPELINE_STAGES,
                   help=f"comma-separated subset of {','.join(PIPELINE_STAGES)}, or 'all'")
    r.add_argument("--offline", action="store_true", help="use the cache only; no API calls")
    r.add_argument("--cache-dir", type=Path, default=Path("cache"))
    r.add_argument("--out-dir", type=Path, default=None)
    r.add_argument("--seed", type=int, default=20261216)
    r.add_argument("--contact", default=DEFAULT_CONTACT, help="your contact address for arXiv (default: $ARXIV_TRENDS_CONTACT)")
    r.add_argument("--page-size", type=_page_size, default=DEFAULT_PAGE_SIZE)
    r.add_argument("--bootstrap-n", type=int, default=200, help="bootstrap resamples for intervals (0 = model-based)")
    r.add_argument("--max-harmonics", type=int, default=6, help="largest number of annual harmonics tried")
    r.add_argument("--events", type=Path, default=None,
                   help="TOML or JSON file of extra events (see README for the format)")
    r.add_argument("--events-mode", choices=("add", "replace"), default="add",
                   help="add file events to the built-in ones, or replace them")
    r.add_argument("--candidates", type=Path, default=None,
                   help="TOML or JSON file of candidate influence dates (format as the packaged list)")
    r.add_argument("--candidates-mode", choices=("add", "replace"), default="add",
                   help="add the file's candidates to the packaged list, or use only the file's")
    r.add_argument("--topic-analysis", action="store_true",
                   help="also analyse title topics (off by default; packaged keyword families)")
    r.add_argument("--topics", type=Path, default=None,
                   help="TOML or JSON file of title topic families (implies --topic-analysis)")
    r.add_argument("--regime-search", nargs=2, metavar=("START", "END"), default=None,
                   help="window in which to look for a change in growth (END may be 'auto')")
    r.add_argument("--regime-sims", type=int, default=200,
                   help="no-change simulations calibrating the growth-regime analysis (0 = skip)")
    r.add_argument("--placebo-n", type=int, default=200, help="placebo dates per event")
    r.add_argument("--event-sims", type=int, default=100,
                   help="simulated series per event for false alarms and smallest detectable effect (0 = skip)")
    r.add_argument("--event-robustness", action=argparse.BooleanOptionalAction, default=True,
                   help="run the robustness grid (specification curve)")
    r.add_argument("--figure-style", choices=("report", "paper"), default="report",
                   help="report: wide and square figures with headline titles; paper: one figure per result, "
                        "serif type, panel letters and captions in .caption.txt files")
    if addon.load():
        addon.load().add_arguments(r)
    r.add_argument("--paper", action="store_true", help="also write the tables behind the written paper (paper/tables) and its own set of figures (paper/figures)")
    r.add_argument("--oai-url", default=OAI_URL, help=argparse.SUPPRESS)
    r.add_argument("--api-url", default=ARXIV_API_URL, help=argparse.SUPPRESS)
    r.add_argument("--log-level", default="info")

    s = sub.add_parser("selftest", help="check both arXiv interfaces with one small request each")
    s.add_argument("--live", action="store_true", required=True)
    s.add_argument("--category", default=DEFAULT_CATEGORY)
    s.add_argument("--contact", default=DEFAULT_CONTACT)

    k = sub.add_parser("calibrate", help="run the tests on invented data and document how far they can be trusted")
    k.add_argument("--worlds", type=int, default=20, help="invented archives of each of three kinds (0 = keep earlier results)")
    k.add_argument("--onset-sims", type=int, default=400, help="series per case for the date of the change (0 = keep earlier results)")
    k.add_argument("--out", type=Path, default=Path("calibration"))

    c = sub.add_parser("cache-info", help="summarise what is cached")
    c.add_argument("--category", default=DEFAULT_CATEGORY)
    c.add_argument("--cache-dir", type=Path, default=Path("cache"))
    return p


def _cmd_run(a) -> int:
    needed = list(CORE)
    for stage in a.stages:
        if stage in IMPLEMENTED_STAGES:
            needed += STAGE_DEPS.get(stage, ())
    require(needed, "this run")
    from .pipeline import RunConfig, last_complete_day, run
    end = a.end or last_complete_day()
    cfg = RunConfig(category=a.category, start=a.start, end=end, listing=a.listing, day=a.day,
                    control=a.control, window_days=a.window_days, stages=a.stages,
                    offline=a.offline, cache_dir=a.cache_dir, out_dir=a.out_dir, seed=a.seed,
                    contact=a.contact, api_url=a.api_url, page_size=a.page_size,
                    bootstrap_n=a.bootstrap_n, max_harmonics=a.max_harmonics, events_file=a.events,
                    events_mode=a.events_mode, placebo_n=a.placebo_n, event_sims=a.event_sims,
                    event_robustness=a.event_robustness, figure_style=a.figure_style, addons=addon.chosen(a),
                    paper=a.paper, candidates_file=a.candidates, candidates_mode=a.candidates_mode,
                    topics_file=a.topics, topic_analysis=a.topic_analysis,
                    regime_search=((a.regime_search[0], None if a.regime_search[1] == "auto" else a.regime_search[1])
                                   if a.regime_search else ("2021-01-01", None)),
                    regime_sims=a.regime_sims, oai_url=a.oai_url)
    out = cfg.resolved_out_dir()
    _setup_logging(a.log_level, out / "run.log")
    res = run(cfg)
    n_err = int((res.flags["severity"] == "error").sum()) if len(res.flags) else 0
    print(f"Output: {res.out_dir}  papers={len(res.papers)}  days={len(res.daily)}  "
          f"flags={len(res.flags)} (errors={n_err})")
    return 1 if n_err else 0


def _cmd_selftest(a) -> int:
    """Two small requests, checking (1) the API is reachable and parses, (2)
    the minute-format date filter returns only papers submitted inside a
    one-day window, and (3) the bulk interface names the submitter."""
    require(CORE, "the self-test")
    from .fetch import ArxivClient, build_query, parse_feed
    _setup_logging("info", None)
    client = ArxivClient(contact=a.contact)
    day = datetime(2026, 4, 15, tzinfo=timezone.utc)
    q = build_query(a.category, day, day.replace(hour=23, minute=59))
    total, recs = parse_feed(client.get({"search_query": q, "start": 0, "max_results": 25,
                                         "sortBy": "submittedDate", "sortOrder": "ascending"}), a.category)
    print(f"[1/3] reachable: totalResults={total}, received={len(recs)}")
    outside = [r for r in recs if r["published"].date() != day.date()]
    print(f"[2/3] date filter: {len(outside)} of {len(recs)} received papers fall outside the window")
    from .records import parse_page
    raw, _ = parse_page(client.get({"verb": "GetRecord", "metadataPrefix": "arXivRaw",
                                    "identifier": f"oai:arXiv.org:{recs[0]['base_id']}"}, url=OAI_URL)) if recs else ([], None)
    print(f"[3/3] bulk interface: submitter {'found' if raw and raw[0]['submitter'] else 'MISSING'}")
    return 0 if recs and not outside and raw and raw[0]["submitter"] else 1


def _cmd_cache_info(a) -> int:
    require(CORE, "cache-info")
    from .store import MonthCache
    cache = MonthCache(a.cache_dir, a.category)
    months = cache.cached_months()
    if not months:
        print("Nothing cached.")
        return 0
    metas = [cache.meta(int(m[:4]), int(m[5:])) for m in months]
    rows = sum(m["rows"] for m in metas if m)
    incomplete = [m["month"] for m in metas if m and not m["complete"]]
    print(f"{a.category}: {len(months)} months ({months[0]} .. {months[-1]}), {rows} papers; "
          f"incomplete: {incomplete or 'none'}")
    return 0


def _cmd_calibrate(a) -> int:
    require([*CORE, *STAGE_DEPS.get("regimes", ())], "the calibration")
    _setup_logging("info", None)
    from .calibration import run
    print(f"Documented in {run(a.out, a.worlds, a.onset_sims)}")
    return 0


def with_default_command(argv: list[str]) -> list[str]:
    """Make ``run`` the default: ``--start 2020-01-01`` means ``run --start 2020-01-01``."""
    if not argv:
        return ["run"]
    if argv[0] in COMMANDS or argv[0] in ("-h", "--help", "--version"):
        return argv
    return ["run", *argv]


def main(argv: list[str] | None = None) -> int:
    check_python()
    argv = with_default_command(list(sys.argv[1:] if argv is None else argv))
    a = build_parser().parse_args(argv)
    return {"run": _cmd_run, "selftest": _cmd_selftest, "cache-info": _cmd_cache_info, "calibrate": _cmd_calibrate}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
