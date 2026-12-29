"""Stage 1 tests. No live arXiv requests: everything runs against a local
fake server or in memory."""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from arxiv_trends import series
from arxiv_trends.cli import main
from arxiv_trends.fetch import ArxivClient, build_query, harvest_month, month_bounds, parse_feed
from arxiv_trends.ids import id_from_entry_url, parse_arxiv_id
from arxiv_trends.pipeline import RunConfig, run
from arxiv_trends.store import MonthCache
from fakearxiv import FakeArxiv, FakeServer, Paper, synthetic_corpus

UTC = timezone.utc


def fast_client(url, **kw):
    return ArxivClient(api_url=url, min_interval=0.0, allow_fast=True, sleep=lambda s: None, **kw)


# ----------------------------------------------------------------- identifiers
@pytest.mark.parametrize("raw,base,ver", [
    ("2604.01234v2", "2604.01234", 2),
    ("0704.0001", "0704.0001", 1),
    ("quant-ph/9701001v3", "quant-ph/9701001", 3),
    ("math.GT/0309136", "math.GT/0309136", 1),
])
def test_parse_ids(raw, base, ver):
    assert parse_arxiv_id(raw) == (base, ver)


def test_old_scheme_url_keeps_archive_prefix():
    # The original script split on the last "/", giving "9701001v2".
    assert id_from_entry_url("http://arxiv.org/abs/quant-ph/9701001v2") == "quant-ph/9701001v2"


def test_bad_id_rejected():
    with pytest.raises(ValueError):
        parse_arxiv_id("not-an-id")


# ----------------------------------------------------------------- queries
def test_query_uses_documented_minute_format():
    s, e = month_bounds(2026, 12)
    assert build_query("quant-ph", s, e) == "cat:quant-ph AND submittedDate:[202612010000 TO 202701010000]"


def test_min_interval_floor_enforced():
    with pytest.raises(ValueError):
        ArxivClient(min_interval=1.0)


def test_spacing_applies_to_every_request_including_retries():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    c = ArxivClient(api_url="http://127.0.0.1:9/none", sleep=sleep, clock=lambda: t[0],
                    max_retries=3, timeout=0.2)
    with pytest.raises(Exception):
        c.get({"q": 1})
    # backoff 3 s then 6 s; the 3 s spacing is already covered by the backoff
    assert slept[:2] == [3.0, 6.0]
    assert all(s >= 3.0 for s in slept)


# ----------------------------------------------------------------- parsing
def test_parse_feed_fields():
    p = Paper("quant-ph/9701001v2", datetime(1997, 1, 3, 10, tzinfo=UTC), datetime(1997, 2, 1, tzinfo=UTC),
              " A  title\n split ", ["Alice One", "LIGO Scientific Collaboration"], "quant-ph",
              ["quant-ph", "cs.IT"])
    xml = FakeArxiv([p]).respond({"search_query": "cat:quant-ph AND submittedDate:[199701010000 TO 199702010000]"})
    total, recs = parse_feed(xml, "quant-ph")
    r = recs[0]
    assert total == 1
    assert (r["base_id"], r["version"]) == ("quant-ph/9701001", 2)
    assert r["title"] == "A title split"
    assert r["n_authors"] == 2 and r["n_person_authors"] == 1 and r["is_collaboration"]
    assert r["is_primary"] and r["has_cs_listing"]


def test_api_error_entry_raises():
    xml = FakeArxiv([]).respond({"search_query": "garbage"})
    with pytest.raises(ValueError):
        parse_feed(xml, "quant-ph")


# ----------------------------------------------------------------- harvesting
@pytest.fixture(scope="module")
def corpus():
    return synthetic_corpus(datetime(2006, 12, 1, tzinfo=UTC), datetime(2007, 6, 1, tzinfo=UTC), per_day=20)


def test_harvest_month_paginates_and_is_complete(corpus):
    fake = FakeArxiv(corpus)
    with FakeServer(fake) as srv:
        res = harvest_month(fast_client(srv.url), "quant-ph", 2007, 3, page_size=100)
    expected = {p.arxiv_id.rsplit("v", 1)[0] for p in corpus
                if p.published.year == 2007 and p.published.month == 3 and "quant-ph" in p.categories}
    assert res.complete and set(res.papers["base_id"]) == expected
    assert len(fake.requests) > 3                       # several pages
    assert all(ua.startswith("arxiv-trends/") for ua in fake.user_agents)


def test_empty_page_glitch_is_retried(corpus):
    fake = FakeArxiv(corpus, glitch_empty_once={100})
    with FakeServer(fake) as srv:
        res = harvest_month(fast_client(srv.url), "quant-ph", 2007, 1, page_size=100)
    assert res.complete


def test_persistent_shortfall_marked_incomplete(corpus):
    fake = FakeArxiv(corpus, underreport=2)
    with FakeServer(fake) as srv:
        res = harvest_month(fast_client(srv.url), "quant-ph", 2007, 2, page_size=500)
    assert not res.complete and "API reported" in res.note


# ----------------------------------------------------------------- cache policy
def test_cache_refresh_at_most_once_a_day(tmp_path, corpus):
    fake = FakeArxiv(corpus)
    cache = MonthCache(tmp_path, "quant-ph")
    with FakeServer(fake) as srv:
        client = fast_client(srv.url)
        now = datetime(2007, 5, 20, 12, tzinfo=UTC)         # May 2007 still "recent"
        st1 = cache.ensure(date(2007, 4, 1), date(2007, 5, 19), client, now=now)
        n1 = len(fake.requests)
        st2 = cache.ensure(date(2007, 4, 1), date(2007, 5, 19), client, now=now + timedelta(hours=3))
        assert len(fake.requests) == n1                    # nothing within 24 h
        assert {s.action for s in st2} == {"cached"}
    assert {s.action for s in st1} == {"fetched"}


def test_final_months_never_refetched(tmp_path, corpus):
    cache = MonthCache(tmp_path, "quant-ph")
    cache.save(2007, 1, pd.DataFrame(), {"fetched_at": "2007-03-01T00:00:00+00:00", "complete": True,
                                         "total_results": 0, "n_received": 0, "requests": 1, "note": ""})
    assert not cache.needs_fetch(2007, 1, datetime(2030, 1, 1, tzinfo=UTC))
    cache.save(2007, 2, pd.DataFrame(), {"fetched_at": "2007-03-01T00:00:00+00:00", "complete": True,
                                         "total_results": 0, "n_received": 0, "requests": 1, "note": ""})
    # fetched one day after month end: not final, refreshed once 24 h have passed
    assert cache.needs_fetch(2007, 2, datetime(2007, 3, 2, 1, tzinfo=UTC))


def test_empty_months_are_cached(tmp_path):
    fake = FakeArxiv([])
    cache = MonthCache(tmp_path, "quant-ph")
    with FakeServer(fake) as srv:
        cache.ensure(date(1994, 1, 1), date(1994, 2, 28), fast_client(srv.url), now=datetime(2026, 1, 1, tzinfo=UTC))
        n = len(fake.requests)
        cache.ensure(date(1994, 1, 1), date(1994, 2, 28), fast_client(srv.url), now=datetime(2026, 6, 1, tzinfo=UTC))
    assert n == 2 and len(fake.requests) == 2


def test_offline_makes_no_requests(tmp_path):
    cache = MonthCache(tmp_path, "quant-ph")
    st = cache.ensure(date(2020, 1, 1), date(2020, 2, 1), None, offline=True)
    assert [s.action for s in st] == ["missing-offline", "missing-offline"]


# ----------------------------------------------------------------- day definitions
def test_day_definitions_dst_and_cutoff():
    ts = pd.Series(pd.to_datetime([
        "2026-03-08T04:30:00Z",   # 23:30 EST Mar 7 (before DST switch)
        "2026-03-09T03:30:00Z",   # 23:30 EDT Mar 8 (after DST switch)
        "2026-04-17T18:30:00Z",   # Fri 14:30 EDT -> cycle Monday Apr 20
        "2026-04-17T17:30:00Z",   # Fri 13:30 EDT -> cycle Friday Apr 17
        "2026-04-19T12:00:00Z",   # Sunday -> cycle Monday Apr 20
    ], utc=True))
    utc = series.assign_day(ts, "utc").dt.strftime("%m-%d").tolist()
    et = series.assign_day(ts, "et").dt.strftime("%m-%d").tolist()
    cyc = series.assign_day(ts, "arxiv-cycle").dt.strftime("%m-%d").tolist()
    assert utc == ["03-08", "03-09", "04-17", "04-17", "04-19"]
    assert et == ["03-07", "03-08", "04-17", "04-17", "04-19"]
    assert cyc == ["03-09", "03-09", "04-20", "04-17", "04-20"]


def test_rolling_starts_only_with_full_window():
    idx = pd.date_range("2020-01-01", periods=10, freq="D", name="day")
    d = series.add_rolling(pd.DataFrame({"papers": range(10)}, index=idx), windows=(7,))
    assert d["papers_mean_7d"].isna().sum() == 6


# ----------------------------------------------------------------- end to end
def test_pipeline_end_to_end_with_control_and_offline_rerun(tmp_path, corpus):
    hep = synthetic_corpus(datetime(2007, 1, 1, tzinfo=UTC), datetime(2007, 4, 1, tzinfo=UTC),
                           per_day=2, seed=7, category="hep-ex")
    fake = FakeArxiv(corpus + hep)
    with FakeServer(fake) as srv:
        cfg = RunConfig(start=date(2007, 1, 1), end=date(2007, 3, 31), cache_dir=tmp_path / "c",
                        out_dir=tmp_path / "o", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                        control="hep-ex", window_days=30)
        res = run(cfg)
    assert res.daily.index.min() == pd.Timestamp("2007-01-01") and len(res.daily) == 90
    assert res.papers["is_primary"].all()
    for f in ("data/daily.csv", "data/papers.parquet", "data/control_daily.csv",
              "data/fetch_status.csv", "flags.csv", "run_manifest.json"):
        assert (tmp_path / "o" / f).exists(), f
    assert set(res.stages_skipped) == {"authors", "events", "regimes"}
    assert (tmp_path / "o" / "report.md").exists()
    assert "needs at least 12 months" in res.stages_skipped["authors"]
    assert {"describe", "seasonal"} <= set(res.stages_run)
    assert (tmp_path / "o" / "tables" / "seasonal_components.csv").exists()
    # offline rerun with another listing and day definition: no new requests
    n = len(fake.requests)
    rc = main(["run", "--offline", "--start", "2007-01-01", "--end", "2007-03-31", "--listing", "all",
               "--day", "arxiv-cycle", "--cache-dir", str(tmp_path / "c"), "--out-dir", str(tmp_path / "o2"),
               "--stages", "fetch,series"])
    assert rc == 0 and len(fake.requests) == n
    d2 = pd.read_csv(tmp_path / "o2" / "data" / "daily.csv", index_col=0, parse_dates=True)
    assert (d2.index.dayofweek < 5).all()


def test_short_and_odd_ranges_run(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2026, 2, 20, tzinfo=UTC), datetime(2026, 3, 5, tzinfo=UTC)))
    with FakeServer(fake) as srv:
        res = run(RunConfig(start=date(2026, 2, 28), end=date(2026, 3, 1), cache_dir=tmp_path / "c",
                            out_dir=tmp_path / "o", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                            window_days=365))
    assert len(res.daily) == 2 and res.daily["papers_mean_365d"].isna().all()
    assert "needs at least" in res.stages_skipped["seasonal"]
    assert "needs at least" in res.stages_skipped["describe"]


def test_pipeline_runs_authors_stage(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 3, 1, tzinfo=UTC), per_day=5))
    with FakeServer(fake) as srv:
        res = run(RunConfig(start=date(2024, 1, 1), end=date(2025, 2, 28), cache_dir=tmp_path / "c",
                            out_dir=tmp_path / "o", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                            bootstrap_n=0, stages=("fetch", "series", "describe", "seasonal", "authors")))
    assert "authors" in res.stages_run, res.stages_skipped
    t = tmp_path / "o" / "tables"
    for f in ("authorship_monthly.csv", "authorship_quarterly.csv", "team_size_model.csv",
              "authorship_summary.json", "new_pairings_monthly.csv"):
        assert (t / f).exists(), f
    figs = {p.name for p in (tmp_path / "o" / "figures").glob("*.png")}
    assert "07_team_size_heatmap.png" in figs and "13_concentration_network_square.png" in figs
    assert not (res.flags["kind"] == "figures-failed").any()


def test_pipeline_events_stage_with_custom_toml(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2022, 1, 1, tzinfo=UTC), datetime(2024, 7, 1, tzinfo=UTC), per_day=5))
    ev = tmp_path / "events.toml"
    ev.write_text('[[event]]\nname = "Workshop season"\ndate = "2023-09-01"\nshape = "pulse"\n'
                  'half_life_months = [1, 2]\npre_years = 1.5\npost_months = 6\nfit_extra_months = 3\n'
                  'outcomes = ["papers", "solo_share"]\n', encoding="utf-8")
    with FakeServer(fake) as srv:
        res = run(RunConfig(start=date(2022, 1, 1), end=date(2024, 6, 30), cache_dir=tmp_path / "c",
                            out_dir=tmp_path / "o", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True,
                            bootstrap_n=0, stages=("fetch", "series", "seasonal", "events"),
                            events_file=ev, events_mode="replace", placebo_n=6, event_sims=4,
                            event_robustness=False))
    assert "events" in res.stages_run, res.stages_skipped
    t = tmp_path / "o" / "tables"
    s = pd.read_csv(t / "events_summary.csv")
    assert list(s["event"]) == ["Workshop season"] and s["declared_shape"].iloc[0] == "pulse"
    for f in ("event_shapes.csv", "event_placebos.csv", "break_dates.csv", "events_summary.json"):
        assert (t / f).exists(), f
    figs = {p.name for p in (tmp_path / "o" / "figures").glob("*.png")}
    assert {"14_event_counterfactuals.png", "15_event_screen.png", "16_break_dates.png"} <= figs
    assert res.extras["event_markers"][0][0] == "Workshop season"
