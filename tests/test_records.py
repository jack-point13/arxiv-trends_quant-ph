"""The second source: submitter, versions, length and licence."""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from arxiv_trends import submitters as sub
from arxiv_trends.fetch import ArxivClient
from arxiv_trends.pipeline import RunConfig, run
from arxiv_trends.records import FIELDS, RecordCache, _PAGES, _FIGURES, _first_int, parse_page, set_spec
from fakearxiv import FakeArxiv, FakeServer, synthetic_corpus

UTC = timezone.utc


def test_set_names():
    assert set_spec("quant-ph") == "physics:quant-ph"
    assert set_spec("cs.AI") == "cs:cs:AI"
    assert set_spec("cond-mat.str-el") == "physics:cond-mat:str-el"


@pytest.mark.parametrize("text, pages, figures", [
    ("12 pages, 5 figures", 12, 5), ("5+3 pages, 4 color figures", 5, 4), ("RevTeX, 4pp, 1 fig", 4, 1),
    ("Accepted in PRL 2020", None, None), ("v2: 21 pages; comments welcome", 21, None)])
def test_length_from_comments(text, pages, figures):
    assert (_first_int(_PAGES, text), _first_int(_FIGURES, text)) == (pages, figures)


def test_errors_are_not_silent():
    head = '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
    assert parse_page(f'{head}<error code="noRecordsMatch"/></OAI-PMH>'.encode()) == ([], None)
    with pytest.raises(ValueError, match="badArgument"):
        parse_page(f'{head}<error code="badArgument">no</error></OAI-PMH>'.encode())


def test_every_paper_gets_its_record_and_months_are_asked_once(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 3, 1, tzinfo=UTC)))
    late = max(p.updated for p in fake.corpus)
    with FakeServer(fake) as srv:
        cache = RecordCache(tmp_path, "quant-ph")
        cache.url = srv.oai_url
        client = ArxivClient(api_url=srv.url, min_interval=0.0, allow_fast=True, sleep=lambda s: None)
        cache.ensure(date(2026, 1, 1), late.date(), client)
        t = cache.table().set_index("base_id")
        n = len(fake.oai_requests)
        cache.ensure(date(2026, 1, 1), late.date(), client)
    assert len(fake.oai_requests) == n and not fake.requests              # nothing twice, and one interface only
    assert any("resumptionToken" in r for r in fake.oai_requests)         # more than one page
    assert set(t.index) == {p.base for p in fake.corpus}
    for p in fake.corpus[:50]:
        r = t.loc[p.base]
        assert r["submitter"] == p.authors[-1] and r["n_versions"] == int(p.arxiv_id[-1])
        wait = (p.updated - p.published).total_seconds() / 86400
        assert np.isnan(r["days_to_v2"]) if r["n_versions"] == 1 else abs(r["days_to_v2"] - wait) < 1e-3
        assert (r["size_kb"], r["abstract_words"], r["n_pages"], r["n_figures"], r["license"]) == (100, 2, 5, 4, "by/4.0")


def test_run_adds_the_columns_and_old_caches_still_work(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)))
    kw = dict(start=date(2026, 1, 1), end=date(2026, 1, 31), cache_dir=tmp_path / "c", stages=("fetch", "series"))
    with FakeServer(fake) as srv:
        run(RunConfig(out_dir=tmp_path / "o", api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True, **kw))
    p = pd.read_parquet(tmp_path / "o/data/papers.parquet")
    past = p["updated"] <= pd.Timestamp.now(tz="UTC")
    assert set(FIELDS) <= set(p.columns) and (p.loc[past, "submitter"] != "").all()
    for f in (tmp_path / "c/quant-ph/records").glob("*"):                  # a cache from before this source existed
        f.unlink()
    res = run(RunConfig(out_dir=tmp_path / "o2", offline=True, **kw))
    assert "records-missing" in set(res.flags["kind"])
    q = pd.read_parquet(tmp_path / "o2/data/papers.parquet")
    assert len(q) == len(p) and (q["submitter"] == "").all()


def test_position_and_lead():
    a = ["Anna Maria Kowalska", "Bo Li", "Bing Li", "José Núñez"]
    assert sub.position("Anna Maria Kowalska", a) == 0
    assert sub.position("Jose Nunez", a) == 3
    assert sub.position("A. Kowalska", a) == 0
    assert sub.position("B. Li", a) == -1                                   # could be either
    assert sub.position("Carl Else", a) == -1
    p = pd.DataFrame({"submitter": ["Bo Li"] * 3 + ["Bing Li"], "authors": [["Bing Li", "Bo Li"]] * 3 + [["Bing Li"]]})
    assert sub.lead_keys(p, [["bing li", "bo li"]] * 3 + [["bing li"]]) == [["bo li", "bing li"]] * 3 + [["bing li"]]


def test_first_and_current_month_stay_inside_what_arxiv_accepts(tmp_path):
    """arXiv refuses dates before its first record and dates in the future."""
    today = datetime.now(UTC).date()
    fake = FakeArxiv([])
    with FakeServer(fake) as srv:
        cache = RecordCache(tmp_path, "quant-ph")
        cache.url = srv.oai_url
        client = ArxivClient(api_url=srv.url, min_interval=0.0, allow_fast=True, sleep=lambda s: None)
        first = cache.ensure(date(2005, 9, 16), date(2005, 10, 31), client)
        now = cache.ensure(today, today, client)
    assert [s.action for s in first + now] == ["fetched"] * 3
    assert [r["from"] for r in fake.oai_requests] == ["2005-09-16", "2005-10-01", f"{today:%Y-%m}-01"]
    assert [r.get("until") for r in fake.oai_requests] == ["2005-09-30", "2005-10-31", None]


def test_a_run_from_the_beginning_of_the_archive_asks_for_nothing_too_early(tmp_path):
    fake = FakeArxiv(synthetic_corpus(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 10, tzinfo=UTC)))
    with FakeServer(fake) as srv:
        res = run(RunConfig(start=date(2004, 1, 1), end=date(2026, 1, 9), cache_dir=tmp_path / "c", out_dir=tmp_path / "o",
                            stages=("fetch", "series"), api_url=srv.url, oai_url=srv.oai_url, min_interval=0.0, _allow_fast=True))
    status = pd.read_csv(tmp_path / "o/data/fetch_status_records.csv")
    assert set(status["action"]) == {"fetched"} and status["month"].iloc[0] == "2005-09"
    assert not [f for f in res.flags["severity"] if f == "error"]
