"""The tests of the submitter and the record: found when planted, silent when not."""

import numpy as np
import pandas as pd
import pytest

from arxiv_trends import experiments as X

END = pd.Timestamp("2026-12-23")


def world(effect: bool, seed: int = 0) -> pd.DataFrame:
    """A small community: 1200 people, thirty of them very busy, papers of one to four authors."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2006-01-01", END)
    n = rng.poisson(6 * np.exp(np.arange(len(days)) / 365.25 * 0.05))
    day = np.repeat(days.to_numpy(), n)
    late = day >= np.datetime64("2025-01-01")
    names = np.array([f"Name{chr(97 + i % 26)}{chr(97 + i // 26 % 26)}{chr(97 + i // 676)} Sur{chr(97 + i % 23)}{chr(97 + i // 23 % 23)}{chr(97 + i // 529)}"
                      for i in range(1200)])
    rate = np.where(np.arange(1200) < 30, 15.0, 1.0)
    lead = rng.choice(1200, len(day), p=rate / rate.sum())
    size = np.where(rng.random(len(day)) < np.where(late & effect, .5, .15), 1, rng.integers(2, 5, len(day)))
    au = [[a, *[(a + j) % 1200 for j in rng.choice(np.arange(1, 9), s - 1, replace=False)]] for a, s in zip(lead, size)]
    sub, sent = lead.copy(), np.ones(len(day), bool)
    if effect:
        done: dict = {}
        for i in np.flatnonzero(day >= np.datetime64("2026-10-01")):
            m = str(day[i])[:7]
            free = [a for a in au[i] if done.get((m, a), 0) < 2]
            sent[i] = bool(free)                          # nobody has a place left: the paper stays at home
            if not free:
                continue
            sub[i] = lead[i] if lead[i] in free else free[0]
            done[m, sub[i]] = done.get((m, sub[i]), 0) + 1
    x = rng.normal(0, .3, len(day))
    return pd.DataFrame({
        "published": pd.to_datetime(day).tz_localize("UTC") + pd.Timedelta(hours=15), "day": pd.to_datetime(day), "is_primary": True,
        "is_collaboration": False, "n_person_authors": size, "authors": [list(names[a]) for a in au], "submitter": names[sub],
        "n_pages": np.exp(2.5 + x + .3 * (late & effect)).round(), "abstract_words": np.exp(5 + x * np.where(late & effect, .5, 1)).round(),
        "days_to_v2": np.where(rng.random(len(day)) < np.where(late & effect, .4, .2), 5.0, np.nan)})[sent]


@pytest.fixture(scope="module")
def runs():
    return {e: X.run(world(e), END) for e in (True, False)}


def test_planted_changes_are_found(runs):
    t = runs[True]["tests"]
    assert {"three_plus", "own_share", "pages", "spread", "alone"} <= set(t.index[t["reading"] == "as expected"]), t["reading"]
    assert t.loc["revised", "reading"] == "changed"                              # no direction is expected here


def test_nothing_is_found_where_nothing_is(runs):
    t = runs[False]["tests"]
    assert not t["reading"].isin(X.FOUND).any(), t["reading"]


def test_every_expectation_is_reported_even_without_records(runs):
    t = X.run(world(False).assign(submitter=""), END)["tests"]
    assert list(t.index) == list(X.EXPECTED)
    assert (t.loc[["three_plus", "own_share", "per_submitter"], "reading"] == "not enough data").all()


def test_no_names_leave_the_tests(runs):
    for t in runs[True].values():
        assert not t.astype(str).apply(lambda c: c.str.contains("Sur")).any(axis=None)


def test_versus_is_calibrated():
    rng = np.random.default_rng(1)
    p = [X.versus(a[0], a[1:], 1)["p"] for a in rng.normal(size=(2000, 9))]
    assert 0.03 < np.mean(np.array(p) < 0.05) < 0.07


def test_missing_records_silence_only_what_needs_them(runs, tmp_path):
    """The last months without records, as after an interrupted download."""
    p = world(True)
    p.loc[p["day"] >= "2026-03-01", ["submitter", "n_pages", "abstract_words", "days_to_v2"]] = ["", np.nan, np.nan, np.nan]
    r = X.run(p, END)
    t = r["tests"]["reading"]
    assert set(t.drop(["signed", "alone"])) == {"not enough data"}
    assert t["alone"] == runs[True]["tests"]["reading"]["alone"]                # needs authors only
    assert r["test_pile_up"].index.max() == "2026-02" and r["test_handover"].index.max() == "2026-02"
    s = r["test_same_person"].query("present and what == 'submitted'").set_index("year")["ratio"]
    assert np.isnan(s[3]) and np.isfinite(s[2])
    from arxiv_trends.figures.descriptive import Context
    from arxiv_trends.figures.tests import make_all
    (tmp_path / "figures").mkdir()
    ctx = Context("quant-ph", "primary", "et", "2006-01-01", "2026-12-23", "2026-12-28")
    for tables in (r, runs[True]):                                             # incomplete and complete
        files = make_all(tmp_path, ctx, tables)
        assert {f.stem for f in files if f.suffix == ".png" and "square" not in f.stem} == {
            "22_cap_by_submitter", "23_same_people", "24_submitters", "25_paper_itself", "26_all_tests"}


def test_the_month_of_the_cap_is_counted_in_utc():
    p = world(False).iloc[[0]].assign(published=pd.Timestamp("2026-10-01 02:00", tz="UTC"), day=pd.Timestamp("2026-09-30"))
    assert X.prepare(p, END)["m"].iloc[0] == 2026 * 12 + 9                      # still September in New York


def test_the_prediction_uses_only_papers_of_other_categories():
    p = world(True)
    other = p.sample(frac=.5, random_state=1).assign(is_primary=False)
    q = X.prepare(pd.concat([p, other], ignore_index=True), END)
    t, v = X.elsewhere(q, END)
    assert set(v.index) == {"pages", "words"} and v.loc["pages", "reading"] == "as expected"
    alone = X.elsewhere(X.prepare(other, END), END)[0]
    pd.testing.assert_frame_equal(t, alone)
