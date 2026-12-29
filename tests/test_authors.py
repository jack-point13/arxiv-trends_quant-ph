"""Stage 3 tests: name keys, exact counting helpers on tiny examples, and
known-answer recovery on a synthetic author population."""

import numpy as np
import pandas as pd
import pytest

from arxiv_trends.authors import (_active_counts, cohorts, gini, monthly_series, name_key, new_pair_share,
                                  prepare, run_authorship, size_group)
from synth_authors import make_papers, true_mean_team


@pytest.mark.parametrize("name,loose,strict", [
    ("Jakub Czartowski", "j czartowski", "jakub czartowski"),
    ("J. Czartowski", "j czartowski", "j czartowski"),
    ("Søren Ö. Müller-Lüdenscheidt Jr.", "s muller-ludenscheidt", "soren muller-ludenscheidt"),
    ("Johannes van der Waals", "j waals", "johannes waals"),
])
def test_name_keys(name, loose, strict):
    assert name_key(name) == loose and name_key(name, strict=True) == strict


def test_size_groups():
    assert size_group(1, False) == "1" and size_group(5, False) == "4-5" and size_group(80, False) == "51+"
    assert size_group(3, True) == "Collaboration"


def test_gini():
    assert gini(np.array([1, 1, 1, 1])) == pytest.approx(0)
    assert gini(np.array([0, 0, 0, 4])) == pytest.approx(0.75)


def _tiny():
    rows = [("a", "2020-01-02", ["Ann One", "Bob Two"]), ("b", "2020-03-01", ["Ann One"]),
            ("c", "2020-07-01", ["Cid Three", "Bob Two"]), ("d", "2021-02-01", ["Ann One", "Bob Two"]),
            ("e", "2021-09-01", ["Dee Four"]), ("f", "2022-12-01", ["Ann One", "Dee Four"])]
    df = pd.DataFrame(rows, columns=["base_id", "day", "authors"])
    df["day"] = pd.to_datetime(df["day"])
    df["n_authors"] = df["authors"].map(len)
    df["n_person_authors"] = df["n_authors"]
    df["is_collaboration"] = False
    return df


def test_active_counts_match_brute_force():
    p, long = prepare(_tiny())
    n = int(p["m"].max()) + 1
    got = _active_counts(long, "key", n)
    for m in range(n):
        brute = long[(long["m"] > m - 12) & (long["m"] <= m)]["key"].nunique()
        assert got[m] == brute


def test_new_pairs_with_memory():
    p, long = prepare(_tiny())
    out = new_pair_share(p, long)
    # Jan 2020 (a,b) new; Jul 2020 (b,c) new; Feb 2021 (a,b) seen 13 months ago -> not new; Dec 2022 (a,d) new
    s = out["new_pair_share"]
    assert s.loc["2020-01-01"] == 1 and s.loc["2021-02-01"] == 0 and s.loc["2022-12-01"] == 1


def test_cohorts_retention():
    df = _tiny()
    p, long = prepare(df)
    coh = cohorts(p, long)
    # Range 2020-01-02..2022-12-01: 2020 is the first full year, 2021 the last full year.
    assert coh.loc[2020, "size"] == 3                       # Ann, Bob, Cid
    assert coh.loc[2020, "active_after_1y"] == pytest.approx(2 / 3)   # Ann and Bob in 2021


@pytest.fixture(scope="module")
def synth():
    df, years = make_papers(start="2010-01-01", end="2016-12-31", papers_per_day=4, seed=9)
    return df, years, run_authorship(df, n_draws=60)


def test_team_size_model_recovers_truth(synth):
    df, years, res = synth
    g = res.team_model.grid
    t = ((g.index - df["day"].min()).days / 365.2425).to_numpy()
    truth = true_mean_team(t, years)
    assert np.median(np.abs(g["mean_team"] / truth - 1)) < 0.03
    assert (g["mean_team_lo"] <= g["mean_team"]).all() and (g["mean_team"] <= g["mean_team_hi"]).all()
    shares = g[[c for c in g if c.startswith("share_") and not c.endswith(("_lo", "_hi"))]].sum(axis=1)
    assert np.allclose(shares, 1, atol=1e-6)


def test_growth_identity_exact(synth):
    _, _, res = synth
    m = res.monthly.dropna(subset=["dlog_papers"])
    lhs = m["dlog_papers"]
    rhs = m["dlog_people"] + m["dlog_papers_per_person"] + m["dlog_team_size_contribution"]
    assert np.allclose(lhs, rhs, atol=1e-12) and len(m) > 12


def test_structure_tables(synth):
    _, _, res = synth
    q = res.quarterly
    assert {"top1pct_share", "gini", "coauthors_per_author", "largest_group_share"} <= set(q.columns)
    assert q["top1pct_share"].between(0, 1).all() and q["gini"].between(0, 1).all()
    assert res.summary["name_matching_robust"]
    assert res.weekend is not None and res.quantiles is not None


def test_authorship_figures(synth, tmp_path):
    from arxiv_trends.figures.authorship import make_all
    from arxiv_trends.figures.descriptive import Context
    _, _, res = synth
    ctx = Context("SIM", "primary", "et", "2010-01-01", "2016-12-31", "n/a", "simulated")
    files = make_all(tmp_path, ctx, res)
    assert len(files) == 7 * 2 * 2


def test_too_few_papers_rejected():
    with pytest.raises(ValueError):
        run_authorship(_tiny())
