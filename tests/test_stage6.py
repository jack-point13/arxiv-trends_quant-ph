"""Stage 6: growth regimes, packaged candidate dates and topics, the
last full day, Christmas and control figures."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arxiv_trends import candidates as cd
from arxiv_trends.models.acceleration import VERDICT, AccelSpec, fit_series
from arxiv_trends import christmas
from arxiv_trends.pipeline import last_full_day
from arxiv_trends.store import MonthCache

from synth import make_daily

SRC = Path(__file__).resolve().parents[1] / "src" / "arxiv_trends"
SIM = "SIMULATED data"


def _accelerating(seed=11, onset="2022-07-01", extra=0.30, level0=30.0, start="2015-01-01", end="2026-10-31"):
    """Steady 6 %/yr growth, then growth rising by ``extra`` per year per year after ``onset``."""
    daily, _ = make_daily(start=start, end=end, seed=seed, level0=level0, growth=0.06, wiggle=0.0, alpha=0.02)
    if extra:
        t = (daily.index - pd.Timestamp(onset)).days.to_numpy() / 365.2425
        mult = np.exp(0.5 * extra * np.clip(t, 0, None) ** 2)
        rng = np.random.default_rng(seed + 1)
        daily["papers"] = rng.poisson(daily["papers"].to_numpy() * mult)
    return daily


SPEC = AccelSpec(search_start="2019-01-01", sims=30, seed=1)


def test_acceleration_onset_recovered():
    onset = pd.Timestamp("2022-07-01")
    f = fit_series(_accelerating(onset=str(onset.date()))["papers"], SPEC, "sim")
    assert f.verdict == VERDICT["change"]
    assert f.onset_lo - pd.DateOffset(months=3) <= onset <= f.onset_hi + pd.DateOffset(months=3)
    assert f.growth_end > f.growth_before + 10           # percent a year


def test_no_false_alarm_without_change():
    alarms = 0
    for seed in (21, 22, 23):
        f = fit_series(_accelerating(seed=seed, extra=0.0)["papers"], replace(SPEC, seed=seed), "flat")
        alarms += f.verdict == VERDICT["change"]
    assert alarms <= 1


def test_packaged_candidates():
    cands = cd.load_candidates()
    assert len(cands) >= 20
    names = " ".join(c.name for c in cands)
    for must in ("ChatGPT", "GPT-4", "COVID", "cap"):
        assert must in names
    assert all(c.source for c in cands), "every candidate cites a source"
    assert cands == sorted(cands, key=lambda c: c.date)
    willow = next(c for c in cands if "Willow" in c.name)
    assert not willow.applies_to("quant-ph") and willow.applies_to("quant-ph", "error correction")
    cs_rule = next(c for c in cands if c.scope == "cs")
    assert cs_rule.applies_to("cs.LG") and not cs_rule.applies_to("quant-ph")
    hit = cd.inside(cands, pd.Timestamp("2022-11-01"), pd.Timestamp("2022-12-31"), "quant-ph")
    assert any("ChatGPT" in c.name for c in hit)


def test_candidates_user_file(tmp_path):
    p = tmp_path / "mine.toml"
    p.write_text('[[candidate]]\ndate = 2024-03-01\nname = "Local workshop"\nkind = "field"\n'
                 'source = "notes"\n')
    added = cd.load_candidates(p, "add")
    only = cd.load_candidates(p, "replace")
    assert len(only) == 1 and only[0].name == "Local workshop"
    assert len(added) == len(cd.load_candidates()) + 1
    bad = tmp_path / "bad.toml"
    bad.write_text('[[candidate]]\ndate = 2024-03-01\nname = "x"\nkind = "nonsense"\n')
    with pytest.raises(ValueError):
        cd.load_candidates(bad, "replace")


def test_toml_subset_parser_matches_tomllib():
    tomllib = pytest.importorskip("tomllib")
    for name in ("candidates.toml", "topics.toml"):
        text = (SRC / "data" / name).read_text(encoding="utf-8")
        assert cd._parse_toml_subset(text) == tomllib.loads(text)


def test_topics_loader_and_flags():
    topics = cd.load_topics()
    assert len(topics) >= 8
    titles = pd.Series(["Surface code decoding with neural networks", "A note on Bell inequalities", None])
    flags = cd.topic_flags(titles, topics)
    assert flags.loc[0, "error correction"] and flags.loc[1, "foundations"]
    assert not flags.loc[2].any()


def test_no_platform_specific_date_formats():
    bad = []
    for f in SRC.rglob("*.py"):
        if re.search(r"%-[a-zA-Z]", f.read_text(encoding="utf-8")):
            bad.append(f.name)
    assert not bad, f"'%-' strftime codes fail on Windows: {bad}"


def _papers_from(daily: pd.DataFrame, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    k = 0
    for day, n in daily["papers"].items():
        for _ in range(int(n)):
            size = 1 if rng.random() < 0.2 else int(rng.integers(2, 9))
            names = [f"A{int(rng.integers(0, 4000))} Person" for _ in range(size)]
            rows.append({"base_id": f"s{k}", "day": day, "authors": names, "n_authors": size,
                         "n_person_authors": size, "is_collaboration": False, "title": "A study"})
            k += 1
    return pd.DataFrame(rows)


def test_regimes_with_control_figures(tmp_path):
    from arxiv_trends import regimes
    from arxiv_trends.figures.descriptive import Context
    from arxiv_trends.figures.regimes import make_all

    daily = _accelerating(level0=12.0, start="2017-01-01")
    control = _accelerating(seed=31, extra=0.0, level0=12.0, start="2017-01-01")
    papers = _papers_from(daily)
    spec = AccelSpec(search_start="2020-01-01", sims=20, seed=2)
    res = regimes.run(papers, daily, "SIM", cd.load_candidates(), spec=spec, control=("ctl", control))
    assert res.main.verdict == VERDICT["change"]
    assert res.control is not None and res.contrast is not None
    assert not res.topics                                  # topic analysis is opt-in
    ctx = Context("SIM", "primary", "et", str(daily.index[0].date()), str(daily.index[-1].date()), "n/a", SIM)
    files = make_all(tmp_path, ctx, res, cd.load_candidates(), daily, {"control": ("ctl", control, None)},
                     shapes=["wide"])
    names = {Path(f).relative_to(tmp_path).as_posix() for f in files}
    assert any(n.startswith("figures/18_growth_regime") for n in names)
    assert any(n.startswith("figures/19_mechanisms") for n in names)
    assert not any("21_topics" in n for n in names)
    assert any(n.startswith("control/ctl/figures/20_contrast") for n in names)
    assert any(n.startswith("control/ctl/figures/18_growth_regime_ctl") for n in names)
    tabs = regimes.tables(res, cd.load_candidates(), tmp_path / "tables")
    assert (tmp_path / "tables" / "growth_regimes.csv").exists()


# --------------------------------------------------------------------------- #
# Review corrections (6.1)
# --------------------------------------------------------------------------- #

def test_display_start_skips_sparse_founding_months():
    from arxiv_trends.figures.display import display_start, figure_view
    daily, _ = make_daily(start="1994-07-01", end="2000-12-31", seed=4, level0=0.3, growth=0.6, wiggle=0.0)
    d0 = display_start(daily)
    assert d0 > daily.index[0] and d0.day == 1
    assert daily.loc[d0:, "papers"].iloc[:180].mean() >= 0.8
    dense, _ = make_daily(start="2016-01-01", end="2018-12-31", seed=4, level0=20.0)
    assert display_start(dense) == dense.index[0]
    view_daily, view, _ = figure_view(daily, {"weekday_structure": daily[["papers"]]})
    assert view_daily.index[0] == d0 and view["weekday_structure"].index[0] >= d0


def test_true_minus_keeps_names():
    from arxiv_trends.figures.style import minus
    assert minus("COVID-19 -3.2% [-1.0, +4]") == "COVID-19 \u22123.2% [\u22121.0, +4]"


def test_weekend_share_one_definition():
    from arxiv_trends.report import weekend_share
    idx = pd.date_range("2024-01-01", periods=120, freq="W-MON")
    ws = pd.DataFrame({"weekend_to_weekday": np.r_[np.full(60, 0.2), np.full(60, 0.4)]}, index=idx)
    assert weekend_share(ws) == pytest.approx(0.4)
    assert weekend_share(ws, year=2024) == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# Step 1 of the paper (6.2)
# --------------------------------------------------------------------------- #

def test_shape_averaged_onset_and_second_turn():
    f = fit_series(_accelerating()["papers"], SPEC, "sim")
    assert f.onset_lo <= pd.Timestamp("2022-07-01") <= f.onset_hi
    assert set(f.shape_onsets["shape"]) == {"sigmoid", "bend"}
    assert f.shape_onsets["weight"].sum() == pytest.approx(1, abs=1e-6)
    assert f.posterior["cumulative"].iloc[-1] == pytest.approx(1, abs=1e-6)
    assert f.second["p"] > 0.05                         # one turn was put in, one turn is found


def test_growth_curves_are_smooth_and_consistent():
    from arxiv_trends.models import acceleration as A
    t = np.linspace(-4, 4, 4001)
    for shape in A.SHAPES:
        for width in (3, 18, 48):
            x, g = A._event_x(t, 0.3, shape, width), A._event_growth(t, 0.3, shape, width)
            assert np.allclose(np.gradient(x, t)[2:-2], g[2:-2], atol=2e-3)          # the count is the integral of the rate
            assert np.isfinite(x).all() and (np.diff(g) >= -1e-12).all()
            cross = float(A._crossing(0.3, shape == "sigmoid", A._scale(width), np.array(0.4)))
            assert 0.4 * A._event_growth(np.array([cross]), 0.3, shape, width)[0] == pytest.approx(A.LIFT, rel=1e-6)
    # A change smaller than the lift never crosses it.
    assert np.isinf(A._crossing(0.0, True, 0.1, np.array(0.04)))


def test_second_turn_found_when_present():
    d = _accelerating(extra=0.0, level0=60.0)
    t = lambda x: np.clip((d.index - pd.Timestamp(x)).days.to_numpy() / 365.2425, 0, None)
    s = pd.Series(np.random.default_rng(5).poisson(d["papers"] * np.exp(0.35 * t("2021-06-01") + 0.9 * t("2025-01-01"))),
                  index=d.index)
    f = fit_series(s, replace(SPEC, sims=200), "two")
    assert f.second["p"] < 0.05
    assert abs((pd.Timestamp(f.second["second"]) - pd.Timestamp("2025-01-01")).days) < 200


def test_qip_terms_only_for_quant_ph():
    from arxiv_trends.models.acceleration import nuisance_for_category
    assert sum("QIP" in n.label for n in nuisance_for_category("quant-ph")) == 2
    assert not any("QIP" in n.label for n in nuisance_for_category("hep-ex"))


def _mini(rows):
    return pd.DataFrame([{"day": pd.Timestamp(d), "authors": a, "n_person_authors": len(a), "is_collaboration": False}
                         for d, a in rows])


def test_paper_engine_and_entrants():
    from arxiv_trends import paperstats as ps
    end = pd.Timestamp("2025-12-23")
    p = _mini([("2023-06-01", ["Ada Lovelace", "Emmy Noether"]), ("2023-07-01", ["Lise Meitner"]),
               ("2024-12-24", ["Ada Lovelace"]),               # belongs to the window ending 2025-12-23
               ("2025-03-01", ["Lise Meitner"]), ("2025-04-01", ["Marie Curie"]),
               ("2025-05-01", ["Ada Lovelace", "Marie Curie"])])
    t = ps.entrants(p, end)
    assert t.loc[2025, "solo_established"] == 1 and t.loc[2025, "solo_later_debutant"] == 1
    assert t.loc[2025, "solo_debut"] == 1 and t.loc[2025, "team_established"] == 1 and t.loc[2025, "papers"] == 4
    e = ps.engine_eras(ps.engine(p, end), eras=((2023, 2025),)).iloc[0]
    assert e[["people_pct", "papers_per_person_pct", "smaller_teams_pct"]].sum() == pytest.approx(100)


def test_paper_announcement_batches():
    from arxiv_trends import paperstats as ps
    # Friday 13:59 closes Friday; Friday 14:01 and Sunday close Monday (US Eastern).
    p = pd.DataFrame({"published": pd.to_datetime(["2026-12-11 18:59", "2026-12-11 19:01", "2026-12-13 20:00"], utc=True),
                      "is_primary": [True, True, False]})
    a = ps.announcements(p)
    assert a.loc["2026-12-11", "primary"] == 1 and a.loc["2026-12-14"].tolist() == [1, 2]


@pytest.mark.parametrize("last, end, fetched, expected", [
    ("2026-12-28 18:59", "2026-12-28", "2026-12-29", "2026-12-27"),      # cut off at 14:00 US Eastern on the 28th
    ("2026-12-28 18:59", "2026-12-25", "2026-12-29", "2026-12-25"),      # an earlier end is full
    ("2026-12-24 18:58", "2026-12-26", "2026-12-28", "2026-12-23"),      # nothing announced over the holidays
    ("2026-12-28 18:59", "2026-12-31", "2027-02-01", "2026-12-31"),      # fetched long after: quiet days are quiet days
])
def test_last_full_day(tmp_path, last, end, fetched, expected):
    from datetime import date
    from arxiv_trends.fetch import empty_papers
    cache = MonthCache(tmp_path, "sim")
    p = pd.DataFrame({"published": pd.to_datetime(["2026-12-20 12:00", last], utc=True), "base_id": ["a", "b"], "authors": [["A"], ["B"]],
                      "categories": [["sim"], ["sim"]]}).reindex(columns=empty_papers().columns)
    cache.save(2026, 12, p, {"fetched_at": f"{fetched}T19:00:00+00:00", "complete": True})
    assert last_full_day(cache, date.fromisoformat(end)) == date.fromisoformat(expected)


def _calm_christmases(seed: int, factor: float = 1.0) -> pd.Series:
    """Ten years with the same quiet Christmas; ``factor`` lifts the last one, which ends on the 27th."""
    idx = pd.date_range("2008-01-01", "2026-12-27")
    level = 15 * 1.08 ** ((idx - idx[0]).days / 365.25) * np.where(idx.dayofweek >= 5, 0.35, 1.2)
    level = level * np.where((idx.month == 12) & (idx.day >= 24), 0.55, 1.0) * np.where(idx >= "2026-12-24", factor, 1.0)
    return pd.Series(np.random.default_rng(seed).poisson(level), index=idx)


def test_christmas_finds_a_busy_one_and_leaves_calm_ones_alone():
    calm = [christmas.run(_calm_christmases(s))["test"].loc["holidays"] for s in range(200)]
    assert np.mean([c["p"] < 0.05 for c in calm]) < 0.09
    assert np.mean([c["usual"] for c in calm]) == pytest.approx(0.55, abs=0.02)
    busy = [christmas.run(_calm_christmases(s, 1.6)) for s in range(40)]
    assert np.mean([b["test"].loc["holidays", "p"] < 0.05 for b in busy]) > 0.8 and busy[0]["last"] == 27
