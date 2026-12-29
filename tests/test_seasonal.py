"""Stage 2 known-answer tests: synthetic series with set weekday factors,
annual cycle, holiday drop, deadline boost and growth must be recovered."""

import numpy as np
import pandas as pd
import pytest

from arxiv_trends.describe import mstl_check, weekday_structure
from arxiv_trends.models.calendar import DEADLINES
from arxiv_trends.models.seasonal import capabilities, fit_seasonal, holdout_folds
from arxiv_trends.outliers import catalogue, recurring
from synth import TRUE_WEEKDAY, make_daily


@pytest.fixture(scope="module")
def fitted():
    daily, truth = make_daily(start="2012-01-01", end="2026-11-30", level0=12, growth=0.09,
                              deadlines=[d for _, d in DEADLINES], seed=11)
    return daily, truth, fit_seasonal(daily, n_boot=40, seed=2)


def test_weekday_factors_recovered(fitted):
    _, _, res = fitted
    est = res.weekday_profile.iloc[-1].to_numpy()
    assert np.max(np.abs(est - TRUE_WEEKDAY)) < 0.06


def test_trend_and_growth_recovered(fitted):
    daily, truth, res = fitted
    comp = res.components
    # The model trend averages over holidays (~2% below the holiday-free level).
    rel = comp["trend"].to_numpy() / truth["trend"] - 1
    core = slice(180, len(rel) - 180)
    assert np.median(np.abs(rel[core])) < 0.04
    # Growth: true log-growth is 0.09 + d/dt 0.15 sin(t/3) = 0.09 + 0.05 cos(t/3).
    t = (comp.index - comp.index[0]).days.to_numpy() / 365.2425
    true_g = 0.09 + 0.05 * np.cos(t / 3)
    err = np.abs(comp["growth_log_per_year"].to_numpy() - true_g)[core]
    assert np.median(err) < 0.02
    inside = (comp["trend_lo"] <= comp["trend"]) & (comp["trend"] <= comp["trend_hi"])
    assert inside.all()


def test_calendar_effects_recovered(fitted):
    _, _, res = fitted
    eff = res.calendar_effects.set_index("term")["factor"]
    assert 0.25 < eff["xmas:27 Dec"] < 0.5            # true 0.35
    assert 1.12 < eff["deadline:week before"] < 1.4        # true 1.25
    assert 0.85 < eff["deadline:2nd week before"] < 1.15      # true 1.0


def test_annual_cycle_selected_and_factors_normalised(fitted):
    _, _, res = fitted
    s = res.summary
    assert s["spec"]["harmonics"] >= 2
    assert s["seasonal_factor_mean_ok"] and s["adjusted_vs_raw_ok"]
    assert 0.9 < s["quantile_residual_sd"] < 1.1
    prof = res.annual_profile.iloc[:, -1]
    assert prof.loc[215:229].mean() < prof.loc[270:300].mean()   # August dip below October


def test_short_range_switches_terms_off():
    daily, _ = make_daily(start="2024-01-01", end="2025-03-31", level0=40)
    caps = capabilities(daily.index)
    assert not caps.annual and not caps.varying and caps.holidays
    res = fit_seasonal(daily, n_boot=0)
    assert res.summary["spec"]["harmonics"] == 0 and np.isfinite(res.components["trend"]).all()


def test_business_day_series():
    daily, _ = make_daily(start="2018-01-01", end="2024-12-31", level0=30)
    biz = daily[daily.index.dayofweek < 5]
    res = fit_seasonal(biz, n_boot=0, max_harmonics=2)
    assert list(res.weekday_profile.columns) == ["Mon", "Tue", "Wed", "Thu", "Fri"]


def test_folds_cover_every_day_once():
    folds = holdout_folds(1000)
    allidx = np.concatenate(folds)
    assert len(allidx) == 1000 and len(set(allidx)) == 1000


def test_outlier_catalogue_finds_injected_spike(fitted):
    daily, _, _ = fitted
    d = daily.copy()
    spike_day = pd.Timestamp("2019-06-12")
    d.loc[spike_day, "papers"] += 150
    res = fit_seasonal(d, n_boot=0, max_harmonics=3)
    papers = pd.DataFrame({"day": [spike_day] * 5, "title": ["Proceedings of the Workshop on Qubits"] * 5})
    cat = catalogue(res.components, papers)
    top = cat.iloc[0]
    assert str(top["start"]) == "2019-06-12" and top["sign"] == "high" and top["tier"] == "strong"
    assert "proceedings" in top["title_words"]


def test_recurring_anomalies():
    cat = pd.DataFrame({"start": ["2018-09-20", "2019-09-18", "2020-09-22", "2021-03-01"],
                        "sign": ["high"] * 4, "excess": [30, 40, 35, 50]})
    rec = recurring(cat)
    assert len(rec) == 1 and rec.iloc[0]["n_years"] == 3


def test_weekday_structure_and_mstl(fitted):
    daily, _, res = fitted
    ws = weekday_structure(daily)
    assert ws["weekend_to_weekday"].between(0.1, 0.5).mean() > 0.9
    _, info = mstl_check(daily, res.components["trend"], business_days=False)
    assert info["ran"] and info["agrees"]


def test_figures_render_both_shapes_and_fallback(fitted, tmp_path):
    from arxiv_trends.figures.descriptive import Context, make_all
    daily, _, res = fitted
    ctx = Context("quant-ph", "primary", "et", "2012-01-01", "2026-11-30", "2026-12-16")
    files = make_all(tmp_path, ctx, daily, {"seasonal": res, "weekday_structure": weekday_structure(daily)})
    names = {p.name for p in files}
    for stem in ("01_headline", "02_weekdays", "03_decomposition", "04_calendar", "05_growth", "06_diagnostics"):
        assert f"{stem}.png" in names and f"{stem}_square.pdf" in names
    short = make_all(tmp_path / "short", ctx, daily.iloc[:20], {})
    assert {p.name for p in short} == {"01_headline.png", "01_headline.pdf",
                                       "01_headline_square.png", "01_headline_square.pdf"}
