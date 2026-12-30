"""Stage 4 tests. Events are injected into synthetic data with the assumed
signatures; the screen must find them, size them, date the searched one and
leave a dated non-event alone."""

import json
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from arxiv_trends.models import events as ev_mod
from arxiv_trends.models.events import (ScreenConfig, VERDICTS, make_frame, screen_events, shape_columns,
                                        summary_table)
from arxiv_trends.models.eventspec import DEFAULT_EVENTS, EventSpec, load_events, resolve_events
from synth import event_multiplier, make_daily

INJECTED = {
    "COVID-19 pandemic declared": dict(shape="pulse", date="2020-03-11", size=0.15, param=6),
    "ChatGPT released": dict(shape="ramp", date="2022-11-30", size=0.12, param=6),
    "AI acceleration": dict(shape="acceleration", date="2024-10-01", size=0.20),
    "arXiv per-submitter cap": dict(shape="step", date="2026-10-01", size=-0.15),
}
SOLO = [dict(shape="ramp", date="2022-11-30", size=0.30, param=6)]
NULL = EventSpec("Null control", date="2017-06-01", shape="step", label="Null")


def true_excess(daily, truth, name, post_months, date_):
    """(with - without) / without over the post window, from the injected signature."""
    e = INJECTED[name]
    m = event_multiplier(daily.index, e)
    mu = truth["mu"]
    d = pd.Timestamp(date_)
    post = (daily.index >= d) & (daily.index < d + pd.DateOffset(months=int(post_months)))
    post &= daily.index <= daily.index[-1]
    without = mu[post] / m[post]
    return 100 * ((mu[post]).sum() / without.sum() - 1)


@pytest.fixture(scope="module")
def screened():
    daily, truth = make_daily(start="2012-01-01", end="2026-12-15", level0=30, growth=0.08, seed=31,
                              events=list(INJECTED.values()), solo_events=SOLO)
    events = [*DEFAULT_EVENTS, NULL]
    from arxiv_trends.models.acceleration import AccelSpec, fit_series
    from arxiv_trends.models.events import Nuisance
    acc = fit_series(daily["papers"], AccelSpec(sims=0))
    extra = [Nuisance(acc.onset, acc.shape, acc.width_months)] if acc.onset is not None else []
    res, breaks = screen_events(daily, events, ScreenConfig(placebo_n=30, sims=12, robustness=False, seed=1),
                                extra_nuisance=extra)
    return daily, truth, {r.spec.name: r for r in res}, breaks


# ----------------------------------------------------------------- spec handling
def test_spec_validation():
    with pytest.raises(ValueError):
        EventSpec("x", date="2020-01-01", shape="wiggle")
    with pytest.raises(ValueError):
        EventSpec("x")                                     # neither date nor search
    with pytest.raises(ValueError):
        EventSpec("x", date="2020-01-01", search=("2020-01-01", "2020-06-01"))
    with pytest.raises(ValueError):
        EventSpec("x", date="2020-01-01", outcomes=["papers", "vibes"])


def test_load_toml_and_json(tmp_path):
    t = tmp_path / "ev.toml"
    t.write_text('[[event]]\nname = "Deadline rush"\ndate = "2024-10-05"\nshape = "pulse"\n'
                 'half_life_months = [0.25, 0.5]\npost_months = 3\n', encoding="utf-8")
    j = tmp_path / "ev.json"
    j.write_text(json.dumps({"event": [{"name": "Policy", "search": ["2021-01-01", "2021-12-01"],
                                        "shape": "break"}]}), encoding="utf-8")
    a, b = load_events(t)[0], load_events(j)[0]
    assert a.shape == "pulse" and a.half_life_months == [0.25, 0.5] and b.search == ("2021-01-01", "2021-12-01")
    assert len(resolve_events(t, "add")) == len(DEFAULT_EVENTS) + 1
    assert [e.name for e in resolve_events(t, "replace")] == ["Deadline rush"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"event": [{"name": "x", "date": "2020-01-01", "colour": "red"}]}))
    with pytest.raises(ValueError):
        load_events(bad)


def test_shape_columns():
    mid = pd.Series(pd.date_range("2020-01-01", periods=400, freq="D"))
    d = pd.Timestamp("2020-06-01")
    step = shape_columns(mid, d, "step", None)[:, 0]
    ramp = shape_columns(mid, d, "ramp", 6)[:, 0]
    pulse = shape_columns(mid, d, "pulse", 3)[:, 0]
    assert step[mid < d].sum() == 0 and (step[mid >= d] == 1).all()
    assert ramp[mid < d].max() == 0 and ramp.max() == pytest.approx(1) and np.all(np.diff(ramp) >= -1e-12)
    half = mid.searchsorted(d + pd.Timedelta(days=round(365.2425 / 4)))
    assert pulse[half] == pytest.approx(0.5, abs=0.01)
    assert shape_columns(mid, d, "break", None).shape[1] == 2


def test_weekly_frame_drops_partial_weeks():
    daily, _ = make_daily(start="2024-01-03", end="2024-03-30", level0=20)
    f = make_frame(daily, "weekly")
    assert (f["exposure"] == 7).all() and f["papers"].sum() < daily["papers"].sum()


# ----------------------------------------------------------------- known answers
@pytest.mark.parametrize("name", ["COVID-19 pandemic declared", "ChatGPT released", "arXiv per-submitter cap"])
def test_fixed_events_recovered(screened, name):
    daily, truth, res, _ = screened
    r = res[name]
    truth_pct = true_excess(daily, truth, name, r.spec.post_months, r.spec.date)
    p = r.primary
    assert 100 * p.lo <= truth_pct <= 100 * p.hi, (name, truth_pct, p.lo, p.hi)
    assert np.sign(p.rel) == np.sign(truth_pct)


def test_ramp_shape_and_secondary(screened):
    _, _, res, _ = screened
    r = res["ChatGPT released"]
    assert r.primary.param in (3, 6, 12)
    sec = r.secondary.set_index("outcome")
    assert sec.loc["solo_share", "excess_pct"] > 10          # injected +30% odds
    assert abs(sec.loc["cs_share", "excess_pct"]) < sec.loc["solo_share", "excess_pct"] / 2


def test_null_event_not_flagged(screened):
    _, _, res, _ = screened
    r = res["Null control"]
    assert r.primary.lo <= 0 <= r.primary.hi
    assert r.verdict == VERDICTS["ordinary"]


def test_calibration_outputs(screened):
    _, _, res, _ = screened
    for r in res.values():
        if r.primary is None:
            continue
        assert 0 <= r.false_alarm_rate <= 1
        assert len(r.placebo) >= 10 and 0 < r.p_placebo <= 1
        assert "power_curve" in r.mde


def test_breaks_and_summary(screened):
    _, _, res, breaks = screened
    s = summary_table(list(res.values()))
    assert set(s["verdict"]) <= set(VERDICTS.values())
    assert len(breaks) >= 1 and {"date", "type", "interval_start", "interval_end"} <= set(breaks.columns)
    for _, b in breaks.iterrows():
        assert pd.Timestamp(b["interval_start"]) <= pd.Timestamp(b["date"]) <= pd.Timestamp(b["interval_end"])


def test_range_rules():
    daily, _ = make_daily(start="2019-01-01", end="2024-06-30", level0=30)
    evs = [EventSpec("Too early", date="2019-06-01"), EventSpec("Outside", date="2010-01-01"),
           EventSpec("Too late", date="2024-06-01")]
    res, _ = screen_events(daily, evs, ScreenConfig(placebo_n=5, sims=0, robustness=False, secondary=False))
    v = {r.spec.name: r.verdict for r in res}
    assert v == {"Too early": VERDICTS["insufficient"], "Outside": VERDICTS["out"], "Too late": VERDICTS["insufficient"]}


def test_robustness_grid_dimensions():
    daily, _ = make_daily(start="2014-01-01", end="2023-12-31", level0=30, seed=5,
                          events=[dict(shape="step", date="2020-01-01", size=0.15)])
    ev = EventSpec("Jump", date="2020-01-01", shape="step", outcomes=["papers"])
    res, _ = screen_events(daily, [ev], ScreenConfig(placebo_n=8, sims=0, robustness=True, secondary=False),
                           variant_daily=lambda listing, day: daily,
                           outlier_days={pd.Timestamp("2019-05-05")})
    rob = res[0].robustness
    assert {"aggregation", "trend", "shift_months", "outliers", "listing", "day"} <= set(rob.columns)
    assert set(rob["aggregation"]) == {"daily", "weekly", "monthly"}
    base = rob[(rob["aggregation"] == "weekly") & (rob["shift_months"] == 0) & (rob["trend"] == "quadratic")]
    assert (base["excess_lo_pct"] > 0).all()


def _share_frame(rate, seed=3):
    days = pd.date_range("2015-01-01", "2023-12-31")
    rng = np.random.default_rng(seed)
    papers = rng.poisson(9, len(days)) + 1
    daily = pd.DataFrame({"papers": papers, "cs_listed": rng.binomial(papers, rate)}, index=days)
    return ev_mod.make_frame(daily, "weekly")


def test_rare_share_is_left_out():
    """A share met a handful of times a year (computer science in hep-th) has no
    finite fit; it is skipped instead of overflowing. An ordinary one is kept."""
    assert ev_mod.outcome_for(_share_frame(0.001), "cs_share") is None
    assert ev_mod.outcome_for(_share_frame(0.999), "cs_share") is None
    assert ev_mod.outcome_for(_share_frame(0.1), "cs_share") is not None


def test_share_mean_does_not_overflow():
    out = ev_mod.Outcome("cs_share", np.array([0.0, 5.0]), np.zeros(2), np.array([10.0, 10.0]))
    with np.errstate(all="raise", under="ignore"):
        assert np.allclose(ev_mod._mean(out, np.array([-2000.0, 2000.0])), [0, 10])


def test_reference_curve_has_no_redundant_column():
    frame = ev_mod.make_frame(pd.DataFrame({"papers": 10.0}, index=pd.date_range("2010-01-01", "2024-12-31")), "monthly")
    origin = frame["mid"].min()
    X = np.column_stack([ev_mod.base_design(frame, origin)[0], ev_mod._spline_basis(frame, origin)])
    assert np.linalg.matrix_rank(X) == X.shape[1]
