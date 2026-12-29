"""Synthetic daily series with known components, for known-answer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from arxiv_trends.models.basis import easter

TRUE_WEEKDAY = np.array([1.30, 1.38, 1.36, 1.28, 1.05, 0.30, 0.33])   # Mon..Sun, mean 1
TRUE_WEEKDAY = TRUE_WEEKDAY / TRUE_WEEKDAY.mean()


def true_annual(doy: np.ndarray) -> np.ndarray:
    a = 1 - 0.10 * np.exp(-0.5 * ((doy - 222) / 14) ** 2) + 0.06 * np.exp(-0.5 * ((doy - 285) / 25) ** 2)
    return a / a.mean() if np.ndim(doy) and len(doy) == 365 else a


def make_daily(start="1995-01-01", end="2026-11-30", seed=3, alpha=0.04,
               christmas=0.35, deadline_boost=0.25, deadlines=(), level0=3.0, growth=0.12,
               events=(), solo_share=0.15, solo_events=(), wiggle=0.15):
    """``events``: dicts {shape, date, size, param} injected multiplicatively on
    submissions (size = level change, or growth change per year for 'slope';
    param = ramp width or pulse half-life in months). ``solo_events`` act the
    same way on the odds of a paper being single-authored."""
    idx = pd.date_range(start, end, freq="D", name="day")
    t = (idx - idx[0]).days.to_numpy() / 365.2425
    trend = level0 * np.exp(growth * t + wiggle * np.sin(t / 3))
    wd = TRUE_WEEKDAY[idx.dayofweek]
    ann_full = true_annual(np.arange(1, 366))
    ann = (ann_full / ann_full.mean())[np.minimum(idx.dayofyear.to_numpy(), 365) - 1]
    md = idx.month * 100 + idx.day
    hol = np.where((md >= 1224) | (md <= 101), christmas, 1.0)
    for y in range(idx.year.min(), idx.year.max() + 1):
        e = easter(y)
        hol = np.where((idx >= e - pd.Timedelta(days=2)) & (idx <= e + pd.Timedelta(days=1)), 0.7, hol)
    dl = np.ones(len(idx))
    for d in deadlines:
        d = pd.Timestamp(d)
        dl = np.where((idx >= d - pd.Timedelta(days=7)) & (idx <= d - pd.Timedelta(days=1)), 1 + deadline_boost, dl)
    ev_factor = np.ones(len(idx))
    for e in events:
        ev_factor *= event_multiplier(idx, e)
    mu = trend * wd * ann * hol * dl * ev_factor
    rng = np.random.default_rng(seed)
    y = rng.poisson(rng.gamma(1 / alpha, alpha * mu))
    odds = np.full(len(idx), solo_share / (1 - solo_share))
    for e in solo_events:
        odds = odds * event_multiplier(idx, e)
    p_solo = odds / (1 + odds)
    solo = rng.binomial(y, p_solo)
    slots = solo + rng.poisson(np.maximum(y - solo, 0) * 3.2) + (y - solo)
    cs = rng.binomial(y, 0.12)
    df = pd.DataFrame({"papers": y, "solo_papers": solo, "author_slots": slots, "cs_listed": cs}, index=idx)
    return df, {"trend": trend, "mu": mu, "growth": growth, "event_factor": ev_factor}


def event_multiplier(idx, e) -> np.ndarray:
    from arxiv_trends.models.events import shape_columns
    cols = shape_columns(pd.Series(idx), pd.Timestamp(e["date"]), e["shape"], e.get("param"))
    return np.exp(np.log1p(e["size"]) * cols[:, 0])
