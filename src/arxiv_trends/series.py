"""Turn the paper table into daily series: listing filter, day definition,
counts and rolling windows."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .config import ARXIV_CUTOFF_HOUR_ET, ARXIV_TZ, DAY_DEFINITIONS, LISTINGS


def filter_listing(papers: pd.DataFrame, listing: str) -> pd.DataFrame:
    if listing not in LISTINGS:
        raise ValueError(f"listing must be one of {LISTINGS}")
    if listing == "all":
        return papers
    mask = papers["is_primary"].astype(bool)
    return papers[mask if listing == "primary" else ~mask]


def assign_day(published_utc: pd.Series, how: str) -> pd.Series:
    """Map UTC submission timestamps to a calendar day (tz-naive dates).

    * ``utc``: UTC calendar date.
    * ``et``: US Eastern calendar date, daylight saving handled.
    * ``arxiv-cycle``: the weekday whose 14:00 ET cutoff closes the cycle the
      paper was submitted in. Submissions from Friday 14:00 to Monday 14:00
      all belong to Monday, so this definition has no weekend days. arXiv
      holidays are not modelled here.
    """
    if how not in DAY_DEFINITIONS:
        raise ValueError(f"day definition must be one of {DAY_DEFINITIONS}")
    ts = pd.to_datetime(published_utc, utc=True)
    if how == "utc":
        return ts.dt.tz_localize(None).dt.normalize()
    local = ts.dt.tz_convert(ARXIV_TZ)
    day = local.dt.tz_localize(None).dt.normalize()
    if how == "et":
        return day
    after_cutoff = local.dt.hour >= ARXIV_CUTOFF_HOUR_ET
    day = day + pd.to_timedelta(after_cutoff.astype(int), unit="D")
    # Saturday -> Monday (+2), Sunday -> Monday (+1).
    shift = day.dt.dayofweek.map({5: 2, 6: 1}).fillna(0).astype(int)
    return day + pd.to_timedelta(shift, unit="D")


def day_index(start: date, end: date, how: str) -> pd.DatetimeIndex:
    freq = "B" if how == "arxiv-cycle" else "D"
    return pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=freq, name="day")


def with_days(papers: pd.DataFrame, how: str, start: date, end: date) -> pd.DataFrame:
    """Add a ``day`` column and keep only papers whose day lies in [start, end]."""
    out = papers.copy()
    out["day"] = assign_day(out["published"], how)
    keep = (out["day"] >= pd.Timestamp(start)) & (out["day"] <= pd.Timestamp(end))
    return out[keep].reset_index(drop=True)


def daily_counts(papers_with_days: pd.DataFrame, start: date, end: date, how: str) -> pd.DataFrame:
    idx = day_index(start, end, how)
    g = papers_with_days.groupby("day")
    out = pd.DataFrame(index=idx)
    out["papers"] = g.size().reindex(idx, fill_value=0).astype(int)
    out["author_slots"] = g["n_authors"].sum().reindex(idx, fill_value=0).astype(int)
    if {"n_person_authors", "is_collaboration"} <= set(papers_with_days.columns):
        solo = (papers_with_days["n_person_authors"] == 1) & ~papers_with_days["is_collaboration"].astype(bool)
    else:
        solo = papers_with_days["n_authors"] == 1
    out["solo_papers"] = solo.groupby(papers_with_days["day"]).sum().reindex(idx, fill_value=0).astype(int)
    out["cs_listed"] = g["has_cs_listing"].sum().reindex(idx, fill_value=0).astype(int)
    out["weekday"] = idx.dayofweek
    return out


def add_rolling(daily: pd.DataFrame, windows=(7, 30, 365), column: str = "papers") -> pd.DataFrame:
    """Rolling sums and means that start only once a full window exists."""
    out = daily.copy()
    for w in windows:
        roll = out[column].rolling(w, min_periods=w)
        out[f"{column}_sum_{w}d"] = roll.sum()
        out[f"{column}_mean_{w}d"] = roll.mean()
    return out


def mark_provisional(daily: pd.DataFrame, provisional_days: int) -> pd.DataFrame:
    out = daily.copy()
    cutoff = out.index.max() - pd.Timedelta(days=provisional_days - 1)
    out["provisional"] = out.index >= cutoff
    return out


def monthly_counts(papers: pd.DataFrame) -> pd.DataFrame:
    """Counts per UTC month for each listing definition (for validation)."""
    month = papers["published"].dt.tz_localize(None).dt.to_period("M").astype(str)
    prim = papers["is_primary"].astype(bool)
    return pd.DataFrame({
        "all": papers.groupby(month).size(),
        "primary": papers[prim].groupby(month[prim]).size(),
        "crosslist": papers[~prim].groupby(month[~prim]).size(),
    }).fillna(0).astype(int)
