"""Model-free descriptions: weekday-resolved moving averages (the original
script's Stage I, fixed) and the MSTL cross-check."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def weekday_structure(daily: pd.DataFrame, weeks: int = 8, holiday_weeks: bool = False) -> pd.DataFrame:
    """For each complete week (ending on the week's last weekday present):
    the mean of the last ``weeks`` occurrences of each weekday, the weekday
    and weekend means and their ratio. Weeks touching 20 Dec - 6 Jan are
    excluded unless ``holiday_weeks``."""
    s = daily["papers"]
    present = sorted(set(s.index.dayofweek))
    per_day = {}
    for d in present:
        sub = s[s.index.dayofweek == d]
        per_day[d] = sub.rolling(weeks, min_periods=weeks).mean()
    md = s.index.month * 100 + s.index.day
    in_hol = pd.Series((md >= 1220) | (md <= 106), index=s.index)
    week = s.index.to_period("W-SUN")
    rows = []
    for wk, idx in s.groupby(week).groups.items():
        idx = pd.DatetimeIndex(idx)
        if len(idx) != len(present):
            continue
        if not holiday_weeks and in_hol.loc[idx].any():
            continue
        vals = {WEEKDAY_NAMES[d]: per_day[d].get(idx[idx.dayofweek == d][0], np.nan) for d in present}
        rec = {"week_end": idx.max(), **vals}
        wk_days = [vals[WEEKDAY_NAMES[d]] for d in present if d < 5]
        we_days = [vals[WEEKDAY_NAMES[d]] for d in present if d >= 5]
        rec["weekday_mean"] = np.mean(wk_days) if all(np.isfinite(wk_days)) else np.nan
        rec["weekend_mean"] = np.mean(we_days) if we_days and all(np.isfinite(we_days)) else np.nan
        rec["weekend_to_weekday"] = (rec["weekend_mean"] / rec["weekday_mean"]
                                     if np.isfinite(rec["weekend_mean"]) and rec["weekday_mean"] > 0 else np.nan)
        rows.append(rec)
    return pd.DataFrame(rows).set_index("week_end") if rows else pd.DataFrame()


def mstl_check(daily: pd.DataFrame, model_trend: pd.Series, business_days: bool,
               tolerance_pct: float = 10.0) -> tuple[pd.DataFrame, dict]:
    """Independent decomposition (MSTL on log1p counts) compared with the
    model trend over the interior of the range."""
    from statsmodels.tsa.seasonal import MSTL
    y = np.log1p(daily["papers"].to_numpy(dtype=float))
    periods = (5, 261) if business_days else (7, 365)
    periods = tuple(p for p in periods if len(y) >= 2 * p)
    if not periods:
        return pd.DataFrame(), {"ran": False, "reason": "range too short"}
    res = MSTL(y, periods=periods, iterate=2).fit()
    # MSTL works on log1p; its level is a geometric-type mean. Rescale to the
    # model's arithmetic level by matching medians, then compare shape.
    mstl_level = np.expm1(res.trend)
    df = pd.DataFrame({"mstl_trend": mstl_level, "model_trend": model_trend.to_numpy()}, index=daily.index)
    n = len(df)
    core = df.iloc[int(0.05 * n): int(0.95 * n)]
    core = core[core["model_trend"] > 1]
    if core.empty:
        return df, {"ran": True, "comparable": False}
    scale = np.median(core["model_trend"] / core["mstl_trend"].clip(lower=1e-9))
    rel = (core["mstl_trend"] * scale / core["model_trend"] - 1).abs() * 100
    df["mstl_trend_rescaled"] = df["mstl_trend"] * scale
    out = {"ran": True, "comparable": True, "scale": float(scale),
           "median_abs_diff_pct": float(rel.median()), "p95_abs_diff_pct": float(rel.quantile(0.95)),
           "agrees": bool(rel.quantile(0.95) <= tolerance_pct), "tolerance_pct": tolerance_pct}
    return df, out
