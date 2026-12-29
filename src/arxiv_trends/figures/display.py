"""What the figures show of a long series.

An archive's first months hold a handful of papers a day; on a log axis
they take half the panel and draw a false explosion. Figures therefore start
where the series has settled: the first month after which the trailing
180-day mean reaches one paper a day. Tables keep everything.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd


def display_start(daily: pd.DataFrame | pd.Series, per_day: float = 1.0) -> pd.Timestamp:
    s = daily["papers"] if isinstance(daily, pd.DataFrame) else daily
    if len(s) == 0:
        return pd.Timestamp("1900-01-01")
    m = s.rolling(180, min_periods=150).mean()
    ok = m[m >= per_day]
    if len(ok) == 0 or ok.index[0] <= s.index[0] + pd.Timedelta(days=200):
        # Never sparse (or sparse throughout): show everything.
        if s.iloc[:90].mean() >= per_day or len(ok) == 0:
            return s.index[0]
    d = ok.index[0]
    return pd.Timestamp(year=d.year, month=d.month, day=1) + pd.offsets.MonthBegin(1)


def _trim(x, d0: pd.Timestamp):
    if isinstance(x, (pd.DataFrame, pd.Series)) and len(x):
        idx = x.index
        if isinstance(idx, pd.DatetimeIndex):
            return x.loc[idx >= d0]
        if isinstance(idx, pd.PeriodIndex):
            return x.loc[idx.to_timestamp(how="end") >= d0]
        if pd.api.types.is_integer_dtype(idx) and len(idx) and 1900 <= int(np.min(idx)) and int(np.max(idx)) <= 2200:
            return x.loc[idx >= d0.year]
        if isinstance(x, pd.DataFrame):
            for col in ("day", "date", "quarter", "month"):
                if col in x.columns and pd.api.types.is_datetime64_any_dtype(x[col]):
                    return x.loc[x[col] >= d0]
            if "year" in x.columns and pd.api.types.is_integer_dtype(x["year"]):
                return x.loc[x["year"] >= d0.year]
    return x


def trimmed(obj, d0: pd.Timestamp):
    """A shallow copy of a result object (dataclass) or frame with every
    time-indexed table cut at ``d0``."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        changes = {}
        for f in dataclasses.fields(obj):
            v = getattr(obj, f.name)
            t = _trim(v, d0)
            if t is not v:
                changes[f.name] = t
        if not changes:
            return obj
        try:
            return dataclasses.replace(obj, **changes)
        except TypeError:          # fields with init=False
            new = dataclasses.copy.copy(obj) if hasattr(dataclasses, "copy") else __import__("copy").copy(obj)
            for k, v in changes.items():
                setattr(new, k, v)
            return new
    return _trim(obj, d0)


def figure_view(daily: pd.DataFrame, extras: dict) -> tuple[pd.DataFrame, dict, pd.Timestamp]:
    d0 = display_start(daily)
    if d0 <= daily.index[0]:
        return daily, extras, daily.index[0]
    view = dict(extras)
    for key, v in extras.items():
        if isinstance(v, (pd.DataFrame, pd.Series)) and key not in ("breaks",):
            view[key] = _trim(v, d0)
    for key in ("seasonal", "authorship"):
        if view.get(key) is not None:
            view[key] = trimmed(view[key], d0)
    seas = view.get("seasonal")
    ap = getattr(seas, "annual_profile", None)
    if ap is not None and len(ap.columns) > 1:
        # Period columns are labelled "YYYY-YYYY"; drop periods that begin before the display start.
        keep = [c for c in ap.columns if not str(c)[:4].isdigit() or int(str(c)[:4]) >= d0.year]
        if keep and len(keep) < len(ap.columns):
            view["seasonal"] = dataclasses.replace(seas, annual_profile=ap[keep])
    if view.get("regimes") is not None and getattr(view["regimes"], "productivity", None) is not None:
        view["regimes"] = dataclasses.replace(view["regimes"],
                                              productivity=_trim(view["regimes"].productivity, d0))
    return daily.loc[daily.index >= d0], view, d0
