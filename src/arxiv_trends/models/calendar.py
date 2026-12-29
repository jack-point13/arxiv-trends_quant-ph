"""Calendar terms: holiday windows and conference-deadline windows.

Each term is used only when the analysed range contains it at least twice,
otherwise it cannot be separated from the trend.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .basis import easter

# Conference talk-submission deadlines. Only conferences large enough to move
# daily counts belong here; more can be added once the outlier catalogue
# suggests them. The date is the day by which the manuscript had to be on
# arXiv where the call says so (QIP 2026: 10 Oct 2025, four weeks after the
# talk deadline; QIP 2027: 5 Oct 2026, with protection against moderation
# delays for submissions before 30 Sep 2026, 14:00 US Eastern), otherwise the
# talk deadline. Sources: qipconference.org/2026/call, qipconference.org/2027/call;
# earlier years from the QIP list in the original analysis script.
DEADLINES = (
    ("QIP 2021", "2020-11-20"),
    ("QIP 2023", "2022-09-23"),
    ("QIP 2024", "2023-09-15"),
    ("QIP 2025", "2024-10-05"),
    ("QIP 2026", "2025-10-10"),
    ("QIP 2027", "2026-10-05"),
)
# Day bands relative to a deadline, shared across all deadlines.
DEADLINE_BANDS = (("2nd week before", -14, -8), ("week before", -7, -1), ("week after", 0, 7))

CHRISTMAS_OFFSETS = range(-5, 13)        # 20 Dec .. 6 Jan around 25 Dec
EASTER_OFFSETS = range(-2, 2)            # Good Friday .. Easter Monday


def christmas_columns(index: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    years = range(index.min().year - 1, index.max().year + 1)
    for off in CHRISTMAS_OFFSETS:
        days = {pd.Timestamp(y, 12, 25) + pd.Timedelta(days=off) for y in years}
        cols.append(index.isin(list(days)).astype(float))
        d = pd.Timestamp(2001, 12, 25) + pd.Timedelta(days=off)
        names.append(f"xmas:{d:%d %b}")
    return np.column_stack(cols), names


def easter_columns(index: pd.DatetimeIndex) -> tuple[np.ndarray, list[str]]:
    years = range(index.min().year, index.max().year + 1)
    labels = {-2: "Good Friday", -1: "Holy Saturday", 0: "Easter Sunday", 1: "Easter Monday"}
    cols, names = [], []
    for off in EASTER_OFFSETS:
        days = [easter(y) + pd.Timedelta(days=off) for y in years]
        cols.append(index.isin(days).astype(float))
        names.append(f"easter:{labels[off]}")
    return np.column_stack(cols), names


def holiday_occurrences(index: pd.DatetimeIndex) -> int:
    """How many Christmas windows the range covers (at least partly)."""
    years = range(index.min().year - 1, index.max().year + 1)
    return sum(index.isin([pd.Timestamp(y, 12, 25)]).any() or
               ((index >= pd.Timestamp(y, 12, 20)) & (index <= pd.Timestamp(y + 1, 1, 6))).any()
               for y in years)


def deadline_dates(index: pd.DatetimeIndex, table=DEADLINES) -> list[tuple[str, pd.Timestamp]]:
    lo, hi = index.min() - pd.Timedelta(days=7), index.max() + pd.Timedelta(days=14)
    return [(n, pd.Timestamp(d)) for n, d in table if lo <= pd.Timestamp(d) <= hi]


def deadline_columns(index: pd.DatetimeIndex, dates) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    for name, a, b in DEADLINE_BANDS:
        m = np.zeros(len(index))
        for _, d in dates:
            m += ((index >= d + pd.Timedelta(days=a)) & (index <= d + pd.Timedelta(days=b))).astype(float)
        cols.append(np.minimum(m, 1.0))
        names.append(f"deadline:{name}")  # e.g. "deadline:week before"
    return np.column_stack(cols), names
