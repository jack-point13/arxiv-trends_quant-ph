"""Design-matrix building blocks.

All time axes are in years from the first day of the range, so every basis
adapts to whatever range is analysed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

YEAR_DAYS = 365.2425


def years_since(index: pd.DatetimeIndex, origin: pd.Timestamp | None = None) -> np.ndarray:
    origin = origin if origin is not None else index[0]
    return np.asarray((index - origin).days, dtype=float) / YEAR_DAYS


def bspline_basis(x: np.ndarray, n_basis: int, lo: float | None = None, hi: float | None = None,
                  degree: int = 3) -> np.ndarray:
    """Cubic B-spline basis with equally spaced knots on [lo, hi]; rows sum
    to one (so it contains the constant). Values outside [lo, hi] are
    clipped to the boundary (constant extension); forecasting models in
    stage 4 use their own straight-line trend instead."""
    lo = float(np.min(x)) if lo is None else lo
    hi = float(np.max(x)) if hi is None else hi
    if hi <= lo:
        hi = lo + 1e-9
    n_basis = max(n_basis, degree + 1)
    n_inner = n_basis - degree + 1
    inner = np.linspace(lo, hi, n_inner)
    step = inner[1] - inner[0]
    knots = np.r_[lo - step * np.arange(degree, 0, -1), inner, hi + step * np.arange(1, degree + 1)]
    xc = np.clip(x, lo, hi)
    B = BSpline.design_matrix(xc, knots, degree, extrapolate=False).toarray()
    return B[:, :n_basis] if B.shape[1] >= n_basis else B


def difference_penalty(n: int, order: int = 2) -> np.ndarray:
    if n <= order:
        return np.zeros((n, n))
    D = np.diff(np.eye(n), n=order, axis=0)
    return D.T @ D


def weekday_contrasts(index: pd.DatetimeIndex, business_days: bool) -> tuple[np.ndarray, list[int]]:
    """Sum-to-zero weekday coding: k-1 columns for k weekdays present."""
    days = list(range(5)) if business_days else list(range(7))
    wd = index.dayofweek.to_numpy()
    ref = days[-1]
    cols = []
    for d in days[:-1]:
        cols.append((wd == d).astype(float) - (wd == ref).astype(float))
    return np.column_stack(cols), days


def fourier(index: pd.DatetimeIndex, harmonics: int) -> np.ndarray:
    if harmonics <= 0:
        return np.empty((len(index), 0))
    doy = np.asarray((index - pd.Timestamp("2000-01-01")).days, dtype=float)
    return np.column_stack([f(2 * np.pi * k * doy / YEAR_DAYS)
                            for k in range(1, harmonics + 1) for f in (np.sin, np.cos)])


def row_kron(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Row-wise Kronecker product: each column of A times each column of B."""
    return (A[:, :, None] * B[:, None, :]).reshape(A.shape[0], -1)


def easter(year: int) -> pd.Timestamp:
    """Gregorian Easter Sunday (anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year, month, day)
