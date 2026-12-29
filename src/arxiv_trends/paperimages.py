"""The two images of the paper: the spiral of all days, and the levels of water."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

SERIF = "EB Garamond"


def _geometry(days: pd.DatetimeIndex, counts: np.ndarray, R: float, core: float = 0.06):
    """Radius grows by the same amount for every paper (so each turn is as
    wide as its year's output); angle by day of the year. Returns radius,
    angle and the local gap between turns."""
    c = np.asarray(counts, dtype=float)
    cum = (np.cumsum(c) - 0.5 * c) / max(c.sum(), 1)
    r = R * (core + (1 - core) * cum)
    frac = (days.dayofyear.to_numpy() - 0.5) / np.where(days.is_leap_year, 366, 365)
    theta = np.pi / 2 - 2 * np.pi * frac
    # Gap to the next turn: the radius a year later minus the radius now.
    s = pd.Series(r, index=days)
    ahead = s.reindex(days + pd.DateOffset(years=1)).to_numpy()
    year_rate = pd.Series(c, index=days).rolling(365, min_periods=30, center=True).sum().to_numpy()
    est = R * (1 - core) * (year_rate / max(c.sum(), 1))
    gap = np.where(np.isfinite(ahead), ahead - r, est)
    return r, theta, np.maximum(gap, 0)


def spiral(ax, daily: pd.Series, hint, R: float, ink: str, accent: str, paper: str = "#ffffff", pt: float = 0.62, lw: float = 1.05) -> None:
    """One turn a year, January at the top, around the origin. The spiral moves
    outwards by the same step for every paper, a hairline is a day, and its length
    is the day's papers against the year's average. ``hint`` holds the likely date
    of the change in growth and its range: a bead and a brush stroke."""
    days, n = daily.index, daily.to_numpy(dtype=float)
    mix = lambda t: tuple((1 - t) * np.array(to_rgb(paper)) + t * np.array(to_rgb(ink)))
    r, th, gap = _geometry(days, n, R)
    mean = pd.Series(n, index=days).groupby(days.year).transform("mean").to_numpy()
    length = np.clip(n / np.maximum(mean * 1.35, 1e-9), 0, 1.1) * gap * 0.92
    x0, y0 = r * np.cos(th), r * np.sin(th)
    segs = np.stack([np.column_stack([x0, y0]), np.column_stack([(r + length) * np.cos(th), (r + length) * np.sin(th)])], axis=1)
    # The dense core is drawn finer, so that it does not clot.
    ax.add_collection(LineCollection(segs, colors=ink, linewidths=0.26 * lw * np.clip(0.45 + 0.85 * (r / R) ** 1.5, 0.45, 1.3),
                                     capstyle="butt", zorder=3))
    ax.plot(x0, y0, color=mix(0.2), lw=0.22 * lw, zorder=2)
    ax.plot([0, 0], [R + 3, R + 5.5], color=mix(0.45), lw=0.35 * lw)
    ax.text(0, R + 9, "J", fontsize=6 * pt, family=SERIF, color=mix(0.5), ha="center", va="center")
    size = 6.4 * pt
    unit = size * 420.0 / (ax.figure.get_figwidth() * 72)
    for y in (2005, 2015, days[-1].year):
        i = days.searchsorted(pd.Timestamp(y, 1, 1))
        if days[0].year < y and gap[i] > 1.05 * unit:
            ax.text(0.4 * unit, r[i] + gap[i] * 0.5, str(y), fontsize=size, family=SERIF, color=mix(0.6), alpha=0.85,
                    ha="left", va="center", zorder=4)
    on, lo, hi = (pd.Timestamp(t) for t in hint)
    i = np.flatnonzero((days >= lo) & (days <= hi))
    k = int(np.clip(days.searchsorted(on), i[0], i[-1]))
    w = np.where(i <= k, (i - i[0] + 1) / max(k - i[0] + 1, 1), (i[-1] - i + 1) / max(i[-1] - k + 1, 1))
    at = np.column_stack([x0[i], y0[i]])
    ax.add_collection(LineCollection(np.stack([at[:-1], at[1:]], axis=1), colors=accent,
                                     linewidths=(0.35 + 1.5 * w[:-1] ** 1.3) * 0.8 * lw, capstyle="round", zorder=5))
    ax.scatter([x0[k]], [y0[k]], s=26, color=accent, edgecolor=paper, linewidth=0.6 * lw, zorder=6)


def doorway(ax, d: dict, side: str, top: float, ink: str, blue: str, paper: str, lw: float) -> None:
    """One doorway: the past in ink, the years ahead in blue, on ``paper``."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, top)
    ax.set_axis_off()
    x = d["grid"]
    past, ahead = d["past"], d[side]
    pap = np.array(to_rgb(paper))
    mix = lambda col, t: tuple(pap + (np.array(to_rgb(col)) - pap) * t)
    last = max(past)
    floor = np.zeros(len(x))
    # A wash between one year and the next, darker with depth. The water of the past is ink and blue in equal parts.
    ys = sorted(past)
    deep = tuple((np.array(to_rgb(ink)) + np.array(to_rgb(blue))) / 2)
    for i, y in enumerate(ys):
        v = past[y]
        if y == last and np.isfinite(v).any():             # the last days of an unfinished year keep its level
            v = np.where(np.isfinite(v), v, np.minimum(pd.Series(v).ffill(), ahead[last + 1]))
        t = 0.46 - 0.26 * (np.nanmean(v) / np.nanmean(past[last])) ** 0.6
        up = np.where(np.isfinite(v), np.fmax(v, floor), floor)
        ax.fill_between(x, floor, up, color=mix(deep, t), lw=0, zorder=1)
        floor = up
    for j, y in enumerate(sorted(ahead)):
        up = np.maximum(ahead[y], floor)
        ax.fill_between(x, floor, up, color=mix(blue, max(0.20 - 0.035 * j, 0.03)), lw=0, zorder=1)
        floor = up
    segs, cols, ws = [], [], []
    for y in ys:
        ok = np.isfinite(past[y])
        a = (y - ys[0]) / max(last - ys[0], 1)
        segs.append(np.column_stack([x[ok], past[y][ok]]))
        cols.append(mix(ink, 0.50 + 0.50 * a ** 2))
        ws.append(lw * (0.45 + 0.75 * a ** 3))
    ws[-1] = lw * 2.0                                # today's water is the heaviest line
    for y in sorted(ahead):
        segs.append(np.column_stack([x, ahead[y]]))
        cols.append(mix(blue, 0.95))
        ws.append(lw * 1.15)
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=ws, capstyle="butt", joinstyle="round", zorder=3))
