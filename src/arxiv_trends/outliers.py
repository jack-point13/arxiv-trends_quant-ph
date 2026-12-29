"""Outlier catalogue and recurring-anomaly detection.

Days whose randomised quantile residual exceeds a threshold are merged into
episodes of consecutive days. Each episode carries the most frequent title
words of its papers, to help identify proceedings volumes, conference batches
or data glitches when matching against known events later.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

STOPWORDS = set("""a an and are as at be by for from in into is it its of on or over the their
this to under using via with without towards toward new based between beyond through
quantum""".split())
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{2,}")


def title_words(titles, top: int = 6) -> str:
    c = Counter(w.lower() for t in titles for w in _WORD.findall(t or "") if w.lower() not in STOPWORDS)
    return ", ".join(f"{w} ({n})" for w, n in c.most_common(top))


def catalogue(comp: pd.DataFrame, papers: pd.DataFrame | None, loose: float = 3.0,
              strong: float = 4.0) -> pd.DataFrame:
    """One row per episode of consecutive days with |residual| > ``loose``
    and the same sign."""
    r = comp["quantile_residual"]
    flag = r.abs() > loose
    if not flag.any():
        return pd.DataFrame(columns=["start", "end", "days", "sign", "tier", "observed", "expected",
                                     "excess", "max_abs_residual", "weekdays", "title_words"])
    sign = np.sign(r)
    days = comp.index[flag]
    groups, current = [], [days[0]]
    for prev, d in zip(days[:-1], days[1:]):
        gap = (d - prev).days
        consecutive = gap == 1 or (gap <= 3 and d.dayofweek == 0)   # business-day series
        if consecutive and sign[d] == sign[prev]:
            current.append(d)
        else:
            groups.append(current)
            current = [d]
    groups.append(current)
    by_day = None
    if papers is not None and len(papers) and "day" in papers:
        by_day = papers.groupby("day")["title"].apply(list)
    rows = []
    for g in groups:
        sub = comp.loc[g]
        titles = [t for d in g for t in (by_day.get(d, []) if by_day is not None else [])]
        mx = float(sub["quantile_residual"].abs().max())
        rows.append({
            "start": g[0].date(), "end": g[-1].date(), "days": len(g),
            "sign": "high" if sign[g[0]] > 0 else "low",
            "tier": "strong" if mx > strong else "loose",
            "observed": int(sub["papers"].sum()), "expected": round(float(sub["expected"].sum()), 1),
            "excess": round(float((sub["papers"] - sub["expected"]).sum()), 1),
            "max_abs_residual": round(mx, 2),
            "weekdays": ",".join(d.day_name()[:3] for d in g),
            "title_words": title_words(titles) if titles else "",
        })
    return pd.DataFrame(rows).sort_values("max_abs_residual", ascending=False).reset_index(drop=True)


def recurring(cat: pd.DataFrame, window_days: int = 5, min_years: int = 3) -> pd.DataFrame:
    """High-side episodes that come back within ``window_days`` of the same
    calendar date in at least ``min_years`` different years: candidate
    deadlines or annual events."""
    hi = cat[cat["sign"] == "high"].copy()
    if hi.empty:
        return pd.DataFrame(columns=["typical_date", "years", "n_years", "mean_excess"])
    hi["doy"] = pd.to_datetime(hi["start"]).dt.dayofyear
    hi["year"] = pd.to_datetime(hi["start"]).dt.year
    hi = hi.sort_values("doy")
    clusters, used = [], set()
    for i, row in hi.iterrows():
        if i in used:
            continue
        dist = np.minimum((hi["doy"] - row["doy"]).abs(), 365 - (hi["doy"] - row["doy"]).abs())
        members = hi[dist <= window_days]
        years = sorted(set(members["year"]))
        if len(years) >= min_years:
            used.update(members.index)
            typical = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(members["doy"].median()) - 1)
            clusters.append({"typical_date": typical.strftime("%d %b"), "years": ", ".join(map(str, years)),
                             "n_years": len(years), "mean_excess": round(float(members["excess"].mean()), 1)})
    return pd.DataFrame(clusters).sort_values("n_years", ascending=False).reset_index(drop=True) if clusters \
        else pd.DataFrame(columns=["typical_date", "years", "n_years", "mean_excess"])
