"""Synthetic paper-level data with a known author population: team size
drifts from a mean of 2 to 5 persons, authors join and leave at known rates."""

from __future__ import annotations

import numpy as np
import pandas as pd


def letters(i: int) -> str:
    out = ""
    i += 26 * 27
    while i:
        i, r = divmod(i, 26)
        out = "abcdefghijklmnopqrstuvwxyz"[r] + out
    return out


def true_mean_team(t_years: np.ndarray, years: float) -> np.ndarray:
    return 2.0 + 3.0 * t_years / years


def make_papers(start="2000-01-01", end="2020-12-31", papers_per_day=6.0, seed=4, collab_rate=0.01):
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    years = (days[-1] - days[0]).days / 365.2425
    pool: list[int] = []
    next_id = 0
    retire_at: dict[int, pd.Timestamp] = {}
    rows = []
    for d in days:
        t = (d - days[0]).days / 365.2425
        pool = [a for a in pool if retire_at[a] > d]
        for _ in range(rng.poisson(papers_per_day * (1 + t / years))):
            mean = true_mean_team(np.array([t]), years)[0]
            k = 1 + rng.negative_binomial(4, 4 / (4 + mean - 1))
            authors = []
            for _ in range(k):
                if pool and rng.random() < 0.85:
                    authors.append(int(rng.choice(pool)))
                else:
                    a = next_id
                    next_id += 1
                    retire_at[a] = d + pd.Timedelta(days=int(rng.exponential(365 * 6)) + 30)
                    pool.append(a)
                    authors.append(a)
            authors = list(dict.fromkeys(authors))
            names = [f"{letters(a).title()} Sur{letters(a)}" for a in authors]
            collab = rng.random() < collab_rate
            if collab:
                names.append("Big Detector Collaboration")
            rows.append({"base_id": f"x{len(rows)}", "day": d + pd.Timedelta(hours=10), "authors": names,
                         "n_authors": len(names), "n_person_authors": len(authors), "is_collaboration": collab,
                         "title": "t"})
    df = pd.DataFrame(rows)
    df["day"] = df["day"].dt.normalize()
    return df, years
