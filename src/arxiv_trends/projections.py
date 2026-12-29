"""What the submission cap can stop, and where the numbers may go.

The query API names those who signed a paper, not who submitted it. Under a cap
of two submissions per submitter and calendar month three readings bracket the
number of papers that would not fit (:mod:`submitters` has the measured one,
once the records are fetched):

* ``coordinated``: co-authors share the work of submitting as well as they can
  (a maximum matching between papers and authors with two places each);
* ``first_author``: the first author always submits;
* ``per_author``: a stricter rule that arXiv did *not* introduce, under which
  every signature counts (papers taken in order of submission).

Only papers whose primary category is analysed are seen, so submissions the
same people make elsewhere are missed and all three are lower bounds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

CAP = 2
CAP_START = pd.Timestamp("2026-10-01")


def _ids(keys: list[list]) -> tuple[list[np.ndarray], int]:
    ids: dict = {}
    out = [np.array([ids.setdefault(k, len(ids)) for k in ks], dtype=np.int64) for ks in keys]
    return out, len(ids)


def coordinated(papers: list[np.ndarray], n: int, cap: int = CAP) -> int:
    if not papers:
        return 0
    size = np.array([len(p) for p in papers])
    rows = np.repeat(np.arange(len(papers)), size * cap)
    cols = (np.concatenate(papers)[:, None] * cap + np.arange(cap)).ravel()
    m = csr_matrix((np.ones(len(rows), bool), (rows, cols)), shape=(len(papers), n * cap))
    return int((maximum_bipartite_matching(m, perm_type="column") < 0).sum())


def first_author(papers: list[np.ndarray], n: int, cap: int = CAP) -> int:
    c = np.bincount([p[0] for p in papers], minlength=n) if papers else np.zeros(1)
    return int(np.clip(c - cap, 0, None).sum())


def per_author(papers: list[np.ndarray], n: int, cap: int = CAP) -> int:
    used = np.zeros(n, int)
    out = 0
    for p in papers:
        if (used[p] >= cap).any():
            out += 1
        else:
            used[p] += 1
    return out


RULES = {"coordinated": coordinated, "first_author": first_author, "per_author": per_author}


def over_cap(papers: pd.DataFrame, keys: list[list], start: str = "2015-01") -> pd.DataFrame:
    """Per calendar month: papers above the cap under each reading, and the
    people whose submitter status is certain, namely authors of solo papers.
    ``papers`` needs ``sent`` (UTC, as arXiv counts) and ``n_person_authors``."""
    m = papers["sent"].dt.to_period("M")
    d = pd.DataFrame({"m": m.to_numpy(), "k": keys, "n": papers["n_person_authors"].to_numpy(),
                      "sent": papers["sent"].to_numpy()}).sort_values("sent")
    d = d[(d["m"] >= pd.Period(start)) & (d["k"].str.len() > 0)]
    rows = []
    for mm, g in d.groupby("m"):
        ps, n = _ids(g["k"].tolist())
        solo = pd.Series([k[0] for k, a in zip(g["k"], g["n"]) if a == 1], dtype=object).value_counts()
        rows.append({"month": str(mm), "papers": len(g), "people": n, "solo_papers": int(solo.sum()),
                     "solo_exactly_two": int((solo == 2).sum()), "solo_three_plus": int((solo >= 3).sum()),
                     **{r: f(ps, n) for r, f in RULES.items()}})
    t = pd.DataFrame(rows).set_index("month")
    for r in RULES:
        t[f"{r}_pct"] = 100 * t[r] / t["papers"]
    return t


# --- a larger flood ------------------------------------------------------- #

def _thin(ps, target: float) -> float:
    """Keep-probability for non-first authors giving mean team size ``target``."""
    mean = np.mean([len(p) for p in ps])
    return float(np.clip((target - 1) / (mean - 1), 0, 1))


def _month(ps: list[np.ndarray], n: int, times: float, copies: float, keep: float, rng) -> tuple[list, int]:
    """One simulated month. Every paper of a whole year recurs at the Poisson
    rate ``times`` / 12, so nobody's output is tied to a particular month.
    ``copies``: more people, as further copies of the community (a fractional
    copy keeps a random part of it); ``keep``: chance that an author after the
    first stays on the paper."""
    out, whole = [], int(np.floor(copies))
    reps = [1.0] * whole + ([copies - whole] if copies - whole > 1e-9 else [])
    lead = np.array([p[0] for p in ps])
    for c, frac in enumerate(reps):
        k = rng.poisson(times / 12, len(ps)) * (rng.random(n) < frac)[lead]
        for i in np.repeat(np.arange(len(ps)), k):
            p = ps[i]
            if keep < 1 and len(p) > 1:
                p = p[np.r_[True, rng.random(len(p) - 1) < keep]]
            out.append(p + c * n)
    return [out[i] for i in rng.permutation(len(out))], n * len(reps)


def cap_under_growth(papers: pd.DataFrame, keys: list[list], shares: dict, end: pd.Timestamp = CAP_START,
                     sizes=(1, 1.5, 2, 3, 4, 6, 8, 10), reps: int = 12, seed: int = 0) -> pd.DataFrame:
    """Share of papers above the cap in a month when the flow is ``size`` times
    that of the twelve months before ``end``, for three ways of getting there:

    * ``as_now``: people, output per person and team size keep the shares of
      growth in ``shares`` (people, output, team; they add up to 1);
    * ``same_people``: nobody new; everybody writes more, in smaller teams;
    * ``solo_only``: every added paper is a solo paper by someone who already
      writes them, in proportion to how many each writes now.
    """
    sel = ((papers["sent"] < end) & (papers["sent"] >= end - pd.DateOffset(years=1))).to_numpy()
    year = [(k, a) for k, a, u in zip(keys, papers["n_person_authors"], sel) if u and k]
    base, n = _ids([k for k, _ in year])
    solo = np.array([p[0] for p, (_, a) in zip(base, year) if a == 1])
    mean, rest = np.mean([len(p) for p in base]), shares["output"] + shares["team"]
    rng = np.random.default_rng(seed)
    rows = []
    for size in sizes:
        for route in ("as_now", "same_people", "solo_only"):
            tot, hit = 0, dict.fromkeys(RULES, 0)
            c = size ** shares["people"] if route == "as_now" else 1.0
            t = size ** (-shares["team"] if route == "as_now" else -shares["team"] / rest)
            for _ in range(reps):
                if route == "solo_only":
                    g, nn = _month(base, n, 1.0, 1.0, 1.0, rng)
                    extra = rng.choice(solo, rng.poisson((size - 1) * len(base) / 12))
                    g = g + [np.array([e]) for e in extra]
                    g = [g[i] for i in rng.permutation(len(g))]
                else:
                    g, nn = _month(base, n, size / c, c, _thin(base, max(1.0, mean * t)), rng)
                tot += len(g)
                for r, f in RULES.items():
                    hit[r] += f(g, nn)
            rows.append({"size": size, "route": route, **{f"{r}_pct": 100 * h / tot for r, h in hit.items()}})
    return pd.DataFrame(rows).set_index("size")


# --- where the numbers may go --------------------------------------------- #

def hindcast(yearly: pd.Series, horizons=(1, 2, 3, 5, 10), long: int = 8, start: int = 1999) -> pd.DataFrame:
    """How well simple forecasts from each past year would have done. ``last``:
    the growth of the latest year goes on; ``long``: the mean growth of the
    latest ``long`` years goes on. Values are actual / forecast."""
    y = np.log(yearly.astype(float))
    rows = []
    for t in range(max(start, y.index[0] + long), y.index[-1]):
        for h in horizons:
            if t + h in y.index:
                rows.append({"from": t, "horizon": h, "growth_last": y[t] - y[t - 1],
                             "growth_next": (y[t + h] - y[t]) / h,
                             "last": np.exp(y[t + h] - y[t] - h * (y[t] - y[t - 1])),
                             "long": np.exp(y[t + h] - y[t] - h * (y[t] - y[t - long]) / long)})
    return pd.DataFrame(rows)


def mornings(level: float, start: pd.Timestamp, before: float, now: float, excess: float, ceiling: float,
             until: int = 2036) -> pd.DataFrame:
    """Papers in a typical announcement. ``before``/``now``: growth per year as
    fractions; ``excess``: today's level over the old trend.

    * ``right``: growth falls back to the old rate, from today's level;
    * ``fills_up``: the new tools give every author a one-off gain, up to
      ``ceiling`` times the old trend, reached exponentially at today's pace;
    * ``wrong``: today's growth goes on.
    """
    days = pd.date_range(start, f"{until}-12-31", freq="MS").insert(0, start)
    t = np.asarray((days - start).days / 365.25, float)
    old, new = np.log1p(before), np.log1p(now)
    room = np.log(ceiling / excess)
    rate = (new - old) / room if room > 0 else np.inf      # continuous with today's growth
    fill = room * -np.expm1(-rate * t) if room > 0 else 0 * t
    return pd.DataFrame({"right": level * np.exp(old * t), "fills_up": level * np.exp(old * t + fill),
                         "wrong": level * np.exp(new * t)}, index=days).rename_axis("date")


def tides(daily: pd.Series, before: float, now: float, until: int = 2031, width: int = 21) -> dict:
    """The years as water levels: papers per day through each calendar year.

    ``past`` maps a year to its level on a 366-step grid (NaN outside the data).
    ``width`` days of smoothing run across the turn of the year. The years ahead
    keep the average shape of the last ten full years, taken against their own
    trend, and grow by ``before`` or ``now`` (fractions a year) from today's level.
    """
    s = daily.astype(float)
    k = np.exp(-0.5 * (np.arange(-3 * width, 3 * width + 1) / (width / 2.355)) ** 2)
    ones = np.convolve(np.ones(len(s)), k, mode="same")
    lev = pd.Series(np.convolve(s.to_numpy(), k, mode="same") / ones, index=s.index)
    grid = np.arange(366) / 365.0
    pos = lambda d: (d.dayofyear.to_numpy() - 1) / (364.0 + d.is_leap_year)
    past = {int(y): np.interp(grid, pos(g.index), g.to_numpy(), left=np.nan, right=np.nan) for y, g in lev.groupby(lev.index.year)}
    end = s.index[-1]
    full = [y for y in past if s.index[0] <= pd.Timestamp(y, 1, 1) and y < end.year][-10:]
    trend = s.rolling(365, center=True, min_periods=183).mean()
    rel = lev / trend
    shape = np.mean([np.interp(grid, pos(g.index), g.to_numpy()) for y, g in rel.groupby(rel.index.year) if y in full], axis=0) if full \
        else np.ones(366)
    # The mean of the last year describes its middle; half a year on, at the present pace, is today.
    level = s.iloc[-364:].mean() * (1 + now) ** 0.5
    t0 = end.year + pos(pd.DatetimeIndex([end]))[0]
    ahead = {k_: {y: level * (1 + g) ** (y + grid - t0) * shape for y in range(end.year + 1, until + 1)}
             for k_, g in (("right", before), ("wrong", now))}
    return {"grid": grid, "past": past, **ahead, "level": level, "end": end}
