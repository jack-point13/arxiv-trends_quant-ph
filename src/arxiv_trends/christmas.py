"""Was this Christmas like the others? Papers of the last days of December
against the same autumn, year by year.

The ordinary pace of a year is taken from 3 November to 15 December, without
the days around Thanksgiving. Weekdays differ, so each day is compared with what
its weekday brings at that pace. The latest season may still be incomplete: then
every year is cut at the same date."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

T = pd.Timestamp
START, LAST = 24, 31                     # December
PERIODS = (("Jan to Aug", (1, 20), (8, 31)), ("September", (9, 1), (9, 30)), ("October", (10, 1), (10, 31)), ("November", (11, 1), (11, 30)),
           ("1-15 Dec", (12, 1), (12, 15)), ("16-23 Dec", (12, 16), (12, 23)))


def _span(s: pd.Series, y: int, a: tuple, b: tuple) -> pd.Series:
    return s[T(y, *a):T(y, *b)]


def _autumn(s: pd.Series, y: int) -> pd.Series:
    r = _span(s, y, (11, 3), (12, 15))
    first = T(y, 11, 1)
    thanks = first + pd.Timedelta(days=(3 - first.dayofweek) % 7 + 21)
    return r[(r.index < thanks - pd.Timedelta(days=1)) | (r.index > thanks + pd.Timedelta(days=3))]


def _weekdays(s: pd.Series, y: int) -> pd.Series:
    """Weekday factors of the year and the two before, mean one."""
    x = s[T(y - 2, 1, 20):T(y, 12, 15)]
    return x.groupby(x.index.dayofweek).mean() / x.mean()


def _due(s: pd.Series, y: int, days: pd.DatetimeIndex) -> np.ndarray:
    w, a = _weekdays(s, y), _autumn(s, y)
    return (a.sum() / w.reindex(a.index.dayofweek).sum()) * w.reindex(days.dayofweek).to_numpy()


def run(daily: pd.Series, before: int = 20) -> dict[str, pd.DataFrame] | None:
    """Levels by year and by day, growth by part of the year, and the test of
    the latest season; None when the data hold no recent one."""
    s = daily.astype(float)
    end = s.index[-1]
    now = end.year if end >= T(end.year, 12, START + 2) else end.year - 1
    last = min(LAST, end.day) if now == end.year else LAST
    years = range(max(s.index[0].year + 3, now - before), now + 1)
    if len(years) < 6:
        return None
    rows, days = [], []
    for y in years:
        x = _span(s, y, (12, 10), (12, last))
        due = _due(s, y, x.index)
        days.append(pd.DataFrame({"year": y, "day": x.index.day, "papers": x.to_numpy(), "ordinary": due}))
        late, rush = x.index.day >= START, (x.index.day >= 16) & (x.index.day < START)
        rows.append({"year": y, "papers": x[late].sum(), "ordinary": due[late].sum(), "autumn": _autumn(s, y).sum(),
                     "rush_papers": x[rush].sum(), "rush_ordinary": due[rush].sum()})
    t = pd.DataFrame(rows).set_index("year")
    if t["papers"].iloc[:-1].sum() < 100:
        return None
    out = []
    for name, n, e in (("holidays", "papers", "ordinary"), ("rush", "rush_papers", "rush_ordinary")):
        t[f"{name}_level"] = t[n] / t[e]
        out.append({"period": name} | _test(t[n], t[e], t["autumn"]))
    # Christmas on a Friday runs into a weekend, on a Tuesday it does not: the years with the same calendar, few as they are.
    same = [y for y in t.index[:-1] if T(y, 12, 25).dayofweek == T(now, 12, 25).dayofweek]
    if len(same) >= 2:
        k = t.loc[same + [now]]
        out.append({"period": "holidays, same calendar"} | _test(k["papers"], k["ordinary"], k["autumn"], scatter=out[0]["scatter"]))
    parts = PERIODS + ((f"{START}-{last} Dec", (12, START), (12, last)),)
    growth = []
    for y in years[1:]:
        r = {"year": y}
        for name, a, b in parts:
            u, v, w = _span(s, y, a, b), _span(s, y - 1, a, b), _weekdays(s, y)
            r[name] = 100 * ((u.sum() / w.reindex(u.index.dayofweek).sum()) / max(v.sum() / w.reindex(v.index.dayofweek).sum(), 1e-9) - 1)
        growth.append(r)
    return {"years": t, "days": pd.concat(days, ignore_index=True), "growth": pd.DataFrame(growth).set_index("year"),
            "test": pd.DataFrame(out).set_index("period"), "last": last}


def _test(n: pd.Series, due: pd.Series, autumn: pd.Series, scatter: float | None = None) -> dict:
    """The last year against all before it. Counts scatter as counts do, times
    a factor estimated from the earlier years (never below one), or given."""
    x, e, a = n.iloc[:-1], due.iloc[:-1], autumn.iloc[:-1]
    usual = x.sum() / e.sum()
    spread = scatter or max(1.0, float(((x - usual * e) ** 2 / (usual * e * (1 + usual * e / a))).sum() / (len(x) - 1)))
    level = n.iloc[-1] / due.iloc[-1]
    m = usual * due.iloc[-1]
    se = np.sqrt(spread * (1 / m + 1 / autumn.iloc[-1] + 1 / x.sum()))
    df = len(x) - 1 if scatter is None else 1000
    k = stats.t.ppf(.975, df)
    return {"level": level, "usual": usual, "lo": usual * np.exp(-k * se), "hi": usual * np.exp(k * se), "papers": n.iloc[-1], "expected": m,
            "scatter": spread, "p": float(2 * stats.t.sf(abs(np.log(level / usual)) / se, df)), "years_above": int((x / e >= level).sum()),
            "years": len(x)}
