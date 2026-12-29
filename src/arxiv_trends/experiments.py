"""Tests that became possible once the submitter and the record are known.

Every test asks the same thing of a different quantity: has it changed by more
than it used to change when nothing special happened? The same number is
computed for earlier, uneventful periods, and the present one is measured
against their mean and spread (``versus``). Periods that overlap are not
independent and are counted accordingly. What was expected is written down here,
in ``EXPECTED``, before any real record was seen; the p-values are corrected for
the number of tests so that at most one finding in twenty is expected to be
false (Benjamini and Hochberg), and a test that fails is reported like the
others. How often each test errs, and how small an effect it can see, is
documented by :mod:`calibration`.

=============  ==============================================================
``pile_up``    Under the cap: fewer people with three or more submissions in a
               month, more with exactly two, than the volume would suggest?
``handover``   Do people who would exceed the cap let co-authors submit?
``same``       Do people active before the change write more than their own
               earlier selves, as earlier generations did not?
``pens``       Growth by submitter: more of them, or more papers from each?
``breadth``    (no test) Do a few people bring the added papers, or many?
``elsewhere``  The prediction of PREDICTIONS.md, on cross-listed papers of other categories.
``buckets``    Has the paper itself changed: length, abstract, revisions?
=============  ==============================================================

Nothing here can show that a paper was written with a tool, and no person is
ever named: all tables hold totals.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from .authors import name_key
from .paperstats import SIZES, window_year
from .projections import CAP, CAP_START
from .submitters import position, sent

log = logging.getLogger(__name__)

CALM_UNTIL = pd.Timestamp("2025-01-01")            # comparisons use nothing from here on
FEW = 10                                           # a test of the cap with fewer expected cases says nothing
FEW_OVER = 60                                      # the same for people above the cap by habit, whose habit is itself uncertain
COMMON_SURNAME = 50                                # surnames borne by this many names are left out of ``same``
KNOWN = 0.95                                       # a period in which fewer papers have a record is left out
FOUND = ("as expected", "the opposite", "changed")  # readings that report a change
# quantity: (test, what it measures, expected sign, unit). Haste, and tools to which words cost nothing, make a paper longer.
# Zero: no direction is expected. Authors are slow to replace a paper for many reasons, so revisions are only watched.
EXPECTED = {
    "three_plus": ("cap", "people with three or more submissions", -1, "%"),
    "exactly_two": ("cap", "people with exactly two submissions", +1, "%"),
    "own_share": ("cap", "own submissions of people above the cap", -1, "%"),
    "signed": ("same people", "papers signed per person", +1, "%"),
    "submitted": ("same people", "papers submitted per person", +1, "%"),
    "alone": ("same people", "papers written alone per person", +1, "%"),
    "per_submitter": ("growth", "papers per submitter", +1, "%"),
    "pages": ("the paper", "pages", +1, "%"),
    "spread": ("the paper", "spread of abstract lengths", -1, "%"),
    "revised": ("the paper", "papers revised within 30 days", 0, "points"),
}

# Written down in PREDICTIONS.md before the papers were looked at.
PREDICTED = {"pages": ("other categories", "pages", +1, "%"), "words": ("other categories", "words of the abstract", +1, "%")}

_strict = lru_cache(maxsize=None)(lambda name: name_key(name, strict=True))


def versus(value: float, calm, overlap: float) -> dict:
    """``value`` against the same number from calm periods, of which
    ``overlap`` share the same data: a t-test for one new observation."""
    x = np.asarray(calm, float)
    x = x[np.isfinite(x)]
    n = len(x) / overlap
    if len(x) < 4 or n < 2 or not np.isfinite(value):
        return {"value": value, "usual": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    se, df = x.std(ddof=1) * np.sqrt(1 + 1 / n), max(n - 1, 2)
    half = stats.t.ppf(.975, df) * se
    return {"value": value, "usual": x.mean(), "lo": x.mean() - half, "hi": x.mean() + half,
            "p": float(2 * stats.t.sf(abs(value - x.mean()) / max(se, 1e-12), df))}


def _in_percent(r: dict, unit: float) -> dict:
    """Standard errors back to (logarithms of) relative changes."""
    return r | {q: np.log1p(max(r[q] * unit, -0.999)) for q in ("value", "usual", "lo", "hi")}


def prepare(papers: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Papers by people, with name keys, the submitter's key and place."""
    p = papers[(papers["day"] <= end) & ~papers["is_collaboration"].astype(bool)].copy()
    p["sent"] = sent(p)
    p["m"] = p["sent"].dt.year * 12 + p["sent"].dt.month - 1
    p["window"] = window_year(p["day"], end)
    p["at"] = [position(s, list(a)) if s else -1 for s, a in zip(p["submitter"], p["authors"])]
    p["keys"] = [[k for k in dict.fromkeys(_strict(a) for a in au) if k] for au in p["authors"]]
    p["who"] = [_strict(list(a)[i]) if i >= 0 else _strict(s) if s else None
                for a, i, s in zip(p["authors"], p["at"], p["submitter"])]
    return p[["day", "sent", "m", "window", "n_person_authors", "is_primary", "at", "keys", "who",
              "n_pages", "abstract_words", "days_to_v2"]].reset_index(drop=True)


def known(p: pd.DataFrame, when) -> pd.Series:
    """Share of papers whose record (hence submitter) is there, by period."""
    return p["who"].notna().groupby(when).mean()


def coverage(p: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"papers": p.groupby("m").size(), "known_pct": 100 * known(p, p["m"])})
    return t.rename(index=_month_name).rename_axis("month")


def _signatures(p: pd.DataFrame, when: str) -> pd.DataFrame:
    """Per person and period: papers signed, submitted, and written alone."""
    size = p["keys"].str.len().to_numpy()
    rep = np.repeat(np.arange(len(p)), size)
    key = np.concatenate(p["keys"].to_numpy()) if len(p) else []
    t = pd.DataFrame({"key": key, "t": p[when].to_numpy()[rep], "submitted": key == p["who"].to_numpy()[rep],
                      "alone": size[rep] == 1})
    return t.groupby(["t", "key"], sort=False).agg(signed=("alone", "size"), submitted=("submitted", "sum"),
                                                  alone=("alone", "sum")).reset_index()


def _month_name(m) -> str:
    return f"{int(m) // 12:04d}-{int(m) % 12 + 1:02d}"


# --- 1. the pile-up at two ------------------------------------------------- #

def _poisson(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Poisson regression by reweighted least squares: coefficients, their
    covariance, and the overdispersion."""
    b = np.linalg.lstsq(X, np.log(y + 0.5), rcond=None)[0]
    for _ in range(30):
        mu = np.exp(np.clip(X @ b, -20, 20))
        A = X.T @ (mu[:, None] * X) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(A, X.T @ (y - mu))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    mu = np.exp(X @ b)
    phi = max(1.0, float(((y - mu) ** 2 / mu).sum() / (len(y) - X.shape[1])))
    return b, phi * np.linalg.inv(A), phi


def pile_up(p: pd.DataFrame, train: int = 36) -> tuple[pd.DataFrame, dict]:
    """Submissions per person and month against what the number of papers in
    the month suggests, learned from the ``train`` months before."""
    q = p[p["who"].notna()]
    n = q.groupby(["m", "who"]).size()
    t = pd.DataFrame({"papers": n.groupby("m").sum(), "exactly_two": (n == CAP).groupby("m").sum(),
                      "three_plus": (n > CAP).groupby("m").sum(), "above": (n - CAP).clip(lower=0).groupby("m").sum()})
    # Do corrections use up the cap? People at the limit who also replaced a paper for the first time in the same month.
    v2 = q["sent"] + pd.to_timedelta(q["days_to_v2"].astype(float), unit="D")
    again = pd.MultiIndex.from_arrays([v2.dt.year * 12 + v2.dt.month - 1, q["who"]])[v2.notna()]
    t["two_and_revised"] = n[n == CAP].index.to_series().isin(set(again)).groupby("m").sum()
    # The share above the cap among primary papers alone, to set beside the bounds from the authors.
    own = q[q["is_primary"].astype(bool)].groupby(["m", "who"]).size()
    t["primary_above_pct"] = 100 * (own - CAP).clip(lower=0).groupby("m").sum() / own.groupby("m").sum()
    t = t[known(p, p["m"]).reindex(t.index) >= KNOWN].astype(float)
    cap = CAP_START.year * 12 + CAP_START.month - 1
    since = [m for m in t.index if m >= cap]
    k = len(since)
    X = lambda q, at: np.column_stack([np.ones(len(q)), np.log(q["papers"]), (q.index.to_numpy() - at) / 12])

    def ahead(start: int, span: int, col: str):
        a, b = t[(t.index >= start - train) & (t.index < start)], t[(t.index >= start) & (t.index < start + span)]
        if len(a) < train or len(b) < span:
            return None
        coef, cov, phi = _poisson(X(a, start), a[col].to_numpy())
        Xb = X(b, start)
        mu = np.exp(Xb @ coef)
        return a, b, mu, np.sqrt(phi * mu + mu ** 2 * np.einsum("ij,jk,ik->i", Xb, cov, Xb)), np.exp(X(a, start) @ coef)

    out = t.copy()
    res = {}
    if not k:
        return out.rename(index=_month_name).rename_axis("month"), res
    for col in ("exactly_two", "three_plus", "above"):
        now = ahead(cap, k, col)
        if now is None:
            return out.rename(index=_month_name).rename_axis("month"), {}
        a, b, mu, se, fitted = now
        out.loc[a.index, f"{col}_expected"] = fitted
        out.loc[b.index, f"{col}_expected"] = mu
        out.loc[b.index, f"{col}_se"] = se
        if col in EXPECTED:
            # Counts grow over the years, so runs of months are compared by their distance in standard errors.
            z = lambda r: (r[1][col].sum() - r[2].sum()) / np.sqrt((r[3] ** 2).sum())
            calm = [z(r) for s in range(int(t.index[0]) + train, cap - k + 1)
                    if (r := ahead(s, k, col)) is not None and r[2].sum() >= 3]
            if mu.sum() < FEW:
                continue
            res[col] = _in_percent(versus(z(now), calm, overlap=k), np.sqrt((se ** 2).sum()) / mu.sum())
    return out.rename(index=_month_name).rename_axis("month"), res


# --- 2. handing over the bucket -------------------------------------------- #

def handover(p: pd.DataFrame, since: int = 2018, memory: int = 12) -> tuple[pd.DataFrame, dict]:
    """Submissions of a person compared with their habit: papers signed this
    month times the share they submitted themselves in the ``memory`` months
    before. ``over``: people whose habit would take them above the cap."""
    q, ok = p[p["who"].notna()], known(p, p["m"])
    s = _signatures(q[q["m"] >= since * 12 - memory], "m").set_index("key")
    last, cap = int(p["m"].max()), CAP_START.year * 12 + CAP_START.month - 1
    rows = []
    for m in range(since * 12, last + 1):
        if ok.get(m, 0) < KNOWN:
            continue
        past = s[(s["t"] >= m - memory) & (s["t"] < m)].groupby(level=0)[["signed", "submitted"]].sum()
        past = past[past["signed"] >= 3]
        now = s[s["t"] == m].join(past, rsuffix="_past", how="inner")
        habit = now["signed"] * now["submitted_past"] / now["signed_past"]
        over, others = habit > CAP, (habit > 0) & (habit <= CAP)
        rows.append({"m": m, "people_over": int(over.sum()), "over_own": now.loc[over, "submitted"].sum(),
                     "over_habit": habit[over].sum(), "others_own": now.loc[others, "submitted"].sum(),
                     "others_habit": habit[others].sum()})
    if not rows:
        return pd.DataFrame(), {}
    t = pd.DataFrame(rows).set_index("m").astype(float)
    k = int((t.index >= cap).sum()) if (t.index == last).any() else 0            # only a complete record of the cap counts

    def drop(m: int, months: int = 36) -> tuple[float, float]:
        """Fall of the ratio of ``over`` to ``others`` from the months before, and its standard error."""
        c, v = [], 0.0
        for z in (t.loc[m:m + k - 1].sum(), t.loc[m - months:m - 1].sum()):
            c.append(np.log((z["over_own"] + .5) / (z["over_habit"] + .5)) - np.log((z["others_own"] + .5) / (z["others_habit"] + .5)))
            v += 1 / (z["over_own"] + .5) + 1 / (z["others_own"] + .5)
        return c[0] - c[1], np.sqrt(v)
    res = {}
    if k and t.loc[t.index >= cap, "people_over"].sum() >= FEW_OVER:
        now, se = drop(cap)
        calm = [d / e for m in range(int(t.index[0]) + 36, cap - k + 1) for d, e in [drop(m)] if t.loc[m:m + k - 1, "people_over"].sum() >= FEW]
        r = versus(now / se, calm, overlap=k)
        res["own_share"] = r | {q: r[q] * se for q in ("value", "usual", "lo", "hi")}
    t["over"], t["others"] = 100 * t["over_own"] / t["over_habit"], 100 * t["others_own"] / t["others_habit"]
    return t.rename(index=_month_name).rename_axis("month"), res


# --- 3. the same person ---------------------------------------------------- #

def same_person(p: pd.DataFrame, end: pd.Timestamp, first_base: int = 2010, boot: int = 400, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """People with three or more papers in three years, followed for the next
    three, relative to their own average in the first three. Those who stop
    are counted, with zero. The present generation ends its first three years
    in 2023; earlier ones are followed only up to 2023."""
    q = _signatures(p[p["is_primary"].astype(bool)], "window")
    now = end.year - 3
    names = pd.Series(q["key"].unique())
    parts = names.str.split(" ")
    many = names.groupby(parts.str[-1]).transform("size") >= COMMON_SURNAME
    q = q[q["key"].isin(set(names[(parts.str.len() > 1) & (parts.str[0].str.len() > 1) & ~many]))]
    rng, rows, calm = np.random.default_rng(seed), [], {}
    ok = known(p[p["is_primary"].astype(bool)], p.loc[p["is_primary"].astype(bool), "window"]) >= KNOWN
    cube = {c: q.pivot(index="key", columns="t", values=c).fillna(0) for c in ("signed", "submitted", "alone")}
    for base in [b for b in range(first_base, now - 2) if b - 2 in cube["signed"].columns] + [now]:
        years = list(range(base - 2, base + 4))
        if not set(years) <= set(cube["signed"].columns):
            continue
        keep = cube["signed"].index[cube["signed"][years[:3]].sum(axis=1) >= 3]
        w = rng.multinomial(len(keep), np.full(len(keep), 1 / len(keep)), size=boot) if base == now and boot else None
        for c, full in cube.items():
            x = full.loc[keep, years].to_numpy(float)
            own = x[:, :3].mean()
            if own <= 0:
                continue
            r = x.mean(axis=0) / own
            if c == "submitted":                                       # years without enough records say nothing
                full_record = np.array([bool(ok.get(y, False)) for y in years])
                if not full_record[:3].all():
                    continue
                r = np.where(full_record, r, np.nan)
            lo = hi = np.full(6, np.nan)
            if w is not None:
                z = w @ x
                lo, hi = np.percentile(z / z[:, :3].mean(axis=1, keepdims=True), [2.5, 97.5], axis=0)
                lo, hi = np.where(np.isnan(r), np.nan, lo), np.where(np.isnan(r), np.nan, hi)
            # Is it a few, or many? The share of people above their own average, and the ratio without the busiest twentieth of each year.
            each = x[:, :3].mean(axis=1)
            rest = [np.argsort(-x[:, j], kind="stable")[len(keep) // 20:] for j in range(6)]
            rows += [{"base": base, "what": c, "year": j - 2, "people": len(keep), "ratio": r[j], "lo": lo[j], "hi": hi[j],
                      "above_pct": 100 * (x[:, j] > each).mean() if np.isfinite(r[j]) else np.nan,
                      "without_top5": x[rest[j], j].sum() / max(each[rest[j]].sum(), 1e-9) if np.isfinite(r[j]) else np.nan,
                      "present": base == now} for j in range(6)]
            calm.setdefault(c, {})[base] = np.log(max(r[5], 1e-3)) if np.isfinite(r[5]) else np.nan
    res = {c: versus(v[now], [x for b, x in v.items() if b != now], overlap=3) for c, v in calm.items() if now in v}
    return pd.DataFrame(rows).set_index("base") if rows else pd.DataFrame(), res


# --- 4. one paper, one submitter ------------------------------------------- #

def pens(p: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Growth by submitter: every paper has one, so nothing is counted twice."""
    q = p[p["is_primary"].astype(bool) & p["who"].notna()]
    own = p[p["is_primary"].astype(bool)]
    ok = known(own, own["window"])
    rows = []
    for y, g in q.groupby("window"):
        if ok[y] < KNOWN or len(g) < 200:
            continue
        n = g["who"].value_counts().to_numpy()
        team = g[g["n_person_authors"] > 1]
        last = team["at"] == team["n_person_authors"] - 1
        rows.append({"window": y, "papers": len(g), "submitters": len(n), "per_submitter": len(g) / len(n),
                     "top_1pct": 100 * n[:max(1, round(len(n) / 100))].sum() / len(g),
                     "first": 100 * (team["at"] == 0).mean(), "last": 100 * ((team["at"] > 0) & last).mean(),
                     "between": 100 * ((team["at"] > 0) & ~last).mean()})
    t = pd.DataFrame(rows, columns=None if rows else ["window"]).set_index("window")
    if len(t) < 6 or t.index[-1] != end.year:                         # the last year is the question
        return t, {}
    d = np.log(t["per_submitter"]).diff()
    return t, {"per_submitter": versus(d.iloc[-1], d[(d.index > 2005) & (d.index < CALM_UNTIL.year)], overlap=1)}


def breadth(p: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Who brings the added papers, by year: a description, not a test. Submitters
    who had submitted before, those who had only signed, and those new to the
    category; how many papers each brings; and the length of the abstracts of
    people who submitted both in the last nine months of the year and in the
    same months of the year before."""
    own = p[p["is_primary"].astype(bool)]
    q, ok = own[own["who"].notna()], known(own, own["window"])
    first = q.groupby("who")["window"].min()
    signed = own[["keys", "window"]].explode("keys").groupby("keys")["window"].min()
    q = q.assign(before=q["who"].map(first) < q["window"], name=q["who"].map(signed) < q["window"],
                 lw=np.log(q["abstract_words"].astype(float).where(q["abstract_words"] >= 20)))
    people = own[["keys", "window"]].explode("keys").groupby("window")["keys"].nunique()
    late = pd.to_datetime(q["day"])
    late = late > pd.to_datetime((q["window"].astype(int) - 1).astype(str) + end.strftime("-%m-%d")) + pd.DateOffset(months=3)
    words = q[late].groupby(["window", "who"])["lw"].mean().unstack(0)
    rows = []
    for y, g in q.groupby("window"):
        if ok[y] < KNOWN or len(g) < 200 or y - 1 not in ok.index:
            continue
        n = g["who"].value_counts()
        d = (words[y] - words[y - 1]).dropna() if {y, y - 1} <= set(words.columns) else pd.Series(dtype=float)
        rows.append({"window": y, "papers": len(g), "submitters": len(n), "signers": people[y],
                     "one_pct": 100 * (n == 1).mean(), "five_pct": 100 * (n >= 5).mean(), "papers_of_five": n[n >= 5].sum(),
                     "papers_returning": g["before"].sum(), "papers_signed_before": (~g["before"] & g["name"]).sum(),
                     "papers_new": (~g["before"] & ~g["name"]).sum(), "words_people": len(d),
                     "words_change_pct": 100 * np.expm1(d.mean()) if len(d) > 1 else np.nan,
                     "words_change_se": 100 * d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan})
    return (pd.DataFrame(rows).set_index("window") if rows else pd.DataFrame()), {}


# --- 5. the paper itself --------------------------------------------------- #

def _off_trend(x: pd.Series, at: int, fit: int = 28, gap: int = 4, last: int = 4) -> float:
    """Mean distance of the ``last`` quarters up to position ``at`` from the
    straight line through the ``fit`` quarters that ended before them and a gap."""
    a = at - last - gap - fit
    if a < 0 or x.iloc[a:at].isna().any():
        return np.nan
    t = np.arange(a, at)
    b = np.polyfit(t[:fit], x.iloc[a:a + fit], 1)
    return float((x.iloc[at - last:at].to_numpy() - np.polyval(b, t[-last:])).mean())


def buckets(p: pd.DataFrame, end: pd.Timestamp, own: bool = True, tested=("pages", "spread", "revised")) -> tuple[pd.DataFrame, dict]:
    """Length, abstract and revisions, by quarter, with the mixture of team sizes
    held at that of 2018-2022, so that smaller teams alone change nothing. With
    ``own`` false, the papers of other categories that are cross-listed."""
    q = p[(p["is_primary"].astype(bool) == own) & (p["day"] >= "2005-01-01")]
    q = q.assign(quarter=q["day"].dt.to_period("Q"), group=pd.cut(q["n_person_authors"], [0, 1, 2, 5, 10 ** 9], labels=[s[0] for s in SIZES]))
    mix = q[q["day"].dt.year.between(2018, 2022)]["group"].value_counts(normalize=True)
    mix = mix[mix > 0]
    old = q["day"] <= end - pd.Timedelta(days=37)          # had thirty days, and a week to be announced
    lw = np.log(q["abstract_words"].astype(float).where(lambda v: v >= 20))
    cols = {"pages": np.log(q["n_pages"].astype(float).where(lambda v: v > 0)), "words": lw,
            "revised": (100.0 * (q["days_to_v2"] <= 30)).where(old)}
    by = [q["quarter"], q["group"]]
    hold = lambda x: (x.unstack()[list(mix.index)] * mix).sum(axis=1, min_count=len(mix))
    t = pd.DataFrame({k: hold(v.groupby(by, observed=False).mean()) for k, v in cols.items()})
    iqr = lw.groupby(by, observed=False).quantile(.75) - lw.groupby(by, observed=False).quantile(.25)
    t["spread"] = np.log(hold(iqr))
    good = known(q, q["quarter"]) >= KNOWN
    t = t.where(good.reindex(t.index))
    t["papers"] = q.groupby("quarter").size()
    t["pages_stated"] = 100 * q["n_pages"].notna().groupby(q["quarter"]).mean()
    res = {}
    n_calm = int((t.index < pd.Period(CALM_UNTIL, "Q")).sum())
    for k in tested:
        # Without the latest quarters nothing can be said about them. Revisions need a month of waiting.
        x = t[k].dropna()
        if len(x) > 36 and x.index[-1] >= pd.Period(end, "Q") - (1 if k == "revised" else 0):
            res[k] = versus(_off_trend(x, len(x)), [_off_trend(x, i) for i in range(36, min(n_calm, len(x)) + 1)], overlap=8)
    fit = t.index < pd.Period(CALM_UNTIL, "Q")
    for k in ("pages", "words", "spread", "revised"):                  # the old trend, for the figure
        x, i = t[k], np.arange(len(t))
        use = fit & (i >= n_calm - 28) & x.notna().to_numpy()
        t[f"{k}_trend"] = np.where(i >= n_calm - 28, np.polyval(np.polyfit(i[use], x[use], 1), i), np.nan) if use.sum() > 8 else np.nan
    for k in ("pages", "words", "spread"):
        t[k], t[f"{k}_trend"] = np.exp(t[k]), np.exp(t[f"{k}_trend"])
    for k in ("spread", "spread_trend"):                                  # as the ratio of the two quartiles
        t[k] = np.exp(t[k])
    return t.rename_axis("quarter"), res


def elsewhere(p: pd.DataFrame, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The prediction of PREDICTIONS.md: pages and abstracts of papers from
    other categories, by quarter, and one row for each of the two tests."""
    t, res = buckets(p, end, own=False, tested=("pages", "words"))
    return t, verdicts(res, PREDICTED)


# --- all of them ----------------------------------------------------------- #

def verdicts(res: dict, expected: dict = EXPECTED) -> pd.DataFrame:
    """One row per expectation, percentages where the test works on logarithms."""
    rows = []
    for k, (test, what, sign, unit) in expected.items():
        r = res.get(k)
        row = {"quantity": k, "test": test, "what": what, "expected": {1: "up", -1: "down", 0: "either"}[sign], "unit": unit}
        if r:
            f = (lambda x: 100 * np.expm1(x)) if unit == "%" else (lambda x: x)
            row |= {q: f(r[q]) for q in ("value", "usual", "lo", "hi")} | {"p": r["p"]}
        rows.append(row)
    t = pd.DataFrame(rows).reindex(columns=["quantity", "test", "what", "expected", "unit", "value", "usual", "lo", "hi", "p"])
    p = t["p"].astype(float)
    q = p.dropna().sort_values(ascending=False)
    rank = np.arange(len(q), 0, -1)
    t["p_corrected"] = (q * len(q) / rank).cummin().clip(upper=1.0).reindex(t.index)
    up = t["value"] > t["usual"]
    t["reading"] = np.select([p.isna(), t["p_corrected"] >= .05, t["expected"] == "either", up == (t["expected"] == "up")],
                             ["not enough data", "no clear change", "changed", "as expected"], "the opposite")
    return t.set_index("quantity")


def run(papers: pd.DataFrame, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    p = prepare(papers, end)
    out, res = {"coverage": coverage(p)}, {}
    for name, f in (("pile_up", lambda: pile_up(p)), ("handover", lambda: handover(p)),
                    ("same_person", lambda: same_person(p, end)), ("pens", lambda: pens(p, end)), ("breadth", lambda: breadth(p, end)), ("buckets", lambda: buckets(p, end))):
        table, r = f()
        res |= r
        if len(table):
            out[f"test_{name}"] = table
    late = out["coverage"]["known_pct"].iloc[-36:]
    gap = late.index[late < 100 * KNOWN]
    if len(gap):
        log.warning("Records are missing for papers of %s to %s; nothing is concluded about those months. Run again "
                    "without --offline to fetch them.", gap[0], gap[-1])
    out["tests"] = verdicts(res)
    table, predicted = elsewhere(p, end) if (~p["is_primary"].astype(bool)).sum() > 5000 else ({}, None)
    if len(table):
        out["test_elsewhere"], out["test_predicted"] = table, predicted
    for k, r in out["tests"].iterrows():
        log.info("Test %-13s %-45s %s", k, r["what"], r["reading"])
    return out
