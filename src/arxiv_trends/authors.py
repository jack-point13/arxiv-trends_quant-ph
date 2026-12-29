"""Stage 3: time-resolved authorship.

Everything is a curve over time:

* team size: a negative-binomial model of authors per paper whose mean (penalised
  spline) and spread (per era) change smoothly with date; empirical rolling
  percentiles alongside;
* community: active authors, newcomers, departures and papers per author over
  trailing 12-month windows, monthly; an exact split of paper growth into
  people x papers per person / team size;
* concentration and network over trailing 12-month windows, quarterly: top-1%
  share, Gini, distinct co-authors, largest connected group, new pairings;
* entry cohorts: retention and output by career age.

Authors are matched by approximate name keys. ``loose`` = first initial +
surname, ``strict`` = full first name + surname (initials fall back to loose).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SIZE_GROUPS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"),
               (11, 20, "11-20"), (21, 50, "21-50"), (51, 10 ** 9, "51+")]
COARSE_GROUPS = [(1, 1, "Solo"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10 ** 9, "11+")]
COLLAB = "Collaboration"
NETWORK_MAX_AUTHORS = 50
PAIR_MAX_AUTHORS = 20
PAIR_MEMORY_YEARS = 5
NEWCOMER_BURN_IN_MONTHS = 36
DEPARTURE_CENSOR_MONTHS = 24
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


# --------------------------------------------------------------------------- #
# Name keys and size groups
# --------------------------------------------------------------------------- #

_TRANSLIT = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ß": "ss",
                           "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "þ": "th", "ı": "i"})


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(_TRANSLIT))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z\- ]+", " ", s.replace(".", ". "))


def name_key(name: str, strict: bool = False) -> str | None:
    tokens = [t for t in _fold(name).split() if t and t.strip("-") not in _SUFFIXES]
    if not tokens:
        return None
    surname = tokens[-1].strip("-")
    if len(tokens) == 1:
        return surname
    first = tokens[0].strip("-")
    if strict and len(first) > 1:
        return f"{first} {surname}"
    return f"{first[0]} {surname}"


def size_group(n: int, collaboration: bool, groups=SIZE_GROUPS) -> str:
    if collaboration:
        return COLLAB
    for lo, hi, label in groups:
        if lo <= n <= hi:
            return label
    return groups[-1][2]


def group_order(groups=SIZE_GROUPS) -> list[str]:
    return [g[2] for g in groups] + [COLLAB]


# --------------------------------------------------------------------------- #
# Preparation
# --------------------------------------------------------------------------- #

def prepare(papers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (paper table with month index and groups, long table of
    paper x person-author keys). ``papers`` needs ``day`` and ``authors``."""
    p = papers[["base_id", "day", "authors", "n_authors", "n_person_authors", "is_collaboration"]].copy()
    p = p.sort_values(["day", "base_id"]).reset_index(drop=True)
    p["month"] = p["day"].dt.to_period("M")
    first_month = p["month"].min()
    p["m"] = ((p["day"].dt.year - first_month.year) * 12 + p["day"].dt.month - first_month.month).astype(int)
    p["group"] = [size_group(n, c) for n, c in zip(p["n_authors"], p["is_collaboration"])]
    p["coarse"] = [size_group(n, c, COARSE_GROUPS) for n, c in zip(p["n_authors"], p["is_collaboration"])]
    p["pid"] = np.arange(len(p))
    from .config import COLLABORATION_PATTERN
    collab_re = re.compile(COLLABORATION_PATTERN, re.IGNORECASE)
    rows = []
    for pid, m, day, auths in zip(p["pid"], p["m"], p["day"], p["authors"]):
        for a in auths:
            if collab_re.search(a):
                continue
            k1, k2 = name_key(a), name_key(a, strict=True)
            if k1:
                rows.append((pid, m, day, k1, k2))
    long = pd.DataFrame(rows, columns=["pid", "m", "day", "key", "key_strict"])
    long = long.drop_duplicates(["pid", "key"]).reset_index(drop=True)
    p.attrs["first_month"] = first_month
    return p, long


# --------------------------------------------------------------------------- #
# Smooth team-size model
# --------------------------------------------------------------------------- #

@dataclass
class TeamSizeModel:
    grid: pd.DataFrame            # monthly: mean, band, shares by coarse group, quantiles
    summary: dict = field(default_factory=dict)


def fit_team_size(p: pd.DataFrame, n_draws: int = 200, seed: int = 0) -> TeamSizeModel:
    """NB model of (person authors - 1) for papers without a collaboration
    name, fitted on weekly x size aggregates with frequency weights."""
    from scipy.stats import nbinom
    from .models.basis import bspline_basis, difference_penalty
    from .models.nbfit import Penalty, fit_nb

    d = p[(~p["is_collaboration"]) & (p["n_person_authors"] >= 1)]
    week = d["day"].dt.to_period("W-SUN").dt.start_time + pd.Timedelta(days=3)
    agg = pd.DataFrame({"week": week, "y": d["n_person_authors"].clip(upper=500) - 1}) \
        .groupby(["week", "y"]).size().rename("w").reset_index()
    t0 = d["day"].min()
    t = ((agg["week"] - t0).dt.days / 365.2425).to_numpy()
    years = max(float(t.max()), 0.5)
    nb = int(np.clip(round(years * 1.5) + 4, 5, 60))
    B = bspline_basis(t, nb, 0.0, years)
    y = agg["y"].to_numpy(dtype=float)
    w = agg["w"].to_numpy(dtype=float)
    era = 2.0 if years >= 4 else 1e9
    best = None
    for lam in 10.0 ** np.arange(0, 8):
        pen = [Penalty("trend", 0, nb, difference_penalty(nb, 2), lam)]
        f = fit_nb(y, B, pen, t, w=w, era_years=era, outer=2)
        if best is None or f.aic < best[0].aic:
            best = (f, lam)
    fit, lam = best
    months = pd.period_range(d["day"].min().to_period("M"), d["day"].max().to_period("M"), freq="M")
    mid = months.to_timestamp() + pd.Timedelta(days=14)
    tg = np.clip(((mid - t0).days / 365.2425).to_numpy(), 0, years)
    Bg = bspline_basis(tg, nb, 0.0, years)
    if fit.era_alpha:
        ca, va = zip(*fit.era_alpha)
        alpha = np.exp(np.interp(tg, ca, np.log(va)))
    else:
        alpha = np.full(len(tg), float(np.median(fit.alpha)))
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(fit.beta, fit.cov, size=n_draws, method="cholesky")
    mu_draws = np.exp(np.clip(Bg @ draws.T, -20, 20))            # (months, draws)
    mu = np.exp(Bg @ fit.beta)
    r = 1 / alpha

    def share(lo, hi, m):
        pr = (r / (r + m.T)).T if m.ndim == 2 else r / (r + m)
        rr = r[:, None] if m.ndim == 2 else r
        hi_c = nbinom.cdf(min(hi, 10 ** 6) - 1, rr, pr)
        lo_c = nbinom.cdf(lo - 2, rr, pr) if lo >= 2 else 0.0
        return hi_c - lo_c

    out = pd.DataFrame(index=months.to_timestamp())
    out.index.name = "month"
    out["mean_team"] = 1 + mu
    out["mean_team_lo"] = 1 + np.percentile(mu_draws, 2.5, axis=1)
    out["mean_team_hi"] = 1 + np.percentile(mu_draws, 97.5, axis=1)
    for lo, hi, label in COARSE_GROUPS:
        s_d = share(lo, hi, mu_draws)
        out[f"share_{label}"] = share(lo, hi, mu)
        out[f"share_{label}_lo"] = np.percentile(s_d, 2.5, axis=1)
        out[f"share_{label}_hi"] = np.percentile(s_d, 97.5, axis=1)
    p_ = r / (r + mu)
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        out[f"q{int(q * 100)}"] = 1 + nbinom.ppf(q, r, p_)
    out["alpha"] = alpha
    return TeamSizeModel(out, {"lambda": float(lam), "edf": fit.edf, "n_basis": nb,
                               "dispersion_eras": [{"centre_year": round(float(c), 2), "alpha": a}
                                                   for c, a in fit.era_alpha]})


# --------------------------------------------------------------------------- #
# Monthly community series and growth breakdown
# --------------------------------------------------------------------------- #

def _active_counts(long: pd.DataFrame, key: str, n_months: int, window: int = 12) -> np.ndarray:
    """Authors with at least one paper in months m-window+1..m, for every m,
    by merging each author's coverage intervals."""
    pres = long[[key, "m"]].drop_duplicates().sort_values([key, "m"])
    start = pres["m"].to_numpy()
    end = start + window - 1
    k = pres[key].to_numpy()
    same = np.r_[False, k[1:] == k[:-1]]
    run_max = pd.Series(end).groupby(pd.Series(k)).cummax().shift().to_numpy()
    new_seg = ~same | (start > np.nan_to_num(run_max, nan=-10) + 1)
    seg = np.cumsum(new_seg)
    s = pd.DataFrame({"seg": seg, "s": start, "e": end}).groupby("seg").agg(s=("s", "min"), e=("e", "max"))
    diff = np.zeros(n_months + window + 1)
    np.add.at(diff, s["s"].to_numpy(), 1)
    np.add.at(diff, np.minimum(s["e"].to_numpy() + 1, len(diff) - 1), -1)
    return np.cumsum(diff)[:n_months]


def monthly_series(p: pd.DataFrame, long: pd.DataFrame, key: str = "key") -> pd.DataFrame:
    first = p.attrs["first_month"]
    n_months = int(p["m"].max()) + 1
    idx = pd.period_range(first, periods=n_months, freq="M").to_timestamp()
    out = pd.DataFrame(index=idx)
    out.index.name = "month"
    persons = p[p["n_person_authors"] >= 1]
    papers_m = np.bincount(persons["m"], minlength=n_months)
    slots_m = np.bincount(long["m"], minlength=n_months)
    solo_m = np.bincount(persons.loc[persons["n_person_authors"] == 1, "m"], minlength=n_months)
    out["papers"] = np.bincount(p["m"], minlength=n_months)
    out["papers_12m"] = pd.Series(papers_m).rolling(12, min_periods=12).sum().to_numpy()
    out["slots_12m"] = pd.Series(slots_m).rolling(12, min_periods=12).sum().to_numpy()
    out["solo_share_12m"] = pd.Series(solo_m).rolling(12, min_periods=12).sum().to_numpy() / out["papers_12m"]
    active = _active_counts(long, key, n_months)
    out["active_authors_12m"] = np.where(np.arange(n_months) >= 11, active, np.nan)
    out["papers_per_author_12m"] = out["slots_12m"] / out["active_authors_12m"]
    out["mean_team_12m"] = out["slots_12m"] / out["papers_12m"]

    firsts = long.groupby(key)["m"].min()
    lasts = long.groupby(key)["m"].max()
    out["newcomers"] = np.bincount(firsts, minlength=n_months).astype(float)
    out["newcomers_burn_in"] = np.arange(n_months) < NEWCOMER_BURN_IN_MONTHS
    out["newcomers_12m"] = out["newcomers"].rolling(12, min_periods=12).sum()
    out.loc[out["newcomers_burn_in"], "newcomers_12m"] = np.nan
    dep = np.bincount(lasts, minlength=n_months).astype(float)
    dep[n_months - DEPARTURE_CENSOR_MONTHS:] = np.nan
    out["departures"] = dep
    out["departures_12m"] = pd.Series(dep).rolling(12, min_periods=12).sum().to_numpy()
    out["newcomer_share_12m"] = out["newcomers_12m"] / out["active_authors_12m"]

    # Exact split: log P = log A + log(S/A) - log(S/P), year-on-year differences.
    for name, col in (("people", "active_authors_12m"), ("papers_per_person", "papers_per_author_12m"),
                      ("team_size", "mean_team_12m"), ("papers", "papers_12m")):
        lg = np.log(out[col].where(out[col] > 0))
        out[f"dlog_{name}"] = lg - lg.shift(12)
    out["dlog_team_size_contribution"] = -out["dlog_team_size"]
    return out


# --------------------------------------------------------------------------- #
# Concentration and network, quarterly
# --------------------------------------------------------------------------- #

def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return np.nan
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def quarterly_structure(p: pd.DataFrame, long: pd.DataFrame, key: str = "key") -> pd.DataFrame:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n_months = int(p["m"].max()) + 1
    first = p.attrs["first_month"]
    size = p.set_index("pid")["n_person_authors"]
    rows = []
    for end in range(11, n_months, 3):
        w = long[(long["m"] > end - 12) & (long["m"] <= end)]
        if w.empty:
            continue
        counts = w.groupby(key).size()
        n_auth = len(counts)
        top_n = max(1, int(np.ceil(0.01 * n_auth)))
        top_keys = set(counts.nlargest(top_n).index)
        papers_in = w["pid"].nunique()
        top_papers = w.loc[w[key].isin(top_keys), "pid"].nunique()
        rec = {"window_end": (first + end).to_timestamp(how="end").normalize(),
               "active_authors": n_auth, "papers": papers_in,
               "top1pct_share": top_papers / papers_in, "gini": gini(counts.to_numpy())}
        net = w[w["pid"].map(size).between(2, NETWORK_MAX_AUTHORS)]
        if len(net):
            a_codes, a_uni = pd.factorize(net[key])
            p_codes, _ = pd.factorize(net["pid"])
            M = csr_matrix((np.ones(len(net)), (p_codes, a_codes)), shape=(p_codes.max() + 1, len(a_uni)))
            C = (M.T @ M).tocsr()
            C.data[:] = 1
            co = np.asarray(C.sum(axis=1)).ravel() - 1
            # Bipartite graph papers + authors: components give collaboration groups.
            n_p = M.shape[0]
            from scipy.sparse import bmat
            G = bmat([[None, M], [M.T, None]]).tocsr()
            n_comp, lab = connected_components(G, directed=False)
            auth_lab = lab[n_p:]
            largest = np.bincount(auth_lab).max()
            rec.update(coauthors_per_author=float(co.mean()), largest_group_share=largest / n_auth,
                       network_authors=len(a_uni))
        rows.append(rec)
    return pd.DataFrame(rows).set_index("window_end")


def new_pair_share(p: pd.DataFrame, long: pd.DataFrame, key: str = "key") -> pd.DataFrame:
    """Monthly share of multi-author papers that bring together at least one
    pair not seen together in the previous ``PAIR_MEMORY_YEARS`` years."""
    memory = pd.Timedelta(days=int(365.25 * PAIR_MEMORY_YEARS))
    keys_by_pid = long.groupby("pid")[key].apply(list)
    last_seen: dict = {}
    flags = np.full(len(p), np.nan)
    for pid, day in zip(p["pid"], p["day"]):
        ks = keys_by_pid.get(pid)
        if ks is None or not 2 <= len(ks) <= PAIR_MAX_AUTHORS:
            continue
        ks = sorted(set(ks))
        new = False
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                pair = (ks[i], ks[j])
                prev = last_seen.get(pair)
                if prev is None or day - prev > memory:
                    new = True
                last_seen[pair] = day
        flags[pid] = float(new)
    s = pd.Series(flags, index=p["day"]).dropna()
    monthly = s.groupby(s.index.to_period("M")).mean()
    out = pd.DataFrame({"new_pair_share": monthly})
    out.index = out.index.to_timestamp()
    out["new_pair_share_12m"] = out["new_pair_share"].rolling(12, min_periods=6).mean()
    burn = p["day"].min() + memory
    out["burn_in"] = out.index < burn
    out.index.name = "month"
    return out


# --------------------------------------------------------------------------- #
# Cohorts, group shares, weekend shares
# --------------------------------------------------------------------------- #

def cohorts(p: pd.DataFrame, long: pd.DataFrame, key: str = "key",
            ages=(1, 3, 5, 10)) -> pd.DataFrame:
    yr = long.assign(year=long["day"].dt.year)
    first_year = yr.groupby(key)["year"].min().rename("cohort")
    yr = yr.join(first_year, on=key)
    last_full = int(p["day"].max().year) - (0 if p["day"].max().month == 12 and p["day"].max().day >= 28 else 1)
    first_full = int(p["day"].min().year) + (0 if p["day"].min().month == 1 and p["day"].min().day <= 3 else 1)
    size = first_year.value_counts().sort_index()
    act = yr.drop_duplicates([key, "year"]).assign(age=lambda d: d["year"] - d["cohort"])
    rows = []
    for c, n in size.items():
        if c < first_full or c > last_full:
            continue
        rec = {"cohort": int(c), "size": int(n)}
        sub = act[act["cohort"] == c]
        for a in ages:
            rec[f"active_after_{a}y"] = (sub["age"] == a).sum() / n if c + a <= last_full else np.nan
        papers = yr[yr["cohort"] == c].assign(age=lambda d: d["year"] - d["cohort"]).groupby("age").size()
        for a in range(0, 11):
            rec[f"papers_per_member_age{a}"] = papers.get(a, 0) / n if c + a <= last_full else np.nan
        rows.append(rec)
    return pd.DataFrame(rows).set_index("cohort") if rows else pd.DataFrame()


def quarterly_group_shares(p: pd.DataFrame, column: str = "group", groups=None) -> pd.DataFrame:
    groups = groups or group_order(SIZE_GROUPS if column == "group" else COARSE_GROUPS)
    q = p["day"].dt.to_period("Q")
    tab = pd.crosstab(q, p[column]).reindex(columns=groups, fill_value=0)
    share = tab.div(tab.sum(axis=1), axis=0)
    share.index = share.index.to_timestamp()
    share.index.name = "quarter"
    return share


def yearly_group_counts(p: pd.DataFrame) -> pd.DataFrame:
    tab = pd.crosstab(p["day"].dt.year, p["coarse"]).reindex(columns=group_order(COARSE_GROUPS), fill_value=0)
    tab.index.name = "year"
    return tab


def empirical_quantiles(p: pd.DataFrame, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> pd.DataFrame:
    """Percentiles of person authors per paper over trailing 12-month windows,
    monthly (collaboration-name papers excluded)."""
    d = p[(~p["is_collaboration"]) & (p["n_person_authors"] >= 1)]
    n_months = int(p["m"].max()) + 1
    by_m = [np.empty(0)] * n_months
    for m, g in d.groupby("m")["n_person_authors"]:
        by_m[m] = g.to_numpy()
    rows = []
    for m in range(11, n_months):
        v = np.concatenate(by_m[m - 11:m + 1])
        rows.append([np.quantile(v, q, method="lower") if len(v) else np.nan for q in qs])
    idx = pd.period_range(p.attrs["first_month"] + 11, periods=len(rows), freq="M").to_timestamp()
    return pd.DataFrame(rows, index=pd.Index(idx, name="month"), columns=[f"q{int(q * 100)}" for q in qs])


def weekend_share_by_group(p: pd.DataFrame) -> pd.DataFrame:
    g = p["coarse"].map({"Solo": "Solo", "2": "2-5", "3-5": "2-5", "6-10": "6+", "11+": "6+", COLLAB: "6+"})
    we = p["day"].dt.dayofweek >= 5
    tab = pd.DataFrame({"year": p["day"].dt.year, "g": g, "we": we}).groupby(["year", "g"])["we"].agg(["mean", "size"])
    share = tab["mean"].unstack("g")
    n = tab["size"].unstack("g")
    return share.where(n >= 30)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class AuthorshipResult:
    papers: pd.DataFrame
    monthly: pd.DataFrame
    monthly_strict: pd.DataFrame
    quarterly: pd.DataFrame
    pairs: pd.DataFrame
    cohorts: pd.DataFrame
    team_model: TeamSizeModel | None
    group_shares: pd.DataFrame
    coarse_shares: pd.DataFrame
    yearly_groups: pd.DataFrame
    weekend: pd.DataFrame | None
    summary: dict
    quantiles: pd.DataFrame | None = None
    cohort_stream: pd.DataFrame | None = None


def cohort_stream(long: pd.DataFrame) -> pd.DataFrame:
    """Active authors in each calendar year (rows) by the year of their
    first paper (columns). An author counts as active in a year with at
    least one paper; the first cohort of the range also holds everyone
    already active before it began."""
    y = long["day"].dt.year
    first = y.groupby(long["key"]).transform("min")
    act = pd.DataFrame({"key": long["key"], "year": y, "cohort": first}).drop_duplicates(["key", "year"])
    return act.groupby(["year", "cohort"]).size().unstack(fill_value=0).sort_index()


def run_authorship(papers: pd.DataFrame, *, weekends: bool = True, seed: int = 0,
                   n_draws: int = 200) -> AuthorshipResult:
    if len(papers) < 200:
        raise ValueError(f"authorship analysis needs at least 200 papers; range has {len(papers)}")
    p, long = prepare(papers)
    months = int(p["m"].max()) + 1
    log.info("Authorship: %d papers, %d authorships, %d loose / %d strict name keys, %d months",
             len(p), len(long), long["key"].nunique(), long["key_strict"].nunique(), months)
    monthly = monthly_series(p, long, "key")
    strict = monthly_series(p, long, "key_strict")
    quarterly = quarterly_structure(p, long) if months >= 12 else pd.DataFrame()
    pairs = new_pair_share(p, long)
    coh = cohorts(p, long) if months >= 24 else pd.DataFrame()
    team = fit_team_size(p, n_draws=n_draws, seed=seed) if months >= 6 else None
    # Sensitivity of the main conclusions to the name-matching rule.
    both = pd.DataFrame({"loose": monthly["active_authors_12m"], "strict": strict["active_authors_12m"]}).dropna()
    growth = lambda s: float(np.log(s.iloc[-1] / s.iloc[0]) / max(1e-9, (s.index[-1] - s.index[0]).days / 365.25)) \
        if len(s) > 12 and s.iloc[0] > 0 else np.nan
    summary = {
        "papers": int(len(p)), "authorships": int(len(long)),
        "name_keys": {"loose": int(long["key"].nunique()), "strict": int(long["key_strict"].nunique())},
        "active_author_growth_per_year": {"loose": growth(both["loose"]), "strict": growth(both["strict"])},
        "strict_to_loose_active_ratio_latest": float(both["strict"].iloc[-1] / both["loose"].iloc[-1]) if len(both) else np.nan,
        "collaboration_papers": int(p["is_collaboration"].sum()),
        "team_model": team.summary if team else None,
        "notes": [f"network measures exclude papers with more than {NETWORK_MAX_AUTHORS} authors",
                  f"new pairings use a {PAIR_MEMORY_YEARS}-year memory and papers with 2-{PAIR_MAX_AUTHORS} authors",
                  f"newcomers are not reported for the first {NEWCOMER_BURN_IN_MONTHS} months (warm-up)",
                  f"departures are censored in the last {DEPARTURE_CENSOR_MONTHS} months"],
    }
    lg, ls = summary["active_author_growth_per_year"]["loose"], summary["active_author_growth_per_year"]["strict"]
    summary["name_matching_robust"] = bool(np.isfinite(lg) and np.isfinite(ls) and abs(lg - ls) < 0.01)
    return AuthorshipResult(p, monthly, strict, quarterly, pairs, coh, team,
                            quarterly_group_shares(p), quarterly_group_shares(p, "coarse"),
                            yearly_group_counts(p), weekend_share_by_group(p) if weekends else None, summary,
                            empirical_quantiles(p) if months >= 12 else None, cohort_stream(long))
