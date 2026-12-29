"""When did growth change, and how? The growth-regime analysis.

The event screen tests named dates. This module asks the data first: over a
search window it looks for a change in *growth*, described by a smooth curve
for the growth rate itself. Nothing in it can jump.

* ``none``     one steady growth rate (plus nuisance terms)
* ``sigmoid``  the growth rate rises along a logistic curve from the old rate
               to a new, constant one:   r(t) = b + c / (1 + exp(-u))
* ``bend``     the growth rate is constant and then rises in a straight line,
               with the corner between the two rounded off:
               r(t) = b + c s log(1 + exp(u))

with u = (t - centre) / s. In both, ``width`` = 2 ln 9 s is the time in which
the transition runs from a tenth to nine tenths. Centre and width are free.
The sigmoid says that something was taken up and then stayed; the bend that
it is still coming. The centre must lie at least ``tail_months`` before the
end of the data: a change that has not reached its middle cannot be measured. A sudden jump and a sharp corner are the limits of zero
width and are not on the grid.

The expected log count is the integral of r(t). The old rate is learned from
the years before the search window. Annual seasonality (two harmonics), the
Christmas weeks and the known disturbances (the COVID-19 period as a decaying
pulse; the two QIP arXiv deadlines that moved whole weeks; the arXiv cap as a
step) enter as nuisance terms.

**The date.** A smooth change has no first day, and the centres of the two
curves mean different things (halfway up the one, the corner of the other).
The onset is therefore defined on the growth rate itself, in the same way for
both: the day on which it stands ``LIFT`` = 0.05 a year, about five percentage
points, away from the old rate. It is averaged over shapes, centres and widths
with weights exp(-IC/2) and flat priors on the grid, and over the uncertainty
of the coefficients, by sampling.

Model choice uses a Gaussian log-likelihood with the sample size discounted
for autocorrelation (fixed from the no-change fit, so every curve is judged on
the same footing) and a BIC-style penalty. Whether a change is real is
calibrated by simulation: series with no change, the fitted noise level and
autocorrelation, run through the same search, give the false-alarm
distribution of the criterion. A second change is tested by adding another
sigmoid to the best single-change model, calibrated on simulations of that
model.

Everything works on any weekly count series: the category's papers, its
team-size groups, its topics, or the log ratio to a control category.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

YEAR = 365.2425
SHAPES = ("sigmoid", "bend")
LIFT = 0.05                      # log growth per year above the old rate that dates the change


@dataclass
class Nuisance:
    date: str
    kind: str                     # "pulse" (param: half-life months), "window" (days), "step" (unused),
    param: float                  # or "rush_step" (param: rush days before the date)
    label: str = ""
    scope: str = "all"            # "all" or one category


DEFAULT_NUISANCE = (
    Nuisance("2020-03-11", "pulse", 9.0, "COVID-19"),
    Nuisance("2025-10-06", "window", 5.0, "QIP 2026", "quant-ph"),
    Nuisance("2026-09-28", "window", 8.0, "QIP 2027", "quant-ph"),
    Nuisance("2026-10-01", "step", 0.0, "arXiv cap"),
)


def nuisance_for_category(category: str, terms=DEFAULT_NUISANCE) -> tuple[Nuisance, ...]:
    return tuple(n for n in terms if n.scope in ("all", category))


@dataclass
class AccelSpec:
    search_start: str = "2021-01-01"
    search_end: str | None = None             # last centre tried; default: ``tail_months`` before the data end
    pre_years: float = 3.0                    # fit starts this long before the search window
    shapes: tuple[str, ...] = SHAPES
    widths: tuple[float, ...] = (3, 6, 9, 12, 18, 24, 36, 48)   # months, a tenth to nine tenths
    nuisance: tuple[Nuisance, ...] = DEFAULT_NUISANCE
    tail_months: int = 6                      # a change centred later than this cannot be told from a busy season
    harmonics: int = 2
    min_per_bin: float = 20.0                 # coarser bins if weekly counts are lower
    sims: int = 200
    seed: int = 0


@dataclass
class AccelFit:
    name: str
    shape: str                    # best curve ("none" if no change is preferred)
    onset: pd.Timestamp | None    # growth LIFT above the old rate: weighted median, central 95% below
    onset_lo: pd.Timestamp | None
    onset_hi: pd.Timestamp | None
    width_months: float | None
    delta_ic: float               # best change model minus no-change model (negative favours change)
    crit: float                   # 5% false-alarm point of delta_ic under no change (nan without sims)
    false_alarm: float            # share of no-change simulations at least as extreme
    verdict: str
    growth_before: float          # % per year
    growth_end: float             # % per year at the end of the data
    growth_end_lo: float
    growth_end_hi: float
    excess_12m: float             # % above the no-change continuation over the last 12 months
    bin_days: int
    profile: pd.DataFrame         # onset x shape criterion
    curves: pd.DataFrame          # per bin: observed, fitted, baseline (both with nuisance and season removed), growth
    shapes_table: pd.DataFrame    # best criterion per shape
    candidates_inside: list = field(default_factory=list)
    note: str = ""
    shape_onsets: pd.DataFrame = field(default_factory=pd.DataFrame)   # per shape: onset, range, end growth, weight
    best_onset: pd.Timestamp | None = None                             # centre of the best single curve
    width_lo: float | None = None                                      # weighted 95% range of the width, months
    width_hi: float | None = None
    posterior: pd.DataFrame = field(default_factory=pd.DataFrame)      # onset, weight, cumulative
    second: dict = field(default_factory=dict)                         # test for a second turn


VERDICT = {
    "change": "growth changed",
    "none": "no change in growth beyond ordinary variation",
    "edge": "possible change at the edge of the window; too close to tell",
    "short": "too little data",
}


# --------------------------------------------------------------------------- #
# Series preparation
# --------------------------------------------------------------------------- #

ORIGIN = pd.Timestamp("2000-01-03")          # a Monday: bins run Monday to Sunday


def _bin_sum(counts: pd.Series, days: int) -> pd.Series:
    """Totals over consecutive ``days``-day bins anchored on ORIGIN; partial
    bins at either end are dropped."""
    s = counts.astype(float)
    k = (s.index - ORIGIN).days // days
    g = s.groupby(k)
    out = g.sum()[g.size() == days]
    out.index = ORIGIN + pd.to_timedelta(out.index * days, unit="D")
    return out


def binned(counts: pd.Series, min_per_bin: float = 20.0, reference: pd.Series | None = None) -> tuple[pd.Series, int]:
    """Weekly totals, or 2- or 4-week totals when weekly counts (of the series
    and of ``reference``, if given) average below ``min_per_bin``."""
    for days in (7, 14, 28):
        b = _bin_sum(counts, days)
        lowest = b.mean() if len(b) else 0.0
        if reference is not None:
            rb = _bin_sum(reference, days)
            lowest = min(lowest, rb.mean() if len(rb) else 0.0)
        if lowest >= min_per_bin or days == 28:
            return b, days
    return b, 28


def _years(idx: pd.DatetimeIndex, origin: pd.Timestamp) -> np.ndarray:
    return ((idx - origin).days / YEAR).to_numpy(dtype=float)


def _soft(u: np.ndarray) -> np.ndarray:
    """log(1 + exp(u)), the rounded corner."""
    return np.logaddexp(0.0, u)


def _soft_integral(u: np.ndarray) -> np.ndarray:
    """Integral of ``_soft`` from minus infinity: -Li2(-exp(u))."""
    from scipy.special import spence
    u = np.asarray(u, float)
    lo, hi = np.minimum(u, 0), np.maximum(u, 0)
    return np.where(u <= 0, -spence(1 + np.exp(lo)), np.pi ** 2 / 6 + hi ** 2 / 2 + spence(1 + np.exp(-hi)))


def _scale(width: float) -> float:
    """Years per unit of u, from the width in months."""
    return width / 12.0 / (2 * np.log(9.0))


def _event_x(t: np.ndarray, tau: float, shape: str, width: float) -> np.ndarray:
    """What a change of growth adds to the log count (per unit coefficient)."""
    k = _scale(width)
    u = (t - tau) / k
    if shape == "sigmoid":
        return k * _soft(u)
    if shape == "bend":
        return k ** 2 * _soft_integral(u)
    raise ValueError(shape)


def _event_growth(t: np.ndarray, tau: float, shape: str, width: float) -> np.ndarray:
    """d x / d t: what it adds to the growth rate (per unit coefficient)."""
    k = _scale(width)
    u = (t - tau) / k
    if shape == "sigmoid":
        return 0.5 * (1 + np.tanh(u / 2))
    if shape == "bend":
        return k * _soft(u)
    raise ValueError(shape)


def _crossing(tau, shape_is_sigmoid, k, c, lift: float = LIFT):
    """The time at which the growth rate has moved by ``lift``; infinity if never."""
    a = np.abs(c)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = np.clip(lift / a, 1e-300, None)
        sig = np.where(a > lift, np.log(q) - np.log1p(-np.minimum(q, 1 - 1e-12)), np.inf)
        z = q / k
        bend = z + np.log(-np.expm1(-z))
    return tau + k * np.where(shape_is_sigmoid, sig, bend)


def _design(idx: pd.DatetimeIndex, origin: pd.Timestamp, spec: AccelSpec, bin_days: int):
    t = _years(idx + pd.Timedelta(days=bin_days / 2), origin)
    mid = idx + pd.Timedelta(days=bin_days / 2)
    cols, names = [np.ones(len(t)), t], ["const", "t"]
    doy = (mid - pd.Timestamp("2000-01-01")).days.to_numpy(dtype=float)
    for k in range(1, spec.harmonics + 1):
        cols += [np.sin(2 * np.pi * k * doy / YEAR), np.cos(2 * np.pi * k * doy / YEAR)]
        names += [f"sin{k}", f"cos{k}"]
    # Christmas and New Year: share of the bin's days in 22 Dec - 3 Jan.
    xmas = np.zeros(len(idx))
    for i, start in enumerate(idx):
        days = pd.date_range(start, periods=bin_days, freq="D")
        xmas[i] = np.mean(((days.month == 12) & (days.day >= 22)) | ((days.month == 1) & (days.day <= 3)))
    if xmas.std() > 0:
        cols.append(xmas)
        names.append("xmas")
    for nz in spec.nuisance:
        d = pd.Timestamp(nz.date)
        td = _years(mid, d)
        if nz.kind == "pulse":
            x = (td >= 0) * np.power(2.0, -np.maximum(td, 0) / (nz.param / 12.0))
            if x.any() and (td < 0).any():
                cols.append(x)
                names.append(f"pulse:{nz.label or nz.date}")
        elif nz.kind in ("window", "step"):
            hi = d + pd.Timedelta(days=nz.param) if nz.kind == "window" else idx[-1] + pd.Timedelta(days=bin_days)
            x = np.array([np.mean([(d <= q) and (q < hi) for q in pd.date_range(s, periods=bin_days, freq="D")])
                          for s in idx])
            if x.any() and (x < 1).any():
                cols.append(x)
                names.append(f"{nz.kind}:{nz.label or nz.date}")
        elif nz.kind == "rush_step":
            end_rush = d
            start_rush = d - pd.Timedelta(days=nz.param)
            rush = np.array([np.mean((pd.date_range(s, periods=bin_days, freq="D") >= start_rush) &
                                     (pd.date_range(s, periods=bin_days, freq="D") < end_rush)) for s in idx])
            step = np.array([np.mean(pd.date_range(s, periods=bin_days, freq="D") >= d) for s in idx])
            if rush.any():
                cols.append(rush)
                names.append(f"rush:{nz.label or nz.date}")
            if step.any() and (step < 1).any():
                cols.append(step)
                names.append(f"step:{nz.label or nz.date}")
        else:
            raise ValueError(nz.kind)
    return np.column_stack(cols), names, t


def _ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return b, r


def _ar1(r: np.ndarray) -> float:
    if len(r) < 4:
        return 0.0
    rho = float(np.corrcoef(r[1:], r[:-1])[0, 1])
    return float(np.clip(rho, 0.0, 0.9))


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def _grid(spec: AccelSpec, idx: pd.DatetimeIndex) -> list[pd.Timestamp]:
    end = pd.Timestamp(spec.search_end) if spec.search_end else idx[-1] - pd.DateOffset(months=spec.tail_months)
    start = max(pd.Timestamp(spec.search_start), idx[0] + pd.DateOffset(months=12))
    return list(pd.date_range(start, end, freq="MS"))


def _candidates(X0, t, grid_t, spec) -> tuple[pd.DataFrame, np.ndarray]:
    """Every (shape, width, onset) regressor with the nuisance design projected
    out, as columns of a matrix."""
    Q, _ = np.linalg.qr(X0)
    rows, cols = [], []
    for shape in spec.shapes:
        for w in spec.widths:
            for i, tau in enumerate(grid_t):
                x = _event_x(t, tau, shape, w)
                if x.any():
                    rows.append((shape, w, i))
                    cols.append(x)
    E = np.column_stack(cols)
    E = E - Q @ (Q.T @ E)
    return pd.DataFrame(rows, columns=["shape", "width", "tau_i"]), E


def _ic_all(Y, X0, meta, E, n_eff):
    """No-change and per-candidate criteria for each column of Y."""
    Q, _ = np.linalg.qr(X0)
    Y = Y if Y.ndim == 2 else Y[:, None]
    R = Y - Q @ (Q.T @ Y)
    ss0 = (R ** 2).sum(axis=0)
    ee = np.maximum((E ** 2).sum(axis=0), 1e-12)
    c = E.T @ R
    ss = np.maximum(ss0[None, :] - c ** 2 / ee[:, None], 1e-12)
    n, k0 = len(Y), X0.shape[1]
    pen = np.full(len(meta), (k0 + 3) * np.log(n_eff))       # coefficient, centre, width
    return n_eff * np.log(ss0 / n) + k0 * np.log(n_eff), n_eff * np.log(ss / n) + pen[:, None], c / ee[:, None]


def _search(y, X0, t, grid_t, spec, n_eff):
    """Criterion for every (shape, onset, width); returns a DataFrame."""
    meta, E = _candidates(X0, t, grid_t, spec)
    _, ic, coef = _ic_all(y, X0, meta, E, n_eff)
    return meta.assign(ic=ic[:, 0], coef=coef[:, 0])


def _ar1_noise(rng, sigma: float, rho: float, n: int, sims: int) -> np.ndarray:
    from scipy.signal import lfilter
    z = rng.normal(0, sigma * np.sqrt(1 - rho ** 2), (n, sims))
    z[0] = rng.normal(0, sigma, sims)
    return lfilter([1.0], [1.0, -rho], z, axis=0)


def _second_turn(y, X0, t, grid, grid_t, spec, n_eff, best, rng, sims: int = 200, min_gap_months: int = 6) -> dict:
    """Is there a second turn? Null: the best single-turn model. Alternative:
    sigmoids of one year's width centred at two dates at least ``min_gap_months`` apart."""
    x1 = _event_x(t, grid_t[int(best["tau_i"])], best["shape"], best["width"])
    H = np.column_stack([_event_x(t, tau, "sigmoid", 12.0) for tau in grid_t])
    Q, _ = np.linalg.qr(X0)
    H = H - Q @ (Q.T @ H)
    G = H.T @ H
    pairs = [(i, j) for i in range(len(grid)) for j in range(i + min_gap_months, len(grid))]
    if len(pairs) < 3:
        return {}
    I, J = np.array(pairs).T
    det = G[I, I] * G[J, J] - G[I, J] ** 2
    meta, E = _candidates(X0, t, grid_t, spec)
    n, k0 = len(y), X0.shape[1]

    def stat(Y):
        R = Y - Q @ (Q.T @ Y)
        c = H.T @ R
        num = G[J, J][:, None] * c[I] ** 2 - 2 * G[I, J][:, None] * c[I] * c[J] + G[I, I][:, None] * c[J] ** 2
        ss = np.maximum((R ** 2).sum(axis=0)[None, :] - num / det[:, None], 1e-12)
        two = n_eff * np.log(ss / n) + (k0 + 5) * np.log(n_eff)         # two coefficients, two centres, one width
        _, one, _ = _ic_all(Y, X0, meta, E, n_eff)
        return two, one.min(axis=0)
    two, one = stat(y[:, None])
    k = int(np.argmin(two[:, 0]))
    delta = float(two[k, 0] - one[0])
    X1 = np.column_stack([X0, x1])
    b1, r1 = _ols(X1, y)
    rho, sigma = _ar1(r1), float(np.sqrt(r1 @ r1 / n))
    S = (X1 @ b1)[:, None] + _ar1_noise(rng, sigma, rho, n, sims)
    t2, t1 = stat(S)
    null = t2.min(axis=0) - t1
    XX = np.column_stack([X0, _event_x(t, grid_t[I[k]], "sigmoid", 12.0), _event_x(t, grid_t[J[k]], "sigmoid", 12.0)])
    b, _ = _ols(XX, y)
    g = np.cumsum([b[1], b[-2], b[-1]])
    w = np.exp(-(two[:, 0] - two[k, 0]) / 2)
    w /= w.sum()

    def rng95(ix):
        m = np.bincount(ix, weights=w, minlength=len(grid)).cumsum()
        return [str(grid[int(np.searchsorted(m, q))].date()) for q in (0.025, 0.975)]
    return {"p": float((1 + (null <= delta).sum()) / (1 + sims)), "delta_ic": delta,
            "first": str(grid[I[k]].date()), "first_range": rng95(I),
            "second": str(grid[J[k]].date()), "second_range": rng95(J),
            "growth_pct": [round(float(100 * np.expm1(v)), 1) for v in g]}


def _average(y, X0, t, grid_t, prof, weight, n_eff, rng, draws: int = 20000):
    """Sample curves from the weighted grid, with the uncertainty of their
    coefficients. Returns, per draw, the old rate, the time of the crossing and
    the growth rate over ``t``."""
    order = np.argsort(-weight.to_numpy())
    keep = order[: max(1, int(np.searchsorted(np.cumsum(weight.to_numpy()[order]), 0.9995)) + 1)]
    w = weight.to_numpy()[keep]
    shapes, widths, taus = (prof[c].to_numpy()[keep] for c in ("shape", "width", "tau_i"))
    n = len(y)
    B, L = np.zeros((len(keep), 2)), np.zeros((len(keep), 2, 2))
    G = np.zeros((len(keep), len(t)))
    XtX, Xty, yty = X0.T @ X0, X0.T @ y, y @ y
    for i in range(len(keep)):
        tau = grid_t[int(taus[i])]
        x = _event_x(t, tau, shapes[i], widths[i])
        A = np.block([[XtX, (X0.T @ x)[:, None]], [(X0.T @ x)[None], np.array([[x @ x]])]])
        inv = np.linalg.inv(A)
        b = inv @ np.r_[Xty, x @ y]
        # Residual variance, widened because neighbouring weeks are not independent.
        s2 = max(yty - b @ np.r_[Xty, x @ y], 1e-12) / n * (n / n_eff)
        C = s2 * inv[np.ix_([1, -1], [1, -1])]
        B[i], L[i] = b[[1, -1]], np.linalg.cholesky(C + 1e-14 * np.eye(2))
        G[i] = _event_growth(t, tau, shapes[i], widths[i])
    pick = rng.choice(len(keep), draws, p=w / w.sum())
    bc = B[pick] + np.einsum("nij,nj->ni", L[pick], rng.normal(size=(draws, 2)))
    k = _scale(widths[pick].astype(float))
    cross = _crossing(np.asarray(grid_t)[taus[pick].astype(int)], shapes[pick] == "sigmoid", k, bc[:, 1])
    return {"pick": keep[pick], "old": bc[:, 0], "c": bc[:, 1], "cross": cross, "growth": (bc, G, pick),
            "shape": shapes[pick], "width": widths[pick].astype(float)}


def _growth_quantiles(d, qs=(0.025, 0.25, 0.5, 0.75, 0.975)) -> np.ndarray:
    """Quantiles of the growth rate in per cent a year, one column per time."""
    bc, G, pick = d["growth"]
    use = slice(0, 4000)
    r = bc[use, :1] + bc[use, 1:] * G[pick[use]]
    return 100 * np.expm1(np.quantile(r, qs, axis=0))


def fit_series(counts: pd.Series, spec: AccelSpec | None = None, name: str = "papers",
               log_ratio_to: pd.Series | None = None) -> AccelFit:
    """Run the growth-regime analysis on a daily count series (index: days).
    With ``log_ratio_to``, the outcome is log(counts / reference) per bin."""
    spec = spec or AccelSpec()
    first = pd.Timestamp(spec.search_start) - pd.DateOffset(months=int(12 * spec.pre_years))
    c = counts.loc[counts.index >= first]
    r = None
    if log_ratio_to is not None:
        r = log_ratio_to.reindex(c.index, fill_value=0)
    b, bin_days = binned(c, spec.min_per_bin, r)
    if r is not None:
        rb = _bin_sum(r, bin_days).reindex(b.index)
        y = np.log((b.to_numpy() + 0.5) / (rb.to_numpy() + 0.5))
    else:
        y = np.log(b.to_numpy() + 0.5)
    idx = b.index
    empty = AccelFit(name, "none", None, None, None, None, np.nan, np.nan, np.nan, VERDICT["short"], np.nan, np.nan,
                     np.nan, np.nan, np.nan, bin_days, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    if len(idx) < 40:
        return empty
    origin = idx[0]
    X0, names0, t = _design(idx, origin, spec, bin_days)
    grid = _grid(spec, idx)
    if len(grid) < 3:
        return empty
    grid_t = [(g - origin).days / YEAR for g in grid]
    b0, r0 = _ols(X0, y)
    rho = _ar1(r0)
    n_eff = len(y) * (1 - rho) / (1 + rho)
    ic0 = n_eff * np.log(r0 @ r0 / len(y)) + X0.shape[1] * np.log(n_eff)
    prof = _search(y, X0, t, grid_t, spec, n_eff)
    best = prof.loc[prof["ic"].idxmin()]
    delta = float(best["ic"] - ic0)
    shape, width, tau_i = best["shape"], float(best["width"]), int(best["tau_i"])

    # Calibration by simulation of the no-change model with AR(1) noise.
    crit, fa = np.nan, np.nan
    if spec.sims:
        rng = np.random.default_rng(spec.seed)
        sigma = float(np.sqrt(r0 @ r0 / len(y)))
        S = (X0 @ b0)[:, None] + _ar1_noise(rng, sigma, rho, len(y), spec.sims)
        meta, E = _candidates(X0, t, grid_t, spec)
        ics0, ics, _ = _ic_all(S, X0, meta, E, n_eff)
        null = ics.min(axis=0) - ics0
        crit = float(np.quantile(null, 0.05))
        fa = float((null <= delta).mean())

    # Average over curves: dates, widths and the growth rate itself.
    weight = np.exp(-(prof["ic"] - prof["ic"].min()) / 2)
    weight = weight / weight.sum()
    av = _average(y, X0, t, grid_t, prof, weight, n_eff, np.random.default_rng(spec.seed + 2))
    months = pd.date_range(idx[0].normalize().replace(day=1), idx[-1], freq="MS")
    edges = np.array([(q - origin).days / YEAR for q in months])
    never = ~np.isfinite(av["cross"]) | (av["cross"] > t[-1])

    def monthly(mask):
        """Share of the draws whose crossing falls in each month; later or never: the last month."""
        i = np.clip(np.searchsorted(edges, np.where(never, t[-1], av["cross"])[mask], side="right") - 1, 0, len(months) - 1)
        return np.bincount(i, minlength=len(months)) / max(mask.sum(), 1)
    post = monthly(np.ones(len(never), bool))
    cum = np.cumsum(post)

    def at(q, c_=cum):
        return months[min(int(np.searchsorted(c_, q)), len(months) - 1)]
    edge = at(0.5) <= max(grid[0], months[0]) or at(0.5) > idx[-1] - pd.DateOffset(months=3)
    if delta < (crit if np.isfinite(crit) else -10.0):
        verdict = VERDICT["edge"] if edge else VERDICT["change"]
    else:
        verdict = VERDICT["none"]
    changed = verdict == VERDICT["change"]
    wq = lambda q, v=av["width"]: float(np.quantile(v, q, method="inverted_cdf"))
    so = []
    for sh in spec.shapes:
        g_ = prof[prof["shape"] == sh]
        bs_ = g_.loc[g_["ic"].idxmin()]
        tt = grid_t[int(bs_["tau_i"])]
        bq, _ = _ols(np.column_stack([X0, _event_x(t, tt, sh, bs_["width"])]), y)
        mask = av["shape"] == sh
        c_ = np.cumsum(monthly(mask)) if mask.sum() >= 50 else None
        so.append({"shape": sh, "onset": at(.5, c_) if c_ is not None else pd.NaT,
                   "onset_lo": at(.025, c_) if c_ is not None else pd.NaT,
                   "onset_hi": at(.975, c_) if c_ is not None else pd.NaT, "centre": grid[int(bs_["tau_i"])],
                   "width_months": float(bs_["width"]), "delta_ic": float(bs_["ic"] - ic0),
                   "weight": float(weight[g_.index].sum()), "growth_before_pct": float(100 * np.expm1(bq[1])),
                   "growth_end_pct": float(100 * np.expm1(bq[1] + bq[-1] * _event_growth(t, tt, sh, bs_["width"])[-1]))})
    second = _second_turn(y, X0, t, grid, grid_t, spec, n_eff, best, np.random.default_rng(spec.seed + 1),
                          sims=max(spec.sims, 1)) if (changed and spec.sims) else {}

    # Curves and growth with the best model.
    tau = grid_t[tau_i]
    x = _event_x(t, tau, shape, width)
    X = np.column_stack([X0, x])
    bb, rr = _ols(X, y)
    rho1 = _ar1(rr)
    s2 = rr @ rr / max(len(y) - X.shape[1], 1)
    cov = s2 * np.linalg.pinv(X.T @ X) * (1 + rho1) / (1 - rho1)
    keep = [i for i, n in enumerate(names0) if n in ("const", "t")]
    level = X[:, keep] @ bb[keep]
    removed = X0[:, 2:] @ bb[2:X0.shape[1]]                       # seasonality and nuisance
    fitted = level + bb[-1] * x
    observed = y - removed
    g_event = _event_growth(t, tau, shape, width)
    growth = bb[1] + bb[-1] * g_event
    # Band for the end growth from the coefficient covariance.
    gvec = np.zeros(X.shape[1]); gvec[1] = 1; gvec[-1] = g_event[-1]
    g_se = float(np.sqrt(gvec @ cov @ gvec))
    excess = np.nan
    last = t >= t[-1] - 1.0
    if last.sum() > 3:
        excess = float(100 * (np.exp(fitted[last]).sum() / np.exp(level[last]).sum() - 1))
    if not changed:
        # Report the no-change description.
        bb0, rr0 = b0, r0
        level = X0[:, keep] @ bb0[keep]
        fitted = level
        observed = y - X0[:, 2:] @ bb0[2:]
        growth = np.full(len(t), bb0[1])
        s20 = rr0 @ rr0 / max(len(y) - X0.shape[1], 1)
        cov0 = s20 * np.linalg.pinv(X0.T @ X0) * (1 + rho) / (1 - rho)
        g_se = float(np.sqrt(cov0[1, 1]))
        excess = 0.0
    curves = pd.DataFrame({"start": idx, "mid": idx + pd.Timedelta(days=bin_days / 2),
                           "observed": np.exp(observed) / bin_days, "fitted": np.exp(fitted) / bin_days,
                           "baseline": np.exp(level) / bin_days, "growth_pct": 100 * np.expm1(growth)})
    if changed:
        gq = _growth_quantiles(av)
        for j, nm in enumerate(("growth_lo", "growth_q25", "growth_pct", "growth_q75", "growth_hi")):
            curves[nm] = gq[j]
    if log_ratio_to is not None:
        curves[["observed", "fitted", "baseline"]] *= bin_days             # ratios, not per-day counts
    shapes_table = prof.groupby("shape")["ic"].min().sub(ic0).rename("delta_ic").reset_index()
    prof = prof.assign(onset=[grid[i] for i in prof["tau_i"]], delta_ic=prof["ic"] - ic0)
    g_end = growth[-1]
    return AccelFit(
        name=name, shape=shape if changed else "none",
        onset=at(0.5) if changed else None,
        onset_lo=at(0.025) if changed else None, onset_hi=at(0.975) if changed else None,
        width_months=width if changed else None, width_lo=wq(.025) if changed else None, width_hi=wq(.975) if changed else None, delta_ic=delta, crit=crit, false_alarm=fa, verdict=verdict,
        growth_before=float(100 * np.expm1(np.median(av["old"]) if changed else b0[1])),
        growth_end=float(gq[2][-1]) if changed else float(100 * np.expm1(g_end)),
        growth_end_lo=float(gq[0][-1]) if changed else float(100 * np.expm1(g_end - 1.96 * g_se)),
        growth_end_hi=float(gq[4][-1]) if changed else float(100 * np.expm1(g_end + 1.96 * g_se)),
        excess_12m=excess, bin_days=bin_days, profile=prof.drop(columns=["tau_i"]), curves=curves,
        shapes_table=shapes_table,
        note=("onset at the edge of the search window" if edge and delta < -10 else ""),
        shape_onsets=pd.DataFrame(so), second=second,
        best_onset=grid[tau_i] if changed else None,
        posterior=pd.DataFrame({"onset": months, "weight": post, "cumulative": cum}),
    )


def summary(fits: list[AccelFit]) -> pd.DataFrame:
    rows = []
    for f in fits:
        rows.append({
            "series": f.name, "verdict": f.verdict, "shape": f.shape,
            "onset": f.onset.date() if f.onset is not None else None,
            "onset_lo": f.onset_lo.date() if f.onset_lo is not None else None,
            "onset_hi": f.onset_hi.date() if f.onset_hi is not None else None,
            "second_turn_p": round(f.second["p"], 3) if f.second else None,
            "width_months": f.width_months, "width_lo_months": f.width_lo, "width_hi_months": f.width_hi,
            "growth_before_pct": round(f.growth_before, 1) if np.isfinite(f.growth_before) else None,
            "growth_end_pct": round(f.growth_end, 1) if np.isfinite(f.growth_end) else None,
            "growth_end_lo_pct": round(f.growth_end_lo, 1) if np.isfinite(f.growth_end_lo) else None,
            "growth_end_hi_pct": round(f.growth_end_hi, 1) if np.isfinite(f.growth_end_hi) else None,
            "excess_last_12m_pct": round(f.excess_12m, 1) if np.isfinite(f.excess_12m) else None,
            "delta_ic": round(f.delta_ic, 1) if np.isfinite(f.delta_ic) else None,
            "crit_5pct": round(f.crit, 1) if np.isfinite(f.crit) else None,
            "false_alarm": round(f.false_alarm, 3) if np.isfinite(f.false_alarm) else None,
            "bin_days": f.bin_days,
            "candidates_inside": "; ".join(c.name for c in f.candidates_inside),
            "note": f.note,
        })
    return pd.DataFrame(rows)
