"""Stage 4: automated event screening.

For each event (see ``eventspec``) three methods run side by side:

1. **Before/after model** on weekly totals in a local window: a straight-line
   log trend, annual harmonics, holiday weeks, the event's shape terms and the
   terms of any other event inside the window. Negative-binomial GLM with
   Newey-West (HAC) standard errors. Every shape is summarised by the same
   quantity: the relative excess of submissions over the post window compared
   with the same model without the event.
2. **Forecast of what would have happened**: the same baseline fitted only on
   the 3 and 5 years before the event, forecast forward with parameter and
   count uncertainty.
3. **Break dates chosen by the data** (``break_search``): slope changes and
   level steps found by forward selection on monthly totals, at least 12
   months apart, penalised with the effective sample size.

Calibration: placebo dates (empirical p-value of the standardised effect),
false-alarm rate and smallest detectable effect on simulated series with the
fitted autocorrelation, and a robustness grid.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.special import expit

from .basis import YEAR_DAYS, easter
from .eventspec import EventSpec

log = logging.getLogger(__name__)
HARMONICS = 3
N_DRAWS = 400
MIN_CASES = 200          # about ten per term of the largest event model


# --------------------------------------------------------------------------- #
# Frames: daily / weekly / monthly aggregates with calendar covariates
# --------------------------------------------------------------------------- #

COUNT_COLS = ("papers", "solo_papers", "cs_listed", "author_slots", "weekend_papers", "crosslist", "all_papers")


def _holiday_flags(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    md = index.month * 100 + index.day
    xmas = ((md >= 1224) | (md <= 101)).astype(float)
    eas = np.zeros(len(index))
    for y in range(index.year.min(), index.year.max() + 1):
        e = easter(y)
        eas += ((index >= e - pd.Timedelta(days=2)) & (index <= e + pd.Timedelta(days=1))).astype(float)
    return xmas, eas


def make_frame(daily: pd.DataFrame, how: str = "weekly") -> pd.DataFrame:
    """Aggregate a daily table (index = day) into analysis rows with
    ``exposure`` (days), holiday fractions and a mid-date. Incomplete edge
    periods are dropped."""
    d = pd.DataFrame(index=daily.index)
    for c in COUNT_COLS:
        if c in daily:
            d[c] = daily[c].astype(float)
    if "weekend_papers" not in d and "papers" in d:
        d["weekend_papers"] = d["papers"] * (daily.index.dayofweek >= 5)
    d["xmas"], d["easter"] = _holiday_flags(daily.index)
    d["days"] = 1.0
    if how == "daily":
        out = d.copy()
        out["mid"] = out.index
        out["weekday"] = out.index.dayofweek
    else:
        rule = "W-SUN" if how == "weekly" else "MS"
        agg = {c: "sum" for c in d.columns if c not in ("xmas", "easter")}
        agg.update(xmas="mean", easter="mean")
        g = d.resample(rule, label="left" if how == "monthly" else "right", closed="left" if how == "monthly" else "right")
        out = g.agg(agg)
        full = out["days"].max() if how == "weekly" else None
        if how == "weekly":
            out = out[out["days"] >= full]
        else:
            dim = out.index.days_in_month
            biz = (daily.index.dayofweek < 5).all()
            expected = np.where(biz, np.round(dim * 5 / 7), dim)
            out = out[out["days"] >= expected - (2 if biz else 0)]
        offset = pd.Timedelta(days=3) if how == "weekly" else pd.Timedelta(days=14)
        out["mid"] = out.index - offset if how == "weekly" else out.index + offset
    out["exposure"] = out["days"]
    return out.reset_index(drop=True)


def _years(mid: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    return ((pd.to_datetime(mid) - origin).dt.days / YEAR_DAYS).to_numpy(dtype=float)


def base_design(frame: pd.DataFrame, origin: pd.Timestamp, quadratic: bool = False) -> tuple[np.ndarray, list[str]]:
    t = _years(frame["mid"], origin)
    cols, names = [np.ones(len(frame)), t], ["const", "t"]
    if quadratic:
        cols.append(t ** 2)
        names.append("t2")
    doy = (pd.to_datetime(frame["mid"]) - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=float)
    for k in range(1, HARMONICS + 1):
        cols += [np.sin(2 * np.pi * k * doy / YEAR_DAYS), np.cos(2 * np.pi * k * doy / YEAR_DAYS)]
        names += [f"sin{k}", f"cos{k}"]
    for c in ("xmas", "easter"):
        if frame[c].std() > 0:
            cols.append(frame[c].to_numpy(dtype=float))
            names.append(c)
    if "weekday" in frame:
        present = sorted(frame["weekday"].unique())
        for wd in present[1:]:
            cols.append((frame["weekday"] == wd).to_numpy(dtype=float))
            names.append(f"wd{wd}")
    return np.column_stack(cols), names


def shape_columns(mid: pd.Series, date: pd.Timestamp, shape: str, param: float | None) -> np.ndarray:
    """Event regressors (n x k) for one shape; ``param`` in months."""
    t = ((pd.to_datetime(mid) - date).dt.days / YEAR_DAYS).to_numpy(dtype=float)
    after = (t >= 0).astype(float)
    if shape == "step":
        return after[:, None]
    if shape == "slope":
        return np.maximum(t, 0)[:, None]
    if shape == "break":
        return np.column_stack([after, np.maximum(t, 0)])
    if shape == "ramp":
        s = np.clip(t / (param / 12.0), 0, 1)
        return (s * s * (3 - 2 * s))[:, None]
    if shape == "pulse":
        return (after * np.power(2.0, -np.maximum(t, 0) / (param / 12.0)))[:, None]
    if shape == "acceleration":
        return (np.maximum(t, 0) ** 2)[:, None]
    if shape == "adoption":
        w, u = param / 12.0, np.maximum(t, 0)
        return np.where(u < w, u ** 2 / (2 * w), w / 2 + (u - w))[:, None]
    if shape in ("sigmoid", "bend"):                 # the smooth change of growth found by the regime analysis
        from .acceleration import _event_x
        return _event_x(t, 0.0, shape, param)[:, None]
    if shape == "rush_step":
        # Weekly rows: share of the week's days in the rush window (param in months here).
        rush = ((t < 0) & (t >= -param / 12.0 - 7 / YEAR_DAYS)).astype(float)
        return np.column_stack([rush, after])
    raise ValueError(shape)


def shape_grid(ev: EventSpec, shape: str) -> list[float | None]:
    if shape == "ramp":
        return list(ev.ramp_months)
    if shape == "pulse":
        return list(ev.half_life_months)
    if shape == "adoption":
        return list(ev.adoption_months)
    if shape == "rush_step":
        return [d / 30.44 for d in ev.rush_days]
    return [None]


def quadratic_for(shapes) -> bool:
    """A quadratic baseline would absorb a change in growth, so growth-type
    shapes are judged against a linear (pre-period) trend."""
    from .eventspec import GROWTH_SHAPES
    return not any(s in GROWTH_SHAPES for s in shapes)


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #

def _hac_lags(n: int) -> int:
    return int(max(1, np.floor(4 * (n / 100) ** (2 / 9))))


def estimate_alpha(y, X, offset) -> float:
    from scipy.optimize import minimize_scalar
    from .nbfit import nb_loglik
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
    mu = pois.fittedvalues
    res = minimize_scalar(lambda la: -nb_loglik(y, mu, np.exp(la)), bounds=(np.log(1e-5), np.log(5)),
                          method="bounded", options={"xatol": 1e-3})
    return float(np.exp(res.x))


@dataclass
class Outcome:
    """What is modelled: a count (``trials`` None, NB with offset) or a share
    (``trials`` given, binomial)."""
    name: str
    y: np.ndarray
    offset: np.ndarray
    trials: np.ndarray | None = None


def glm(outcome: Outcome, X: np.ndarray, alpha: float | None):
    import statsmodels.api as sm
    lags = _hac_lags(len(outcome.y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if outcome.trials is None:
            fam = sm.families.NegativeBinomial(alpha=alpha)
            model = sm.GLM(outcome.y, X, family=fam, offset=outcome.offset)
        else:
            endog = np.column_stack([outcome.y, outcome.trials - outcome.y])
            model = sm.GLM(endog, X, family=sm.families.Binomial())
        return model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def _mean(outcome: Outcome, eta: np.ndarray) -> np.ndarray:
    if outcome.trials is None:
        return np.exp(np.clip(eta + outcome.offset, -30, 30))
    return outcome.trials * expit(eta)


def _rel_fn(outcome: Outcome, X, idx, post):
    def rel(b):
        eta = X @ b
        eta_cf = eta - X[:, idx] @ b[idx]
        m, m0 = _mean(outcome, eta)[post], _mean(outcome, eta_cf)[post]
        return (m.sum() - m0.sum()) / max(m0.sum(), 1e-12)
    return rel


def _draw(beta, cov, rng, n):
    try:
        return rng.multivariate_normal(beta, cov, size=n, method="cholesky")
    except np.linalg.LinAlgError:
        return rng.multivariate_normal(beta, cov + np.eye(len(beta)) * 1e-10, size=n, method="eigh")


def relative_excess(outcome: Outcome, X, beta, cov, idx, post, rng, n_draws=N_DRAWS):
    """Relative excess over the post window, (with - without) / without, with
    a draw-based interval and standardised effect z."""
    rel = _rel_fn(outcome, X, idx, post)
    point = rel(beta)
    vals = np.array([rel(b) for b in _draw(beta, cov, rng, n_draws)])
    sd = float(np.std(vals))
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), \
        (point / sd if sd > 0 else 0.0), sd


@dataclass
class ShapeFit:
    shape: str
    param: float | None
    llf: float
    aic: float
    k: int
    rel: float
    lo: float
    hi: float
    z: float
    coefs: dict
    p_hac: float
    curves: pd.DataFrame | None = None

    def as_row(self) -> dict:
        return {"shape": self.shape, "param_months": self.param, "llf": self.llf, "aic": self.aic,
                "excess_pct": 100 * self.rel, "excess_lo_pct": 100 * self.lo, "excess_hi_pct": 100 * self.hi,
                "z": self.z, "p_hac": self.p_hac, **{f"coef_{k}": v for k, v in self.coefs.items()}}


def _coef_summary(shape, b, se):
    if shape == "slope":
        return {"growth_change_pct_per_year": 100 * (np.exp(b[0]) - 1)}
    if shape == "break":
        return {"level_change_pct": 100 * (np.exp(b[0]) - 1), "growth_change_pct_per_year": 100 * (np.exp(b[1]) - 1)}
    if shape == "acceleration":
        return {"growth_rise_pct_points_per_year": 100 * 2 * b[0]}
    if shape == "adoption":
        return {"growth_change_pct_per_year": 100 * (np.exp(b[0]) - 1)}
    if shape == "rush_step":
        return {"rush_pct": 100 * (np.exp(b[0]) - 1), "level_change_pct": 100 * (np.exp(b[1]) - 1)}
    key = {"step": "level_change_pct", "ramp": "level_change_pct", "pulse": "initial_change_pct"}[shape]
    return {key: 100 * (np.exp(b[0]) - 1)}


@dataclass
class Nuisance:
    date: pd.Timestamp
    shape: str
    param: float | None


def _design_with(frame, origin, nuisance: list[Nuisance], quadratic=False):
    X, names = base_design(frame, origin, quadratic)
    extra = []
    for nz in nuisance:
        cols = shape_columns(frame["mid"], nz.date, nz.shape, nz.param)
        if cols.std(axis=0).min() > 0:
            extra.append(cols)
    if extra:
        X = np.column_stack([X, *extra])
    return X


def fit_shapes(frame, outcome: Outcome, date: pd.Timestamp, shapes_params: dict[str, list],
               nuisance: list[Nuisance], post_end: pd.Timestamp, rng, alpha=None, quadratic=False):
    """Profile each shape over its parameter grid; returns (best per shape,
    null fit info)."""
    origin = date
    X0 = _design_with(frame, origin, nuisance, quadratic)
    if outcome.trials is None and alpha is None:
        alpha = estimate_alpha(outcome.y, X0, outcome.offset)
    null = glm(outcome, X0, alpha)
    mid = pd.to_datetime(frame["mid"])
    post = ((mid >= date) & (mid < post_end)).to_numpy()
    best = {}
    from scipy.stats import norm
    for shape, grid in shapes_params.items():
        fits = []
        for param in grid:
            E = shape_columns(frame["mid"], date, shape, param)
            if E.std(axis=0).min() == 0:
                continue
            X = np.column_stack([X0, E])
            fits.append((glm(outcome, X, alpha), param, X))
        if not fits:
            continue
        # Average over the parameter grid (ramp width, pulse half-life) with
        # likelihood weights, so its uncertainty enters the interval.
        ll = np.array([f[0].llf for f in fits])
        wts = np.exp(ll - ll.max())
        wts /= wts.sum()
        idx = np.arange(X0.shape[1], fits[0][2].shape[1])
        points, vals = [], []
        counts = rng.multinomial(N_DRAWS, wts)
        for (r, param, X), wt, n_d in zip(fits, wts, counts):
            beta, cov = np.asarray(r.params), np.asarray(r.cov_params())
            rel = _rel_fn(outcome, X, idx, post)
            points.append(rel(beta))
            if n_d:
                vals.extend(rel(b) for b in _draw(beta, cov, rng, int(n_d)))
        vals = np.asarray(vals)
        point = float(np.dot(wts, points))
        sd = float(np.std(vals))
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        z = point / sd if sd > 0 else 0.0
        top = int(np.argmax(wts))
        r, param, X = fits[top]
        b = np.asarray(r.params)[idx]
        coefs = _coef_summary(shape, b, None)
        if len(fits) > 1:
            coefs["param_weight"] = float(wts[top])
        k = X.shape[1] + (1 if param is not None else 0)
        eta = X @ np.asarray(r.params)
        _, bnames = base_design(frame, origin, quadratic)
        seas = [i for i, nm in enumerate(bnames) if nm.startswith(("sin", "cos", "xmas", "easter", "wd"))]
        season = np.exp(X[:, seas] @ np.asarray(r.params)[seas]) if seas else np.ones(len(frame))
        season = season / np.mean(season)
        curves = pd.DataFrame({"mid": pd.to_datetime(frame["mid"]).to_numpy(), "observed": outcome.y,
                               "season": season,
                               "fitted": _mean(outcome, eta),
                               "counterfactual": _mean(outcome, eta - X[:, idx] @ np.asarray(r.params)[idx]),
                               "exposure": frame["exposure"].to_numpy()})
        best[shape] = ShapeFit(shape, param, float(ll.max()), float(-2 * ll.max() + 2 * k), k, point, lo, hi, z,
                               coefs, float(2 * norm.sf(abs(z))), curves)
    resid = np.asarray(null.resid_pearson)
    rho = float(np.corrcoef(resid[1:], resid[:-1])[0, 1]) if len(resid) > 3 else 0.0
    return best, {"alpha": alpha, "llf_null": float(null.llf), "rho": rho, "n": len(frame),
                  "mu_null": np.asarray(null.fittedvalues), "X0": X0}


def window(frame: pd.DataFrame, date: pd.Timestamp, pre_years: float, post_end: pd.Timestamp) -> pd.DataFrame:
    mid = pd.to_datetime(frame["mid"])
    lo = date - pd.Timedelta(days=int(pre_years * YEAR_DAYS))
    return frame[(mid >= lo) & (mid < post_end)].reset_index(drop=True)


def outcome_for(frame: pd.DataFrame, name: str) -> Outcome | None:
    off = np.log(frame["exposure"].to_numpy(dtype=float))
    if name == "papers":
        return Outcome(name, frame["papers"].to_numpy(dtype=float), off)
    if name == "team_size" and "author_slots" in frame:
        p = frame["papers"].to_numpy(dtype=float)
        ok = p > 0
        if not ok.all():
            return None
        return Outcome(name, frame["author_slots"].to_numpy(dtype=float), np.log(p))
    num = {"weekend_share": "weekend_papers", "solo_share": "solo_papers", "cs_share": "cs_listed",
           "crosslist_share": "crosslist"}.get(name)
    den = "all_papers" if name == "crosslist_share" else "papers"
    if num is None or num not in frame or den not in frame:
        return None
    trials = frame[den].to_numpy(dtype=float)
    cases = frame[num].to_numpy(dtype=float)
    # A share met only a few times (or nearly always) cannot carry a trend, a
    # season and an event: the fit runs away to infinite coefficients.
    if (trials <= 0).any() or min(cases.sum(), (trials - cases).sum()) < MIN_CASES:
        return None
    return Outcome(name, cases, off, trials)


# --------------------------------------------------------------------------- #
# Method 2: forecast
# --------------------------------------------------------------------------- #

def forecast_excess(frame, date, pre_years, post_end, nuisance, rng, n_draws=N_DRAWS):
    """Fit before the event only; forecast the post window."""
    w = window(frame, date, pre_years, post_end)
    mid = pd.to_datetime(w["mid"])
    train, post = (mid < date).to_numpy(), (mid >= date).to_numpy()
    if train.sum() < 26 or post.sum() < 2:
        return None
    out = outcome_for(w, "papers")
    nz = [n for n in nuisance if n.date < date]
    X = _design_with(w, date, nz)
    keep = X[train].std(axis=0) > 0
    keep[0] = True
    X = X[:, keep]
    tr = Outcome("papers", out.y[train], out.offset[train])
    alpha = estimate_alpha(tr.y, X[train], tr.offset)
    r = glm(tr, X[train], alpha)
    beta, cov = np.asarray(r.params), np.asarray(r.cov_params())
    draws = rng.multivariate_normal(beta, cov, size=n_draws, method="eigh")
    eta = X[post] @ draws.T + out.offset[post][:, None]
    mu = np.exp(np.clip(eta, -30, 30))
    n_ = 1 / alpha
    sims = rng.poisson(rng.gamma(n_, mu / n_)).sum(axis=0)
    obs = out.y[post].sum()
    pred_mean = float(sims.mean())
    rel = (obs - pred_mean) / pred_mean
    lo, hi = np.percentile((obs - sims) / pred_mean, [2.5, 97.5])
    sd = float(np.std(sims))
    per = rng.poisson(rng.gamma(n_, mu / n_))
    path = pd.DataFrame({"mid": pd.to_datetime(w["mid"][post]).to_numpy(), "observed": out.y[post],
                         "expected": mu.mean(axis=1), "lo": np.percentile(per, 5, axis=1),
                         "hi": np.percentile(per, 95, axis=1), "exposure": w["exposure"][post].to_numpy()})
    return {"path": path, "pre_years": pre_years, "observed": float(obs), "expected": pred_mean,
            "excess_pct": 100 * rel, "excess_lo_pct": 100 * lo, "excess_hi_pct": 100 * hi,
            "z": (obs - pred_mean) / sd if sd > 0 else 0.0, "post_periods": int(post.sum())}


# --------------------------------------------------------------------------- #
# Search events: estimated date
# --------------------------------------------------------------------------- #

def _n_eff(n, rho):
    rho = float(np.clip(rho, 0, 0.95))
    return float(np.clip(n * (1 - rho) / (1 + rho), max(5.0, n / 20), n))


def search_date(frame, ev: EventSpec, outcome_name, nuisance, rng, step_months=1, range_end=None,
                quadratic=None):
    """Profile the event date over its search window with the declared
    shape. Returns best date, interval, support decision and the fit."""
    if quadratic is None:
        quadratic = quadratic_for([ev.shape])
    a, b = (pd.Timestamp(x) for x in ev.search)
    range_end = range_end or pd.to_datetime(frame["mid"]).max()
    cands = pd.date_range(a, b, freq=f"{step_months}MS")
    lo_bound = a - pd.Timedelta(days=int(ev.pre_years * YEAR_DAYS))
    w = frame[(pd.to_datetime(frame["mid"]) >= lo_bound)].reset_index(drop=True)
    out = outcome_for(w, outcome_name)
    grid = {ev.shape: shape_grid(ev, ev.shape)}
    X0 = _design_with(w, a, nuisance, quadratic)
    alpha = estimate_alpha(out.y, X0, out.offset)
    rows = []
    fits = {}
    null_info = None
    for d in cands:
        mid = pd.to_datetime(w["mid"])
        if (mid >= d).sum() < 4:
            continue
        post_end = d + pd.DateOffset(months=int(ev.post_months))
        best, info = fit_shapes(w, out, d, grid, nuisance, post_end, rng, alpha=alpha, quadratic=quadratic)
        null_info = info
        if ev.shape in best:
            fits[d] = best[ev.shape]
            rows.append({"date": d, "llf": best[ev.shape].llf})
    if not rows:
        return None
    prof = pd.DataFrame(rows)
    n_eff = _n_eff(null_info["n"], null_info["rho"])
    scale = n_eff / null_info["n"]
    prof["crit"] = -2 * prof["llf"] * scale
    best_row = prof.loc[prof["crit"].idxmin()]
    prof["delta"] = prof["crit"] - best_row["crit"]
    inside = prof[prof["delta"] < 2]["date"]
    k_extra = (2 if ev.shape == "break" else 1) + 1          # event coefficients + the date itself
    crit_null = -2 * null_info["llf_null"] * scale
    supported = bool(best_row["crit"] + k_extra * np.log(n_eff) < crit_null)
    return {"date": pd.Timestamp(best_row["date"]), "interval": (inside.min(), inside.max()),
            "supported": supported, "fit": fits[best_row["date"]], "profile": prof,
            "delta_crit_vs_null": float(crit_null - best_row["crit"]), "n_eff": n_eff}


# --------------------------------------------------------------------------- #
# Method 3: break search on monthly totals
# --------------------------------------------------------------------------- #

def break_search(daily: pd.DataFrame, max_breaks: int = 6, min_sep_months: int = 12,
                 step_months: int = 1, events: list[tuple[str, pd.Timestamp]] = (),
                 years: float | None = 15.0, step_penalty: float = 1.5) -> pd.DataFrame:
    """Forward selection of slope changes ('kink') and level steps ('step')
    on monthly totals over the last ``years`` of the range (None = all);
    each accepted break is re-profiled for an interval. A level step costs
    ``step_penalty`` times the penalty of a slope change: jumps in submission
    counts are rarer than changes in growth."""
    if years is not None:
        daily = daily[daily.index >= daily.index.max() - pd.Timedelta(days=int(years * YEAR_DAYS))]
    f = make_frame(daily, "monthly")
    if len(f) < 48:
        return pd.DataFrame(columns=["date", "type", "estimate", "interval_start", "interval_end"])
    origin = pd.to_datetime(f["mid"]).min()
    out = outcome_for(f, "papers")
    X0, _ = base_design(f, origin)
    X_ref = np.column_stack([X0, _spline_basis(f, origin)])
    alpha = estimate_alpha(out.y, X_ref, out.offset)
    # Short-term correlation from a flexible reference fit (not trend misfit); fixed
    # for all comparisons so the criterion stays comparable across models.
    ref = glm(out, X_ref, alpha)
    res_ref = np.asarray(ref.resid_pearson)
    n_eff = _n_eff(len(f), float(np.corrcoef(res_ref[1:], res_ref[:-1])[0, 1]))
    scale = n_eff / len(f)
    mid = pd.to_datetime(f["mid"])
    # Two years of data before a break and one after (recent breaks matter most).
    cands = [d for d in pd.date_range(mid.min() + pd.DateOffset(months=24), mid.max() - pd.DateOffset(months=12),
                                      freq=f"{step_months}MS")]
    chosen: list[tuple[pd.Timestamp, str]] = []

    def design(ch):
        cols = [X0] + [shape_columns(f["mid"], d, "slope" if t == "kink" else "step", None) for d, t in ch]
        return np.column_stack(cols)

    def crit(ch):
        r = glm(out, design(ch), alpha)
        k = X0.shape[1] + sum(2 * (step_penalty if t == "step" else 1.0) for _, t in ch)
        return -2 * r.llf * scale + k * np.log(n_eff), r

    current, _ = crit(chosen)
    for _ in range(max_breaks):
        best = None
        for d in cands:
            if any(abs((d - c).days) < min_sep_months * 30.4 for c, _ in chosen):
                continue
            for typ in ("kink", "step"):
                c, _ = crit(chosen + [(d, typ)])
                if best is None or c < best[0]:
                    best = (c, d, typ)
        if best is None or best[0] >= current:
            break
        current = best[0]
        chosen.append((best[1], best[2]))
    def profile(i):
        d, typ = chosen[i]
        others = [c for j, c in enumerate(chosen) if j != i]
        prof = []
        for dd in pd.date_range(d - pd.DateOffset(months=24), d + pd.DateOffset(months=24), freq="MS"):
            if not cands[0] <= dd <= cands[-1]:
                continue
            if any(abs((dd - c).days) < min_sep_months * 30.4 for c, _ in others):
                continue
            prof.append((dd, crit(others + [(dd, typ)])[0]))
        return pd.DataFrame(prof, columns=["date", "crit"])

    # Refinement: re-place each break at its profile minimum given all the others.
    for _ in range(2):
        moved = False
        for i in range(len(chosen)):
            p = profile(i)
            if len(p):
                best_d = p.loc[p["crit"].idxmin(), "date"]
                if best_d != chosen[i][0]:
                    chosen[i] = (best_d, chosen[i][1])
                    moved = True
        if not moved:
            break
    chosen.sort(key=lambda c: c[0])
    rows = []
    _, final = crit(chosen)
    params = np.asarray(final.params)[X0.shape[1]:]
    for i, (d, typ) in enumerate(chosen):
        p = profile(i)
        ok = p[p["crit"] - p["crit"].min() < 2]["date"] if len(p) else pd.Series([d])
        est = 100 * (np.exp(params[i]) - 1)
        near = min(events, key=lambda e: abs((e[1] - d).days)) if events else None
        rows.append({"date": d.date(), "type": typ,
                     "estimate": est, "unit": "% per year change in growth" if typ == "kink" else "% level change",
                     "interval_start": ok.min().date(), "interval_end": ok.max().date(),
                     "nearest_event": near[0] if near else None,
                     "months_from_event": round((d - near[1]).days / 30.44, 1) if near else None})
    cols = ["date", "type", "estimate", "unit", "interval_start", "interval_end", "nearest_event", "months_from_event"]
    return pd.DataFrame(rows, columns=cols).sort_values("date").reset_index(drop=True)


def _spline_basis(f, origin):
    from .basis import bspline_basis
    t = _years(f["mid"], origin)
    # The full basis contains the constant and the straight line, which the base
    # design already holds, so two of its columns are left out.
    return bspline_basis(t, int(max(4, round(t.max() * 2))), 0, t.max())[:, 2:]


# --------------------------------------------------------------------------- #
# Calibration: placebo dates and simulations
# --------------------------------------------------------------------------- #

def placebo_dates(frame, ev: EventSpec, all_events: list[EventSpec], n: int, rng) -> list[pd.Timestamp]:
    mid = pd.to_datetime(frame["mid"])
    first, last = mid.min(), mid.max()
    pre = pd.Timedelta(days=int(ev.pre_years * YEAR_DAYS))
    post = pd.Timedelta(days=max(ev.min_post_days, int(ev.post_months * 30.44)))
    cands = pd.date_range(first + pre, last - post, freq="MS")
    blocked = []
    for e in all_events:
        if e.search:
            blocked.append((pd.Timestamp(e.search[0]) - pd.DateOffset(months=12),
                            pd.Timestamp(e.search[1]) + pd.DateOffset(months=12)))
        else:
            d = pd.Timestamp(e.date)
            blocked.append((d - pd.DateOffset(months=12), d + pd.DateOffset(months=12)))
    ok = [d for d in cands if not any(a <= d <= b for a, b in blocked)]
    anchor = ev.anchor()
    ref = frame.loc[(mid >= anchor - pre) & (mid < anchor + post), "papers"].mean()
    ok = [d for d in ok if frame.loc[(mid >= d - pre) & (mid < d + post), "papers"].mean() >= 0.5 * ref]
    if len(ok) > n:
        ok = [ok[i] for i in np.linspace(0, len(ok) - 1, n).round().astype(int)]
    return ok


def _empirical_p(z, placebo_z) -> float:
    pz = np.abs(np.asarray(placebo_z, dtype=float))
    pz = pz[np.isfinite(pz)]
    if len(pz) == 0:
        return float("nan")
    return float((1 + np.sum(pz >= abs(z))) / (1 + len(pz)))


def simulate_null(mu, alpha, rho, rng, n_sims):
    """Counts with the fitted mean, the fitted overdispersion and AR(1)
    correlation of a latent log-scale multiplier."""
    n = len(mu)
    s2 = np.log1p(alpha)
    rho_l = float(np.clip(rho, 0, 0.95))
    out = np.empty((n_sims, n))
    for i in range(n_sims):
        e = np.empty(n)
        e[0] = rng.normal(0, np.sqrt(s2))
        innov = rng.normal(0, np.sqrt(s2 * (1 - rho_l ** 2)), n)
        for t in range(1, n):
            e[t] = rho_l * e[t - 1] + innov[t]
        out[i] = rng.poisson(mu * np.exp(e - s2 / 2))
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class EventResult:
    spec: EventSpec
    status: str                     # "screened", "not in range", "insufficient data", "no break supported"
    reason: str = ""
    date: pd.Timestamp | None = None
    date_interval: tuple | None = None
    shapes: pd.DataFrame = field(default_factory=pd.DataFrame)
    chosen_shape: str | None = None
    primary: ShapeFit | None = None
    forecasts: list = field(default_factory=list)
    placebo: pd.DataFrame = field(default_factory=pd.DataFrame)
    p_placebo: float = float("nan")
    false_alarm_rate: float = float("nan")
    mde: dict = field(default_factory=dict)
    secondary: pd.DataFrame = field(default_factory=pd.DataFrame)
    robustness: pd.DataFrame = field(default_factory=pd.DataFrame)
    search_profile: pd.DataFrame | None = None
    sensitivity: list = field(default_factory=list)
    calibrated: tuple | None = None        # (lo, hi) widened by the simulated-null critical value
    verdict: str = ""
    fit_frame: pd.DataFrame | None = None


@dataclass
class ScreenConfig:
    placebo_n: int = 200
    sims: int = 100
    robustness: bool = True
    secondary: bool = True
    max_breaks: int = 6
    break_years: float | None = 15.0
    seed: int = 0


VERDICTS = {
    "unusual": "unusual relative to placebo dates",
    "ordinary": "not distinguishable from ordinary variation",
    "insufficient": "insufficient data",
    "out": "not in range",
    "nobreak": "no break supported by the data",
}


def _fit_end(ev: EventSpec, date: pd.Timestamp) -> pd.Timestamp:
    return date + pd.DateOffset(months=int(ev.post_months + ev.fit_extra_months))


def _primary_fit(frame, ev, date, nuisance, rng, shapes=None, quadratic=None):
    post_end = date + pd.DateOffset(months=int(ev.post_months))
    w = window(frame, date, ev.pre_years, _fit_end(ev, date))
    out = outcome_for(w, "papers")
    grid = {s: shape_grid(ev, s) for s in (shapes or ev.shapes())}
    if quadratic is None:
        quadratic = quadratic_for(grid)
    best, info = fit_shapes(w, out, date, grid, nuisance, post_end, rng, quadratic=quadratic)
    return best, info, w


def _check_range(frame, ev: EventSpec) -> tuple[str, str]:
    mid = pd.to_datetime(frame["mid"])
    first, last = mid.min(), mid.max()
    a = pd.Timestamp(ev.search[0]) if ev.search else pd.Timestamp(ev.date)
    b = pd.Timestamp(ev.search[1]) if ev.search else pd.Timestamp(ev.date)
    if b < first or a > last:
        return "out", f"outside the analysed range ({first.date()} to {last.date()})"
    pre_avail = (a - first).days / YEAR_DAYS
    if pre_avail < min(2.0, ev.pre_years):
        return "insufficient", f"only {pre_avail:.1f} years before the event; needs 2"
    post_avail = (last - a).days
    if post_avail < ev.min_post_days:
        return "insufficient", f"only {post_avail} days after the event; needs {ev.min_post_days}"
    return "", ""


def screen_events(daily: pd.DataFrame, events: list[EventSpec], cfg: ScreenConfig,
                  variant_daily: Callable[[str, str], pd.DataFrame] | None = None,
                  outlier_days: set | None = None,
                  extra_nuisance: list | None = None) -> tuple[list[EventResult], pd.DataFrame]:
    """Run the full screen. ``variant_daily(listing, day)`` supplies daily
    series for the robustness grid and the cross-list outcome.
    ``extra_nuisance``: changes found elsewhere (the growth-regime analysis)
    that every event fit must allow for when they fall in its window."""
    rng = np.random.default_rng(cfg.seed)
    frame = make_frame(daily, "weekly")
    results: dict[str, EventResult] = {}
    resolved: dict[str, Nuisance] = {}

    # Range checks and search events first (their dates feed the nuisance terms).
    for ev in events:
        code, why = _check_range(frame, ev)
        if code:
            results[ev.name] = EventResult(ev, VERDICTS[code], why, verdict=VERDICTS[code])
    fixed = [e for e in events if not e.search and e.name not in results]
    for ev in fixed:
        g = shape_grid(ev, ev.shape)
        resolved[ev.name] = Nuisance(pd.Timestamp(ev.date), ev.shape, g[len(g) // 2])
    for ev in [e for e in events if e.search and e.name not in results]:
        log.info("Estimating the date of %s", ev.name)
        a = pd.Timestamp(ev.search[0]) - pd.Timedelta(days=int(ev.pre_years * YEAR_DAYS))
        nz_fixed = [n for n in resolved.values() if n.date >= a]
        s = search_date(frame, ev, "papers", nz_fixed, rng)
        if s is None:
            results[ev.name] = EventResult(ev, VERDICTS["insufficient"], "no usable date in the search window",
                                           verdict=VERDICTS["insufficient"])
            continue
        r = EventResult(ev, "screened", date=s["date"], date_interval=s["interval"], search_profile=s["profile"])
        if not s["supported"]:
            r.status, r.reason = VERDICTS["nobreak"], (f"best date {s['date'].date()} does not beat a no-break "
                                                      f"model after the correlation-adjusted penalty")
        else:
            resolved[ev.name] = Nuisance(s["date"], ev.shape, s["fit"].param)
        results[ev.name] = r

    def nuisance_for(name, date, ev):
        lo = date - pd.Timedelta(days=int(ev.pre_years * YEAR_DAYS))
        hi = _fit_end(ev, date)
        own = [n for k, n in resolved.items() if k != name and lo <= n.date < hi and abs((n.date - date).days) > 14]
        return own + [n for n in (extra_nuisance or []) if lo <= n.date < hi and abs((n.date - date).days) > 14]

    # Two passes so each event's nuisance terms use the others' fitted parameters.
    to_screen = [e for e in events if e.name in resolved]
    for _ in range(2):
        for ev in sorted(to_screen, key=lambda e: resolved[e.name].date):
            date = resolved[ev.name].date
            best, info, _ = _primary_fit(frame, ev, date, nuisance_for(ev.name, date, ev), rng, shapes=[ev.shape])
            if ev.shape in best:
                resolved[ev.name] = Nuisance(date, ev.shape, best[ev.shape].param)

    for ev in sorted(to_screen, key=lambda e: resolved[e.name].date):
        date = resolved[ev.name].date
        nz = nuisance_for(ev.name, date, ev)
        log.info("Screening %s (%s, %s)", ev.name, date.date(), ev.shape)
        best, info, w = _primary_fit(frame, ev, date, nz, rng)
        r = results.get(ev.name) or EventResult(ev, "screened", date=date)
        r.date, r.fit_frame = date, w
        r.shapes = pd.DataFrame([f.as_row() for f in best.values()]).sort_values("aic").reset_index(drop=True)
        r.shapes["declared"] = r.shapes["shape"] == ev.shape
        r.chosen_shape = r.shapes.iloc[0]["shape"] if len(r.shapes) else None
        r.primary = best.get(ev.shape)
        post_end = date + pd.DateOffset(months=int(ev.post_months))
        r.forecasts = [f for f in (forecast_excess(frame, date, py, post_end, nz, rng) for py in (3, 5)) if f]
        for sd in ev.sensitivity_dates:
            sdate = pd.Timestamp(sd)
            b2, _, _ = _primary_fit(frame, ev, sdate, nuisance_for(ev.name, sdate, ev), rng, shapes=[ev.shape])
            if ev.shape in b2:
                r.sensitivity.append({"date": sdate.date(), **b2[ev.shape].as_row()})
        if r.primary is not None:
            _calibrate(r, frame, ev, events, resolved, nuisance_for, info, cfg, rng)
            if cfg.secondary:
                pl = [pd.Timestamp(d) for d in r.placebo["date"]] if len(r.placebo) else []
                r.secondary = _secondary(frame, ev, date, nz, rng, variant_daily, pl, nuisance_for)
            if cfg.robustness:
                r.robustness = _robustness(daily, ev, date, nz, r.primary.param, rng, variant_daily, outlier_days,
                                           shape=r.primary.shape,
                                           base_quad=quadratic_for({s_: None for s_ in ev.shapes()}))
                # The headline specification is the primary fit itself, whose shape parameter was
                # chosen from a grid; its row carries the primary's numbers so the two always agree.
                rb = r.robustness
                if len(rb) and "is_baseline" in rb and rb["is_baseline"].any():
                    j = rb.index[rb["is_baseline"]][0]
                    p_ = r.primary
                    rb.loc[j, ["excess_pct", "excess_lo_pct", "excess_hi_pct", "z"]] = \
                        [100 * p_.rel, 100 * p_.lo, 100 * p_.hi, p_.z]
        if r.status == "screened":
            ok = np.isfinite(r.p_placebo)
            r.verdict = VERDICTS["unusual"] if ok and r.p_placebo < 0.05 else VERDICTS["ordinary"]
        else:
            r.verdict = r.status
        results[ev.name] = r

    events_found = [(e.short, resolved[e.name].date) for e in events if e.name in resolved]
    breaks = break_search(daily, max_breaks=cfg.max_breaks, events=events_found, years=cfg.break_years)
    return [results[e.name] for e in events], breaks


def _calibrate(r, frame, ev, events, resolved, nuisance_for, info, cfg, rng):
    """Placebo p-value, false-alarm rate and smallest detectable effect."""
    rows = []
    for d in placebo_dates(frame, ev, events, cfg.placebo_n, rng):
        nz = nuisance_for(ev.name, d, ev)
        if ev.search:
            width = pd.Timestamp(ev.search[1]) - pd.Timestamp(ev.search[0])
            pseudo = EventSpec(ev.name, search=(str((d - width / 2).date()), str((d + width / 2).date())),
                               shape=ev.shape, pre_years=ev.pre_years, post_months=ev.post_months,
                               ramp_months=ev.ramp_months, half_life_months=ev.half_life_months)
            s = search_date(frame[pd.to_datetime(frame["mid"]) < d + width / 2 + pd.DateOffset(months=int(ev.post_months))],
                            pseudo, "papers", nz, rng, step_months=2)
            if s:
                rows.append({"date": d.date(), "z": s["fit"].z, "excess_pct": 100 * s["fit"].rel})
            continue
        best, _, _ = _primary_fit(frame, ev, d, nz, rng, shapes=[ev.shape])
        if ev.shape in best:
            post_end = d + pd.DateOffset(months=int(ev.post_months))
            fc = forecast_excess(frame, d, min(5.0, ev.pre_years), post_end, nz, rng)
            rows.append({"date": d.date(), "z": best[ev.shape].z, "excess_pct": 100 * best[ev.shape].rel,
                         "forecast_z": fc["z"] if fc else np.nan})
    r.placebo = pd.DataFrame(rows)
    r.p_placebo = _empirical_p(r.primary.z, r.placebo["z"]) if len(r.placebo) else float("nan")
    if len(r.placebo) < 20:
        r.reason = (r.reason + "; " if r.reason else "") + f"only {len(r.placebo)} placebo dates: p-value is coarse"

    if cfg.sims <= 0:
        return
    w = r.fit_frame
    mu, alpha, rho = info["mu_null"], info["alpha"], info["rho"]
    sims = simulate_null(mu, alpha, rho, rng, cfg.sims)
    date = r.date
    nz = nuisance_for(ev.name, date, ev)
    post_end = date + pd.DateOffset(months=int(ev.post_months))
    null_z = []
    grid = {ev.shape: [r.primary.param]}
    for ysim in sims:
        ws = w.copy()
        ws["papers"] = ysim
        b, _ = fit_shapes(ws, outcome_for(ws, "papers"), date, grid, nz, post_end, rng, quadratic=quadratic_for(grid))
        null_z.append(abs(b[ev.shape].z) if ev.shape in b else np.nan)
    null_z = np.asarray(null_z, dtype=float)
    r.false_alarm_rate = float(np.nanmean(null_z > 1.96))
    # Detection threshold calibrated on the simulated nulls (the model's own z can
    # be anti-conservative, notably for slopes near the end of the range).
    crit = float(max(1.96, np.nanquantile(null_z, 0.95)))
    # Smallest detectable effect: inject the declared shape at increasing sizes.
    E = shape_columns(w["mid"], date, ev.shape, r.primary.param)
    e1 = E[:, 0] if ev.shape != "break" else E[:, 0]
    sizes = [0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.25, 0.40]
    power = []
    n_each = max(10, cfg.sims // 4)
    for s in sizes:
        mult = np.exp(np.log1p(s) * e1)
        det = []
        for ysim in simulate_null(mu * mult, alpha, rho, rng, n_each):
            ws = w.copy()
            ws["papers"] = ysim
            b, _ = fit_shapes(ws, outcome_for(ws, "papers"), date, grid, nz, post_end, rng, quadratic=quadratic_for(grid))
            det.append(ev.shape in b and b[ev.shape].z > crit)
        power.append(float(np.mean(det)))
        if power[-1] >= 0.9:
            break
    pw = pd.Series(power, index=sizes[:len(power)])
    mde = float("nan")
    above = pw[pw >= 0.8]
    if len(above):
        s1 = above.index[0]
        i = list(pw.index).index(s1)
        if i == 0:
            mde = s1
        else:
            s0, p0, p1 = pw.index[i - 1], pw.iloc[i - 1], pw.iloc[i]
            mde = s0 + (0.8 - p0) * (s1 - s0) / max(p1 - p0, 1e-9)
    unit = {"slope": "growth change, % per year", "pulse": "initial bump, %", "break": "level change, %"}.get(
        ev.shape, "level change, %")
    # Calibrated interval: widen by the simulated-null critical value.
    p = r.primary
    k = crit / 1.96
    r.calibrated = (p.rel - k * (p.rel - p.lo), p.rel + k * (p.hi - p.rel))
    r.mde = {"size_pct": 100 * mde if np.isfinite(mde) else None, "unit": unit, "critical_z": crit,
             "power_curve": {f"{100 * k:g}%": v for k, v in pw.items()},
             "note": "" if np.isfinite(mde) else f"not reached up to {100 * pw.index[-1]:g}%"}


def _secondary(frame, ev, date, nz, rng, variant_daily, placebo_dates_=(), nuisance_for=None,
               max_placebo: int = 100):
    """Secondary outcomes with the declared shape; p-values from placebo dates
    (same procedure, same outcome), then Holm-corrected across outcomes."""
    from statsmodels.stats.multitest import multipletests
    alld = None
    if "crosslist_share" in ev.outcomes and variant_daily is not None:
        try:
            alld = make_frame(variant_daily("all", None), "weekly")[["mid", "papers"]].rename(
                columns={"papers": "all_papers"})
        except Exception as exc:  # pragma: no cover - optional outcome
            log.info("cross-list outcome unavailable: %s", exc)

    def stat(d, name, nzs):
        post_end = d + pd.DateOffset(months=int(ev.post_months))
        w = window(frame, d, ev.pre_years, _fit_end(ev, d))
        if name == "crosslist_share":
            if alld is None:
                return None
            w = pd.merge(w, alld, on="mid", how="left").dropna(subset=["all_papers"]).reset_index(drop=True)
            w["crosslist"] = w["all_papers"] - w["papers"]
        out = outcome_for(w, name)
        if out is None or len(w) < 20:
            return None
        best, _ = fit_shapes(w, out, d, {ev.shape: shape_grid(ev, ev.shape)}, nzs, post_end, rng,
                             quadratic=quadratic_for([ev.shape]))
        return best.get(ev.shape)

    pl = list(placebo_dates_)
    if len(pl) > max_placebo:
        pl = [pl[i] for i in np.linspace(0, len(pl) - 1, max_placebo).round().astype(int)]
    rows = []
    for name in ev.outcomes:
        if name == "papers":
            continue
        f = stat(date, name, nz)
        if f is None:
            log.info("%s: %s left out (no data, or fewer than %d cases)", ev.name, name, MIN_CASES)
            continue
        pz = []
        for d in pl:
            fp = stat(d, name, nuisance_for(ev.name, d, ev) if nuisance_for else [])
            if fp is not None:
                pz.append(fp.z)
        rows.append({"outcome": name, **f.as_row(), "p_placebo": _empirical_p(f.z, pz), "n_placebo": len(pz)})
    df = pd.DataFrame(rows)
    if len(df):
        p = df["p_placebo"].fillna(df["p_hac"]).to_numpy()
        df["p_holm"] = multipletests(p, method="holm")[1]
    return df


def _robustness(daily, ev, date, nz, param, rng, variant_daily, outlier_days, shape=None, base_quad=True):
    """The primary fit (same shape, parameter and trend) varied one analytic
    choice at a time and in combination. The row with every choice at its
    primary value is flagged ``is_baseline``: it reproduces the headline
    estimate, with a nominal (uncalibrated) interval."""
    shape = shape or ev.shape
    rows = []
    shifts = (-3, 0, 3)
    variants = [("primary", "et")]
    if variant_daily is not None:
        variants += [("all", "et"), ("primary", "utc")]
    for listing, day in variants:
        base = daily if (listing, day) == ("primary", "et") else variant_daily(listing, day)
        for how in ("daily", "weekly", "monthly"):
            fr_full = make_frame(base, how)
            for drop in (False, True):
                fr = fr_full
                if drop:
                    if not outlier_days:
                        continue
                    if how == "daily":
                        fr = fr_full[~pd.to_datetime(fr_full["mid"]).isin(outlier_days)].reset_index(drop=True)
                    else:
                        span = pd.Timedelta(days=3 if how == "weekly" else 15)
                        od = pd.DatetimeIndex(sorted(outlier_days))
                        mids = pd.to_datetime(fr_full["mid"])
                        bad = np.array([((od >= m - span) & (od <= m + span)).any() for m in mids])
                        fr = fr_full[~bad].reset_index(drop=True)
                pres = sorted({3.0, 5.0, float(ev.pre_years)})
                for pre, quad in [(p_, base_quad) for p_ in pres] + [(float(ev.pre_years), not base_quad)]:
                    for sh in shifts:
                        d = date + pd.DateOffset(months=sh)
                        post_end = d + pd.DateOffset(months=int(ev.post_months))
                        w = window(fr, d, pre, _fit_end(ev, d))
                        if len(w) < 20 or (pd.to_datetime(w["mid"]) >= d).sum() < 2:
                            continue
                        best, _ = fit_shapes(w, outcome_for(w, "papers"), d, {shape: [param]}, nz, post_end, rng,
                                             quadratic=quad)
                        if shape in best:
                            f = best[shape]
                            rows.append({"listing": listing, "day": day, "aggregation": how,
                                         "outliers": "dropped" if drop else "kept", "pre_years": pre,
                                         "trend": "quadratic" if quad else "linear",
                                         "shift_months": sh, "excess_pct": 100 * f.rel,
                                         "excess_lo_pct": 100 * f.lo, "excess_hi_pct": 100 * f.hi, "z": f.z,
                                         "is_baseline": bool((listing, day, how, drop, sh) == ("primary", "et", "weekly", False, 0)
                                                             and pre == float(ev.pre_years) and quad == base_quad)})
    return pd.DataFrame(rows)


def summary_table(results: list[EventResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        p = r.primary
        fc5 = next((f for f in r.forecasts if f["pre_years"] == 5), None)
        rows.append({
            "event": r.spec.name, "label": r.spec.short, "declared_shape": r.spec.shape,
            "date": r.date.date() if r.date is not None else r.spec.date,
            "date_interval": f"{r.date_interval[0].date()} to {r.date_interval[1].date()}" if r.date_interval else "",
            "best_shape_by_aic": r.chosen_shape,
            "param_months": p.param if p else None,
            "excess_pct": 100 * p.rel if p else None, "excess_lo_pct": 100 * p.lo if p else None,
            "excess_hi_pct": 100 * p.hi if p else None, "z": p.z if p else None,
            "calibrated_lo_pct": 100 * r.calibrated[0] if r.calibrated else None,
            "calibrated_hi_pct": 100 * r.calibrated[1] if r.calibrated else None,
            "p_placebo": r.p_placebo, "n_placebo": len(r.placebo),
            "forecast_excess_pct": fc5["excess_pct"] if fc5 else None,
            "forecast_lo_pct": fc5["excess_lo_pct"] if fc5 else None,
            "forecast_hi_pct": fc5["excess_hi_pct"] if fc5 else None,
            "false_alarm_rate": r.false_alarm_rate,
            "smallest_detectable_pct": r.mde.get("size_pct") if r.mde else None,
            "smallest_detectable_unit": r.mde.get("unit") if r.mde else None,
            "verdict": r.verdict, "reason": r.reason,
            **({k: v for k, v in p.coefs.items()} if p else {}),
        })
    return pd.DataFrame(rows)
