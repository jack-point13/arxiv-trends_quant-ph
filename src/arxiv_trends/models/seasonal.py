"""Stage 2 descriptive model: trend x weekly pattern x annual cycle x
holidays x deadlines, with negative-binomial noise.

    log mu_t = trend(t) + weekday(d_t, t) + annual(doy_t, t) + holiday_t + deadline_t

* trend: penalised cubic B-spline (P-spline), smoothness chosen by AIC;
* weekday: sum-to-zero weekday effects, optionally drifting smoothly in time;
* annual: Fourier terms, optionally with slowly drifting strength; the number
  of harmonics and the weekday variant are chosen by cross-validation on
  blocks held out *inside* the history (never by forecasting);
* holidays: one coefficient per day of the Christmas window and of Easter;
* deadlines: shared bands around conference deadlines;
* noise: NB2 with overdispersion estimated per ~2-year era.

Seasonal factors are scaled so that they average 1 over every year of the
actual calendar; adjusted counts are therefore in real papers per day and
adjusted yearly totals match raw ones.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import calendar as cal
from .basis import (YEAR_DAYS, bspline_basis, difference_penalty, fourier, row_kron,
                    weekday_contrasts, years_since)
from .nbfit import NBFit, Penalty, fit_nb, nb_logpmf, quantile_residuals

log = logging.getLogger(__name__)

LAMBDA_GRID = 10.0 ** np.arange(-1, 8)
MIN_DAYS = 56


@dataclass
class Spec:
    harmonics: int = 4
    weekday_varying: bool = True
    annual_varying: bool = True
    holidays: bool = True
    deadlines: bool = True


@dataclass
class Design:
    X: np.ndarray
    penalties: list[Penalty]
    blocks: dict[str, tuple[int, int]]
    names: list[str]
    weekday_days: list[int]
    t: np.ndarray
    vc_basis: np.ndarray | None
    deadline_list: list = field(default_factory=list)


@dataclass
class Capabilities:
    """What the range allows, with reasons for anything switched off."""
    years: float
    annual: bool
    varying: bool
    holidays: bool
    deadlines: bool
    cv: bool
    notes: list[str]


def is_business(index: pd.DatetimeIndex) -> bool:
    """True for weekday-only series (the arxiv-cycle day definition)."""
    return len(index) >= 7 and not (index.dayofweek >= 5).any()


def capabilities(index: pd.DatetimeIndex) -> Capabilities:
    years = len(index) / (260.9 if is_business(index) else YEAR_DAYS)
    notes = []
    annual = years >= 3
    if not annual:
        notes.append(f"annual cycle off: {years:.1f} years in range, needs 3")
    varying = years >= 6
    if not varying:
        notes.append(f"time-varying weekly/annual patterns off: {years:.1f} years, needs 6")
    hol = cal.holiday_occurrences(index) >= 2
    if not hol:
        notes.append("holiday terms off: fewer than two Christmas periods in range")
    dl = len(cal.deadline_dates(index)) >= 2
    if not dl:
        notes.append("deadline terms off: fewer than two listed deadlines in range")
    cv = years >= 3
    return Capabilities(years, annual, varying, hol, dl, cv, notes)


def n_trend_basis(years: float) -> int:
    return int(np.clip(round(years * 2) + 4, 6, 80))   # about one knot per 6 months


def n_vc_basis(years: float) -> int:
    return int(np.clip(round(years / 4), 3, 8))


def build_design(index: pd.DatetimeIndex, spec: Spec, lambdas: dict | None = None) -> Design:
    lambdas = lambdas or {}
    business = is_business(index)
    t = years_since(index)
    years = max(t[-1], 1e-6)
    cols, blocks, pens, names = [], {}, [], []

    def add(name, M, pen=None, lam=1.0, labels=None):
        start = sum(c.shape[1] for c in cols)
        cols.append(M)
        stop = start + M.shape[1]
        blocks[name] = (start, stop)
        names.extend(labels or [f"{name}{i}" for i in range(M.shape[1])])
        if pen is not None:
            pens.append(Penalty(name, start, stop, pen, lambdas.get(name, lam)))

    nt = n_trend_basis(years)
    add("trend", bspline_basis(t, nt, 0.0, years), difference_penalty(nt, 2), 1e3)

    C, days = weekday_contrasts(index, business)
    vc = bspline_basis(t, n_vc_basis(years), 0.0, years) if (spec.weekday_varying or spec.annual_varying) else None
    if spec.weekday_varying:
        add("weekday", row_kron(C, vc), np.kron(np.eye(C.shape[1]), difference_penalty(vc.shape[1], 2)), 1e3)
    else:
        add("weekday", C, None)

    if spec.harmonics > 0:
        F = fourier(index, spec.harmonics)
        if spec.annual_varying:
            add("annual", row_kron(F, vc), np.kron(np.eye(F.shape[1]), difference_penalty(vc.shape[1], 2)), 1e3)
        else:
            add("annual", F, None)

    if spec.holidays:
        H1, n1 = cal.christmas_columns(index)
        H2, n2 = cal.easter_columns(index)
        H = np.column_stack([H1, H2])
        keep = H.sum(axis=0) > 0
        add("holiday", H[:, keep], np.eye(int(keep.sum())), 0.1, [n for n, k in zip(n1 + n2, keep) if k])

    dl = []
    if spec.deadlines:
        dl = cal.deadline_dates(index)
        D, nd = cal.deadline_columns(index, dl)
        keep = D.sum(axis=0) > 0
        add("deadline", D[:, keep], np.eye(int(keep.sum())), 0.1, [n for n, k in zip(nd, keep) if k])

    return Design(np.column_stack(cols), pens, blocks, names, days, t, vc, dl)


# --------------------------------------------------------------------------- #
# Smoothing-parameter selection and cross-validation
# --------------------------------------------------------------------------- #

def select_lambdas(y, design: Design, alpha, beta0=None, passes: int = 2) -> tuple[dict, NBFit]:
    """Coordinate search of each smoothing parameter over a log grid by AIC,
    with alpha held fixed."""
    tunable = [p for p in design.penalties if p.name in ("trend", "weekday", "annual")]
    best = fit_nb(y, design.X, design.penalties, design.t, alpha=alpha, beta0=beta0, fixed_alpha=True)
    for _ in range(passes):
        for pen in tunable:
            current = pen.lam
            scores = {}
            for lam in LAMBDA_GRID:
                pen.lam = lam
                f = fit_nb(y, design.X, design.penalties, design.t, alpha=alpha, beta0=best.beta, fixed_alpha=True)
                scores[lam] = f
            lam_best = min(scores, key=lambda k: scores[k].aic)
            pen.lam = lam_best
            if scores[lam_best].aic <= best.aic:
                best = scores[lam_best]
            else:
                pen.lam = current
    return {p.name: p.lam for p in design.penalties}, best


def holdout_folds(n: int, n_folds: int = 5, block: int = 28) -> list[np.ndarray]:
    """Blocked K-fold: consecutive 4-week blocks assigned to folds in turn, so
    every day is held out exactly once and held-out blocks sit *inside* the
    history (interpolation, not forecasting)."""
    block = int(min(block, max(7, n // (n_folds * 4))))
    fold_of = (np.arange(n) // block) % n_folds
    return [np.flatnonzero(fold_of == k) for k in range(n_folds)]


def cross_validate(y, index, specs: list[Spec], lambdas: dict, alpha) -> pd.DataFrame:
    folds = holdout_folds(len(y))
    rows = []
    for spec in specs:
        d = build_design(index, spec, lambdas)
        full = fit_nb(y, d.X, d.penalties, d.t, alpha=alpha, fixed_alpha=True)
        scores = []
        for test in folds:
            w = np.ones_like(y, dtype=float)
            w[test] = 0.0
            f = fit_nb(y, d.X, d.penalties, d.t, w=w, alpha=alpha, beta0=full.beta, fixed_alpha=True)
            scores.append(float(np.mean(nb_logpmf(y[test], f.mu[test], alpha[test]))))
        rows.append({**asdict(spec), "cv_loglik_per_day": float(np.mean(scores)),
                     "fold_scores": scores, "aic_full": full.aic})
        log.info("CV harmonics=%d weekday_varying=%s: %.4f", spec.harmonics, spec.weekday_varying,
                 rows[-1]["cv_loglik_per_day"])
    df = pd.DataFrame(rows)
    # Paired comparison with the best specification, fold by fold.
    best = np.array(df.loc[df["cv_loglik_per_day"].idxmax(), "fold_scores"])
    diffs = [np.array(f) - best for f in df["fold_scores"]]
    df["diff_to_best"] = [float(d.mean()) for d in diffs]
    df["diff_se"] = [float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0 for d in diffs]
    return df.drop(columns="fold_scores")


def pick_best(selection: pd.DataFrame) -> pd.Series:
    """Best cross-validated specification. Alternatives within one paired
    standard error are marked in the table (``within_1se``) but not preferred:
    dropping a modest real seasonal cycle would bias the adjusted series more
    than keeping a slightly richer model."""
    selection["within_1se"] = selection["diff_to_best"] >= -selection["diff_se"]
    return selection.loc[selection["cv_loglik_per_day"].idxmax()]


# --------------------------------------------------------------------------- #
# Components, normalisation, growth
# --------------------------------------------------------------------------- #

def _block_eta(d: Design, beta, name):
    if name not in d.blocks:
        return np.zeros(len(d.t))
    a, b = d.blocks[name]
    return d.X[:, a:b] @ beta[a:b]


def _weekday_effects_all(d: Design, beta, index) -> np.ndarray:
    """Effect of every weekday at every date: shape (n_days, n_weekdays)."""
    a, b = d.blocks["weekday"]
    k = len(d.weekday_days)
    out = np.zeros((len(index), k))
    for j, day in enumerate(d.weekday_days):
        c = np.zeros(k - 1)
        if j < k - 1:
            c[j] = 1.0
        else:
            c[:] = -1.0
        row = np.tile(c, (len(index), 1))
        Xw = row_kron(row, d.vc_basis) if (b - a) != k - 1 else row
        out[:, j] = Xw @ beta[a:b]
    return out


def _year_window(index) -> int:
    return 261 if is_business(index) else 365


def centred_year_mean(x: np.ndarray, index) -> np.ndarray:
    w = _year_window(index)
    s = pd.Series(x)
    return s.rolling(w, center=True, min_periods=max(7, w // 4)).mean().bfill().ffill().to_numpy()


def components(y, index, d: Design, fit: NBFit) -> pd.DataFrame:
    beta = fit.beta
    eta_trend = _block_eta(d, beta, "trend")
    eta_wd = _block_eta(d, beta, "weekday")
    eta_an = _block_eta(d, beta, "annual")
    eta_hol = _block_eta(d, beta, "holiday")
    eta_dl = _block_eta(d, beta, "deadline")
    seasonal_raw = np.exp(eta_wd + eta_an + eta_hol + eta_dl)
    c = centred_year_mean(seasonal_raw, index) if len(y) >= 28 else np.full(len(y), seasonal_raw.mean())
    wd_all = np.exp(_weekday_effects_all(d, beta, index))
    out = pd.DataFrame(index=index)
    out["papers"] = y
    out["expected"] = fit.mu
    out["trend"] = np.exp(eta_trend) * c                    # papers/day, seasonally neutral level
    out["seasonal_factor"] = seasonal_raw / c
    out["weekday_factor"] = np.exp(eta_wd) / wd_all.mean(axis=1)
    out["annual_factor"] = np.exp(eta_an) / centred_year_mean(np.exp(eta_an), index)
    out["holiday_factor"] = np.exp(eta_hol)
    out["deadline_factor"] = np.exp(eta_dl)
    out["adjusted"] = y / out["seasonal_factor"]
    out["alpha"] = fit.alpha
    g = np.gradient(eta_trend, d.t) if len(y) > 2 else np.zeros(len(y))
    out["growth_log_per_year"] = g
    out["growth_pct_per_year"] = 100 * (np.exp(g) - 1)
    return out


def weekday_profile(d: Design, fit: NBFit, index) -> pd.DataFrame:
    """Weekday factors (arithmetic mean 1 across weekdays) at the middle of
    every calendar year in range."""
    eff = np.exp(_weekday_effects_all(d, fit.beta, index))
    eff = eff / eff.mean(axis=1, keepdims=True)
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df = pd.DataFrame(eff, index=index, columns=[names[i] for i in d.weekday_days])
    mid = [index[np.argmin(np.abs(index - pd.Timestamp(yr, 7, 1)))] for yr in sorted(set(index.year))]
    return df.loc[mid].set_index(pd.Index([m.year for m in mid], name="year"))


def annual_profile(comp: pd.DataFrame) -> pd.DataFrame:
    """Annual factor by day of year, averaged within each decade-ish era."""
    df = comp[["annual_factor"]].copy()
    df["doy"] = np.minimum(df.index.dayofyear.to_numpy(), 365)
    span = df.index.year.max() - df.index.year.min() + 1
    width = 5 if span >= 10 else max(1, span)
    df["era"] = (df.index.year - df.index.year.min()) // width
    eras = {e: f"{df.index.year.min() + e * width}-{min(df.index.year.max(), df.index.year.min() + e * width + width - 1)}"
            for e in df["era"].unique()}
    prof = df.groupby(["era", "doy"])["annual_factor"].mean().unstack(0)
    prof.columns = [eras[e] for e in prof.columns]
    return prof


def effect_table(d: Design, beta, cov, name) -> pd.DataFrame:
    if name not in d.blocks:
        return pd.DataFrame(columns=["term", "factor", "lo", "hi"])
    a, b = d.blocks[name]
    se = np.sqrt(np.clip(np.diag(cov)[a:b], 0, None))
    return pd.DataFrame({"term": d.names[a:b], "factor": np.exp(beta[a:b]),
                         "lo": np.exp(beta[a:b] - 1.96 * se), "hi": np.exp(beta[a:b] + 1.96 * se)})


def yearly_checks(comp: pd.DataFrame, index) -> pd.DataFrame:
    """Per full calendar year: mean seasonal factor (should be 1), and the
    adjusted-minus-raw total in units of its model-implied noise SD
    (dividing by small factors amplifies noise, so a fixed % tolerance would
    be wrong at low counts)."""
    var_y = comp["expected"] + comp["alpha"] * comp["expected"] ** 2
    k = (1 / comp["seasonal_factor"] - 1) ** 2
    g = pd.DataFrame({"raw": comp["papers"], "adjusted": comp["adjusted"],
                      "seasonal_factor_mean": comp["seasonal_factor"], "var": var_y * k}).groupby(comp.index.year)
    out = g.agg(raw=("raw", "sum"), adjusted=("adjusted", "sum"),
                seasonal_factor_mean=("seasonal_factor_mean", "mean"), var=("var", "sum"))
    full = comp.groupby(comp.index.year).size() >= (_year_window(index) - 5)
    out = out[full.reindex(out.index, fill_value=False)]
    out["difference_pct"] = 100 * (out["adjusted"] / out["raw"].replace(0, np.nan) - 1)
    out["z"] = (out["adjusted"] - out["raw"]) / np.sqrt(out["var"]).replace(0, np.nan)
    return out.drop(columns="var")


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #

def block_bootstrap(y, index, d: Design, fit: NBFit, n_boot: int, seed: int, block: int = 28):
    """Moving-block bootstrap: whole 4-week blocks resampled with replacement
    (as case weights), model refitted with smoothing and dispersion fixed.
    Returns arrays of trend log-level, growth and calendar coefficients."""
    rng = np.random.default_rng(seed)
    n = len(y)
    block = min(block, max(2, n // 8))
    n_blocks = int(np.ceil(n / block))
    trends, growths, coefs = [], [], []
    a_t, b_t = d.blocks["trend"]
    cal_idx = [i for nm in ("holiday", "deadline") if nm in d.blocks for i in range(*d.blocks[nm])]
    for _ in range(n_boot):
        w = np.zeros(n)
        for s in rng.integers(0, n - block + 1, n_blocks):
            w[s:s + block] += 1.0
        f = fit_nb(y, d.X, d.penalties, d.t, w=w, alpha=fit.alpha, beta0=fit.beta, fixed_alpha=True)
        eta = d.X[:, a_t:b_t] @ f.beta[a_t:b_t]
        trends.append(eta)
        growths.append(np.gradient(eta, d.t))
        coefs.append(f.beta[cal_idx])
    return np.array(trends), np.array(growths), np.array(coefs), cal_idx


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

@dataclass
class SeasonalResult:
    components: pd.DataFrame
    selection: pd.DataFrame
    summary: dict
    weekday_profile: pd.DataFrame
    annual_profile: pd.DataFrame
    calendar_effects: pd.DataFrame
    design: Design
    fit: NBFit


def fit_seasonal(daily: pd.DataFrame, *, max_harmonics: int = 6, n_boot: int = 200, seed: int = 0,
                 column: str = "papers") -> SeasonalResult:
    index = daily.index
    if len(index) < MIN_DAYS:
        raise ValueError(f"seasonal model needs at least {MIN_DAYS} days; range has {len(index)}")
    y = daily[column].to_numpy(dtype=float)
    caps = capabilities(index)
    for note in caps.notes:
        log.info("Seasonal model: %s", note)

    base = Spec(harmonics=min(4, max_harmonics) if caps.annual else 0, weekday_varying=caps.varying,
                annual_varying=caps.varying, holidays=caps.holidays, deadlines=caps.deadlines)
    d0 = build_design(index, base)
    first = fit_nb(y, d0.X, d0.penalties, d0.t, era_years=2.0 if caps.years >= 4 else 1e9)
    alpha = first.alpha
    lambdas, _ = select_lambdas(y, d0, alpha, beta0=first.beta)
    log.info("Smoothing parameters: %s", {k: f"{v:.0e}" for k, v in lambdas.items()})

    if caps.cv:
        hs = range(0, max_harmonics + 1) if caps.annual else [0]
        wds = (False, True) if caps.varying else (False,)
        specs = [Spec(h, wv, caps.varying, caps.holidays, caps.deadlines) for h in hs for wv in wds]
        selection = cross_validate(y, index, specs, lambdas, alpha)
        pick = pick_best(selection)
        spec = Spec(int(pick["harmonics"]), bool(pick["weekday_varying"]), caps.varying,
                    caps.holidays, caps.deadlines)
    else:
        selection = pd.DataFrame([{**asdict(base), "cv_loglik_per_day": np.nan, "aic_full": first.aic,
                                   "diff_to_best": np.nan, "diff_se": np.nan}])
        spec = base

    d = build_design(index, spec, lambdas)
    lambdas, _ = select_lambdas(y, d, alpha, passes=1)
    final = fit_nb(y, d.X, d.penalties, d.t, era_years=2.0 if caps.years >= 4 else 1e9, alpha=alpha)
    comp = components(y, index, d, final)
    comp["quantile_residual"] = quantile_residuals(y, final.mu, final.alpha, np.random.default_rng(seed))
    comp["adjusted_mean_30d"] = comp["adjusted"].rolling(30, min_periods=30).mean()
    comp["papers_mean_30d"] = comp["papers"].rolling(30, min_periods=30).mean()

    cal_eff = pd.concat([effect_table(d, final.beta, final.cov, "holiday"),
                         effect_table(d, final.beta, final.cov, "deadline")], ignore_index=True)
    boot_note = "posterior (model-based) intervals"
    if n_boot > 0:
        tr, gr, cf, cal_idx = block_bootstrap(y, index, d, final, n_boot, seed)
        c = comp["trend"].to_numpy() / np.exp(_block_eta(d, final.beta, "trend"))
        comp["trend_lo"] = np.exp(np.percentile(tr, 2.5, axis=0)) * c
        comp["trend_hi"] = np.exp(np.percentile(tr, 97.5, axis=0)) * c
        comp["growth_pct_lo"] = 100 * (np.exp(np.percentile(gr, 2.5, axis=0)) - 1)
        comp["growth_pct_hi"] = 100 * (np.exp(np.percentile(gr, 97.5, axis=0)) - 1)
        if len(cal_idx):
            cal_eff["lo"] = np.exp(np.percentile(cf, 2.5, axis=0))
            cal_eff["hi"] = np.exp(np.percentile(cf, 97.5, axis=0))
        boot_note = f"moving-block bootstrap, {n_boot} resamples of 28-day blocks"

    yearly = yearly_checks(comp, index)
    sf_worst = float((yearly["seasonal_factor_mean"] - 1).abs().max() * 100) if len(yearly) else 0.0
    z_worst = float(yearly["z"].abs().max()) if len(yearly) else 0.0
    # Informational: local trend misfit is amplified by 1/factor on quiet
    # days, so the threshold is generous and corrected for the number of years.
    from scipy.stats import norm as _norm
    z_crit = max(4.0, float(_norm.ppf(1 - 0.005 / max(1, len(yearly)))))

    summary = {
        "yearly_checks": yearly.round(4).reset_index(names="year").to_dict(orient="records"),
        "spec": asdict(spec), "lambdas": lambdas, "capabilities": asdict(caps),
        "n_days": int(len(y)), "edf": final.edf, "aic": final.aic, "converged": final.converged,
        "dispersion_eras": [{"centre_year": round(float(c), 2), "alpha": a} for c, a in final.era_alpha],
        "seasonal_factor_mean_max_dev_pct": sf_worst, "seasonal_factor_mean_ok": sf_worst <= 1.0,
        "adjusted_vs_raw_max_abs_z": z_worst, "adjusted_vs_raw_z_threshold": z_crit,
        "adjusted_vs_raw_ok": z_worst <= z_crit,
        "interval_method": boot_note,
        "deadlines_used": [n for n, _ in d.deadline_list],
        "quantile_residual_sd": float(np.std(comp["quantile_residual"])),
    }
    if not summary["seasonal_factor_mean_ok"]:
        log.warning("Seasonal factors deviate from a yearly mean of 1 by up to %.2f%%", sf_worst)
    if not summary["adjusted_vs_raw_ok"]:
        log.warning("Adjusted and raw yearly totals differ by up to %.1f noise SDs", z_worst)
    return SeasonalResult(comp, selection, summary, weekday_profile(d, final, index),
                          annual_profile(comp) if spec.harmonics else pd.DataFrame(), cal_eff, d, final)
