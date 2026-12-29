"""Penalised negative-binomial (NB2) regression with a log link and an
overdispersion that may vary over time.

    y_t ~ NB(mu_t, alpha_t),  Var = mu + alpha * mu^2,  log mu = X beta

beta minimises  -loglik + 0.5 * beta' S beta  (S = sum of scaled penalties),
by iteratively reweighted least squares with step-halving. alpha_t is
estimated per era (blocks of about two years) by maximum likelihood given mu,
interpolated smoothly in log scale, and the two steps alternate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import nbinom, norm


def nb_loglik(y: np.ndarray, mu: np.ndarray, alpha: np.ndarray | float, w: np.ndarray | None = None) -> float:
    a = np.maximum(np.broadcast_to(alpha, y.shape), 1e-10)
    r = 1.0 / a
    mu = np.maximum(mu, 1e-12)
    ll = (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
          + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))
    return float(np.sum(ll if w is None else w * ll))


def nb_logpmf(y, mu, alpha):
    a = np.maximum(np.broadcast_to(alpha, np.shape(y)), 1e-10)
    r = 1.0 / a
    mu = np.maximum(mu, 1e-12)
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def quantile_residuals(y, mu, alpha, rng: np.random.Generator) -> np.ndarray:
    """Randomised quantile residuals (Dunn & Smyth); standard normal if the
    model is right."""
    a = np.maximum(np.broadcast_to(alpha, np.shape(y)), 1e-10)
    n = 1.0 / a
    p = n / (n + mu)
    lo = np.where(y > 0, nbinom.cdf(y - 1, n, p), 0.0)
    hi = nbinom.cdf(y, n, p)
    u = lo + rng.uniform(size=len(y)) * (hi - lo)
    return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))


@dataclass
class Penalty:
    """A penalty block on columns [start, stop) with its own smoothing
    parameter."""
    name: str
    start: int
    stop: int
    matrix: np.ndarray
    lam: float = 1.0


@dataclass
class NBFit:
    beta: np.ndarray
    mu: np.ndarray
    alpha: np.ndarray
    loglik: float
    edf: float
    aic: float
    cov: np.ndarray          # Bayesian posterior covariance of beta (approximate)
    iterations: int
    converged: bool
    era_alpha: list = field(default_factory=list)


def penalty_matrix(p: int, penalties: list[Penalty]) -> np.ndarray:
    S = np.zeros((p, p))
    for pen in penalties:
        S[pen.start:pen.stop, pen.start:pen.stop] += pen.lam * pen.matrix
    return S


def _irls(y, X, S, alpha, w, beta0=None, max_iter=60, tol=1e-8):
    n, p = X.shape
    if beta0 is None:
        eta = np.log(np.maximum(y, 0) + 0.5)
        beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], eta * np.sqrt(w), rcond=None)[0]
    else:
        beta = beta0.copy()
    eta = X @ beta
    mu = np.exp(np.clip(eta, -30, 30))
    obj = -nb_loglik(y, mu, alpha, w) + 0.5 * beta @ S @ beta
    converged = False
    for it in range(1, max_iter + 1):
        W = w * mu / (1.0 + alpha * mu)
        z = eta + (y - mu) / mu
        XtW = X.T * W
        A = XtW @ X + S
        try:
            new = np.linalg.solve(A, XtW @ z)
        except np.linalg.LinAlgError:
            new = np.linalg.lstsq(A, XtW @ z, rcond=None)[0]
        step = new - beta
        for _ in range(30):               # step-halving
            cand = beta + step
            eta_c = X @ cand
            mu_c = np.exp(np.clip(eta_c, -30, 30))
            obj_c = -nb_loglik(y, mu_c, alpha, w) + 0.5 * cand @ S @ cand
            if obj_c <= obj + 1e-10 * abs(obj):
                break
            step *= 0.5
        beta, eta, mu = cand, eta_c, mu_c
        done = abs(obj - obj_c) < tol * (abs(obj) + 1)
        obj = obj_c
        if done:
            converged = True
            break
    W = w * mu / (1.0 + alpha * mu)
    XtWX = (X.T * W) @ X
    try:
        cov = np.linalg.inv(XtWX + S)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(XtWX + S)
    edf = float(np.sum(cov * XtWX))      # trace((XtWX+S)^-1 XtWX)
    return beta, mu, cov, edf, it, converged


def estimate_alpha_eras(y, mu, t, era_years: float, w=None, floor=1e-4, cap=5.0):
    """ML overdispersion per era of about ``era_years``; returns (alpha per
    day, list of (era centre, alpha))."""
    w = np.ones_like(y) if w is None else w
    span = t.max() - t.min()
    n_eras = max(1, int(round(span / era_years)))
    edges = np.linspace(t.min(), t.max() + 1e-9, n_eras + 1)
    centres, values = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (t >= lo) & (t < hi) & (w > 0)
        if m.sum() < 20:
            continue
        res = minimize_scalar(lambda la: -nb_loglik(y[m], mu[m], np.exp(la), w[m]),
                              bounds=(np.log(floor), np.log(cap)), method="bounded",
                              options={"xatol": 1e-3})
        centres.append((lo + hi) / 2)
        values.append(float(np.exp(res.x)))
    if not values:
        return np.full_like(y, 0.05, dtype=float), []
    la = np.interp(t, centres, np.log(values))
    return np.exp(la), list(zip(centres, values))


def fit_nb(y, X, penalties: list[Penalty], t, *, w=None, era_years: float = 2.0,
           alpha=None, beta0=None, outer: int = 3, fixed_alpha: bool = False) -> NBFit:
    """Fit with alternating beta / alpha updates. With ``fixed_alpha`` (used
    in cross-validation and the bootstrap) alpha is taken as given."""
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    S = penalty_matrix(X.shape[1], penalties)
    alpha_t = np.full_like(y, 0.05) if alpha is None else np.broadcast_to(alpha, y.shape).astype(float)
    eras = []
    beta = beta0
    rounds = 1 if fixed_alpha else outer
    for _ in range(rounds):
        beta, mu, cov, edf, it, conv = _irls(y, X, S, alpha_t, w, beta0=beta)
        if not fixed_alpha:
            alpha_t, eras = estimate_alpha_eras(y, mu, t, era_years, w)
    if not fixed_alpha:
        beta, mu, cov, edf, it, conv = _irls(y, X, S, alpha_t, w, beta0=beta)
    ll = nb_loglik(y, mu, alpha_t, w)
    aic = -2 * ll + 2 * (edf + len(eras))
    return NBFit(beta, mu, alpha_t, ll, edf, aic, cov, it, conv, eras)
