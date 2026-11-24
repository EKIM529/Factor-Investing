from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _forward(r, pi, A, mu, sd):
    T = r.size
    alpha = np.zeros((T, 2))
    scale = np.zeros(T)
    for t in range(T):
        emit = norm.pdf(r[t], mu, sd)
        prior = pi if t == 0 else alpha[t - 1] @ A
        a = prior * emit
        scale[t] = a.sum()
        alpha[t] = a / scale[t]
    return alpha, scale


def fit_hmm(r: np.ndarray, n_iter: int = 200, tol: float = 1e-8):
    r = np.asarray(r, dtype=float)
    q = np.quantile(r, [0.25, 0.75])
    pi, A = np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.05, 0.95]])
    mu, sd = np.array([q[1], q[0]]), np.array([r.std() * 0.7, r.std() * 1.5])
    prev = -np.inf
    for _ in range(n_iter):
        alpha, scale = _forward(r, pi, A, mu, sd)
        T = r.size
        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (norm.pdf(r[t + 1], mu, sd) * beta[t + 1])) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((2, 2))
        for t in range(T - 1):
            x = alpha[t][:, None] * A * (norm.pdf(r[t + 1], mu, sd) * beta[t + 1])[None, :] / scale[t + 1]
            xi += x / x.sum()
        pi = gamma[0]
        A = xi / xi.sum(axis=1, keepdims=True)
        mu = (gamma * r[:, None]).sum(0) / gamma.sum(0)
        sd = np.sqrt((gamma * (r[:, None] - mu) ** 2).sum(0) / gamma.sum(0)).clip(1e-4)
        ll = np.log(scale).sum()
        if ll - prev < tol:
            break
        prev = ll
    if sd[0] > sd[1]:
        pi, A, mu, sd = pi[::-1], A[::-1, ::-1], mu[::-1], sd[::-1]
    return pi, A, mu, sd


def filtered_stress_prob(r: np.ndarray, params) -> np.ndarray:
    alpha, _ = _forward(np.asarray(r, dtype=float), *params)
    return alpha[:, 1]


def stress_feature(row_month: np.ndarray, market_month: np.ndarray, market_ret: np.ndarray, fit_through: int) -> np.ndarray:
    mm, p, _ = fit_stress(market_month, market_ret, fit_through)
    lookup = dict(zip(mm.tolist(), p.tolist()))
    return np.array([lookup.get(int(m), np.nan) for m in row_month])


def fit_stress(market_month: np.ndarray, market_ret: np.ndarray, fit_through: int):
    order = np.argsort(market_month, kind="stable")
    mm, r = np.asarray(market_month)[order], np.asarray(market_ret, dtype=float)[order]
    params = fit_hmm(r[mm <= fit_through])
    return mm, filtered_stress_prob(r, params), params


NEVER_LEFT = 0.999
SHORT_STAY = 2.0
FEW_MONTHS = 0.05
SAME_SPREAD = 1.15
MEAN_OVER_SPREAD = 1.0
MOSTLY_STRESS = 0.8
FLAT = 0.05


def _f(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def hmm_diagnostics(params, p_window: np.ndarray) -> dict:
    _, A, mu, sd = (np.asarray(x, dtype=float) for x in params)
    p = np.asarray(p_window, dtype=float)
    stay = np.diag(A)
    occupancy = np.array([1.0 - p.mean(), p.mean()]) if p.size else np.full(2, np.nan)
    flags = []
    if stay[0] > NEVER_LEFT:
        flags.append("calm state never left")
    if stay[1] > NEVER_LEFT:
        flags.append("stress state never left")
    if np.any(stay < 1.0 - 1.0 / SHORT_STAY):
        flags.append(f"a state lasts under {SHORT_STAY:g} months")
    if np.any(occupancy < FEW_MONTHS):
        flags.append(f"a state holds under {FEW_MONTHS:.0%} of the months")
    if mu[1] >= mu[0]:
        flags.append("stress state has the higher average return")
    if sd[1] < SAME_SPREAD * sd[0]:
        flags.append("the two states differ little in spread")
    if np.any(np.abs(mu) > MEAN_OVER_SPREAD * sd):
        flags.append("a state's average move is bigger than its spread")
    if p.size and np.mean(p >= 0.5) >= MOSTLY_STRESS:
        flags.append(f"stress in at least {MOSTLY_STRESS:.0%} of the months")
    if p.size and p.std() < FLAT:
        flags.append("stress probability nearly constant")
    if not (np.isfinite(A).all() and np.isfinite(mu).all() and np.isfinite(sd).all() and np.isfinite(p).all()):
        flags.append("not a finite fit")
    return {"months": int(p.size), "switch_calm_to_stress": _f(A[0, 1]), "switch_stress_to_calm": _f(A[1, 0]),
            "stay_calm": _f(stay[0]), "stay_stress": _f(stay[1]), "mean_calm": _f(mu[0]), "mean_stress": _f(mu[1]),
            "sd_calm": _f(sd[0]), "sd_stress": _f(sd[1]),
            "share_stress": _f(np.mean(p >= 0.5)) if p.size else None, "p_sd": _f(p.std()) if p.size else None,
            "flags": flags, "stuck": bool(flags)}
