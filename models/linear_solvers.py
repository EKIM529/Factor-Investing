from __future__ import annotations

import numpy as np
from scipy.linalg import solve


def _standardize(X, y, w):
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    sw = w.sum()
    mu = (w @ X) / sw
    Xc = X - mu
    sd = np.sqrt((w @ (Xc * Xc)) / sw)
    flat = sd <= 1e-6 * np.maximum(np.abs(mu), 1.0)
    Xc[:, flat] = 0.0
    sd[flat] = 1.0
    Xs = Xc / sd
    ybar = (w @ y) / sw
    return Xs, y - ybar, w / sw, mu, sd, ybar


def _gram(X, y, w):
    Xs, yc, wn, mu, sd, ybar = _standardize(np.asarray(X, np.float64), np.asarray(y, np.float64), w)
    return Xs.T @ (Xs * wn[:, None]), Xs.T @ (wn * yc), mu, sd, ybar


def ridge_fit(X, y, alpha: float, w=None):
    G, c, mu, sd, ybar = _gram(X, y, w)
    b_std = solve(G + alpha * np.eye(G.shape[0]), c, assume_a="pos")
    coef = b_std / sd
    return coef, ybar - mu @ coef, b_std


def ridge_path(X, y, alphas, w=None):
    G, c, mu, sd, ybar = _gram(X, y, w)
    lam, V = np.linalg.eigh(G)
    b_std = (V @ ((V.T @ c)[:, None] / (lam[:, None] + np.asarray(alphas, np.float64)[None, :]))).T
    coefs = b_std / sd
    return coefs, ybar - coefs @ mu, b_std


def lasso_alpha_max(X, y, w=None) -> float:
    _, c, _, _, _ = _gram(X, y, w)
    return float(np.abs(c).max() * (1 + 1e-10))


def lasso_path(X, y, alphas=None, n_alphas: int = 30, eps: float = 1e-3, w=None, tol: float = 1e-7,
               max_sweeps: int = 10_000, fracs=None, info: dict | None = None):
    G, c, mu, sd, ybar = _gram(X, y, w)
    d = G.shape[0]
    if alphas is None:
        fr = np.logspace(0, np.log10(eps), n_alphas) if fracs is None else np.asarray(fracs, dtype=np.float64)
        alphas = np.abs(c).max() * (1 + 1e-10) * fr
    alphas = np.asarray(alphas, dtype=np.float64)
    diag = np.diag(G).copy()
    b = np.zeros(d)
    q = np.zeros(d)
    path = np.zeros((len(alphas), d))
    sweeps, done = [], []
    for k, a in enumerate(alphas):
        ok, n = False, 0
        for n in range(1, max_sweeps + 1):
            delta = 0.0
            for j in range(d):
                if diag[j] <= 0.0:
                    continue
                old = b[j]
                rho = c[j] - q[j] + diag[j] * old
                new = np.sign(rho) * max(abs(rho) - a, 0.0) / diag[j]
                if new != old:
                    q += G[:, j] * (new - old)
                    b[j] = new
                    delta = max(delta, abs(new - old))
            if delta < tol:
                ok = True
                break
        sweeps.append(n)
        done.append(ok)
        path[k] = b
    coefs = path / sd
    intercepts = ybar - coefs @ mu
    if info is not None:
        info.update(sweeps=sweeps, max_sweeps=int(max_sweeps), converged=bool(all(done)))
    return alphas, path, coefs, intercepts
