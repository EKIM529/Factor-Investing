from __future__ import annotations

import time
from itertools import combinations

import numpy as np

from common.contract import FEATURES, FactorModel, FitInfo, TrainData
from common.pdp import interaction_did
from common.registry import draw
from common.walkforward import HOLD_REASON, choose_candidate, recency_weights, score_candidate, with_previous

KEYS = ("max_depth", "min_samples_leaf", "max_features")

PDP_PAIRS = (("mom_12_1", "roe"), ("mom_12_1", "gross_margin"))
PDP_GRID = np.linspace(0.05, 0.95, 7)
PDP_ROWS, TOP_K = 2000, 6
NULL_MONTHS = 60


def _pdp_batched(predict, X, j1: int, j2: int, grid, n_rows: int, seed: int) -> np.ndarray:
    grid = np.asarray(grid)
    rng = np.random.default_rng(seed)
    S = X[rng.choice(len(X), min(n_rows, len(X)), replace=False)]
    n, g = len(S), grid.size
    B = np.repeat(S[None], g * g, axis=0)
    B[:, :, j1] = np.repeat(grid, g)[:, None]
    B[:, :, j2] = np.tile(grid, g)[:, None]
    pred = np.asarray(predict(B.reshape(g * g * n, X.shape[1])))
    out = np.zeros((g, g))
    for k in range(g * g):
        out[k // g, k % g] = float(np.mean(pred[k * n:(k + 1) * n]))
    return out


def _main(pd2: np.ndarray) -> float:
    return float(np.mean(pd2[-1, :] - pd2[0, :]))


def _corr(X, a: int, b: int) -> float:
    xa, xb = X[:, a].astype(np.float64), X[:, b].astype(np.float64)
    return float(np.corrcoef(xa, xb)[0, 1]) if xa.std() > 0 and xb.std() > 0 else 0.0


def interaction_tables(predict, X, importance, seed: int = 0, n_rows: int = PDP_ROWS, top_k: int = TOP_K,
                       pairs=None) -> dict:
    j = list(FEATURES).index
    pdp, did, main, corr = {}, {}, {}, {}
    for a, b in PDP_PAIRS:
        pd2 = _pdp_batched(predict, X, j(a), j(b), PDP_GRID, n_rows, seed)
        key = f"{a}_x_{b}"
        pdp[key] = [[float(v) for v in row] for row in pd2]
        did[key], main[key], corr[key] = interaction_did(pd2), _main(pd2), _corr(X, j(a), j(b))
    if pairs is None:
        imp = np.asarray(importance, dtype=float)
        top = sorted(range(len(FEATURES)), key=lambda k: (-imp[k], k))[:top_k]
        pairs = [(FEATURES[a], FEATURES[b]) for a, b in combinations(top, 2)]
    corners = PDP_GRID[[0, -1]]
    pairwise = []
    for a, b in pairs:
        c = _pdp_batched(predict, X, j(a), j(b), corners, n_rows, seed)
        pairwise.append({"a": a, "b": b, "did": interaction_did(c), "main_a": _main(c), "corr": _corr(X, j(a), j(b))})
    return {"grid": [float(g) for g in PDP_GRID], "pdp": pdp, "did": did, "main": main, "corr": corr,
            "pairwise": pairwise}


def shuffle_within_month(y, month, seed: int) -> np.ndarray:
    rng, out = np.random.default_rng(seed), np.array(y, copy=True)
    for m in np.unique(month):
        i = np.flatnonzero(month == m)
        out[i] = out[i][rng.permutation(i.size)]
    return out


def null_interactions(make, data, explain: dict, seed: int, n_rows: int = PDP_ROWS, months: int = NULL_MONTHS) -> dict:
    sel = data.month >= data.month.max() - (months - 1)
    w = None if data.weight is None else np.asarray(data.weight)[sel]
    null = make().fit(data.X[sel], shuffle_within_month(data.y[sel], data.month[sel], seed), sample_weight=w)
    null.set_params(n_jobs=1)
    pairs = list(PDP_PAIRS) + [(r["a"], r["b"]) for r in explain["pairwise"]]
    ex = interaction_tables(null.predict, data.X, None, seed, n_rows=n_rows, pairs=pairs)
    dids = [float(r["did"]) for r in ex["pairwise"]]
    return {"dids": dids, "max_abs": float(max(abs(d) for d in dids)), "months": int(np.unique(data.month[sel]).size),
            "n_estimators": int(null.n_estimators)}


def threads_or_refuse(n) -> int:
    if isinstance(n, bool) or int(n) != n or int(n) < 1:
        raise ValueError(f"threads must be a positive whole number, got {n!r} (never -1)")
    return int(n)


class ForestRacer(FactorModel):
    name = "forest"
    explain_rows = PDP_ROWS
    null_forest = True

    def __init__(self, grid=None, draws: int | None = None, n_jobs: int = 2, seed: int = 0, tune_trees: int = 100,
                 final_trees: int = 300, max_samples: float = 0.5):
        from sklearn.ensemble import RandomForestRegressor
        self.RF, self.n_jobs, self.seed, self.draws = RandomForestRegressor, threads_or_refuse(n_jobs), seed, draws
        self.tune_trees, self.final_trees, self.max_samples = tune_trees, final_trees, max_samples
        self.grid = grid or [{"max_depth": d, "min_samples_leaf": l, "max_features": f, "half_life": None}
                             for d in (3, 6) for l in (50, 200) for f in (0.33,)]
        self.model, self.params = None, {}

    def _make(self, p: dict, n_estimators: int):
        return self.RF(n_estimators=n_estimators, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                       max_features=p["max_features"], max_samples=self.max_samples, bootstrap=True,
                       n_jobs=self.n_jobs, random_state=self.seed)

    def tune(self, data: TrainData, folds, as_of):
        drawn = draw(self.grid, self.draws, self.seed, as_of)
        self._explain_due = True
        rows = []
        for k, p in enumerate(with_previous(drawn, self.params)):
            hl, preds = p.get("half_life"), []
            for tr, va in folds:
                m = self._make(p, self.tune_trees).fit(data.X[tr], data.y[tr],
                                                       sample_weight=recency_weights(data.month[tr], hl))
                m.set_params(n_jobs=1)
                preds.append(m.predict(data.X[va]))
            rows.append({**p, **score_candidate(preds, [data.y_raw[va] for _, va in folds],
                                                [data.month[va] for _, va in folds]), "carried": k >= len(drawn)})
        best = choose_candidate(rows, lambda r: (r["max_depth"], -r["min_samples_leaf"], r["max_features"],
                                                 r.get("half_life") is not None))
        if best is None:
            return {"hold_start": True, "reason": HOLD_REASON, "half_life": None, "cv": rows}
        return {k: best[k] for k in KEYS} | {"half_life": best.get("half_life"), "n_estimators": self.final_trees,
                                            "cv": rows}

    def fit(self, data: TrainData, params, as_of):
        t0 = time.perf_counter()
        self.model = self._make(params, params["n_estimators"]).fit(data.X, data.y, sample_weight=data.weight)
        self.model.set_params(n_jobs=1)
        self.params = {k: v for k, v in params.items() if k != "cv"}
        seconds = time.perf_counter() - t0
        self.explain = {}
        if getattr(self, "_explain_due", True):
            self.explain = interaction_tables(self.model.predict, data.X, self.model.feature_importances_, self.seed,
                                              n_rows=self.explain_rows)
            if self.null_forest and self.explain:
                self.explain["null"] = null_interactions(lambda: self._make(params, params["n_estimators"]), data,
                                                         self.explain, self.seed, n_rows=self.explain_rows)
            self._explain_due = False
        return FitInfo(self.name, as_of, len(data.y), self.params, seconds)

    def predict(self, X):
        return self.model.predict(X)

    def native_importance(self):
        return dict(zip(FEATURES, map(float, self.model.feature_importances_)))

    def snapshot(self):
        explain = getattr(self, "explain", None)
        return dict(self.params) | ({"explain": explain} if explain else {})
