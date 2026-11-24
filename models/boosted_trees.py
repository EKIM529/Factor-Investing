from __future__ import annotations

import time

import numpy as np

from threadpoolctl import threadpool_limits

from common.contract import FEATURES, FactorModel, FitInfo, TrainData
from common.explain import permutation_importance
from common.registry import draw
from common.walkforward import HOLD_REASON, choose_candidate, recency_weights, score_candidate, with_previous

KEYS = ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")


class BoostedRacer(FactorModel):
    name = "forest_gb"

    def __init__(self, grid=None, draws: int | None = None, seed: int = 0, threads: int = 2, importance_rows: int = 5000):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.HGB, self.seed, self.draws, self.importance_rows = HistGradientBoostingRegressor, seed, draws, importance_rows
        from models.random_forest import threads_or_refuse
        self.threads = threads_or_refuse(threads)
        self.grid = grid or [{"learning_rate": lr, "max_iter": it, "max_leaf_nodes": 15, "min_samples_leaf": 100,
                              "l2_regularization": 0.0, "half_life": None}
                             for lr in (0.03, 0.1) for it in (50, 100)]
        self.model, self.params, self.importance = None, {}, {}

    def _make(self, p: dict):
        return self.HGB(learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
                        min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
                        early_stopping=False, random_state=self.seed)

    def tune(self, data: TrainData, folds, as_of):
        with threadpool_limits(limits=self.threads):
            return self._tune(data, folds, as_of)

    def _tune(self, data: TrainData, folds, as_of):
        drawn = draw(self.grid, self.draws, self.seed, as_of)
        rows = []
        for k, p in enumerate(with_previous(drawn, self.params)):
            hl, preds = p.get("half_life"), []
            for tr, va in folds:
                m = self._make(p).fit(data.X[tr], data.y[tr], sample_weight=recency_weights(data.month[tr], hl))
                preds.append(m.predict(data.X[va]))
            rows.append({**p, **score_candidate(preds, [data.y_raw[va] for _, va in folds],
                                                [data.month[va] for _, va in folds]), "carried": k >= len(drawn)})
        best = choose_candidate(rows, lambda r: (r["learning_rate"], r["max_iter"], r["max_leaf_nodes"],
                                                 -r["min_samples_leaf"], -r["l2_regularization"],
                                                 r.get("half_life") is not None))
        if best is None:
            return {"hold_start": True, "reason": HOLD_REASON, "half_life": None, "cv": rows}
        return {k: best[k] for k in KEYS} | {"half_life": best.get("half_life"), "cv": rows}

    def fit(self, data: TrainData, params, as_of):
        t0 = time.perf_counter()
        with threadpool_limits(limits=self.threads):
            self.model = self._make(params).fit(data.X, data.y, sample_weight=data.weight)
        self.params = {k: v for k, v in params.items() if k != "cv"}
        rows = np.random.default_rng(self.seed).permutation(len(data.y))[:self.importance_rows]
        drop = permutation_importance(self.predict, data.X[rows], data.y_raw[rows], data.month[rows], n_repeats=1,
                                      seed=self.seed)
        self.importance = dict(zip(FEATURES, map(float, np.clip(drop, 0.0, None))))
        return FitInfo(self.name, as_of, len(data.y), self.params, time.perf_counter() - t0)

    def predict(self, X):
        with threadpool_limits(limits=self.threads):
            return self.model.predict(X)

    def native_importance(self):
        return dict(self.importance)

    def snapshot(self):
        return dict(self.params)
