from __future__ import annotations


import numpy as np

from common.contract import DIRECTION, FEATURES, FactorModel, FitInfo, TrainData
from common.start import start_scores


class BaselineComposite(FactorModel):

    name = "baseline"

    def __init__(self, directions: dict[str, int] | None = None):
        self.directions = {**DIRECTION, **(directions or {})}
        self._sign = np.array([self.directions[f] for f in FEATURES])
        if not (self._sign != 0).any():
            raise ValueError("the baseline needs at least one feature with direction +1 or -1")

    def tune(self, data: TrainData, folds, as_of):
        return {"half_life": None}

    def fit(self, data: TrainData, params, as_of):
        return FitInfo(self.name, as_of, len(data.y), {}, 0.0, "no training: fixed equal weights")

    def predict(self, X):
        return start_scores(X, self.directions)

    def snapshot(self):
        k = int((self._sign != 0).sum())
        return {"weights": {f: (1 / k if self.directions[f] else 0.0) for f in FEATURES}, "directions": self.directions}
