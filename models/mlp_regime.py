from __future__ import annotations

from dataclasses import replace

import numpy as np

from common.contract import FEATURES, MarketContext, TrainData
from models.mlp_net import MLPRacer
from models.regime import fit_stress, hmm_diagnostics

UNKNOWN = 0.5
LABEL_AGREEMENT = 0.9
NO_NUMBER = "the mood model gave no number, so the mood input was 0.5 (\"don't know\")"


def _ym(month: int) -> str:
    return f"{month // 12}-{month % 12 + 1:02d}"


class MLPRegimeRacer(MLPRacer):
    name = "mlp_regime"
    _stress_now: float = UNKNOWN

    def _stress(self, month: np.ndarray, market: MarketContext | None, fit_through: int,
                use: str = "refit") -> np.ndarray:
        if market is None or len(market.month) == 0:
            raise ValueError("mlp_regime needs the MarketContext (SPY) that the runner passes")
        mm = np.asarray(market.month)
        key = (int(fit_through), mm.tobytes(), np.asarray(market.spy_ret, np.float64).tobytes())
        cache = self.__dict__.get("_hmm_cache")
        if cache is None or len(cache) != 3 or cache[0] != key[1:]:
            cache = self.__dict__["_hmm_cache"] = (key[1:], {}, {})
        if key[0] not in cache[1]:
            months, p, params = fit_stress(mm, market.spy_ret, key[0])
            cache[1][key[0]] = dict(zip(months.tolist(), p.tolist()))
            cache[2][key[0]] = self._note_hmm(use, key[0], params, p[months <= key[0]])
        lookup = cache[1][key[0]]
        s = np.array([lookup.get(int(m), np.nan) for m in np.asarray(month)], dtype=float)
        if not np.isfinite(s).all():
            self._warn_no_number(cache[2][key[0]], key[0], month, lookup)
        return np.where(np.isfinite(s), s, UNKNOWN).astype(np.float32)

    def _warn_no_number(self, entry: dict, fit_through: int, month: np.ndarray, lookup: dict) -> None:
        if not any(int(m) in lookup and not np.isfinite(lookup[int(m)]) for m in np.asarray(month)):
            return
        flags = list(entry.get("flags") or [])
        if NO_NUMBER in flags:
            return
        entry["flags"], entry["stuck"] = [*flags, NO_NUMBER], True
        print(f"mlp_regime {_ym(int(fit_through))}: the market-mood model gave no number this month; its mood input "
              f"is 0.5 (\"don't know\"), as for the hedge", flush=True)

    def _note_hmm(self, use: str, fit_through: int, params, p_window: np.ndarray) -> dict:
        try:
            diag = hmm_diagnostics(params, p_window)
        except Exception as exc:
            diag = {"flags": [f"diagnostics failed ({type(exc).__name__})"], "stuck": None}
        entry = {"use": use, "fit_through": _ym(int(fit_through)), **diag}
        self.__dict__.setdefault("_hmm_pending", []).append(entry)
        return entry

    def _with_stress(self, X: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.column_stack([np.asarray(X, np.float32), np.asarray(s, np.float32)])

    def _fold_inputs(self, data: TrainData, tr, va):
        rows = np.concatenate([tr, va])
        s = self._stress(data.month[rows], data.market, int(data.month[tr].max()), "fold")
        X = self._with_stress(data.X[rows], s)
        return X[:len(tr)], X[len(tr):]

    def fit(self, data: TrainData, params, as_of):
        fit_through = int(data.market.month.max()) if data.market is not None and len(data.market.month) else -1
        X = self._with_stress(data.X, self._stress(data.month, data.market, fit_through, "refit"))
        info = super().fit(replace(data, X=X), params, as_of)
        cache = self.__dict__["_hmm_cache"]
        entry, lookup = cache[2].get(fit_through), cache[1].get(fit_through)
        if entry is not None and lookup is not None:
            self._label_check(entry, fit_through, lookup)
        self._hmm_record = {"hmm": entry, "hmm_fits": list(self.__dict__.get("_hmm_pending", []))}
        self.__dict__["_hmm_pending"] = []
        return info

    def _label_check(self, entry: dict, fit_through: int, lookup: dict) -> None:
        prev = self.__dict__.get("_hmm_prev_refit")
        if prev is not None and prev[0] < fit_through:
            common = [m for m, v in prev[1].items() if m <= prev[0] and m in lookup]
            if common:
                agree = float(np.mean([(prev[1][m] >= 0.5) == (lookup[m] >= 0.5) for m in common]))
                entry["agree_previous_refit"] = agree
                if agree < LABEL_AGREEMENT:
                    entry["flags"] = [*entry.get("flags", []), "stress label changed since the previous refit"]
                    entry["stuck"] = True
        self.__dict__["_hmm_prev_refit"] = (int(fit_through), dict(lookup))

    def on_decision(self, as_of, market=None):
        super().on_decision(as_of, market)
        t = int(market.month.max()) if market is not None and len(market.month) else -1
        self._stress_now = float(self._stress(np.array([t]), market, t, "decision")[0])

    def _decision_extra(self) -> dict:
        return {"stress": self._stress_now}

    def predict(self, X):
        X = np.asarray(X, np.float32)
        if X.shape[1] == len(FEATURES):
            X = self._with_stress(X, np.full(len(X), self._stress_now, np.float32))
        return super().predict(X)

    _hmm_record: dict | None = None

    def snapshot(self):
        rec = self._hmm_record or {}
        return {**super().snapshot(), "hmm": rec.get("hmm"), "hmm_fits": list(rec.get("hmm_fits") or [])}
