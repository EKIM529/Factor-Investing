from __future__ import annotations

import time
import warnings

import numpy as np

from common.contract import FEATURES, FactorModel, FitInfo, TrainData
from common.start import start_scores
from common.walkforward import monthly_rank_ic, recency_weights
from models.linear_solvers import lasso_path, ridge_fit, ridge_path


def one_se_pick(family: list[dict]) -> dict:
    best = max(family, key=lambda r: r["ic"])
    ok = [r for r in family if r["ic"] >= best["ic"] - best["se"]]
    return max(ok, key=lambda r: r["strength"])


def paired_se(a, b) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("inf")


def one_se_pick_paired(family: list[dict]) -> dict:
    best = max(family, key=lambda r: r["ic"])
    ok = [r for r in family if r is best or
          float(np.mean(np.subtract(r["monthly_ic"], best["monthly_ic"]))) >= -paired_se(r["monthly_ic"],
                                                                                        best["monthly_ic"])]
    return max(ok, key=lambda r: r["strength"])


def _family_then(within):
    def rule(rows: list[dict]) -> dict:
        families: dict[tuple, list[dict]] = {}
        for r in rows:
            families.setdefault((r["variant"], r["half_life"]), []).append(r)
        return within(max(families.values(), key=lambda fam: max(r["ic"] for r in fam)))
    return rule


RULES = {"family_then_one_se_level": _family_then(one_se_pick),
         "family_then_one_se_paired": _family_then(one_se_pick_paired),
         "best_ic": lambda rows: max(rows, key=lambda r: r["ic"])}
RACE_RULE = "best_ic"


def pick(cv_rows: list[dict], rule: str = RACE_RULE) -> dict | None:
    if rule not in RULES:
        raise ValueError(f"unknown selection_rule {rule!r}; coded rules: {sorted(RULES)}")
    rows = [r for r in cv_rows if np.isfinite(r["ic"])]
    if not rows:
        raise ValueError("no candidate could be scored: the training window is too short for the time-ordered folds "
                         "(start the race later or lower folds.min_train_months)")
    rows = [r for r in rows if r["n_selected"] >= 1]
    return RULES[rule](rows) if rows else None


def _shadow(rows: list[dict], variant: str, rule: str) -> dict | None:
    try:
        best = pick([r for r in rows if r["variant"] == variant], rule)
    except ValueError:
        return None
    return None if best is None else {"penalty": float(best["penalty"]), "half_life": best["half_life"]}


HOLD_REASON = ("no tuning candidate kept a feature (each would give every stock the same score), so the racer holds "
               "the 4% start until its next re-tune")


class LinearRacer(FactorModel):
    name = "linear"

    def __init__(self, half_lives=(None, 36), n_alphas: int = 20, ridge_log10_alpha=(-3.0, 2.0),
                 lasso_eps: float = 1e-3, variants=("lasso", "ridge"), selection_rule: str = RACE_RULE):
        if selection_rule not in RULES:
            raise ValueError(f"unknown selection_rule {selection_rule!r}; coded rules: {sorted(RULES)}")
        self.half_lives, self.variants, self.n_alphas = tuple(half_lives), tuple(variants), int(n_alphas)
        self.selection_rule = selection_rule
        self.ridge_alphas = np.logspace(ridge_log10_alpha[0], ridge_log10_alpha[1], self.n_alphas)
        self.lasso_fracs = np.logspace(0, np.log10(lasso_eps), self.n_alphas + 1)[1:]
        self.coef = self.coef_std = None
        self.icpt, self.params = 0.0, {}

    def _lasso_at(self, X, y, frac: float, w, info: dict | None = None):
        fracs = np.r_[self.lasso_fracs[self.lasso_fracs > frac * (1 + 1e-9)], frac]
        alphas, b_std, coefs, icpts = lasso_path(X, y, fracs=fracs, w=w, info=info)
        return float(alphas[-1]), b_std[-1], coefs[-1], float(icpts[-1])

    def tune(self, data: TrainData, folds, as_of):
        converged, sweeps = True, 0
        rows = []
        for hl in self.half_lives:
            for variant in self.variants:
                monthly = [[] for _ in range(self.n_alphas)]
                active = [data.X.shape[1]] * self.n_alphas
                for tr, va in folds:
                    w = recency_weights(data.month[tr], hl)
                    if variant == "lasso":
                        info: dict = {}
                        _, _, coefs, icpts = lasso_path(data.X[tr], data.y[tr], fracs=self.lasso_fracs, w=w, info=info)
                        converged, sweeps = converged and info["converged"], max(sweeps, max(info["sweeps"]))
                    else:
                        coefs, icpts, _ = ridge_path(data.X[tr], data.y[tr], self.ridge_alphas, w)
                    for k in range(self.n_alphas):
                        active[k] = min(active[k], int(np.count_nonzero(coefs[k])))
                        _, ics = monthly_rank_ic(data.X[va] @ coefs[k] + icpts[k], data.y_raw[va], data.month[va])
                        monthly[k].extend(ics.tolist())
                pen = self.lasso_fracs if variant == "lasso" else self.ridge_alphas
                for k in range(self.n_alphas):
                    m = np.asarray(monthly[k])
                    rows.append({"variant": variant, "half_life": hl, "penalty": float(pen[k]), "n_months": int(m.size),
                                 "ic": float(m.mean()) if m.size else float("nan"),
                                 "se": float(m.std(ddof=1) / np.sqrt(m.size)) if m.size > 1 else float("inf"),
                                 "strength": float(np.log(pen[k])),
                                 "n_selected": active[k], "monthly_ic": [float(v) for v in m]})
        if not converged:
            warnings.warn(f"linear: a Lasso path of the {as_of} re-tune stopped at max_sweeps before converging",
                          RuntimeWarning, stacklevel=2)
        chosen = pick(rows, self.selection_rule)
        extras = {**self._tune_record(data, folds, rows, chosen), "selection_rule": self.selection_rule,
                  "converged": converged, "max_sweeps_used": sweeps,
                  **self._tune_extras(data, rows, chosen)}
        if chosen is None:
            return {"hold_start": True, "reason": HOLD_REASON, "variant": None, "penalty": None, "half_life": None,
                    "cv": rows, **extras}
        return {"variant": chosen["variant"], "penalty": chosen["penalty"], "half_life": chosen["half_life"],
                "cv": rows, **extras}

    def _tune_record(self, data: TrainData, folds, rows: list[dict], chosen: dict | None) -> dict:
        start_ics = []
        for _, va in folds:
            start_ics.extend(monthly_rank_ic(start_scores(data.X[va]), data.y_raw[va], data.month[va])[1].tolist())
        s = np.asarray(start_ics)
        ok = [r for r in rows if np.isfinite(r["ic"]) and r["n_selected"] >= 1]
        best = {v: max((r for r in ok if r["variant"] == v), key=lambda r: r["ic"], default=None)
                for v in ("lasso", "ridge")}
        gap = gap_se = None
        if best["lasso"] is not None and best["ridge"] is not None:
            gap = float(best["lasso"]["ic"] - best["ridge"]["ic"])
            gap_se = paired_se(best["lasso"]["monthly_ic"], best["ridge"]["monthly_ic"])
        edge = None
        if chosen is not None:
            grid = self.lasso_fracs if chosen["variant"] == "lasso" else self.ridge_alphas
            edge = bool(np.isclose(chosen["penalty"], grid[0]) or np.isclose(chosen["penalty"], grid[-1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(np.asarray(data.X, dtype=np.float64), rowvar=False)
        return {"start_ic": float(s.mean()) if s.size else None,
                "start_se": float(s.std(ddof=1) / np.sqrt(s.size)) if s.size > 1 else None,
                "start_monthly_ic": [float(v) for v in s],
                "family_gap": gap, "family_gap_se": gap_se, "chosen_at_grid_edge": edge,
                "corr": [[None if not np.isfinite(v) else round(float(v), 6) for v in row] for row in corr]}

    def fit(self, data: TrainData, params, as_of):
        t0 = time.perf_counter()
        info = {"converged": True, "sweeps": [0]}
        if params["variant"] == "lasso":
            alpha, self.coef_std, self.coef, self.icpt = self._lasso_at(data.X, data.y, float(params["penalty"]),
                                                                        data.weight, info)
        else:
            alpha = float(params["penalty"])
            self.coef, self.icpt, self.coef_std = ridge_fit(data.X, data.y, alpha, data.weight)
        if not np.any(self.coef_std):
            raise ValueError(f"linear: the {params['variant']} fit of {as_of} has no non-zero weight; tuning never "
                             "chooses such a candidate, so the training window itself is degenerate")
        self.converged, self.sweeps_used = bool(info["converged"]), int(max(info["sweeps"]))
        if not self.converged:
            warnings.warn(f"linear: the Lasso fit of {as_of} stopped at max_sweeps before converging",
                          RuntimeWarning, stacklevel=2)
        self.params = {"variant": params["variant"], "penalty": float(params["penalty"]), "alpha": alpha,
                       "half_life": params.get("half_life")}
        info = FitInfo(self.name, as_of, len(data.y), self.params, time.perf_counter() - t0)
        self._fit_extras(data, params)
        return info

    def predict(self, X):
        return X @ self.coef + self.icpt

    def native_importance(self):
        return dict(zip(FEATURES, map(float, np.abs(self.coef_std))))

    def snapshot(self):
        def feats(v):
            return None if v is None else dict(zip(FEATURES, map(float, v)))
        return {**self.params, "coef_std": dict(zip(FEATURES, map(float, self.coef_std))),
                "n_selected": int(np.count_nonzero(self.coef_std)),
                "coef_raw": dict(zip(FEATURES, map(float, self.coef))), "intercept": float(self.icpt),
                "converged": getattr(self, "converged", True), "sweeps_used": getattr(self, "sweeps_used", 0),
                "lasso_coef_std": feats(getattr(self, "lasso_coef_std", None)),
                "ridge_coef_std": feats(getattr(self, "ridge_coef_std", None))}

    def _tune_extras(self, data: TrainData, rows: list[dict], chosen: dict | None) -> dict:
        shadow = _shadow(rows, "lasso", self.selection_rule)
        hl = chosen["half_life"] if chosen is not None and chosen["variant"] == "lasso" else \
            (shadow["half_life"] if shadow else None)
        alphas, b_std, _, _ = lasso_path(data.X, data.y, fracs=self.lasso_fracs, w=recency_weights(data.month, hl))
        return {"lasso_shadow": shadow, "ridge_shadow": _shadow(rows, "ridge", self.selection_rule),
                "lasso_path": {"half_life": hl, "fracs": [float(f) for f in self.lasso_fracs],
                               "alphas": [float(a) for a in alphas], "coef_std": np.round(b_std, 10).tolist()}}

    def _fit_extras(self, data: TrainData, params) -> None:
        own = np.asarray(self.coef_std, dtype=float).copy()
        self.lasso_coef_std = self.ridge_coef_std = None
        if params.get("variant") == "lasso":
            self.lasso_coef_std = own
            shadow = params.get("ridge_shadow")
            if shadow:
                w = recency_weights(data.month, shadow["half_life"])
                self.ridge_coef_std = ridge_fit(data.X, data.y, float(shadow["penalty"]), w)[2]
            return
        self.ridge_coef_std = own
        shadow = params.get("lasso_shadow")
        if shadow:
            w = recency_weights(data.month, shadow["half_life"])
            self.lasso_coef_std = self._lasso_at(data.X, data.y, float(shadow["penalty"]), w)[1]
