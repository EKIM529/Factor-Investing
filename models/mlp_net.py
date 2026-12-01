from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from common.contract import FEATURES, FactorModel, FitInfo, TrainData
from common.registry import draw
from common.start import start_scores
from common.walkforward import (HOLD_REASON, choose_candidate, monthly_rank_ic, recency_weights, score_candidate,
                                with_previous)
from models import hedge

NET_KEYS = ("hidden", "dropout", "lr")
COLD_MIN_EPOCHS = 3
WARM_MIN_EPOCHS = 1


def paired_se(a, b) -> float:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else float("inf")


def start_floor(start_ic, chosen_ic) -> tuple[bool, float, float]:
    s, c = np.asarray(start_ic, dtype=float), np.asarray(chosen_ic, dtype=float)
    if s.size != c.size or s.size == 0:
        raise ValueError(f"start and chosen monthly ICs must pair month by month ({s.size} vs {c.size})")
    gap, se = float(np.mean(s - c)), paired_se(s, c)
    return gap > se, gap, se


def _finite_or_none(v: float):
    return float(v) if np.isfinite(v) else None


def _pooled_monthly_ic(pred_blocks, y_blocks, month_blocks) -> np.ndarray:
    parts = [monthly_rank_ic(p, y, m)[1] for p, y, m in zip(pred_blocks, y_blocks, month_blocks)]
    return np.concatenate(parts) if parts else np.zeros(0)


def stage2_epochs(best_epoch: int, n_stage1: int, n_full: int, floor: int = COLD_MIN_EPOCHS) -> int:
    return max(int(floor), int(round(best_epoch * n_stage1 / max(n_full, 1))))


class Net(nn.Module):
    def __init__(self, d_in: int, hidden=(64, 32), dropout: float = 0.2):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _predict(net: nn.Module, X: np.ndarray, batch: int = 65536) -> np.ndarray:
    net.eval()
    out = []
    with torch.inference_mode():
        for k in range(0, len(X), batch):
            out.append(net(torch.from_numpy(np.ascontiguousarray(X[k:k + batch], dtype=np.float32))).numpy())
    return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


def train_net(X, y, w, hp: dict, seed: int, epochs: int, val=None, patience: int = 6, batch: int = 1024,
              init_state=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    net = Net(X.shape[1], hp["hidden"], hp["dropout"])
    if init_state is not None:
        net.load_state_dict(init_state)
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"])
    Xt, yt = torch.from_numpy(np.ascontiguousarray(X, np.float32)), torch.from_numpy(np.ascontiguousarray(y, np.float32))
    wt = torch.ones_like(yt) if w is None else torch.from_numpy(np.ascontiguousarray(w, np.float32))
    best_ic, best_epoch, best_state, bad, curve = -np.inf, epochs, None, 0, []
    for epoch in range(1, epochs + 1):
        net.train()
        order = torch.randperm(len(yt), generator=gen)
        for k in range(0, len(yt), batch):
            idx = order[k:k + batch]
            opt.zero_grad(set_to_none=True)
            loss = (wt[idx] * (net(Xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward() 
            opt.step()
        if val is not None:
            ic = monthly_rank_ic(_predict(net, val[0]), val[1], val[2])[0]
            curve.append(ic)
            if ic > best_ic + 1e-4:
                best_ic, best_epoch, best_state, bad = ic, epoch, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    elif val is not None:
        best_epoch = max(len(curve), 1)
    return net, best_epoch, curve


def _shapes(state) -> dict:
    return {k: tuple(v.shape) for k, v in state.items()}


class MLPRacer(FactorModel):
    name = "mlp"
    warm_start: bool = False
    hedge_rule: str | None = None
    _stage1_state: dict | None = None
    _chain_fits: int = 0

    def __init__(self, grid: list[dict], seeds=(0, 1, 2), max_epochs: int = 40, threads: int = 4,
                 inner_val_months: int = 12, patience: int = 6, batch: int = 1024, draws: int | None = None,
                 seed: int = 0, probe_rows: int = 4096, warm_start: bool = False, hedge_rule: str | None = None):
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self.grid, self.seeds, self.max_epochs, self.inner_val = grid, tuple(seeds), max_epochs, inner_val_months
        self.patience, self.batch, self.draws, self.seed, self.probe_rows = patience, batch, draws, seed, probe_rows
        self.nets, self.params, self.curves, self._probe = [], {}, [], None
        if hedge_rule is not None and hedge_rule not in hedge.RULES:
            raise ValueError(f"hedge rule {hedge_rule!r} is not one of {sorted(hedge.RULES)}")
        self.warm_start, self.hedge_rule = bool(warm_start), hedge_rule
        self._stage1_state, self._chain_fits = None, 0

    def _early_stopped(self, X, y, w, month, y_raw, hp, seed, init_state=None):
        cut = month.max() - self.inner_val
        a, b = month <= cut, month > cut
        return train_net(X[a], y[a], None if w is None else w[a] / w[a].mean(), hp, seed, self.max_epochs,
                         val=(X[b], y_raw[b], month[b]), patience=self.patience, batch=self.batch,
                         init_state=init_state)

    def _chain_ready(self, d_in: int, hidden) -> tuple[bool, str | None]:
        if not self.warm_start or self._stage1_state is None or len(self.nets) != len(self.seeds):
            return False, None
        with torch.random.fork_rng(devices=[]):
            want = _shapes(Net(d_in, hidden).state_dict())
        if any(_shapes(n.state_dict()) != want for n in self.nets) or _shapes(self._stage1_state) != want:
            return False, "network shape changed"
        return True, None

    def _fold_inputs(self, data: TrainData, tr, va):
        return data.X[tr], data.X[va]

    def tune(self, data: TrainData, folds, as_of):
        drawn = draw(self.grid, self.draws, self.seed, as_of)
        y_blocks, m_blocks = [data.y_raw[va] for _, va in folds], [data.month[va] for _, va in folds]
        rows, row_ics = [], []
        previous, self._carry = self._carry or self.params, None
        for k, cand in enumerate(with_previous(drawn, previous)):
            hp, hl, preds = {key: cand[key] for key in NET_KEYS}, cand.get("half_life"), []
            for tr, va in folds:
                w = recency_weights(data.month[tr], hl)
                Xtr, Xva = self._fold_inputs(data, tr, va)
                net, _, _ = self._early_stopped(Xtr, data.y[tr], w, data.month[tr], data.y_raw[tr], hp, self.seeds[0])
                preds.append(_predict(net, Xva))
            rows.append({**cand, **score_candidate(preds, y_blocks, m_blocks), "carried": k >= len(drawn)})
            row_ics.append(_pooled_monthly_ic(preds, y_blocks, m_blocks))
        start_ic = _pooled_monthly_ic([start_scores(data.X[va][:, :len(FEATURES)]) for _, va in folds],
                                      y_blocks, m_blocks)
        floor = {"rule": "f01", "start_ic": _finite_or_none(start_ic.mean()) if start_ic.size else None,
                 "start_se": _finite_or_none(start_ic.std(ddof=1) / np.sqrt(start_ic.size)) if start_ic.size > 1
                 else None, "start_monthly_ic": [float(v) for v in start_ic]}
        best = choose_candidate(rows, lambda r: (sum(r["hidden"]), -r["dropout"], r.get("half_life") is not None))
        if best is None:
            return {"hold_start": True, "reason": HOLD_REASON, "half_life": None, "cv": rows,
                    "floor": floor | {"chosen_monthly_ic": None, "gap": None, "paired_se": None, "hold": False,
                                      "chosen": None}}
        chosen_ic = row_ics[next(i for i, r in enumerate(rows) if r is best)]
        hold, gap, se = start_floor(start_ic, chosen_ic)
        chosen = {k: best[k] for k in NET_KEYS} | {"half_life": best.get("half_life")}
        floor |= {"chosen_monthly_ic": [float(v) for v in chosen_ic], "gap": _finite_or_none(gap),
                  "paired_se": _finite_or_none(se), "hold": bool(hold), "chosen": chosen}
        if hold:
            self._carry = chosen
            reason = (f"the 4% start's validation rank IC ({float(start_ic.mean()):.4f}) beat the chosen network's "
                      f"({float(chosen_ic.mean()):.4f}) by {gap:.4f} over the same {start_ic.size} validation months, "
                      f"more than one paired standard error ({se:.4f}), so the racer holds the 4% start until its next "
                      "re-tune (f01 floor)")
            return {"hold_start": True, "reason": reason, "half_life": None, "cv": rows, "floor": floor}
        return chosen | {"cv": rows, "floor": floor}

    def fit(self, data: TrainData, params, as_of):
        t0 = time.perf_counter()
        hp = {k: params[k] for k in NET_KEYS}
        warm, restart = self._chain_ready(data.X.shape[1], hp["hidden"])
        stage1, best_epoch, curve = self._early_stopped(data.X, data.y, data.weight, data.month, data.y_raw, hp,
                                                        self.seeds[0], init_state=self._stage1_state if warm else None)
        n_stage1 = int(np.count_nonzero(data.month <= data.month.max() - self.inner_val))
        epochs = stage2_epochs(best_epoch, n_stage1, len(data.y),
                               floor=WARM_MIN_EPOCHS if warm else COLD_MIN_EPOCHS)
        nets = [train_net(data.X, data.y, data.weight, hp, s, epochs, patience=self.patience, batch=self.batch,
                          init_state=self.nets[k].state_dict() if warm else None)[0]
                for k, s in enumerate(self.seeds)]
        latest = np.flatnonzero(data.month > data.month.max() - 12)
        probe_X = data.X[latest[np.linspace(0, latest.size - 1, min(latest.size, self.probe_rows)).astype(int)]]
        probe = np.array([_predict(n, probe_X) for n in nets])
        if not np.isfinite(probe).all():
            raise ValueError(f"{self.name} fit on {as_of} gives non-finite scores (non-finite inputs or a diverged "
                             "loss); a race month of NaN scores would silently hold no stocks")
        params_out = {**hp, "epochs": int(best_epoch), "epochs_stage2": int(epochs), "half_life": params.get("half_life")}
        if not np.isfinite(np.asarray(curve, dtype=float)).any():
            params_out["epochs_fallback"] = True
        if self.warm_start:
            params_out |= {"warm": bool(warm), "chain_fit": self._chain_fits + 1 if warm else 1}
            if restart:
                params_out["warm_restart"] = restart
            self._stage1_state = copy.deepcopy(stage1.state_dict())
            self._chain_fits = params_out["chain_fit"]
        self.nets, self._probe, self.params, self.curves = nets, probe_X, params_out, curve
        return FitInfo(self.name, as_of, len(data.y), self.params, time.perf_counter() - t0)

    _decision: str | None = None
    _carry: dict | None = None

    def on_decision(self, as_of, market=None):
        self._decision = as_of

    def exposure(self, as_of, market=None) -> dict | None:
        if self.hedge_rule is None:
            return None
        if market is None or len(market.month) == 0:
            raise ValueError(f"{self.name}: {hedge.NEED_SPY}")
        return hedge.exposure_row(market, self.hedge_rule, str(as_of))

    def _decision_extra(self) -> dict:
        return {}

    def predict(self, X):
        each = np.array([_predict(n, X) for n in self.nets])
        avg = each.mean(axis=0)
        if self._decision is not None:
            self.__dict__.setdefault("dispersion", []).append(
                {"date": self._decision, **seed_dispersion(each), **self._decision_extra()})
            self._decision = None
        return avg

    def native_importance(self):
        if not self.nets or self._probe is None:
            return None
        X = torch.from_numpy(np.ascontiguousarray(self._probe, dtype=np.float32)).requires_grad_(True)
        g = np.zeros(X.shape[1])
        with torch.enable_grad():
            for net in self.nets:
                net.eval()
                (gx,) = torch.autograd.grad(net(X).sum(), X)
                g += gx.abs().mean(0).numpy()
        P = X.detach().numpy().astype(np.float64)
        spread = np.where(np.ptp(P, axis=0) == 0, 0.0, P.std(axis=0)) if len(P) else np.zeros(X.shape[1])
        names = list(FEATURES) + [f"extra_{k}" for k in range(X.shape[1] - len(FEATURES))]
        return dict(zip(names, (g / len(self.nets) * spread).tolist()))

    def snapshot(self):
        return {**self.params, "val_ic_curve": [float(c) for c in self.curves],
                "seed_dispersion": list(self.__dict__.get("dispersion", [])),
                "settings": {"seeds": list(self.seeds), "max_epochs": int(self.max_epochs),
                             "inner_val_months": int(self.inner_val)}
                | ({"warm_start": True} if self.warm_start else {})}


def seed_dispersion(each: np.ndarray) -> dict:
    seed_sd = float(each.std(axis=0).mean()) if each.size else float("nan")
    avg_sd = float(each.mean(axis=0).std()) if each.size else float("nan")
    return {"n_stocks": int(each.shape[1]) if each.ndim == 2 else 0, "seed_sd": seed_sd, "avg_sd": avg_sd,
            "dispersion": seed_sd / avg_sd if avg_sd > 0 else float("nan")}
