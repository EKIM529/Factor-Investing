from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from common import explain, factors, metrics, regimes, security, sharpe, stats
from common.reportkit import VARIANT_OF
from common.simulator import picks_from_scores, research_book, run_account, summary
from reports.model_report import survivorship_label
from reports.runinfo import data_folder, financial_flag, financial_shares

CLASSIC_BOOKS = ("value", "size", "momentum", "quality", "classic4")
FRENCH_FILES = {"ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip", "mom": "F-F_Momentum_Factor_CSV.zip"}
FF_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
HEAD_TO_HEAD_NOTE = "exploratory head-to-head: variant vs its base model; raw p only, no Holm"
GAP_LABEL = ("estimated survivorship gap: universe replica minus RSP before its fee; it also contains companies "
             "missing from the data and index-change timing")


def make_blend(preds: dict[str, pd.DataFrame], members) -> pd.DataFrame:
    parts = []
    for m in members:
        p = preds[m][["date", "ticker", "score"]].copy()
        p["date"] = pd.to_datetime(p["date"])
        p[m] = p.groupby("date")["score"].rank(pct=True)
        parts.append(p.drop(columns="score").set_index(["date", "ticker"]))
    both = pd.concat(parts, axis=1, join="inner").dropna()
    return both.mean(axis=1).rename("score").reset_index().sort_values(["date", "ticker"], kind="stable") \
        .reset_index(drop=True)


def own_from(log: list) -> pd.Timestamp | None:
    fits = [pd.Timestamp(e["date"]) for e in log if e.get("event") == "fit"]
    return min(fits) if fits else None


def replica_dates(dates) -> list[pd.Timestamp]:
    d = sorted(pd.DatetimeIndex(dates))
    return [x for i, x in enumerate(d) if i == 0 or x.month in (3, 6, 9, 12)]


def fee_series(days: pd.DatetimeIndex, pairs) -> pd.Series:
    s = pd.Series(np.nan, index=days)
    for start, fee in sorted((pd.Timestamp(a), float(b)) for a, b in pairs):
        s[s.index >= start] = fee
    return s


def survivorship_gap(replica: pd.Series, rsp_close: pd.Series | None, pairs) -> dict:
    if not pairs:
        return {"status": "not printed", "note": "RSP's expense ratio is not set, so the "
                                                 "gap cannot be computed"}
    if rsp_close is None or rsp_close.dropna().empty:
        return {"status": "not printed", "note": "no RSP prices in the data"}
    r_rep = replica.pct_change()
    r_rsp = rsp_close.reindex(replica.index).pct_change()
    fee = fee_series(replica.index, pairs)
    d = (r_rep - ((1.0 + r_rsp) * (1.0 + fee / 252.0) - 1.0)).dropna()
    if len(d) < 2:
        return {"status": "not printed", "note": "fewer than two days with RSP, the replica and a fee"}
    return {"status": "ok", "ann_gap": float(d.mean() * 252), "tracking_error": float(d.std(ddof=1) * np.sqrt(252)),
            "days": int(len(d)), "note": GAP_LABEL}


def load_french(folder: Path) -> tuple[pd.DataFrame, list[str]]:
    tables, notes = [], []
    for key, fname in FRENCH_FILES.items():
        path = folder / fname
        if not path.is_file():
            notes.append(f"missing {fname}")
            continue
        try:
            tables.append(factors.read_french_csv(security.read_zip_member(path.read_bytes(), r"(?i).*\.csv")))
        except (ValueError, security.UnsafeInput, OSError) as e:
            notes.append(f"unreadable {fname}: {e}")
    french = pd.concat(tables, axis=1, join="inner") if tables else pd.DataFrame()
    return french, notes


def ff_alphas(books: dict[str, pd.Series], french: pd.DataFrame, notes: list[str],
              owns: dict | None = None) -> list[dict]:
    rows = []
    cols = [c for c in FF_FACTORS if c in french]
    for name, b in books.items():
        base = {"family": "ff_alpha", "racer": name, "versus": "FF5+Mom", "book": "research", "side": "two-sided"}
        if len(cols) < len(FF_FACTORS):
            rows.append(base | {"mean": math.nan, "t": math.nan, "p": math.nan, "months": 0,
                                "note": "; ".join(notes) or f"factors missing: {sorted(set(FF_FACTORS) - set(cols))}"})
            continue
        if owns is not None:
            b = regimes.own_window(b, name, "FF5+Mom", owns)
        y = pd.Series(b.to_numpy(), index=factors.month_end(b.index))
        both = pd.concat([y.rename("y"), french[cols]], axis=1, join="inner").dropna()
        if len(both) < 12:
            rows.append(base | {"mean": math.nan, "t": math.nan, "p": math.nan, "months": len(both),
                                "note": "fewer than 12 common months"})
            continue
        fit = stats.ols_ewc(both["y"].to_numpy(), both[cols].to_numpy())
        rows.append(base | {"mean": float(fit["coef"][0]), "t": float(fit["t"][0]), "p": float(fit["p"][0]),
                            "months": len(both), "note": "alpha per month"})
    return rows


def ewc_bound(mean: float, t: float, nu: int, side: str) -> dict:
    from scipy import stats as st
    out = {"bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan}
    if not (nu and np.isfinite(mean) and np.isfinite(t) and t != 0):
        return out
    se = abs(mean / t)
    q95 = float(st.t.ppf(0.95, nu))
    if side == "greater":
        out["bound_lo"], out["bound_hi"] = mean - q95 * se, math.inf
    elif side == "less":
        out["bound_lo"], out["bound_hi"] = -math.inf, mean + q95 * se
    else:
        out["bound_lo"], out["bound_hi"] = mean - q95 * se, mean + q95 * se
    q_test = q95 if side in ("greater", "less") else float(st.t.ppf(0.975, nu))
    out["mde"] = (q_test + float(st.t.ppf(0.80, nu))) * se
    return out


def diff_row(family, racer, versus, book, a: pd.Series, b: pd.Series, side="two-sided", note="",
             owns: dict | None = None) -> dict:
    d = (a - b.reindex(a.index)).dropna()
    if owns is not None:
        d = regimes.own_window(d, racer, versus, owns)
    r = stats.mean_test(d.to_numpy(), side=side)
    two = stats.mean_test(d.to_numpy(), side="two-sided")
    return {"family": family, "racer": racer, "versus": versus, "book": book, "side": side, "mean": r["mean"],
            "t": r["t"], "p": r["p"], "p_two_sided": two["p"], "months": r["months"],
            "first_month": str(d.index.min().date()) if len(d) else "", **ewc_bound(r["mean"], r["t"], r["nu"], side),
            "note": note}


def missing_row(family, racer, versus, book, note, side="two-sided") -> dict:
    return {"family": family, "racer": racer, "versus": versus, "book": book, "side": side, "mean": math.nan,
            "t": math.nan, "p": math.nan, "p_two_sided": math.nan, "months": 0, "first_month": "",
            "bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan, "note": note}


def head_to_head_rows(names, monthly: dict, book_m: dict, owns: dict) -> list[dict]:
    rows = []
    for n, base in VARIANT_OF.items():
        if n in names and base in names:
            for book, ser in (("account", monthly), ("research", book_m)):
                if n in ser and base in ser:
                    rows.append(diff_row("exploratory", n, base, book, ser[n], ser[base], note=HEAD_TO_HEAD_NOTE,
                                         owns=owns))
    return rows


def regime_pairs(names, monthly: dict) -> list[tuple[str, str]]:
    pairs = []
    for n in names:
        pairs += [(n, "baseline"), (n, "classic4")]
        if n in ("forest", "mlp") and "linear" in monthly:
            pairs.append((n, "linear"))
        if VARIANT_OF.get(n) in monthly:
            pairs.append((n, VARIANT_OF[n]))
    return pairs


BANNED = ("no edge", "no difference", "no evidence of")
EXPLORATORY_VERDICT = "exploratory: no verdict"


def verdict(row) -> str:
    if row.get("family") == "exploratory":
        return EXPLORATORY_VERDICT
    p = row.get("p_holm")
    short = _is_short(row.get("family"), row.get("months"), row.get("p"))
    flag = row.get("significant")
    if (flag is True or (isinstance(flag, np.bool_) and bool(flag))) and not short \
            and row.get("family") in HOLM_FAMILIES + PREREGISTERED \
            and (p is None or (np.isfinite(float(p)) and float(p) < 0.05)):
        return "significant"
    if p is None or not np.isfinite(float(p)):
        return "not available"
    if float(p) < 0.05 and short:
        return SHORT_VERDICT
    return "not shown at 5% (an effect up to the bound remains possible)"


HOLM_FAMILIES = ("vs_baseline", "vs_classic4", "blend_vs_members", "regime_confirmatory", "ff_alpha")
PREREGISTERED = ("primary", "primary_regime")
EWC_FAMILIES = ("primary", "vs_baseline", "vs_classic4", "blend_vs_members", "ff_alpha")
MIN_NU = 4
SHORT_NOTE = "fewer than 32 months (EWC nu < 4): too little evidence to call it significant; numbers kept for reference"
SHORT_VERDICT = "too few months to call significant (fewer than 32)"


def _is_short(family, months, p) -> bool:
    try:
        m, p = float(months), float(p)
    except (TypeError, ValueError):
        return False
    return family in EWC_FAMILIES and np.isfinite(p) and np.isfinite(m) and m > 0 and stats.ewc_dof(int(m)) < MIN_NU


def too_short(tests: pd.DataFrame) -> pd.Series:
    return pd.Series([_is_short(f, m, p) for f, m, p in zip(tests["family"], tests["months"], tests["p"])],
                     index=tests.index, dtype=bool)


def adjust(tests: pd.DataFrame, floors: dict) -> pd.DataFrame:
    tests = tests.reset_index(drop=True)
    tests["p_holm"] = np.nan
    fam = tests["family"].isin(HOLM_FAMILIES)
    if fam.any():
        tests.loc[fam, "p_holm"] = stats.holm_by_family(tests.loc[fam], floors=floors).to_numpy()
    pre = tests["family"].isin(PREREGISTERED)
    tests.loc[pre, "p_holm"] = tests.loc[pre, "p"]
    short = too_short(tests)
    tests["significant"] = (tests["family"].isin(HOLM_FAMILIES + PREREGISTERED)
                            & (tests["p_holm"] < 0.05) & ~short).astype(bool)
    if short.any():
        tests["note"] = tests["note"].astype(object)
        tests.loc[short, "note"] = [f"{n}; {SHORT_NOTE}" if isinstance(n, str) and n else SHORT_NOTE
                                    for n in tests.loc[short, "note"]]
    order = {f: i for i, f in enumerate(PREREGISTERED + HOLM_FAMILIES + ("exploratory",))}
    tests["_o"] = tests["family"].map(order).fillna(len(order))
    return tests.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


def monthly_of_book(book: pd.DataFrame) -> pd.Series:
    if book is None or not len(book):
        return pd.Series(dtype=float)
    return pd.Series(book["net"].to_numpy(dtype=float), index=factors.month_end(book.index))


def importance_comparison(runs: dict, level: float, block: int, draws: int, seed: int) -> pd.DataFrame:
    rows, drops = [], {}
    for n, r in runs.items():
        im = r["importance_monthly"]
        if not len(im):
            continue
        for lvl in ("family", "feature"):
            g = im[im["level"] == lvl]
            if len(g) < 2:
                continue
            tab = g.pivot_table(index="month", columns="item", values="value", aggfunc="mean").sort_index()
            drops[(n, lvl)] = tab
            iv = explain.mean_interval(tab, level=level, block=block, n_boot=draws, seed=seed)
            for item, x in iv.iterrows():
                rows.append({"kind": "importance", "level": lvl, "racer": n, "other": "", "item": item,
                             "value": x["mean"], "lo": x["lo"], "hi": x["hi"], "months": len(tab),
                             "note": "not distinguishable from zero" if x["zero_inside"] else ""})
    for lvl in ("family", "feature"):
        names = sorted(n for (n, l) in drops if l == lvl)
        for a, b in itertools.combinations(names, 2):
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore")
                    ag = explain.agreement_interval(drops[(a, lvl)], drops[(b, lvl)], level=level, block=block,
                                                    n_boot=draws, seed=seed)
            except (ValueError, IndexError) as e:
                rows.append({"kind": "agreement", "level": lvl, "racer": a, "other": b, "item": "spearman",
                             "value": math.nan, "lo": math.nan, "hi": math.nan, "months": 0, "note": str(e)[:80]})
                continue
            rows.append({"kind": "agreement", "level": lvl, "racer": a, "other": b, "item": "spearman",
                         "value": ag["spearman"], "lo": ag["lo"], "hi": ag["hi"], "months": ag["months"],
                         "note": ("undefined: a constant importance vector" if not np.isfinite(ag["spearman"]) else
                                  "not distinguishable from zero" if ag["zero_inside"] else "")})
    top = {}
    for n, r in runs.items():
        im = r["importance"]
        if len(im) and (im["method"] == "permutation_oos").any():
            top[n] = set(im[im["method"] == "permutation_oos"].groupby("feature")["value"].mean().nlargest(5).index)
    for a, b in itertools.combinations(sorted(top), 2):
        rows.append({"kind": "top5_overlap", "level": "feature", "racer": a, "other": b, "item": "top5",
                     "value": float(len(top[a] & top[b])), "lo": math.nan, "hi": math.nan, "months": 0, "note": ""})
    return pd.DataFrame(rows, columns=["kind", "level", "racer", "other", "item", "value", "lo", "hi", "months",
                                       "note"])


PRIMARY_REGIME_WORDING = ("pre-specified on known events (windows chosen after the fact)")
PRIMARY_CAVEAT = ("the one-sided p is the "
                  "test, the two-sided p is for reference only")


def primary_note(fin: dict, racer: str, versus: str, label: str | None) -> str:
    from reports.model_report import pct_plain
    a, b = fin.get(racer, {}), fin.get(versus, {})
    parts = ["pre-registered; " + PRIMARY_CAVEAT,
             f"financial firms: {pct_plain(a.get('picks'))} of {racer}'s picks, {pct_plain(b.get('picks'))} of "
             f"{versus}'s, {pct_plain(b.get('universe'))} of the universe"]
    if label:
        parts.append(label)
    return "; ".join(parts)


def baseline_present(panel: pd.DataFrame, dates, directions: dict | None = None) -> pd.DataFrame:
    from common.contract import DIRECTION, FEATURES
    d = {**DIRECTION, **(directions or {})}
    rows = panel[panel["date"].isin(pd.DatetimeIndex(dates))]
    X = rows[list(FEATURES)].to_numpy(np.float64)
    sign = np.array([d[f] for f in FEATURES])
    used = sign != 0
    oriented = np.where(sign[used] > 0, X[:, used], 1.0 - X[:, used])
    present = X[:, used] != 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(present.any(axis=1), (oriented * present).sum(axis=1) / present.sum(axis=1), 0.5)
    return pd.DataFrame({"date": rows["date"].to_numpy(), "ticker": rows["ticker"].to_numpy(), "score": score})


def break_even_rows(open_adj, close_adj, preds, racer_names, top_q, min_names, capital, owns) -> list[dict]:
    out = []
    base_eq, base_tr = run_account(open_adj, close_adj, picks_from_scores(preds["baseline"], top_q, min_names),
                                   capital, 0.0)
    for n in racer_names:
        if n == "baseline":
            continue
        eq, tr = run_account(open_adj, close_adj, picks_from_scores(preds[n], top_q, min_names), capital, 0.0)
        gross = regimes.own_window((metrics.monthly_returns(eq) - metrics.monthly_returns(base_eq)).dropna(), n,
                                   "baseline", owns)
        to = (tr.set_index("date")["turnover"] - base_tr.set_index("date")["turnover"]).dropna()
        to.index = pd.DatetimeIndex(to.index) + pd.offsets.MonthEnd(0)
        common_months = gross.index.intersection(to.index)
        gross, to = gross.loc[common_months], to.loc[common_months]
        g, d = float(gross.mean()) if len(gross) else math.nan, float(to.mean()) if len(to) else math.nan
        ok = np.isfinite(g) and np.isfinite(d) and g > 0 and d > 0
        out.append({"racer": n, "bps": "break-even vs baseline", "break_even_bps": 1e4 * g / d if ok else "n/a",
                    "gross_diff_0bps": g, "turnover_diff": d, "months": int(len(gross)),
                    "first_month": str(gross.index.min().date()) if len(gross) else "",
                    "note": "report-only: no setting may change because of it"})
    return out


def compounded_break_even(curves: dict, racer_names, owns: dict | None) -> dict:
    costs = sorted({c for (_, c) in curves})
    out = {}
    for n in racer_names:
        if n == "baseline":
            continue
        pts, g, ruined = [], [], False
        for c in costs:
            if (n, c) not in curves or ("baseline", c) not in curves:
                continue
            ra, rb = metrics.monthly_returns(curves[(n, c)]), metrics.monthly_returns(curves[("baseline", c)])
            if (1.0 + ra <= 0).any() or (1.0 + rb <= 0).any():
                ruined = True
                break
            lr = (np.log1p(ra) - np.log1p(rb)).dropna()
            lr = regimes.own_window(lr, n, "baseline", owns)
            if len(lr):
                pts.append(c)
                g.append(float(lr.sum()))
        if ruined or not pts or g[0] <= 0:
            out[n] = "n/a"
            continue
        out[n] = f"> {pts[-1]:g}"
        for (c0, g0), (c1, g1) in zip(zip(pts, g), zip(pts[1:], g[1:])):
            if g0 > 0 >= g1:
                out[n] = float(c0 + (c1 - c0) * g0 / (g0 - g1))
                break
    return out


def arena_inputs(runs: dict, data: dict, race_cfg: dict, profile: str, root: Path) -> SimpleNamespace:
    a = SimpleNamespace(runs=runs, data=data, race_cfg=race_cfg, profile=profile, root=root, notes=[])
    a.panel = data["panel"].copy()
    a.panel["date"] = pd.to_datetime(a.panel["date"])
    prices = data["prices"]
    a.open_adj, a.close_adj = prices["open_adj"], prices["close_adj"]
    a.close_raw = prices["close"] if isinstance(prices.get("close"), pd.DataFrame) else a.close_adj
    a.dates = sorted(pd.to_datetime(next(iter(runs.values()))["preds"]["date"].unique()))
    a.open_adj, a.close_adj = a.open_adj.loc[:a.dates[-1]], a.close_adj.loc[:a.dates[-1]]
    a.close_raw = a.close_raw.loc[:a.dates[-1]]
    a.port = race_cfg.get("portfolio", {})
    a.top_q = float(a.port.get("top_quantile", 0.20))
    a.min_names = int(race_cfg.get(profile, {}).get("min_names", a.port.get("min_names", 20))) if profile != "full" \
        else int(a.port.get("min_names", 20))
    a.capital, a.cost = float(race_cfg.get("capital", 1_000_000)), float(a.port.get("cost_bps_one_way", 10))
    a.rf = metrics.rf_daily_from_irx(a.close_raw["^IRX"]) if "^IRX" in a.close_raw else None
    if profile != "full":
        for r in runs.values():
            im = r["importance_monthly"]
            if len(im):
                r["importance_monthly"] = im[pd.to_datetime(im["month"]) <= a.dates[-1]]
    return a


def arena_predictions(a: SimpleNamespace) -> None:
    a.preds = {n: r["preds"].assign(date=pd.to_datetime(r["preds"]["date"])) for n, r in a.runs.items()}
    a.members = list(a.race_cfg.get("blend", {}).get("members", []))
    a.blend_ok = bool(a.members) and all(m in a.preds for m in a.members)
    if a.blend_ok:
        a.preds["blend"] = make_blend(a.preds, a.members)
    else:
        a.notes.append(f"blend not raced: its members {a.members} are not all loaded")
    if "baseline" not in a.preds:
        a.preds["baseline"] = metrics.baseline_predictions(a.panel, a.dates, a.race_cfg.get("baseline_directions"))
    classic = factors.classic_scores(a.panel[a.panel["date"].isin(a.dates)])
    for c in CLASSIC_BOOKS:
        a.preds[c] = factors.as_predictions(classic, c)
    a.preds["baseline_present"] = baseline_present(a.panel, a.dates, a.race_cfg.get("baseline_directions"))


def arena_race(a: SimpleNamespace) -> None:
    a.accounts, a.trades, a.books, picks_of = {}, {}, {}, {}
    for n, p in a.preds.items():
        picks_of[n] = picks_from_scores(p, a.top_q, a.min_names)
        a.accounts[n], a.trades[n] = run_account(a.open_adj, a.close_adj, picks_of[n], a.capital, a.cost)
        a.books[n] = research_book(a.open_adj, a.close_adj, p, a.top_q, a.cost)
    fin_flag, a.fin_source = financial_flag(a.panel)
    a.fin = {n: financial_shares(a.panel, pk) for n, pk in picks_of.items()}
    a.ex_fin = {}
    if fin_flag is not None and a.blend_ok:
        keep = a.panel.loc[~fin_flag, ["date", "ticker"]]
        for n in ("blend", "baseline"):
            p = a.preds[n].merge(keep, on=["date", "ticker"])
            a.ex_fin[n] = run_account(a.open_adj, a.close_adj, picks_from_scores(p, a.top_q, a.min_names), a.capital,
                                      a.cost)[0]
    a.accounts["equal_weight"], a.trades["equal_weight"] = run_account(
        a.open_adj, a.close_adj, metrics.members_picks(a.panel, a.dates), a.capital, a.cost)
    start = a.dates[0]
    a.curves_bh = {}
    for sym, key in (("SPY", "spy"), ("RSP", "rsp")):
        if sym in a.close_adj and a.close_adj[sym].notna().any():
            a.curves_bh[key] = metrics.buy_and_hold(a.close_adj[sym], start, a.capital,
                                                    a.open_adj[sym] if sym in a.open_adj else None)
        else:
            a.notes.append(f"{sym} buy-and-hold not raced: no {sym} prices in the data")
    a.replica, _ = run_account(a.open_adj, a.close_adj, {t: v for t, v in metrics.members_picks(a.panel, a.dates).items()
                                                         if t in set(replica_dates(a.dates))}, a.capital, 0.0)
    a.gap = survivorship_gap(a.replica, a.close_adj["RSP"] if "RSP" in a.close_adj else None,
                             a.race_cfg.get("rsp_expense_ratio") or [])
    a.racer_names = list(a.runs) + (["blend"] if a.blend_ok else [])
    a.model_racers = [n for n in a.racer_names if n != "baseline"]
    owns = {n: own_from(r["log"]) for n, r in a.runs.items()}
    if a.blend_ok:
        firsts = [owns.get(m) for m in a.members if owns.get(m) is not None]
        owns["blend"] = max(firsts) if firsts else None
    owns["baseline"] = a.dates[0]
    a.owns = {k: v for k, v in owns.items() if v is not None}
    a.label = survivorship_label(a.data.get("coverage"))
    a.spy_eq = a.curves_bh.get("spy")
    a.monthly = {n: metrics.monthly_returns(e) for n, e in {**a.accounts, **a.curves_bh, "rsp_replica": a.replica}.items()}
    a.book_m = {n: monthly_of_book(b) for n, b in a.books.items()}


def arena_leaderboard(a: SimpleNamespace) -> None:
    accounts, trades, books, monthly, fin = a.accounts, a.trades, a.books, a.monthly, a.fin
    lb = []
    for n in a.racer_names + ["baseline", *CLASSIC_BOOKS, "equal_weight", "spy", "rsp", "rsp_replica"]:
        if n in a.curves_bh or n == "rsp_replica":
            eq = a.curves_bh[n] if n in a.curves_bh else a.replica
            tr = pd.DataFrame({"turnover": [np.nan], "cost": [0.0]})
            card = metrics.scorecard(eq, tr, a.spy_eq, a.rf, None, accounts["baseline"])
        elif n in accounts:
            card = metrics.scorecard(accounts[n], trades[n], a.spy_eq, a.rf, books.get(n), accounts["baseline"])
        else:
            continue
        if any(r["name"] == n for r in lb):
            continue
        c4 = (monthly[n] - monthly["classic4"].reindex(monthly[n].index)).dropna()
        c4 = regimes.own_window(c4, n, "classic4", a.owns)
        t4 = stats.mean_test(c4.to_numpy())
        kind = "racer" if n in a.runs else ("blend" if n == "blend" else "yardstick")
        fs = fin.get(n, {})
        lb.append({"name": n, "kind": kind, **{k: card[k] for k in metrics.STEP9}, **{k: card[k] for k in metrics.BOOK_KEYS},
                   "final_value": card["final_value"], "calmar": card["calmar"], "total_costs": card["total_costs"],
                   "sortino": card["sortino"], "book_sortino": card["book_sortino"],
                   "annual_one_way_turnover": card["annual_one_way_turnover"],
                   "share_months_beat_spy": card["share_months_beat_spy"],
                   "information_ratio": card["information_ratio"], "beta_vs_spy": card["beta_vs_spy"],
                   "worst_month": card["worst_month"], "return_2020": card["return_2020"],
                   "return_2022": card["return_2022"], "vs_baseline_mean": card["vs_baseline_mean"],
                   "vs_baseline_p": card["vs_baseline_p"], "vs_classic4_mean": t4["mean"], "vs_classic4_p": t4["p"],
                   "financial_share_picks": fs.get("picks"), "financial_share_universe": fs.get("universe")})
    if "baseline_present" in accounts:
        card = metrics.scorecard(accounts["baseline_present"], trades["baseline_present"], a.spy_eq, a.rf,
                                 books["baseline_present"], accounts["baseline"])
        fs = fin.get("baseline_present", {})
        lb.append({"name": "baseline_present", "kind": "exploratory yardstick",
                   **{k: card[k] for k in metrics.STEP9}, **{k: card[k] for k in metrics.BOOK_KEYS},
                   "final_value": card["final_value"], "sortino": card["sortino"], "book_sortino": card["book_sortino"],
                   "financial_share_picks": fs.get("picks"),
                   "financial_share_universe": fs.get("universe")})
    a.leaderboard = pd.DataFrame(lb)
    a.leaderboard["universe_label"] = a.label or ""


def arena_comparisons(a: SimpleNamespace) -> None:
    rows, monthly, book_m, owns, fin = [], a.monthly, a.book_m, a.owns, a.fin
    pt = a.race_cfg.get("primary_test", {})
    pr, pv, pb = pt.get("racer"), pt.get("versus"), pt.get("book", "account")
    series = monthly if pb == "account" else book_m
    if pr in series and pv in series:
        rows.append(diff_row("primary", pr, pv, pb, series[pr], series[pv], pt.get("side", "greater"),
                             primary_note(fin, pr, pv, a.label), owns))
    else:
        rows.append(missing_row("primary", pr, pv, pb, primary_note(fin, pr, pv, a.label)
                                + f"; not available: {pr} or {pv} not raced", pt.get("side", "greater")))
    for n in a.model_racers:
        for book, ser in (("account", monthly), ("research", book_m)):
            rows.append(diff_row("vs_baseline", n, "baseline", book, ser[n], ser["baseline"], owns=owns))
            rows.append(diff_row("vs_classic4", n, "classic4", book, ser[n], ser["classic4"], owns=owns))
    if a.blend_ok:
        for m in a.members:
            for book, ser in (("account", monthly), ("research", book_m)):
                rows.append(diff_row("blend_vs_members", "blend", m, book, ser["blend"], ser[m], "greater", owns=owns))
    for n in a.model_racers:
        rows.append(diff_row("exploratory", n, "baseline_present", "account", monthly[n], monthly["baseline_present"],
                             note="exploratory yardstick baseline_present; raw p only",
                             owns=owns))
    if a.ex_fin:
        rows.append(diff_row("exploratory", "blend", "baseline ex-financials", "account",
                             metrics.monthly_returns(a.ex_fin["blend"]), metrics.monthly_returns(a.ex_fin["baseline"]),
                             note="blend vs baseline, financial firms excluded from both; raw p only",
                             owns={"blend": owns.get("blend"), "baseline ex-financials": a.dates[0]}))
    rows += head_to_head_rows(a.model_racers, monthly, book_m, owns)
    french, fnotes = load_french(data_folder(a.profile, a.root) / "cache" / "french")
    rows += ff_alphas({n: book_m[n] for n in a.model_racers}, french, fnotes, owns)
    a.ff = factors.ff_check({c: book_m[c] for c in CLASSIC_BOOKS if len(book_m[c])}, french)
    if fnotes:
        a.ff["note"] = ["; ".join([x] + fnotes) if x else "; ".join(fnotes) for x in a.ff["note"]]
    a.rows = rows


def arena_regimes(a: SimpleNamespace) -> None:
    rows, monthly, book_m, owns = a.rows, a.monthly, a.book_m, a.owns
    spy_close = a.close_raw["SPY"] if "SPY" in a.close_raw else a.close_adj["SPY"] if "SPY" in a.close_adj else None
    vix = a.close_raw["^VIX"] if "^VIX" in a.close_raw else None
    pairs = regime_pairs(a.model_racers, monthly)
    reg_tables, conc_tables = [], []
    for book, ser in (("account", monthly), ("research", book_m)):
        ret = pd.DataFrame({k: v for k, v in ser.items() if len(v)})
        if not len(ret):
            continue
        schemes = {"windows": regimes.window_labels(ret.index), "years": regimes.year_labels(ret.index)}
        if spy_close is not None:
            schemes["stress"] = regimes.stress_labels(a.dates, spy_close, vix)
        t, c = regimes.regime_report(ret, pairs, schemes, book, owns)
        reg_tables.append(t)
        conc_tables.append(c)
    reg = pd.concat(reg_tables, ignore_index=True) if reg_tables else pd.DataFrame()
    a.reg, a.conc = reg, (pd.concat(conc_tables, ignore_index=True) if conc_tables else pd.DataFrame())
    a.floors = {}
    if len(reg):
        tests_reg = reg.drop_duplicates(["book", "model", "versus", "scheme"])
        prt = a.race_cfg.get("primary_regime_test", {})
        fam_cfg = a.race_cfg.get("regime_family", {})
        conf_keys = {(m, fam_cfg.get("versus", "baseline"), fam_cfg.get("book", "account"), fam_cfg.get("scheme", "windows"))
                     for m in fam_cfg.get("racers", [])}
        prim_key = (prt.get("racer"), prt.get("versus"), prt.get("book"), prt.get("scheme"))
        T = 0
        for _, x in tests_reg.iterrows():
            key = (x["model"], x["versus"], x["book"], x["scheme"])
            months = int(reg[(reg["book"] == x["book"]) & (reg["model"] == x["model"]) & (reg["versus"] == x["versus"])
                             & (reg["scheme"] == x["scheme"])]["months"].sum())
            fam = "primary_regime" if key == prim_key else ("regime_confirmatory" if key in conf_keys else "exploratory")
            if fam == "regime_confirmatory":
                T = max(T, months)
            if fam == "primary_regime":
                st = tests_reg[(tests_reg["book"] == x["book"]) & (tests_reg["model"] == x["model"])
                               & (tests_reg["versus"] == x["versus"]) & (tests_reg["scheme"] == "stress")]
                stress_p = float(st["p_equal"].iloc[0]) if len(st) else math.nan
                note = (f"{PRIMARY_REGIME_WORDING}; stress scheme p_equal (ex-ante) = "
                        + ("n/a" if not np.isfinite(stress_p) else f"{stress_p:.4g}"))
            elif fam == "exploratory":
                note = "exploratory p (not adjusted; never called significant)"
            else:
                note = "circular-shift p; floor 1/T"
            rows.append({"family": fam, "racer": x["model"], "versus": x["versus"], "book": x["book"],
                         "side": f"regimes:{x['scheme']}", "mean": math.nan, "t": math.nan, "p": x["p_equal"],
                         "p_two_sided": math.nan, "months": months,
                         "first_month": str(regimes.first_own_month(x["model"], x["versus"], owns).date())
                         if regimes.first_own_month(x["model"], x["versus"], owns) is not None else "",
                         "bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan, "note": note})
        if T:
            a.floors["regime_confirmatory"] = 1.0 / T
    if not any(r["family"] == "primary_regime" for r in rows):
        prt = a.race_cfg.get("primary_regime_test", {})
        rows.append(missing_row("primary_regime", prt.get("racer"), prt.get("versus"), prt.get("book"),
                                f"{PRIMARY_REGIME_WORDING}; not available in this arena", f"regimes:{prt.get('scheme')}"))


def arena_adjust(a: SimpleNamespace) -> None:
    a.tests = adjust(pd.DataFrame(a.rows), a.floors)
    a.tests["verdict"] = [verdict(r) for r in a.tests.to_dict("records")]
    acct = a.tests[(a.tests["family"] == "vs_baseline") & (a.tests["book"] == "account")].set_index("racer")
    lb = a.leaderboard
    for col_lb, col_t in (("vs_baseline_mean", "mean"), ("vs_baseline_p", "p"), ("vs_baseline_bound_lo", "bound_lo"),
                          ("vs_baseline_bound_hi", "bound_hi"), ("vs_baseline_mde", "mde"),
                          ("vs_baseline_months", "months")):
        lb[col_lb] = [acct[col_t].get(n, lb.loc[i, col_lb] if col_lb in lb else math.nan)
                      for i, n in zip(lb.index, lb["name"])]


def arena_costs(a: SimpleNamespace) -> None:
    cs, curves = [], {}
    for bps in a.port.get("cost_sensitivity_bps", [0, 10, 50]):
        for n in a.racer_names + ["baseline"]:
            if n in [r["racer"] for r in cs if r["bps"] == bps]:
                continue
            eq, tr = run_account(a.open_adj, a.close_adj, picks_from_scores(a.preds[n], a.top_q, a.min_names),
                                 a.capital, float(bps))
            curves[(n, float(bps))] = eq
            s = summary(eq, tr, a.rf)
            cs.append({"racer": n, "bps": bps, "final_value": s["final_value"], "cagr": s["cagr"],
                       "sharpe": s["sharpe"], "sortino": s["sortino"], "total_costs": s["total_costs"]})
    comp = compounded_break_even(curves, a.racer_names, a.owns)
    be = break_even_rows(a.open_adj, a.close_adj, a.preds, a.racer_names, a.top_q, a.min_names, a.capital, a.owns)
    for row in be:
        row["break_even_bps_compounded"] = comp.get(row["racer"], "n/a")
    cs += be
    a.cost_table = pd.DataFrame(cs)


SHARPE_NOTE = "exploratory: raw p only, no Holm adjustment, never called significant"


def monthly_rf(rf_daily: pd.Series | None, months, days=None) -> pd.Series:
    idx = factors.month_end(months)
    if rf_daily is None or not len(rf_daily):
        return pd.Series(0.0, index=idx)
    r = pd.Series(rf_daily, dtype=float)
    r = r.dropna() if days is None else r.reindex(pd.DatetimeIndex(days)).fillna(0.0)
    by_month = (1.0 + r).groupby(factors.month_end(r.index)).prod() - 1.0
    return by_month.reindex(idx).fillna(0.0)


def sharpe_series(a: SimpleNamespace) -> dict[str, dict[str, pd.Series]]:
    curves = {**a.accounts, **a.curves_bh, "rsp_replica": a.replica}
    order = a.racer_names + ["baseline", *CLASSIC_BOOKS, "equal_weight", "spy", "rsp", "rsp_replica", "baseline_present"]
    rank = {n: i for i, n in enumerate(dict.fromkeys(order))}
    acct = {}
    for n, m in sorted(a.monthly.items(), key=lambda kv: rank.get(kv[0], len(rank))):
        if len(m):
            days = curves[n].index[1:] if n in curves else None
            acct[n] = pd.Series(m.to_numpy(dtype=float) - monthly_rf(a.rf, m.index, days).to_numpy(), index=m.index)
    book = {n: m for n, m in sorted(a.book_m.items(), key=lambda kv: rank.get(kv[0], len(rank))) if len(m)}
    return {"account": acct, "research": book}


def _sharpe_kind(a: SimpleNamespace, n: str) -> str:
    if n == "blend":
        return "blend"
    if n in a.runs:
        return "racer"
    return "exploratory yardstick" if n == "baseline_present" else "yardstick"


def arena_sharpe(a: SimpleNamespace) -> None:
    rows, tests = [], []
    for book, series in sharpe_series(a).items():
        stats_of = {n: sharpe.describe(s.to_numpy(dtype=float), 12) for n, s in series.items()}
        models = [n for n in a.model_racers if n in stats_of]
        sr0 = sharpe.expected_max_sharpe([stats_of[n]["sr"] for n in models])
        trials = int(np.isfinite([stats_of[n]["sr"] for n in models]).sum()) if models else 0
        for n, d in stats_of.items():
            s = series[n].dropna()
            counted = n in models and bool(np.isfinite(d["sr"]))
            rows.append({"book": book, "name": n, "kind": _sharpe_kind(a, n), "months": d["months"],
                         "first_month": str(s.index.min().date()) if len(s) else "", "sharpe": d["sharpe"],
                         "se": d["se"], "lo": d["lo"], "hi": d["hi"], "nu": d["nu"], "sortino_monthly": d["sortino"],
                         "skew": d["skew"], "kurtosis": d["kurtosis"], "ac1": d["ac1"], "psr0": d["psr0"],
                         "dsr": sharpe.probabilistic_sharpe(d["sr"], d["months"], d["skew"], d["kurtosis"], sr0)
                         if counted else math.nan,
                         "sr0": sr0 * math.sqrt(12) if counted else math.nan, "trials": trials if counted else 0})
        if "baseline" not in series:
            continue
        for n in models:
            x = regimes.own_window(series[n], n, "baseline", a.owns)
            y = regimes.own_window(series["baseline"], n, "baseline", a.owns)
            both = pd.concat([x.rename("a"), y.rename("b")], axis=1, join="inner").dropna()
            t = sharpe.sharpe_difference(both["a"].to_numpy(), both["b"].to_numpy(), 12)
            tests.append({"book": book, "racer": n, "versus": "baseline", "months": t["months"],
                          "first_month": str(both.index.min().date()) if len(both) else "",
                          "sharpe_racer": t["sharpe_a"], "sharpe_versus": t["sharpe_b"], "diff": t["diff"],
                          "se": t["se"], "t": t["t"], "p": t["p"], "lo": t["lo"], "hi": t["hi"], "nu": t["nu"],
                          "note": SHARPE_NOTE, "verdict": EXPLORATORY_VERDICT})
    a.sharpe = pd.DataFrame(rows, columns=["book", "name", "kind", "months", "first_month", "sharpe", "se", "lo", "hi",
                                           "nu", "sortino_monthly", "skew", "kurtosis", "ac1", "psr0", "dsr", "sr0",
                                           "trials"])
    a.sharpe_tests = pd.DataFrame(tests, columns=["book", "racer", "versus", "months", "first_month", "sharpe_racer",
                                                  "sharpe_versus", "diff", "se", "t", "p", "lo", "hi", "nu", "note",
                                                  "verdict"])


def run_arena(runs: dict, data: dict, race_cfg: dict, profile: str, root: Path = Path(".")) -> dict:
    a = arena_inputs(runs, data, race_cfg, profile, root)
    arena_predictions(a)
    arena_race(a)
    arena_leaderboard(a)
    arena_comparisons(a)
    arena_regimes(a)
    arena_adjust(a)
    arena_costs(a)
    arena_sharpe(a)
    ex = race_cfg.get("explain", {})
    imp = importance_comparison(runs, float(ex.get("interval_level", 0.90)), int(ex.get("interval_block_months", 12)),
                                int(ex.get("interval_draws", 2000)), int(race_cfg.get("seed", 0)))
    return {"leaderboard": a.leaderboard, "tests": a.tests, "regimes": a.reg, "concentration": a.conc, "ff_check": a.ff,
            "cost": a.cost_table, "importance": imp, "gap": a.gap, "notes": a.notes, "accounts": a.accounts,
            "curves_bh": a.curves_bh, "replica": a.replica, "books": a.books, "monthly": a.monthly,
            "book_monthly": a.book_m, "runs": runs, "racers": a.racer_names,
            "members": a.members if a.blend_ok else [], "dates": a.dates,
            "coverage_label": survivorship_label(data.get("coverage")), "floors": a.floors, "preds": a.preds,
            "rf": a.rf, "open_adj": a.open_adj, "close_adj": a.close_adj, "top_q": a.top_q, "min_names": a.min_names,
            "capital": a.capital, "financial": a.fin, "financial_source": a.fin_source,
            "sharpe": a.sharpe, "sharpe_tests": a.sharpe_tests}
