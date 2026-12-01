from __future__ import annotations

import itertools
import math
import warnings
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from common import explain, factors, metrics, regimes, security, sharpe, stats
from common.reportkit import VARIANT_OF
from common.simulator import HedgePlan, picks_from_scores, research_book, run_account, summary
from common.walkforward import account_end
from reports import arena_report
from reports.model_report import survivorship_label
from reports.runinfo import data_folder, financial_flag, financial_shares

CLASSIC_BOOKS = ("value", "size", "momentum", "quality", "classic4")
FRENCH_FILES = {"ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip", "mom": "F-F_Momentum_Factor_CSV.zip"}
FF_FACTORS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
HEAD_TO_HEAD_NOTE = "exploratory head-to-head: variant vs its base model; raw p only, no Holm"
GAP_LABEL = ("estimated survivorship gap: universe replica minus RSP before its fee; it also contains companies "
             "missing from the data and index-change timing")


class ArenaRefused(ValueError):
    pass


HEDGE_NOTE = ("{names} hold cash and a SPY short set by the market-mood model: their accounts are not "
              "always fully invested; the hedge-effect table shows the same picks fully invested")
HEDGE_NO_IRX_NOTE = "^IRX (T-bill rate) not in the data: the cash of {names} earns 0"
MEMBER_HEDGE_NOTE = "; the blend is traded fully invested, this member holds cash and a SPY short"


def check_hedge_fee(runs: dict, race_cfg: dict) -> None:
    fee = float((race_cfg.get("portfolio") or {}).get("borrow_fee_bps_year", 25.0))
    for n, r in runs.items():
        block = (r.get("meta") or {}).get("hedge")
        if not block:
            continue
        got = block.get("borrow_fee_bps_year")
        try:
            same = abs(float(got) - fee) <= 1e-12
        except (TypeError, ValueError):
            same = False
        if not same:
            raise ArenaRefused(f"{n}: its run paid a SPY borrow fee of {got!r} bp a year, the race settings say "
                               f"{fee:g}: re-run that racer")


def hedge_plan_from_table(table: pd.DataFrame, fee: float) -> HedgePlan:
    when = [pd.Timestamp(t) for t in table["date"]]
    return HedgePlan({t: (float(s), float(h)) for t, s, h in zip(when, table["invested"], table["spy_short"])},
                     {t: float(y) for t, y in zip(when, table["cash_yield"])}, float(fee))


RESERVED_NAMES = ("blend", "value", "size", "momentum", "quality", "classic4", "baseline_present", "equal_weight",
                  "spy", "rsp", "rsp_replica")


def empty_runs(runs: dict) -> list[str]:
    out = []
    for n, r in runs.items():
        p = r["preds"]
        if not len(p) or "score" not in p or "date" not in p or not pd.to_datetime(p["date"]).notna().any():
            out.append(f"{n} has no scores at all: its predictions.csv.gz is empty or damaged; re-run "
                       f"that racer")
    return out


def unscored_months(runs: dict) -> list[str]:
    out = empty_runs(runs)
    for n, r in runs.items():
        p = r["preds"]
        if not len(p) or "score" not in p or "date" not in p:
            continue
        scored = pd.Series(np.isfinite(pd.to_numeric(p["score"], errors="coerce").to_numpy(dtype=float)),
                           index=pd.DatetimeIndex(pd.to_datetime(p["date"]))).groupby(level=0).any()
        bad = [d for d, ok in scored.items() if not ok]
        if bad:
            k = len(bad) - 1
            more = f" and {k} more month{'s' if k > 1 else ''}" if k else ""
            out.append(f"{n} gave no score at all on {pd.Timestamp(bad[0]).date()}{more}: its predictions.csv.gz is "
                       f"damaged or incomplete; re-run that racer")
    return out


def check_race_inputs(a: SimpleNamespace) -> None:
    if len(a.dates) < 2:
        when = pd.Timestamp(a.dates[0]).date() if len(a.dates) else "none"
        raise ArenaRefused(f"the race has only one decision month ({when}): the arena needs at least two decisions "
                           "(one finished month)")
    months = set(pd.DatetimeIndex(a.panel["date"].unique()))
    off = [d for d in a.dates if pd.Timestamp(d) not in months]
    if off:
        raise ArenaRefused(f"{len(off)} of the racers' {len(a.dates)} decision dates are not months of the loaded "
                           f"panel (first: {pd.Timestamp(off[0]).date()}): these runs were made on another data "
                           "build; re-run the racers on the current data")
    clash = [n for n in a.runs if n in RESERVED_NAMES]
    if clash:
        raise ArenaRefused("a racer may not be named like a yardstick or the blend: " + ", ".join(clash)
                           + "; rename the racer's folder")
    bad = unscored_months(a.runs)
    if bad:
        raise ArenaRefused("the arena refuses to compare these runs: " + "; ".join(bad))


def check_blend(a: SimpleNamespace) -> None:
    if not a.blend_ok:
        return
    have = set(pd.DatetimeIndex(a.preds["blend"]["date"].unique()))
    hole = [d for d in a.dates if pd.Timestamp(d) not in have]
    if hole:
        raise ArenaRefused(f"blend: no stock was scored by every member on {pd.Timestamp(hole[0]).date()}: the blend "
                           "cannot be traded that month")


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
        except (ValueError, security.UnsafeInput, OSError, zipfile.BadZipFile, zlib.error, EOFError) as e:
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
        alpha, t = float(fit["coef"][0]), float(fit["t"][0])
        rows.append(base | {"mean": alpha, "t": t, "p": float(fit["p"][0]), "months": len(both),
                            **ewc_bound(alpha, t, int(fit["nu"]), "two-sided"), "note": "alpha per month"})
    return rows


def ewc_bound(mean: float, t: float, nu: int, side: str) -> dict:
    from scipy import stats as st
    out = {"bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan}
    if not (nu and np.isfinite(mean) and np.isfinite(t) and t != 0):
        return out
    se = abs(mean / t)
    q95 = float(st.t.ppf(0.95, nu))
    out["bound_lo"], out["bound_hi"] = mean - q95 * se, mean + q95 * se
    q_test = q95 if side in ("greater", "less") else float(st.t.ppf(0.975, nu))
    out["mde"] = (q_test + float(st.t.ppf(0.80, nu))) * se
    return out


def join_note(note: str, more: str) -> str:
    return f"{note}; {more}" if note else more


def no_p_reason(racer: str, versus: str, d: np.ndarray, idle: dict | None = None) -> str:
    for name in (racer, versus):
        if idle and name in idle:
            return f"not available: {idle[name]}"
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 12:
        return f"not available: {d.size} months in the test's window; a test needs at least 12"
    if np.ptp(d) == 0 or np.all(np.abs(d) < 1e-12):
        return f"not available: {racer} and {versus} earned the same every month (nothing to test)"
    return "not available: the test statistic is undefined"


def diff_row(family, racer, versus, book, a: pd.Series, b: pd.Series, side="two-sided", note="",
             owns: dict | None = None, idle: dict | None = None) -> dict:
    d = (a - b.reindex(a.index)).dropna()
    if owns is not None:
        d = regimes.own_window(d, racer, versus, owns)
    r = stats.mean_test(d.to_numpy(), side=side)
    two = stats.mean_test(d.to_numpy(), side="two-sided")
    if not np.isfinite(r["p"]):
        note = join_note(note, no_p_reason(racer, versus, d.to_numpy(), idle))
    return {"family": family, "racer": racer, "versus": versus, "book": book, "side": side, "mean": r["mean"],
            "t": r["t"], "p": r["p"], "p_two_sided": two["p"], "months": r["months"],
            "first_month": str(d.index.min().date()) if len(d) else "", **ewc_bound(r["mean"], r["t"], r["nu"], side),
            "note": note}


def missing_row(family, racer, versus, book, note, side="two-sided") -> dict:
    return {"family": family, "racer": racer, "versus": versus, "book": book, "side": side, "mean": math.nan,
            "t": math.nan, "p": math.nan, "p_two_sided": math.nan, "months": 0, "first_month": "",
            "bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan, "note": note}


def head_to_head_rows(names, monthly: dict, book_m: dict, owns: dict, idle: dict | None = None) -> list[dict]:
    rows = []
    for n, base in VARIANT_OF.items():
        if n in names and base in names:
            for book, ser in (("account", monthly), ("research", book_m)):
                if n in ser and base in ser:
                    rows.append(diff_row("exploratory", n, base, book, ser[n], ser[base], note=HEAD_TO_HEAD_NOTE,
                                         owns=owns, idle=idle))
    return rows


def regime_pairs(names, monthly: dict) -> list[tuple[str, str]]:
    pairs = []
    for n in names:
        pairs += [(n, "baseline"), (n, "classic4")]
        if "spy" in monthly and len(monthly["spy"]):
            pairs.append((n, "spy"))
        if n in ("forest", "mlp") and "linear" in monthly:
            pairs.append((n, "linear"))
        if VARIANT_OF.get(n) in monthly:
            pairs.append((n, VARIANT_OF[n]))
    return pairs


BANNED = ("no edge", "no difference", "no evidence of")
EXPLORATORY_VERDICT = "exploratory: no verdict"
NOT_SHOWN_VERDICT = "not shown at 5% (an effect up to the bound remains possible)"
NO_BOUND_VERDICT = "not shown at 5% (this test has no bound; an effect remains possible)"
SIDE_POSITIVE = "significant on the positive side (above zero)"
SIDE_NEGATIVE = "significant on the negative side (below zero)"
BOUND_BELOW_ZERO = "The bound is below zero: even the most favourable reading of these months is a shortfall."


def _finite_number(x) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return False
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def verdict(row) -> str:
    if row.get("family") == "exploratory":
        return EXPLORATORY_VERDICT
    p = row.get("p_holm")
    short = _is_short(row.get("family"), row.get("months"), row.get("p"))
    flag = row.get("significant")
    if (flag is True or (isinstance(flag, np.bool_) and bool(flag))) and not short \
            and row.get("family") in HOLM_FAMILIES \
            and (p is None or (np.isfinite(float(p)) and float(p) < 0.05)):
        return "significant"
    if p is None or not np.isfinite(float(p)):
        return "not available"
    if float(p) < 0.05 and short:
        return SHORT_VERDICT
    if (row.get("family") in HOLM_FAMILIES and str(row.get("side", "")).startswith("regimes:")
            and not _finite_number(row.get("bound_hi"))):
        return NO_BOUND_VERDICT
    return NOT_SHOWN_VERDICT


MAIN_FAMILIES = ("vs_spy",)
SECOND_FAMILIES = ("vs_baseline",)
QUESTION_FAMILIES = MAIN_FAMILIES + SECOND_FAMILIES
MAIN_VERSUS, SECOND_VERSUS = ("spy",), ("baseline",)
REGIME_FAMILIES = ("regime_confirmatory_spy", "regime_confirmatory")
HOLM_FAMILIES = QUESTION_FAMILIES + REGIME_FAMILIES + ("ff_alpha",)
EWC_FAMILIES = QUESTION_FAMILIES + ("ff_alpha",)


def regime_family_name(versus: str) -> str:
    return "regime_confirmatory" if versus == "baseline" else f"regime_confirmatory_{versus}"


MAIN_CAVEAT = ("pre-registered before any run on the real data set, but after the "
               "race period was known, as two tests per model (against the baseline and against "
               "SPY); " + arena_report.PRACTICE_RUNS + "; " + arena_report.SPY_MAIN_CHANGE + "; the one-sided p is "
               "the test, the two-sided p is for reference only")
SHOWN_NOTE = ("shown beside the two questions, not part of either: raw one-sided p only, "
              "no Holm, no verdict")
WINDOWS_WORDING = "windows pre-specified on known events (chosen after the fact)"
TEST_COLUMNS = ("family", "racer", "versus", "book", "side", "mean", "t", "p", "p_two_sided", "months", "first_month",
                "bound_lo", "bound_hi", "mde", "note", "p_holm", "significant", "verdict")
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


def unreachable_families(tests: pd.DataFrame, floors: dict | None, level: float = 0.05) -> dict[str, str]:
    out = {}
    if not len(tests):
        return out
    for fam, floor in (floors or {}).items():
        if fam not in HOLM_FAMILIES or not floor:
            continue
        p = pd.to_numeric(tests.loc[tests["family"] == fam, "p"], errors="coerce").to_numpy(dtype=float)
        m = int(np.isfinite(p).sum())
        if m and m * floor >= level - 1e-12:
            most = int(np.ceil((level - 1e-12) / floor)) - 1
            out[fam] = (f"{m} regime test(s) whose p cannot fall below 1/T = {floor:.4f} can never reach an adjusted "
                        f"{level:g} (at most {most} could); the raw p is kept for reference")
    return out


def adjust(tests: pd.DataFrame, floors: dict) -> pd.DataFrame:
    tests = tests.reset_index(drop=True)
    if not len(tests):
        return tests
    tests["p_holm"] = np.nan
    blocked = unreachable_families(tests, floors)
    fam = tests["family"].isin(HOLM_FAMILIES) & ~tests["family"].isin(list(blocked))
    if fam.any():
        tests.loc[fam, "p_holm"] = stats.holm_by_family(tests.loc[fam], floors=floors).to_numpy()
    short = too_short(tests)
    tests["significant"] = (tests["family"].isin(HOLM_FAMILIES) & (tests["p_holm"] < 0.05) & ~short).astype(bool)
    if short.any() or blocked:
        if "note" not in tests:
            tests["note"] = ""
        tests["note"] = tests["note"].astype(object)
    if short.any():
        tests.loc[short, "note"] = [f"{n}; {SHORT_NOTE}" if isinstance(n, str) and n else SHORT_NOTE
                                    for n in tests.loc[short, "note"]]
    for name, reason in blocked.items():
        sel = tests["family"] == name
        tests.loc[sel, "note"] = [join_note(n if isinstance(n, str) else "", f"not available: {reason}")
                                  for n in tests.loc[sel, "note"]]
    if "side" in tests and "mean" in tests:
        mean = pd.to_numeric(tests["mean"], errors="coerce")
        sided = (tests["significant"] & (tests["side"] == "two-sided") & tests["family"].isin(HOLM_FAMILIES)
                 & (mean != 0) & mean.notna())
        if sided.any():
            if "note" not in tests:
                tests["note"] = ""
            tests["note"] = tests["note"].astype(object)
            tests.loc[sided, "note"] = [join_note(n if isinstance(n, str) else "",
                                                  SIDE_POSITIVE if m > 0 else SIDE_NEGATIVE)
                                        for n, m in zip(tests.loc[sided, "note"], mean[sided])]
    order = {f: i for i, f in enumerate(HOLM_FAMILIES + ("exploratory",))}
    tests["_o"] = tests["family"].map(order).fillna(len(order))
    return tests.sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True)


def pair_row(tests: pd.DataFrame, racer: str, versus: str, book: str = "account"):
    if tests is None or not len(tests):
        return None
    sel = tests[(tests["racer"] == racer) & (tests["versus"] == versus) & (tests["book"] == book)
                & ~tests["side"].astype(str).str.startswith("regimes:")]
    return sel.iloc[0] if len(sel) else None


def monthly_of_book(book: pd.DataFrame) -> pd.Series:
    if book is None or not len(book):
        return pd.Series(dtype=float)
    return pd.Series(book["net"].to_numpy(dtype=float), index=factors.month_end(book.index))


def _interval_note(value, lo, hi, zero_inside, months, block: int) -> str:
    if not np.isfinite(float(value)):
        return "undefined: no usable month"
    if not (np.isfinite(float(lo)) and np.isfinite(float(hi))):
        return f"no interval: {int(months)} months, more than {int(block)} needed"
    return "not distinguishable from zero" if bool(zero_inside) else ""


ONE_MONTH_NOTE = "one scored month: no interval"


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
            scored = int(len(tab.dropna(how="all")))
            if scored < 2:
                for item, value in tab.mean(axis=0).items():
                    rows.append({"kind": "importance", "level": lvl, "racer": n, "other": "", "item": item,
                                 "value": value, "lo": math.nan, "hi": math.nan, "months": scored,
                                 "note": ONE_MONTH_NOTE})
                continue
            iv = explain.mean_interval(tab, level=level, block=block, n_boot=draws, seed=seed)
            for item, x in iv.iterrows():
                months = x.get("months", len(tab))
                months = len(tab) if months is None or not np.isfinite(float(months)) else int(months)
                rows.append({"kind": "importance", "level": lvl, "racer": n, "other": "", "item": item,
                             "value": x["mean"], "lo": x["lo"], "hi": x["hi"], "months": months,
                             "note": _interval_note(x["mean"], x["lo"], x["hi"], x["zero_inside"], months, block)})
    for lvl in ("family", "feature"):
        names = sorted(n for (n, l) in drops if l == lvl)
        for a, b in itertools.combinations(names, 2):
            common = len(drops[(a, lvl)].dropna(how="all").index.intersection(drops[(b, lvl)].dropna(how="all").index))
            if common < 2:
                rows.append({"kind": "agreement", "level": lvl, "racer": a, "other": b, "item": "spearman",
                             "value": math.nan, "lo": math.nan, "hi": math.nan, "months": common,
                             "note": ONE_MONTH_NOTE if common == 1 else "no common scored month: no interval"})
                continue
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
                                  _interval_note(ag["spearman"], ag["lo"], ag["hi"], ag["zero_inside"],
                                                 ag["months"], block))})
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


def main_note(fin: dict, racer: str, versus: str, label: str | None, judged: bool, question: str = "main") -> str:
    from reports.model_report import pct_plain
    a, b = fin.get(racer, {}), fin.get(versus, {})
    if versus == "spy":
        shares = (f"financial firms: {pct_plain(a.get('picks'))} of {racer}'s picks, {pct_plain(a.get('universe'))} "
                  "of the universe")
    else:
        shares = (f"financial firms: {pct_plain(a.get('picks'))} of {racer}'s picks, {pct_plain(b.get('picks'))} of "
                  f"{versus}'s, {pct_plain(b.get('universe'))} of the universe")
    parts = [f"{question} question; " + MAIN_CAVEAT if judged else SHOWN_NOTE, shares]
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


BREAK_EVEN_CAP = 1000.0
AHEAD_ABOVE_CAP = ("ahead before costs and trades about as much as the baseline: ahead at every cost an account can "
                   f"pay (above {BREAK_EVEN_CAP:.0f} bp)")
BEHIND_ABOVE_CAP = ("behind before costs and trades about as much as the baseline: no cost level an account can pay "
                    "puts it ahead")
BREAK_EVEN_LABEL = {"baseline": "break-even vs baseline", "spy": "break-even vs SPY"}
SPY_AHEAD_ABOVE_CAP = ("ahead of SPY before costs and trades little: ahead at every cost an account can pay (above "
                       f"{BREAK_EVEN_CAP:.0f} bp)")
SPY_NO_TRADE = "ahead of SPY before costs and did not trade in these months: ahead at every cost"


def break_even_value(g: float, d: float):
    if not (np.isfinite(g) and np.isfinite(d) and g > 0 and d > 0):
        return "n/a"
    bps = 1e4 * g / d
    return bps if bps <= BREAK_EVEN_CAP else "n/a"


def break_even_note(g: float, d: float, months: int, versus: str = "baseline") -> str:
    if not months:
        return "not available: no own-model month"
    if not (np.isfinite(g) and np.isfinite(d)):
        return ""
    if versus != "baseline":
        if g > 0 and d <= 0:
            return SPY_NO_TRADE if versus == "spy" else f"ahead before costs and trades less than {versus}: ahead at " \
                "every cost"
        if g <= 0:
            return "behind before costs: no cost level puts it ahead"
        if 1e4 * g / d > BREAK_EVEN_CAP:
            return SPY_AHEAD_ABOVE_CAP if versus == "spy" else AHEAD_ABOVE_CAP
        return ""
    if g > 0 and d <= 0:
        return "ahead before costs and trades less than the baseline: ahead at every cost"
    if g <= 0 <= d:
        return "behind before costs: no cost level puts it ahead"
    if g == 0 and d < 0:
        return "level with the baseline before costs and trades less: ahead at every cost above 0 bp"
    if g < 0 and d < 0:
        if 1e4 * g / d > BREAK_EVEN_CAP:
            return BEHIND_ABOVE_CAP
        return f"behind before costs but trades less than the baseline: ahead only above about {1e4 * g / d:.0f} bp"
    if g > 0 and d > 0 and 1e4 * g / d > BREAK_EVEN_CAP:
        return AHEAD_ABOVE_CAP
    return ""


def monthly_turnover(trades: pd.DataFrame) -> pd.Series:
    to = pd.Series(pd.to_numeric(trades["turnover"], errors="coerce").to_numpy(dtype=float),
                   index=pd.DatetimeIndex(pd.to_datetime(trades["date"])) + pd.offsets.MonthEnd(0))
    return to


def break_even_from_series(racer: str, versus: str, gross: pd.Series, gross_versus: pd.Series, turnover: pd.Series,
                           turnover_versus: pd.Series | None, owns: dict | None) -> dict:
    g_ser = regimes.own_window((gross - gross_versus.reindex(gross.index)).dropna(), racer, versus, owns)
    to = turnover.dropna() if turnover_versus is None else (turnover - turnover_versus).dropna()
    common_months = g_ser.index.intersection(to.index)
    g_ser, to = g_ser.loc[common_months], to.loc[common_months]
    g, d = float(g_ser.mean()) if len(g_ser) else math.nan, float(to.mean()) if len(to) else math.nan
    months = int(len(g_ser))
    return {"racer": racer, "bps": BREAK_EVEN_LABEL.get(versus, f"break-even vs {versus}"),
            "break_even_bps": break_even_value(g, d), "gross_diff_0bps": g, "turnover_diff": d, "months": months,
            "first_month": str(g_ser.index.min().date()) if months else "",
            "note": "report-only: no setting may change because of it",
            "break_even_note": break_even_note(g, d, months, versus)}


def break_even_rows(open_adj, close_adj, preds, racer_names, top_q, min_names, capital, owns,
                    spy_monthly: pd.Series | None = None, hedges: dict | None = None) -> list[dict]:
    hedges = hedges or {}
    out, spy_rows = [], []
    base_eq, base_tr = run_account(open_adj, close_adj, picks_from_scores(preds["baseline"], top_q, min_names),
                                   capital, 0.0)
    base_m, base_to = metrics.monthly_returns(base_eq), monthly_turnover(base_tr)
    for n in racer_names:
        if n == "baseline":
            continue
        eq, tr = run_account(open_adj, close_adj, picks_from_scores(preds[n], top_q, min_names), capital, 0.0,
                             hedge=hedges.get(n))
        gross, to = metrics.monthly_returns(eq), monthly_turnover(tr)
        out.append(break_even_from_series(n, "baseline", gross, base_m, to, base_to, owns))
        if spy_monthly is not None and len(spy_monthly):
            spy_rows.append(break_even_from_series(n, "spy", gross, spy_monthly, to, None, owns))
    return out + spy_rows


def relative_growth_monthly(racer_by_cost: dict, versus_by_cost: dict, n: str, versus: str,
                            owns: dict | None) -> tuple[list[float], list[float], bool]:
    pts, g = [], []
    for c in sorted(set(racer_by_cost) & set(versus_by_cost)):
        ra, rb = racer_by_cost[c], versus_by_cost[c]
        if (1.0 + ra <= 0).any() or (1.0 + rb <= 0).any():
            return pts, g, True
        lr = (np.log1p(ra) - np.log1p(rb)).dropna()
        lr = regimes.own_window(lr, n, versus, owns)
        if len(lr):
            pts.append(c)
            g.append(float(lr.sum()))
    return pts, g, False


def relative_growth(curves: dict, n: str, owns: dict | None) -> tuple[list[float], list[float], bool]:
    racer = {c: metrics.monthly_returns(e) for (k, c), e in curves.items() if k == n}
    base = {c: metrics.monthly_returns(e) for (k, c), e in curves.items() if k == "baseline"}
    return relative_growth_monthly(racer, base, n, "baseline", owns)


def compounded_value(pts: list, g: list, ruined: bool):
    if ruined or not pts or g[0] <= 0:
        return "n/a"
    out = f"> {pts[-1]:g}"
    for (c0, g0), (c1, g1) in zip(zip(pts, g), zip(pts[1:], g[1:])):
        if g0 > 0 >= g1:
            return float(c0 + (c1 - c0) * g0 / (g0 - g1))
    return out


def compounded_note_text(pts: list, g: list, ruined: bool) -> str:
    if ruined or len(pts) < 2 or g[0] > 0 or g[-1] <= 0:
        return ""
    return f"compounded: behind at {pts[0]:g} bp, ahead at {pts[-1]:g} bp (costs favour it)"


def compounded_break_even(curves: dict, racer_names, owns: dict | None) -> dict:
    return {n: compounded_value(*relative_growth(curves, n, owns)) for n in racer_names if n != "baseline"}


def compounded_note(curves: dict, n: str, owns: dict | None) -> str:
    return compounded_note_text(*relative_growth(curves, n, owns))


def compounded_versus(racer_by_cost: dict, versus_by_cost: dict, n: str, versus: str,
                      owns: dict | None) -> tuple[object, str]:
    pts, g, ruined = relative_growth_monthly(racer_by_cost, versus_by_cost, n, versus, owns)
    value = compounded_value(pts, g, ruined)
    return value, (compounded_note_text(pts, g, ruined) if value == "n/a" else "")


def arena_hedges(a: SimpleNamespace) -> None:
    check_hedge_fee(a.runs, a.race_cfg)
    fee = float(a.port.get("borrow_fee_bps_year", 25.0))
    a.hedges = {}
    for n, r in a.runs.items():
        if not (r.get("meta") or {}).get("hedge"):
            continue
        if r.get("hedge") is None or not len(r["hedge"]):
            raise ArenaRefused(f"{n}: the run was hedged, but its hedge schedule was not "
                               "loaded")
        a.hedges[n] = hedge_plan_from_table(r["hedge"], fee)
    if a.hedges:
        names = " and ".join(a.hedges)
        a.notes.append(HEDGE_NOTE.format(names=names))
        no_irx = [n for n in a.hedges if str(a.runs[n]["meta"]["hedge"].get("cash", "")).startswith("none")]
        if no_irx:
            a.notes.append(HEDGE_NO_IRX_NOTE.format(names=" and ".join(no_irx)))


def arena_inputs(runs: dict, data: dict, race_cfg: dict, profile: str, root: Path) -> SimpleNamespace:
    a = SimpleNamespace(runs=runs, data=data, race_cfg=race_cfg, profile=profile, root=root, notes=[])
    empty = empty_runs(runs)
    if empty:
        raise ArenaRefused("the arena refuses to compare these runs: " + "; ".join(empty))
    a.panel = data["panel"].copy()
    a.panel["date"] = pd.to_datetime(a.panel["date"])
    prices = data["prices"]
    a.open_adj, a.close_adj = prices["open_adj"], prices["close_adj"]
    a.close_raw = prices["close"] if isinstance(prices.get("close"), pd.DataFrame) else a.close_adj
    a.dates = sorted(pd.to_datetime(next(iter(runs.values()))["preds"]["date"].unique()))
    try:
        a.end = account_end(race_cfg, profile, a.dates[-1], a.close_adj.index)
    except ValueError as e:
        raise ArenaRefused(str(e)) from None
    if profile == "full":
        a.panel = a.panel[a.panel["date"] <= a.dates[-1]]
    other_end = sorted(n for n, r in runs.items() if ((r.get("meta") or {}).get("decisions") or {}).get("account_end")
                       not in (None, str(a.end.date())))
    if other_end:
        raise ArenaRefused(f"the arena refuses to compare these runs: their accounts do not end on {a.end.date()}, the "
                           f"race's end day ({', '.join(other_end)}): re-run the racers on the current data")
    a.open_adj, a.close_adj = a.open_adj.loc[:a.end], a.close_adj.loc[:a.end]
    a.close_raw = a.close_raw.loc[:a.end]
    a.port = race_cfg.get("portfolio", {})
    a.top_q = float(a.port.get("top_quantile", 0.20))
    a.min_names = int(race_cfg.get(profile, {}).get("min_names", a.port.get("min_names", 20))) if profile != "full" \
        else int(a.port.get("min_names", 20))
    a.capital, a.cost = float(race_cfg.get("capital", 1_000_000)), float(a.port.get("cost_bps_one_way", 10))
    irx = a.close_raw["^IRX"] if "^IRX" in a.close_raw else None
    a.rf = metrics.rf_daily_from_irx(irx) if irx is not None and np.isfinite(pd.Series(irx, dtype=float)).any() \
        else None
    if a.rf is None:
        a.notes.append("^IRX (T-bill rate) not in the data: every Sharpe and Sortino ratio is on raw returns, not in "
                       "excess of the T-bill rate")
    arena_hedges(a)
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


def hole_notes(curves_bh: dict) -> list[str]:
    holes_of = getattr(metrics, "month_holes", None)
    out = []
    if holes_of is None:
        return out
    for key, sym in (("spy", "SPY"), ("rsp", "RSP")):
        curve = curves_bh.get(key)
        if curve is None or not len(curve):
            continue
        holes = sorted(holes_of(curve))
        if holes:
            out.append(f"{sym} has no price in {len(holes)} whole months ({holes[0]} to {holes[-1]}): those months "
                       "and the month after them are left out of its comparisons")
    return out


def arena_race(a: SimpleNamespace) -> None:
    a.accounts, a.trades, a.books, picks_of, a.unhedged = {}, {}, {}, {}, {}
    for n, p in a.preds.items():
        picks_of[n] = picks_from_scores(p, a.top_q, a.min_names)
        a.accounts[n], a.trades[n] = run_account(a.open_adj, a.close_adj, picks_of[n], a.capital, a.cost,
                                                 hedge=a.hedges.get(n))
        if n in a.hedges:
            a.unhedged[n] = run_account(a.open_adj, a.close_adj, picks_of[n], a.capital, a.cost)[0]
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
    a.notes += hole_notes(a.curves_bh)
    a.replica, _ = run_account(a.open_adj, a.close_adj, {t: v for t, v in metrics.members_picks(a.panel, a.dates).items()
                                                         if t in set(replica_dates(a.dates))}, a.capital, 0.0)
    a.gap = survivorship_gap(a.replica, a.close_adj["RSP"] if "RSP" in a.close_adj else None,
                             a.race_cfg.get("rsp_expense_ratio") or [])
    a.racer_names = list(a.runs) + (["blend"] if a.blend_ok else [])
    a.model_racers = [n for n in a.racer_names if n != "baseline"]
    owns = {n: own_from(r["log"]) for n, r in a.runs.items()}
    a.never_own = [n for n in a.runs if n != "baseline" and owns[n] is None]
    a.idle = {}
    for n in a.never_own:
        owns[n] = a.end
        a.idle[n] = f"{n} never traded a model of its own (it held the 4% start all race)"
        a.notes.append(f"{a.idle[n]}: it is not judged; its account is the baseline's")
    if a.blend_ok:
        firsts = [owns.get(m) for m in a.members if owns.get(m) is not None]
        owns["blend"] = max(firsts) if firsts else None
        idle_members = [m for m in a.members if m in a.never_own]
        if idle_members:
            owns["blend"] = a.end
            a.idle["blend"] = (f"the blend's member {idle_members[0]} never traded a model of its own (it held the 4% "
                               "start all race)")
            a.notes += [f"blend: its member {m} never traded a model of its own, so the blend has no own-model month"
                        for m in idle_members]
    owns["baseline"] = a.dates[0]
    a.owns = {k: v for k, v in owns.items() if v is not None}
    a.label = survivorship_label(a.data.get("coverage"))
    a.spy_eq = a.curves_bh.get("spy")
    a.monthly = {n: metrics.monthly_returns(e) for n, e in {**a.accounts, **a.curves_bh, "rsp_replica": a.replica}.items()}
    a.book_m = {n: monthly_of_book(b) for n, b in a.books.items()}


def leaderboard_row(a: SimpleNamespace, n: str, kind: str, card: dict) -> dict:
    c4 = (a.monthly[n] - a.monthly["classic4"].reindex(a.monthly[n].index)).dropna()
    c4 = regimes.own_window(c4, n, "classic4", a.owns)
    t4 = stats.mean_test(c4.to_numpy())
    fs = a.fin.get(n, {})
    return {"name": n, "kind": kind, **{k: card[k] for k in metrics.STEP9}, **{k: card[k] for k in metrics.BOOK_KEYS},
            "final_value": card["final_value"], "calmar": card["calmar"], "total_costs": card["total_costs"],
            "sortino": card["sortino"], "book_sortino": card["book_sortino"],
            "annual_one_way_turnover": card["annual_one_way_turnover"],
            "share_months_beat_spy": card["share_months_beat_spy"],
            "information_ratio": card["information_ratio"], "beta_vs_spy": card["beta_vs_spy"],
            "worst_month": card["worst_month"],
            "worst_month_date": card["worst_month_date"],
            "return_2020": card["return_2020"],
            "return_2022": card["return_2022"], "vs_baseline_mean": card["vs_baseline_mean"],
            "vs_baseline_p": card["vs_baseline_p"], "vs_classic4_mean": t4["mean"], "vs_classic4_p": t4["p"],
            "financial_share_picks": fs.get("picks"), "financial_share_universe": fs.get("universe")}


def arena_leaderboard(a: SimpleNamespace) -> None:
    accounts, trades, books = a.accounts, a.trades, a.books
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
        kind = "racer" if n in a.runs else ("blend" if n == "blend" else "yardstick")
        lb.append(leaderboard_row(a, n, kind, card))
    if "baseline_present" in accounts:
        card = metrics.scorecard(accounts["baseline_present"], trades["baseline_present"], a.spy_eq, a.rf,
                                 books["baseline_present"], accounts["baseline"])
        lb.append(leaderboard_row(a, "baseline_present", "exploratory yardstick", card))
    a.leaderboard = pd.DataFrame(lb)
    a.leaderboard["universe_label"] = a.label or ""


def question_yardsticks(race_cfg: dict) -> list[tuple[str, str]]:
    main = race_cfg.get("main_test") or {}
    if main:
        names = list(main.get("versus") or MAIN_VERSUS) + list(main.get("second_versus") or ())
    else:
        names = list(MAIN_VERSUS + SECOND_VERSUS)
    pairs = [(y, "main" if f"vs_{y}" in MAIN_FAMILIES else "second") for y in dict.fromkeys(names)]
    return [p for p in pairs if p[1] == "main"] + [p for p in pairs if p[1] == "second"]


RESEARCH_NOTE = "research book vs baseline: reference only, not judged"
CLASSIC4_NOTE = "vs classic4: shown, not judged (the two questions name SPY and the baseline)"
MEMBER_NOTE = "blend vs its member: shown, not judged (the blend is outside the main question)"


def arena_comparisons(a: SimpleNamespace) -> None:
    rows, monthly, book_m, owns, fin, idle = [], a.monthly, a.book_m, a.owns, a.fin, a.idle
    for y, question in question_yardsticks(a.race_cfg):
        for n in a.model_racers:
            judged = n != "blend"
            fam = f"vs_{y}" if judged else "exploratory"
            note = main_note(fin, n, y, a.label, judged, question)
            if y in monthly and len(monthly[y]):
                rows.append(diff_row(fam, n, y, "account", monthly[n], monthly[y], "greater", note, owns, idle))
            else:
                rows.append(missing_row(fam, n, y, "account", join_note(
                    note, f"not available: no {y.upper()} prices in the data"), "greater"))
    for n in a.model_racers:
        rows.append(diff_row("exploratory", n, "baseline", "research", book_m[n], book_m["baseline"],
                             note=RESEARCH_NOTE, owns=owns, idle=idle))
    for n in a.model_racers:
        for book, ser in (("account", monthly), ("research", book_m)):
            rows.append(diff_row("exploratory", n, "classic4", book, ser[n], ser["classic4"], note=CLASSIC4_NOTE,
                                 owns=owns, idle=idle))
    if a.blend_ok:
        for m in a.members:
            if m == "baseline":
                continue
            for book, ser in (("account", monthly), ("research", book_m)):
                rows.append(diff_row("exploratory", "blend", m, book, ser["blend"], ser[m], "greater",
                                     MEMBER_NOTE + (MEMBER_HEDGE_NOTE if m in a.hedges else ""), owns, idle))
    for n in a.model_racers:
        rows.append(diff_row("exploratory", n, "baseline_present", "account", monthly[n], monthly["baseline_present"],
                             note="exploratory yardstick baseline_present; raw p only",
                             owns=owns, idle=idle))
    if a.ex_fin:
        rows.append(diff_row("exploratory", "blend", "baseline ex-financials", "account",
                             metrics.monthly_returns(a.ex_fin["blend"]), metrics.monthly_returns(a.ex_fin["baseline"]),
                             note="blend vs baseline, financial firms excluded from both; raw p only",
                             owns={"blend": owns.get("blend"), "baseline ex-financials": a.dates[0]}, idle=idle))
    rows += head_to_head_rows(a.model_racers, monthly, book_m, owns, idle)
    french, fnotes = load_french(data_folder(a.profile, a.root) / "cache" / "french")
    for row in ff_alphas({n: book_m[n] for n in a.model_racers}, french, fnotes, owns):
        rows.append(row | {"family": "exploratory"} if row["racer"] == "blend" else row)
    a.ff = factors.ff_check({c: book_m[c] for c in CLASSIC_BOOKS if len(book_m[c])}, french)
    if fnotes:
        a.ff["note"] = ["; ".join([x] + fnotes) if x else "; ".join(fnotes) for x in a.ff["note"]]
    a.rows = rows


def arena_regimes(a: SimpleNamespace) -> None:
    rows, monthly, book_m, owns = a.rows, a.monthly, a.book_m, a.owns
    spy_close = a.close_raw["SPY"] if "SPY" in a.close_raw else a.close_adj["SPY"] if "SPY" in a.close_adj else None
    vix = a.close_raw["^VIX"] if "^VIX" in a.close_raw else None
    if spy_close is not None and (vix is None or not np.isfinite(pd.Series(vix, dtype=float)).any()):
        a.notes.append("^VIX not in the data: the stress label reads SPY's close only (no 'VIX at 30 or more' half)")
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
        fam_cfg = a.race_cfg.get("regime_family", {})
        yards = list(dict.fromkeys([fam_cfg.get("versus", "baseline")] + list(fam_cfg.get("also_versus", ["spy"]))))
        conf_keys = {(m, y, fam_cfg.get("book", "account"), fam_cfg.get("scheme", "windows")): regime_family_name(y)
                     for y in yards for m in fam_cfg.get("racers", [])}
        no_p = f"not available: fewer than two regimes with at least {regimes.MIN_MONTHS} months"
        T = {}
        for _, x in tests_reg.iterrows():
            key = (x["model"], x["versus"], x["book"], x["scheme"])
            months = int(reg[(reg["book"] == x["book"]) & (reg["model"] == x["model"]) & (reg["versus"] == x["versus"])
                             & (reg["scheme"] == x["scheme"])]["months"].sum())
            fam = conf_keys.get(key, "exploratory")
            has_p = bool(np.isfinite(float(x["p_equal"])))
            if fam != "exploratory":
                T[fam] = max(T.get(fam, 0), months)
                note = f"{WINDOWS_WORDING}; " + ("circular-shift p; floor 1/T" if has_p else no_p)
            else:
                note = "exploratory p (not adjusted; never called significant)" if has_p else no_p
            first = regimes.first_own_month(x["model"], x["versus"], owns)
            rows.append({"family": fam, "racer": x["model"], "versus": x["versus"], "book": x["book"],
                         "side": f"regimes:{x['scheme']}", "mean": math.nan, "t": math.nan, "p": x["p_equal"],
                         "p_two_sided": math.nan, "months": months,
                         "first_month": str(first.date()) if first is not None else "",
                         "bound_lo": math.nan, "bound_hi": math.nan, "mde": math.nan, "note": note})
        for fam, months in T.items():
            if months:
                a.floors[fam] = 1.0 / months


def arena_adjust(a: SimpleNamespace) -> None:
    a.tests = adjust(pd.DataFrame(a.rows, columns=list(TEST_COLUMNS)), a.floors)
    a.tests["verdict"] = [verdict(r) for r in a.tests.to_dict("records")]
    a.notes += [f"{fam}: not available in this race ({reason})"
                for fam, reason in unreachable_families(a.tests, a.floors).items()]
    lb, t = a.leaderboard, a.tests
    cols = {c: [] for c in ("vs_baseline_mean", "vs_baseline_p", "vs_baseline_bound_lo", "vs_baseline_bound_hi",
                            "vs_baseline_mde", "vs_baseline_months", "beats_baseline_p", "beats_baseline_p_holm",
                            "beats_baseline_verdict", "beats_spy_mean", "beats_spy_p", "beats_spy_p_holm",
                            "beats_spy_months", "beats_spy_verdict")}
    for i, n, kind in zip(lb.index, lb["name"], lb["kind"]):
        model = kind in ("racer", "blend") and n != "baseline"
        rb = pair_row(t, n, "baseline") if model else None
        rs = pair_row(t, n, "spy") if model else None
        if rb is not None:
            nu = stats.ewc_dof(int(rb["months"])) if rb["months"] else 0
            two = ewc_bound(float(rb["mean"]), float(rb["t"]), nu, "two-sided")
            old = {"vs_baseline_mean": rb["mean"], "vs_baseline_p": rb["p_two_sided"],
                   "vs_baseline_months": rb["months"], "vs_baseline_bound_lo": two["bound_lo"],
                   "vs_baseline_bound_hi": two["bound_hi"], "vs_baseline_mde": two["mde"]}
        else:
            old = {c: (lb.loc[i, c] if c in lb else math.nan) for c in cols if c.startswith("vs_baseline_")}
        new = {"beats_baseline_p": rb["p"] if rb is not None else math.nan,
               "beats_baseline_p_holm": rb["p_holm"] if rb is not None else math.nan,
               "beats_baseline_verdict": rb["verdict"] if rb is not None else "",
               "beats_spy_mean": rs["mean"] if rs is not None else math.nan,
               "beats_spy_p": rs["p"] if rs is not None else math.nan,
               "beats_spy_p_holm": rs["p_holm"] if rs is not None else math.nan,
               "beats_spy_months": rs["months"] if rs is not None else math.nan,
               "beats_spy_verdict": rs["verdict"] if rs is not None else ""}
        for c in cols:
            cols[c].append({**old, **new}[c])
    for c, values in cols.items():
        lb[c] = values


def arena_costs(a: SimpleNamespace) -> None:
    cs, curves = [], {}
    for bps in a.port.get("cost_sensitivity_bps", [0, 10, 50]):
        for n in a.racer_names + ["baseline"]:
            if n in [r["racer"] for r in cs if r["bps"] == bps]:
                continue
            eq, tr = run_account(a.open_adj, a.close_adj, picks_from_scores(a.preds[n], a.top_q, a.min_names),
                                 a.capital, float(bps), hedge=a.hedges.get(n))
            curves[(n, float(bps))] = eq
            s = summary(eq, tr, a.rf)
            cs.append({"racer": n, "bps": bps, "final_value": s["final_value"], "cagr": s["cagr"],
                       "sharpe": s["sharpe"], "sortino": s["sortino"], "total_costs": s["total_costs"]})
    comp = compounded_break_even(curves, a.racer_names, a.owns)
    spy_m = a.monthly.get("spy")
    spy_m = spy_m if spy_m is not None and len(spy_m) else None
    be = break_even_rows(a.open_adj, a.close_adj, a.preds, a.racer_names, a.top_q, a.min_names, a.capital, a.owns,
                         spy_m, a.hedges)
    by_cost = {}
    for (n, c), eq in curves.items():
        by_cost.setdefault(n, {})[c] = metrics.monthly_returns(eq)
    for row in be:
        if row["bps"] == BREAK_EVEN_LABEL["spy"]:
            value, extra = compounded_versus(by_cost.get(row["racer"], {}), {c: spy_m for c in by_cost.get(
                row["racer"], {})}, row["racer"], "spy", a.owns)
            row["break_even_bps_compounded"] = value
        else:
            row["break_even_bps_compounded"] = comp.get(row["racer"], "n/a")
            extra = compounded_note(curves, row["racer"], a.owns) if row["break_even_bps_compounded"] == "n/a" else ""
        note = row.pop("break_even_note")
        if row["break_even_bps_compounded"] == "n/a":
            note = "; ".join(x for x in (note, extra) if x)
        row["break_even_note"] = note
    cs += be
    a.cost_table = pd.DataFrame(cs)


HEDGE_EFFECT_COLUMNS = ("racer", "period", "months", "final_hedged", "final_unhedged", "mean_diff", "months_helped",
                        "worst_hedged", "worst_unhedged", "mdd_hedged", "mdd_unhedged", "mean_invested",
                        "mean_spy_short", "borrow_fees", "interest")


def _path_drawdown(returns: np.ndarray) -> float:
    if not len(returns):
        return math.nan
    path = np.r_[1.0, np.cumprod(1.0 + returns)]
    return float((path / np.maximum.accumulate(path) - 1.0).min())


def hedge_effect_rows(racer: str, hedged: pd.Series, unhedged: pd.Series, trades: pd.DataFrame, owns: dict,
                      capital: float) -> list[dict]:
    both = pd.concat({"h": hedged, "u": unhedged}, axis=1).dropna()
    both = metrics.own_window(both, racer, "baseline", owns)
    months = pd.DatetimeIndex(both.index)
    fills = pd.DatetimeIndex(pd.to_datetime(trades["date"])) + pd.offsets.MonthEnd(0) if len(trades) \
        else pd.DatetimeIndex([])
    tail = trades.attrs.get("hedge_tail", {}) if len(trades) else {}
    interest, fees = (np.r_[trades[c].to_numpy(dtype=float)[1:], float(tail.get(c, 0.0))] if len(trades)
                      else np.zeros(0) for c in ("interest", "borrow_fee"))
    per = pd.DataFrame({"invested": trades["invested"].to_numpy(dtype=float) if len(trades) else [],
                        "spy_short": trades["spy_short"].to_numpy(dtype=float) if len(trades) else [],
                        "interest": interest, "borrow_fee": fees}, index=fills).reindex(months)
    windows = regimes.window_labels(months).to_numpy() if len(months) else np.array([], dtype=object)
    periods = [("own months", np.ones(len(months), bool))]
    periods += [(str(y), months.year == y) for y in sorted(set(months.year))]
    periods += [(label, windows == name) for label, name in (("2020 window", "covid_2020"),
                                                             ("2022 window", "hikes_2022"))]
    rows = []
    for label, keep in periods:
        keep = np.asarray(keep, dtype=bool)
        if label != "own months" and not keep.any():
            continue
        rh, ru = both["h"].to_numpy()[keep], both["u"].to_numpy()[keep]
        got = per[keep]
        n = int(keep.sum())
        rows.append({"racer": racer, "period": label, "months": n,
                     "final_hedged": float(capital * np.prod(1.0 + rh)) if n else math.nan,
                     "final_unhedged": float(capital * np.prod(1.0 + ru)) if n else math.nan,
                     "mean_diff": float((rh - ru).mean()) if n else math.nan,
                     "months_helped": int((rh > ru).sum()),
                     "worst_hedged": float(rh.min()) if n else math.nan,
                     "worst_unhedged": float(ru.min()) if n else math.nan,
                     "mdd_hedged": _path_drawdown(rh), "mdd_unhedged": _path_drawdown(ru),
                     "mean_invested": float(got["invested"].mean()) if n else math.nan,
                     "mean_spy_short": float(got["spy_short"].mean()) if n else math.nan,
                     "borrow_fees": float(got["borrow_fee"].sum()), "interest": float(got["interest"].sum())})
    return rows


def arena_hedge_effect(a: SimpleNamespace) -> None:
    rows = []
    for n in a.hedges:
        rows += hedge_effect_rows(n, a.monthly[n], metrics.monthly_returns(a.unhedged[n]), a.trades[n], a.owns,
                                  a.capital)
    a.hedge_effect = pd.DataFrame(rows, columns=list(HEDGE_EFFECT_COLUMNS))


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
        compared = [n for n in a.model_racers if n in stats_of]
        models = [n for n in compared if n not in getattr(a, "idle", {})]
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
        for n in compared:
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
    check_race_inputs(a)
    arena_predictions(a)
    check_blend(a)
    arena_race(a)
    arena_leaderboard(a)
    arena_comparisons(a)
    arena_regimes(a)
    arena_adjust(a)
    arena_costs(a)
    arena_hedge_effect(a)
    arena_sharpe(a)
    ex = race_cfg.get("explain", {})
    imp = importance_comparison(runs, float(ex.get("interval_level", 0.90)), int(ex.get("interval_block_months", 12)),
                                int(ex.get("interval_draws", 2000)), int(race_cfg.get("seed", 0)))
    return {"leaderboard": a.leaderboard, "tests": a.tests, "regimes": a.reg, "concentration": a.conc, "ff_check": a.ff,
            "cost": a.cost_table, "importance": imp, "gap": a.gap, "notes": a.notes, "accounts": a.accounts,
            "curves_bh": a.curves_bh, "replica": a.replica, "books": a.books, "monthly": a.monthly,
            "book_monthly": a.book_m, "runs": runs, "racers": a.racer_names,
            "members": a.members if a.blend_ok else [], "dates": a.dates, "end": a.end,
            "coverage_label": survivorship_label(data.get("coverage")), "floors": a.floors, "preds": a.preds,
            "rf": a.rf, "open_adj": a.open_adj, "close_adj": a.close_adj, "top_q": a.top_q, "min_names": a.min_names,
            "capital": a.capital, "financial": a.fin, "financial_source": a.fin_source,
            "sharpe": a.sharpe, "sharpe_tests": a.sharpe_tests, "never_own": a.never_own,
            "hedge_effect": a.hedge_effect, "hedges": a.hedges}


MAIN_HEAD = ("main question (SPY made the main yardstick after the practice runs on real prices had "
             "been run and read; the tests were first fixed before any run on the real data set): "
             "does each model beat SPY? account after costs, one-sided EWC t, Holm within the family, own-model "
             "months; 'significant' needs at least 32 months; a model's answer is this test's verdict alone")
SECOND_HEAD = ("second question (judged on its own, not part of the main answer): does each model beat the "
               "baseline? the same rules, Holm within its own family")
NO_MAIN = "main question: no model racer in this arena (nothing to judge)"


def _months_text(x) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return str(int(v)) if np.isfinite(v) else "n/a"


def below_zero_sentence(bound_hi) -> str:
    return ". " + BOUND_BELOW_ZERO if _finite_number(bound_hi) and float(bound_hi) < 0 else ""
