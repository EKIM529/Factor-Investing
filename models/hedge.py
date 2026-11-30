from __future__ import annotations

import math

import numpy as np

from common.contract import MarketContext
from models import regime

UNKNOWN_MOOD = 0.5
NEED_SPY = "the hedge needs SPY's monthly returns (the market context passed in)"
MOOD_FLAGS = {
    "calm state never left": "the fit collapsed into one state, so it cannot tell the two apart",
    "stress state never left": "the fit collapsed into one state, so it cannot tell the two apart",
    "a state lasts under 2 months": "a state is a few one-off jumps, not a lasting market mood",
    "a state holds under 5% of the months": "one state is nearly empty: the fit is in effect one state",
    "stress state has the higher average return": "the 'stress' label does not mean the bad times it should",
    "the two states differ little in spread": "the states are split by spread and their spreads are alike",
    "a state's average move is bigger than its spread": "a state is a few big moves, split by mean, not by spread",
    "stress in at least 80% of the months": "'stress' is the normal state, so it says nothing about this month",
    "stress probability nearly constant": "the probability barely moves, so it carries no news",
    "not a finite fit": "the fit's numbers are not finite",
}
BROKEN_FLAGS = frozenset(MOOD_FLAGS)
BROKEN_NOTE = f"the mood model looked broken this month, so the hedge used 'don't know' ({UNKNOWN_MOOD})"


def even_split(p: float) -> tuple[float, float]:
    s = math.sqrt(1.0 - p)
    return s, 1.0 - s


def both_equal_p(p: float) -> tuple[float, float]:
    return 1.0 - p, p


RULES = {"even_split": even_split, "both_equal_p": both_equal_p}


def usable_p(p) -> tuple[float, str]:
    try:
        v = float(p)
    except (TypeError, ValueError):
        v = float("nan")
    if not math.isfinite(v):
        return UNKNOWN_MOOD, (f"the mood model gave no number ({p!r}); {UNKNOWN_MOOD} used, "
                              "no information either way")
    return min(max(v, 0.0), 1.0), ""


def rule_values(p, rule: str, as_of: str = "") -> tuple[float, float]:
    if rule not in RULES:
        raise ValueError(f"hedge rule {rule!r} is not one of {sorted(RULES)}")
    s, h = (float(x) for x in RULES[rule](p))
    if not (0.0 <= s <= 1.0 and 0.0 <= h <= 1.0):
        raise ValueError(f"hedge rule {rule!r} gives invested share {s!r} and SPY short {h!r} on {as_of or '?'}: "
                         "both must lie in [0, 1]")
    return s, h


def mood_now(market: MarketContext | None):
    if market is None or len(market.month) == 0:
        raise ValueError(NEED_SPY)
    mm = np.asarray(market.month)
    t = int(mm.max())
    try:
        months, p, params = regime.fit_stress(mm, market.spy_ret, t)
    except Exception as exc:
        return float("nan"), [], f"the mood model could not be fitted ({type(exc).__name__})"
    raw = dict(zip(months.tolist(), p.tolist())).get(t, float("nan"))
    try:
        flags = list(regime.hmm_diagnostics(params, p[months <= t])["flags"])
    except Exception as exc:
        flags = [f"diagnostics failed ({type(exc).__name__})"]
    return raw, flags, ""


def broken(flags) -> bool:
    return any(str(f) for f in flags)


def exposure_row(market: MarketContext | None, rule: str, as_of: str = "") -> dict:
    if rule not in RULES:
        raise ValueError(f"hedge rule {rule!r} is not one of {sorted(RULES)}")
    raw, flags, why = mood_now(market)
    p, note = usable_p(raw)
    if note and why:
        note = f"{why}; {note}"
    if not note and broken(flags):
        note = f"{BROKEN_NOTE}; the mood model's own probability was {p:.4f}"
        p = UNKNOWN_MOOD
    s, h = rule_values(p, rule, as_of)
    return {"p_stress": p, "rule": rule, "rule_invested": s, "rule_spy_short": h, "mood_flags": "; ".join(flags),
            "note": note}
