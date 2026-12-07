"""Fitting code for Approach 1 (training / cross-validation only; the grader never runs this).

Distances and the rubric features come from submission/a1_model.py, the same module the entrypoints use,
so cross-validation exercises exactly the inference code. This file adds what is fitted on training folds:
distance -> grade mappings, IDF tables, rubric weights.
"""
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[2] / "submission"
if str(SUB) not in sys.path:
    sys.path.insert(0, str(SUB))
import a1_ast  # noqa: E402
import a1_model  # noqa: E402
from a1_model import apply_map, dist_a, dist_b, weight, op_shares, rubric_keys, OPS  # noqa: E402,F401

# ------------------------------------------------------------------------- distance -> grade mappings
def fit_linear(x, y):
    A = np.c_[np.ones(len(x)), x]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"kind": "linear", "a": float(coef[0]), "b": float(coef[1])}


def fit_isotonic(x, y, increasing=False, knots=12):
    """Monotone (non-increasing in distance) step mapping, stored as breakpoints for np.interp.
    Fitted with sklearn's IsotonicRegression, then summarised at quantile knots so it is smooth-ish."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=increasing, out_of_bounds="clip").fit(x, y)
    xs = np.unique(np.quantile(x, np.linspace(0, 1, knots)))
    return {"kind": "interp", "x": xs.tolist(), "y": iso.predict(xs).tolist()}


FITTERS = {"linear": fit_linear, "isotonic": fit_isotonic}


# ------------------------------------------------------------------------- APTED (alternative library)
def apted_distance(q, r):
    from apted import APTED, Config

    class N:
        __slots__ = ("label", "kids")

        def __init__(self, label, kids):
            self.label, self.kids = label, kids

    def conv(e):
        kids = [conv(c) for c in e.iter_expressions() if not isinstance(c, a1_ast.exp.Identifier)]
        return N(a1_ast.full_label(e), kids)

    class C(Config):
        def rename(self, a, b):
            return 0 if a.label == b.label else 1

        def children(self, n):
            return n.kids

    tq, tr = a1_ast.parse(q), a1_ast.parse(r)
    if tq is None or tr is None:
        return None
    a, b = conv(tq), conv(tr)
    return APTED(a, b, C()).compute_edit_distance()


# ------------------------------------------------------------------------- Option B: IDF-weighted edits
def fit_idf(analyses, scheme="full", docs="qr"):
    """IDF of node labels; one document = one query of the TRAINING folds (q and r, or r only)."""
    key = "full" if scheme == "full" else "type"
    df, n = Counter(), 0
    for an in analyses:
        if not an["ok"]:
            continue
        sides = ("q", "r") if docs == "qr" else ("r",)
        for s in sides:
            df.update(set(an[f"{s}_{key}"]))
            n += 1
    idf = {l: math.log((n + 1) / (c + 1)) + 1 for l, c in df.items()}
    return {"idf": idf, "unseen": math.log(n + 1) + 1, "scheme": scheme}


# ------------------------------------------------------------------------- Option C: rubric categories
RUBRIC_CLAUSES = ("select", "from", "where", "group", "having", "order", "limit", "query")
RUBRIC_ROLES = ("column", "table", "join", "literal", "agg", "func", "logic", "pred", "query", "other")


def category(e, scheme):
    if scheme == "clause":
        c, _nested = e["clause"]
        c = "from" if c == "join" else c
        c = c if c in RUBRIC_CLAUSES else "query"
    else:
        c = e["role"]
    if e["op"] == "ins":
        side = "missing"
    elif e["op"] == "rem":
        side = "extra"
    else:
        side = "changed"
    return f"{c}:{side}"


def rubric_names(scheme):
    base = RUBRIC_CLAUSES if scheme == "clause" else RUBRIC_ROLES
    return [f"{c}:{s}" for c in base for s in ("missing", "extra", "changed")]


def rubric_counts(an, scheme, transform="log1p"):
    names = rubric_names(scheme)
    cnt = Counter(category(e, scheme) for e in an["edits"])
    v = np.array([cnt[n] for n in names], float)
    return np.log1p(v) if transform == "log1p" else np.sqrt(v) if transform == "sqrt" else v


def fit_rubric(X, y, lam=1.0):
    """grade = base - sum_k w_k x_k with every w_k >= 0 (an edit can only cost points), ridge penalty lam.
    Solved as a bounded least-squares problem (scipy lsq_linear)."""
    from scipy.optimize import lsq_linear
    n, k = X.shape
    A = np.c_[np.ones(n), -X]
    A = np.r_[A, np.c_[np.zeros(k), math.sqrt(lam) * np.eye(k)]]
    b = np.r_[y, np.zeros(k)]
    lo = np.r_[-np.inf, np.zeros(k)]
    hi = np.r_[np.inf, np.full(k, np.inf)]
    res = lsq_linear(A, b, bounds=(lo, hi))
    return float(res.x[0]), res.x[1:]
