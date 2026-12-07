"""Approach 6 (Open Approach): learned regression on AST, clause and text features of the pair (q, r).

Idea      : the four similarity methods each give one number; graders award points per clause and
            subtract penalties. So q and r are described by 88 named measurements (a6_features.py):
            token edit distance, the SQLGlot AST edit script by kind of node, a per-clause comparison
            (SELECT, FROM/JOIN, JOIN condition, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT; outer and
            inner query kept apart) and size / extra-complexity counts. A model fitted on the graded
            training pairs turns them into a grade.
Model     : average of (1) ridge regression on standardised features and (2) a random forest
            (500 trees, min 3 samples per leaf). Missing values (q that does not parse) are replaced
            by training medians. The prediction is clipped to [0, 100].
Explain   : the prediction is an exact sum of per-feature contributions (ridge: coefficient x
            standardised value; forest: change of the node mean along each tree's decision path).
            Approach6Model.explain() reports them as deductions relative to the grade the same repair
            would get if q had been identical to it:  score(q, r) = score(r, r) + deductions by group.
Fallback  : if q or r cannot be parsed, only token features are used (AST / clause features imputed);
            if feature extraction fails altogether, the training mean grade is returned.
No LLM, no network, no database access. Artifacts: weights/approach6.json, weights/approach6_forest.npz
(plain JSON / numpy arrays; trained offline by part2/approach6/training/train_approach6.py).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import a6_features  # noqa: E402

GROUPS = (("c_loss_select", "SELECT list"), ("c_miss_select", "SELECT list"), ("c_extra_select", "SELECT list"),
          ("_from", "FROM tables"), ("_joincond", "JOIN conditions"), ("_where", "WHERE"), ("_group", "GROUP BY"),
          ("_having", "HAVING"), ("_order", "ORDER BY"), ("_limit", "LIMIT"), ("c_", "overall clause agreement"),
          ("a_miss_", "AST nodes missing from q"), ("a_extra_", "AST nodes extra in q"),
          ("a_parse_fail", "q does not parse"), ("a_", "AST edit distance"), ("t_", "token edit distance"),
          ("x_", "query size / extra complexity"))


def group_of(name):
    for key, label in GROUPS:
        if (name.startswith(key) if key[0] != "_" else name.startswith("c_") and name.endswith(key)):
            return label
    return "other"


class Approach6Model:
    def __init__(self, folder):
        folder = Path(folder)
        meta = json.loads((folder / "approach6.json").read_text())
        self.names = meta["features"]
        self.median = np.array(meta["median"], float)
        self.mean = np.array(meta["mean"], float)
        self.scale = np.array(meta["scale"], float)
        self.coef = np.array(meta["ridge_coef"], float)
        self.intercept = float(meta["ridge_intercept"])
        self.w_ridge = float(meta["w_ridge"])
        self.y_mean = float(meta["y_mean"])
        self.meta = meta
        with np.load(folder / "approach6_forest.npz", allow_pickle=False) as z:
            self.left, self.right = z["left"], z["right"]
            self.feat, self.thr, self.val = z["feature"], z["threshold"], z["value"]
            self.roots = z["roots"]
        self._pf = self.names.index("a_parse_fail") if "a_parse_fail" in self.names else None
        self.diagnostics = {}

    # ------------------------------------------------------------------ features
    def matrix(self, rows):
        X = np.full((len(rows), len(self.names)), np.nan)
        failed = np.zeros(len(rows), bool)
        for i, row in enumerate(rows):
            try:
                f = a6_features.extract(row)
                X[i] = [f.get(n, np.nan) for n in self.names]
            except Exception:
                failed[i] = True
        X = np.where(np.isfinite(X), X, self.median)
        return X, failed

    # ------------------------------------------------------------------ the two models
    def ridge(self, X):
        return self.intercept + ((X - self.mean) / self.scale) @ self.coef

    def forest(self, X, contributions=False):
        Xf = X.astype(np.float32)                       # scikit-learn compares float32 values
        n = len(X)
        out = np.zeros(n)
        contrib = np.zeros_like(X) if contributions else None
        rows = np.arange(n)
        for root in self.roots:
            node = np.full(n, root)
            active = self.left[node] >= 0
            while active.any():
                idx = rows[active]
                cur = node[idx]
                f = self.feat[cur]
                nxt = np.where(Xf[idx, f] <= self.thr[cur], self.left[cur], self.right[cur])
                if contributions:
                    np.add.at(contrib, (idx, f), self.val[nxt] - self.val[cur])
                node[idx] = nxt
                active = self.left[node] >= 0
            out += self.val[node]
        k = len(self.roots)
        return (out / k, contrib / k) if contributions else out / k

    def raw(self, X):
        return self.w_ridge * self.ridge(X) + (1 - self.w_ridge) * self.forest(X)

    # ------------------------------------------------------------------ grader interface
    def predict(self, test_rows, questions=None):
        if not test_rows:
            return []
        X, failed = self.matrix(test_rows)
        p = np.clip(self.raw(X), 0.0, 100.0)
        p[failed] = self.y_mean
        p = np.where(np.isfinite(p), p, self.y_mean)
        self.diagnostics = {"rows": len(test_rows), "feature_failures": int(failed.sum()),
                            "ast_fallbacks": int(X[:, self._pf].sum()) if self._pf is not None else 0}
        return [{"id": row["id"], "score": float(s)} for row, s in zip(test_rows, p)]

    # ------------------------------------------------------------------ explanation
    def _contributions(self, row):
        X, failed = self.matrix([row])
        if failed[0]:
            return None
        z = (X[0] - self.mean) / self.scale
        _, f_c = self.forest(X, contributions=True)
        c = self.w_ridge * self.coef * z + (1 - self.w_ridge) * f_c[0]
        base = self.w_ridge * self.intercept + (1 - self.w_ridge) * float(np.mean(self.val[self.roots]))
        return X[0], c, base

    def explain(self, row, top=8):
        """Exact additive breakdown of one prediction.

        The model output is  baseline + sum_j contribution_j  (ridge: coefficient x standardised value;
        forest: change of the node mean along each tree's decision path, averaged over trees). The
        same breakdown is computed for the pair (r, r), i.e. the grade this model would give if the
        student's query had been identical to its repair. The difference between the two, summed by
        feature group, is reported as the deductions:
            score(q, r) = score(r, r) + sum_groups deduction_group          (before clipping)
        Returns {'score', 'raw', 'if_identical', 'deductions': [(group, points)], 'features': [...]}.
        """
        got = self._contributions(row)
        ref = self._contributions({**row, "q": row.get("r", "")})
        if got is None or ref is None:
            return {"score": self.y_mean, "raw": self.y_mean, "if_identical": self.y_mean, "deductions": [],
                    "features": [], "parsed": False, "note": "feature extraction failed; mean training grade returned"}
        x, c, base = got
        xr, cr, _ = ref
        d = c - cr
        raw, raw_ref = base + c.sum(), base + cr.sum()
        groups = {}
        for n, v in zip(self.names, d):
            groups[group_of(n)] = groups.get(group_of(n), 0.0) + float(v)
        order = np.argsort(-np.abs(d))[:top]
        return {"score": float(min(100.0, max(0.0, raw))), "raw": float(raw), "if_identical": float(raw_ref),
                "deductions": sorted(groups.items(), key=lambda kv: kv[1]),
                "features": [(self.names[i], float(x[i]), float(xr[i]), float(d[i])) for i in order],
                "parsed": self._pf is None or not bool(x[self._pf])}


def _find_weights(weights_dir):
    cands = []
    if weights_dir:
        cands += [Path(weights_dir), Path(weights_dir) / "approach6"]
    cands += [_HERE / "weights", _HERE / "weights" / "approach6"]
    for c in cands:
        if (c / "approach6.json").exists() and (c / "approach6_forest.npz").exists():
            return c
    raise FileNotFoundError(f"approach6 artifacts not found in {[str(c) for c in cands]}")


def load_model(weights_dir, config=None, assets=None):
    # Loads fitted artifacts only; nothing is trained here.
    return Approach6Model(_find_weights(weights_dir))
