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
No LLM, no network. Artifacts: weights/approach6.json, weights/approach6_forest.npz
(plain JSON / numpy arrays; trained offline by part2/approach6/training/train_approach6.py).

Version 2 (Approach6Exec, what load_model returns when its artifacts are present) adds 27 execution
features (a6_exec.py): q and r are run, read-only and in process, on the course SQLite database shipped in
weights/db/, and their result sets are compared (do the results match, share of the correct result's columns
and rows that q returns, row-count ratio, does q run at all). The same ridge + forest blend is trained on the
88 + 27 features (weights/approach6x.json, weights/approach6x_forest.npz). Result sets are supplementary:
the AST, clause and text features remain the main basis. If the database cannot be opened, the question's
database is unknown, r does not run within the step limit, or the time budget is used up, the row is graded by
the model above, which needs no database.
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
import a6_exec  # noqa: E402

GROUPS = (("c_loss_select", "SELECT list"), ("c_miss_select", "SELECT list"), ("c_extra_select", "SELECT list"),
          ("_from", "FROM tables"), ("_joincond", "JOIN conditions"), ("_where", "WHERE"), ("_group", "GROUP BY"),
          ("_having", "HAVING"), ("_order", "ORDER BY"), ("_limit", "LIMIT"), ("c_", "overall clause agreement"),
          ("a_miss_", "AST nodes missing from q"), ("a_extra_", "AST nodes extra in q"),
          ("e_", "query results (execution)"), ("a_parse_fail", "q does not parse"), ("a_", "AST edit distance"), ("t_", "token edit distance"),
          ("x_", "query size / extra complexity"))


def group_of(name):
    for key, label in GROUPS:
        if (name.startswith(key) if key[0] != "_" else name.startswith("c_") and name.endswith(key)):
            return label
    return "other"


class Approach6Model:
    def __init__(self, folder, name="approach6"):
        folder = Path(folder)
        meta = json.loads((folder / f"{name}.json").read_text())
        self.names = meta["features"]
        self.median = np.array(meta["median"], float)
        self.mean = np.array(meta["mean"], float)
        self.scale = np.array(meta["scale"], float)
        self.coef = np.array(meta["ridge_coef"], float)
        self.intercept = float(meta["ridge_intercept"])
        self.w_ridge = float(meta["w_ridge"])
        self.y_mean = float(meta["y_mean"])
        self.meta = meta
        with np.load(folder / f"{name}_forest.npz", allow_pickle=False) as z:
            self.left, self.right = z["left"], z["right"]
            self.feat, self.thr, self.val = z["feature"], z["threshold"], z["value"]
            self.roots = z["roots"]
        self._pf = self.names.index("a_parse_fail") if "a_parse_fail" in self.names else None
        self.diagnostics = {}

    # ------------------------------------------------------------------ features
    def matrix(self, rows, feats=None):
        """Feature matrix. feats: optional precomputed feature dicts, one per row (None = extraction failed)."""
        X = np.full((len(rows), len(self.names)), np.nan)
        failed = np.zeros(len(rows), bool)
        for i, row in enumerate(rows):
            try:
                f = a6_features.extract(row) if feats is None else feats[i]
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
    def _contributions(self, row, feat=None):
        X, failed = self.matrix([row], None if feat is None else [feat])
        if failed[0]:
            return None
        z = (X[0] - self.mean) / self.scale
        _, f_c = self.forest(X, contributions=True)
        c = self.w_ridge * self.coef * z + (1 - self.w_ridge) * f_c[0]
        base = self.w_ridge * self.intercept + (1 - self.w_ridge) * float(np.mean(self.val[self.roots]))
        return X[0], c, base

    def explain(self, row, top=8, feats=None):
        """Exact additive breakdown of one prediction.

        The model output is  baseline + sum_j contribution_j  (ridge: coefficient x standardised value;
        forest: change of the node mean along each tree's decision path, averaged over trees). The
        same breakdown is computed for the pair (r, r), i.e. the grade this model would give if the
        student's query had been identical to its repair. The difference between the two, summed by
        feature group, is reported as the deductions:
            score(q, r) = score(r, r) + sum_groups deduction_group          (before clipping)
        Returns {'score', 'raw', 'if_identical', 'deductions': [(group, points)], 'features': [...]}.
        """
        got = self._contributions(row, feats[0] if feats else None)
        ref = self._contributions({**row, "q": row.get("r", "")}, feats[1] if feats else None)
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


class Approach6Exec:
    """Approach 6, version 2: the model with execution features where the queries can be run, the
    database-free model (Approach6Model on approach6.json) everywhere else."""

    def __init__(self, folder):
        folder = Path(folder)
        self.base = Approach6Model(folder, "approach6")
        self.full = Approach6Model(folder, "approach6x")
        self.cfg = self.full.meta.get("exec", {})
        self.dbdir = folder / "db"
        self.clock = {"spent": 0.0}
        self.runners = {}
        self.y_mean = self.base.y_mean
        self.diagnostics = {}

    # ------------------------------------------------------------------ execution
    def _runner(self, name):
        if name not in self.runners:
            r = None
            path = self.dbdir / name
            if path.exists():
                r = a6_exec.Runner(path, max_calls=self.cfg.get("max_calls", 6000), hard_seconds=self.cfg.get("hard_seconds", 8.0),
                                   budget=self.cfg.get("budget_seconds", 220.0), clean=a6_features.clean, clock=self.clock)
                if r.con is None:
                    r = None
            self.runners[name] = r
        return self.runners[name]

    def _databases(self, row):
        """Candidate database files for a row: by the file name in db_instance_path, then by homework,
        then every shipped database (the features are only used if r runs without error on it)."""
        names = []
        p = str(row.get("db_instance_path") or "").replace("\\", "/").split("/")[-1]
        if p:
            names.append(p)
        hw = self.cfg.get("db_by_hw", {}).get(str(row.get("hw_num", "")).strip())
        if hw:
            names.append(hw)
        names += list(self.cfg.get("databases", []))      # last resort: any shipped database on which r runs
        return [n for i, n in enumerate(names) if n not in names[:i]]

    def exec_features(self, row):
        q, r = row.get("q", row.get("text", "")), row.get("r", "")
        for name in self._databases(row):
            runner = self._runner(name)
            if runner is None:
                continue
            f = a6_exec.exec_features(runner, q, r)
            if f:
                return f
        return {}

    def features(self, row):
        """(feature dict for the database-free model or None, feature dict with execution features or None)."""
        try:
            f = a6_features.extract(row)
        except Exception:
            return None, None
        try:
            e = self.exec_features(row)
        except Exception:
            e = {}
        return f, ({**f, **e} if e else None)

    # ------------------------------------------------------------------ grader interface
    def predict(self, test_rows, questions=None):
        if not test_rows:
            return []
        pairs = [self.features(row) for row in test_rows]
        fb = [a if a is not None else {} for a, _ in pairs]
        Xb, failed = self.base.matrix(test_rows, fb)
        failed |= np.array([a is None for a, _ in pairs])
        p = np.clip(self.base.raw(Xb), 0.0, 100.0)
        use = np.array([b is not None for _, b in pairs])
        if use.any():
            idx = np.where(use)[0]
            Xf, _ = self.full.matrix([test_rows[i] for i in idx], [pairs[i][1] for i in idx])
            p[idx] = np.clip(self.full.raw(Xf), 0.0, 100.0)
        p[failed] = self.y_mean
        p = np.where(np.isfinite(p), p, self.y_mean)
        self.diagnostics = {"rows": len(test_rows), "feature_failures": int(failed.sum()),
                            "with_execution": int(use.sum()), "execution_seconds": round(self.clock["spent"], 1)}
        return [{"id": row["id"], "score": float(s)} for row, s in zip(test_rows, p)]

    def explain(self, row, top=8):
        """Same additive breakdown as Approach6Model.explain, from whichever model grades the row."""
        ref_row = {**row, "q": row.get("r", "")}
        (fb, ff), (rb, rf) = self.features(row), self.features(ref_row)
        if ff is not None and rf is not None:
            out = self.full.explain(row, top, feats=(ff, rf))
            out["model"] = "with execution features"
        else:
            out = self.base.explain(row, top, feats=(fb, rb) if fb is not None and rb is not None else None)
            out["model"] = "without execution features"
        return out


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
    folder = _find_weights(weights_dir)
    if (folder / "approach6x.json").exists() and (folder / "approach6x_forest.npz").exists():
        try:
            return Approach6Exec(folder)
        except Exception:
            pass
    return Approach6Model(folder)
