"""Inference code shared by the three Approach 1 entrypoints (and imported by the training / CV scripts, so
cross-validation runs exactly the code the grader runs).

Option A  distance = unit-cost edit script of sqlglot.diff, normalised by query size
Option B  distance = IDF-weighted edit script (rare node types cost more), normalised by IDF mass
Option C  grade    = base - sum over edit operations of (learned points per share of the query edited)
A and B map their single distance to a grade with a monotone (isotonic) mapping fitted on training data.
All fitted numbers live in weights/approach1_option*.json (plain JSON, no pickles).
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import a1_ast  # noqa: E402

OPS = ("ins", "rem", "upd", "mov")
OP_NAMES = {"ins": "nodes missing from q (inserted by the repair)",
            "rem": "nodes extra in q (removed by the repair)",
            "upd": "nodes changed in place (updated leaf value)",
            "mov": "nodes in the wrong place (moved)"}


# ------------------------------------------------------------------------------------------ mappings
def apply_map(m, x):
    x = np.asarray(x, float)
    if m["kind"] == "linear":
        p = m["a"] + m["b"] * x
    elif m["kind"] == "interp":
        p = np.interp(x, m["x"], m["y"])
    else:
        p = 100 * (1 - x)
    return np.clip(p, 0, 100)


# ------------------------------------------------------------------------------------------ Option A
def dist_a(an, w_mov=1.0, w_upd=1.0, norm="sum"):
    """Unit-cost edit distance: every inserted, removed or updated node costs 1, a moved node w_mov."""
    c = Counter(e["op"] for e in an["edits"])
    d = c["ins"] + c["rem"] + w_upd * c["upd"] + w_mov * c["mov"]
    nq, nr = len(an["q_type"]), len(an["r_type"])
    if norm == "sum":
        return d / (nq + nr)
    if norm == "r":
        return d / nr
    return math.log1p(d)


# ------------------------------------------------------------------------------------------ Option B
def _w(idf, label):
    return idf["idf"].get(label, idf["unseen"])


def weight(idf_full, idf_type, label_full, label_type, scheme):
    if scheme == "full":
        return _w(idf_full, label_full)
    if scheme == "type":
        return _w(idf_type, label_type)
    return 0.5 * (_w(idf_full, label_full) + _w(idf_type, label_type))


def edit_weight(e, idf_full, idf_type, scheme):
    w = weight(idf_full, idf_type, e["full"], e["type"], scheme)
    if e["op"] == "upd":
        w = 0.5 * (w + weight(idf_full, idf_type, e["src_full"], e["src_type"], scheme))
    return w


def idf_mass(an, idf_full, idf_type, scheme):
    return sum(weight(idf_full, idf_type, f, t, scheme) for f, t in zip(an["q_full"], an["q_type"])) + \
        sum(weight(idf_full, idf_type, f, t, scheme) for f, t in zip(an["r_full"], an["r_type"]))


def dist_b(an, idf_full, idf_type, scheme="mix", w_mov=1.0, norm="sum"):
    """IDF-weighted edit distance: an edit costs the IDF of the node it touches (an update the mean of
    the old and new node's IDF, a move w_mov x IDF), divided by the total IDF of both trees."""
    d = 0.0
    for e in an["edits"]:
        w = edit_weight(e, idf_full, idf_type, scheme)
        d += w * (w_mov if e["op"] == "mov" else 1.0)
    if norm == "none":
        return math.log1p(d)
    return d / idf_mass(an, idf_full, idf_type, scheme)


# ------------------------------------------------------------------------------------------ Option C
def op_shares(an, nested=False, denom="sum", idf=None):
    """Share of the query (in %/10, i.e. per 10% of the nodes) touched by each kind of edit operation,
    optionally split into outer query / nested sub-queries, optionally IDF-weighted."""
    keys = [(o, n) for o in OPS for n in ((False, True) if nested else (False,))]
    c = Counter()
    for e in an["edits"]:
        w = edit_weight(e, idf[0], idf[1], idf[2]) if idf else 1.0
        c[(e["op"], bool(e["clause"][1]) if nested else False)] += w
    if idf:
        size = idf_mass(an, idf[0], idf[1], idf[2])
        if denom == "q":
            size = sum(weight(idf[0], idf[1], f, t, idf[2]) for f, t in zip(an["q_full"], an["q_type"]))
    else:
        size = len(an["q_type"]) + len(an["r_type"]) if denom == "sum" else len(an["q_type"])
    return np.array([c[k] for k in keys], float) / max(size, 1e-9) * 10


def rubric_keys(nested):
    return [f"{o}{':nested' if n else ':outer' if nested else ''}" for o in OPS
            for n in ((False, True) if nested else (False,))]


# ------------------------------------------------------------------------------------------ model
class Approach1Model:
    """Loads weights/approach1_option{1,2,3}.json and predicts. One class for all three options."""

    def __init__(self, path=None, cfg=None):
        self.cfg = cfg if cfg is not None else json.loads(Path(path).read_text())
        self.option = self.cfg["option"]
        if self.option == "B" or self.cfg.get("idf"):
            self.idf_full, self.idf_type = self.cfg["idf_full"], self.cfg["idf_type"]

    def _idf(self):
        if self.option == "C" and self.cfg.get("idf"):
            return (self.idf_full, self.idf_type, self.cfg["idf"])
        return None

    def score_one(self, row):
        q, r = row.get("q", row.get("text", "")), row.get("r", "")
        try:
            an = a1_ast.analyse(q, r, self.cfg["root_match"])
        except Exception:
            an = {"ok": False, "tok_sim": 0.0}
        return self.score_analysis(an, q, r), an

    def score_analysis(self, an, q, r):
        c = self.cfg
        if not an["ok"]:
            # Fallback (q or r does not parse): normalised token-level Levenshtein similarity mapped
            # to a grade by a line fitted on the training pairs.
            try:
                return float(apply_map(c["fallback"], [a1_ast.token_similarity(q, r)])[0])
            except Exception:
                return float(c["mean_grade"])
        if self.option == "A":
            d = dist_a(an, c["w_mov"], 1.0, c["norm"])
            return float(apply_map(c["map"], [d])[0])
        if self.option == "B":
            d = dist_b(an, self.idf_full, self.idf_type, c["scheme"], c["w_mov"], c["norm"])
            return float(apply_map(c["map"], [d])[0])
        x = op_shares(an, c["nested"], c["denom"], self._idf())
        return float(np.clip(c["base"] - x @ np.array(c["w"], float), 0, 100))

    def predict(self, test_rows, questions=None):
        out = []
        for row in test_rows:
            try:
                s, _ = self.score_one(row)
            except Exception:
                s = float(self.cfg["mean_grade"])
            if not math.isfinite(s):
                s = float(self.cfg["mean_grade"])
            out.append({"id": row["id"], "score": float(min(100.0, max(0.0, s)))})
        return out

    def explain(self, row):
        """Human-readable account of one prediction (for the report / demo)."""
        s, an = self.score_one(row)
        lines = [f"Option {self.option}: predicted grade {s:.1f}"]
        if not an.get("ok"):
            lines.append("q or r does not parse: token-similarity fallback used")
            return "\n".join(lines)
        c = Counter(e["op"] for e in an["edits"])
        lines.append(f"edit script: {c['ins']} inserted, {c['rem']} removed, {c['upd']} updated, "
                     f"{c['mov']} moved; q has {len(an['q_type'])} nodes, r has {len(an['r_type'])}")
        if self.option == "C":
            x = op_shares(an, self.cfg["nested"], self.cfg["denom"], self._idf())
            lines.append(f"base grade {self.cfg['base']:.1f}")
            for k, xi, wi in zip(rubric_keys(self.cfg["nested"]), x, self.cfg["w"]):
                if xi * wi > 0.05:
                    lines.append(f"  -{xi * wi:5.1f}  {k}: {xi * 10:.1f}% of the query x {wi:.1f} points per 10%")
        for e in an["edits"][:40]:
            lines.append(f"  {e['op']:3s} {e['full']:<35s} in {e['clause'][0]}{' (sub-query)' if e['clause'][1] else ''}")
        return "\n".join(lines)


def load(path):
    return Approach1Model(path)
