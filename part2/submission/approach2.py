"""Approach 2 (Baseline 1): text edit distance.

Method    : q and r are compared as plain text with the Levenshtein edit distance (insertions, deletions,
            substitutions), at character level or SQL-token level, as in approach2/Approach2-TextEditDistance.ipynb.
Preprocess: strip, drop a trailing ';', collapse whitespace.
Tokens    : string literals, quoted identifiers, multi-character operators (>=, <=, <>, !=), numbers, words and
            single punctuation characters.
Normalise : a longer query has a larger raw distance, so the distance is divided by a length and turned into a
            similarity in [0, 1]:   "max" 1 - d / max(len q, len r);   "sum" 1 - d / (len q + len r);
            "r" 1 - d / len r (clipped at 0). Two empty queries have similarity 1.
Grade     : the similarity is mapped to a grade with a mapping fitted on the graded training pairs only
            ("raw" = 100 x similarity, "linear" = least squares line, "isotonic" = monotone step function).
            Unit, normalisation and mapping were chosen by 5-fold cross-validation RMSE
            (part2/approach2/cv_approach2.py); the chosen setting and its fitted mapping are in the weights file.
Fallback  : no parsing is needed, so every row gets a prediction; a missing q or r is treated as an empty string.
No LLM, no network, no database access. Artifact: weights/approach2.json
"""
import json
import re
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

_HERE = Path(__file__).resolve().parent
_TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|>=|<=|<>|!=|\d+(?:\.\d+)?|\w+|[^\w\s]")


def preprocess(query):
    if query is None or (isinstance(query, float) and query != query):
        return ""
    query = str(query).strip().rstrip(";")
    return re.sub(r"\s+", " ", query)


def tokenize(query):
    return _TOKEN.findall(query)


def similarity(q, r, unit="char", norm="max"):
    """Length-normalised edit similarity of two raw SQL strings, in [0, 1]."""
    a, b = preprocess(q), preprocess(r)
    if unit == "token":
        a, b = tokenize(a), tokenize(b)
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 1.0
    d = Levenshtein.distance(a, b)
    denom = {"max": max(la, lb), "sum": la + lb, "r": lb}[norm]
    return max(0.0, 1.0 - d / denom) if denom else 0.0


def apply_mapping(m, sim):
    sim = np.asarray(sim, float)
    if m["kind"] == "linear":
        p = m["intercept"] + m["slope"] * sim
    elif m["kind"] == "isotonic":
        p = np.interp(sim, m["x"], m["y"])
    else:
        p = 100.0 * sim
    return np.clip(p, 0.0, 100.0)


class Approach2Model:
    def __init__(self, cfg):
        self.cfg = cfg
        self.unit, self.norm, self.mapping = cfg["unit"], cfg["norm"], cfg["mapping"]
        self.y_mean = float(cfg.get("y_mean", 73.0))

    def similarities(self, test_rows):
        return np.array([similarity(r.get("q"), r.get("r"), self.unit, self.norm) for r in test_rows], float)

    def predict(self, test_rows, questions=None):
        if not test_rows:
            return []
        try:
            p = apply_mapping(self.mapping, self.similarities(test_rows))
            p = np.where(np.isfinite(p), p, self.y_mean)
        except Exception:
            p = np.full(len(test_rows), self.y_mean)
        return [{"id": row["id"], "score": float(s)} for row, s in zip(test_rows, p)]

    def explain(self, row):
        """The whole prediction is one edit similarity passed through the fitted mapping."""
        a, b = preprocess(row.get("q")), preprocess(row.get("r"))
        if self.unit == "token":
            a, b = tokenize(a), tokenize(b)
        sim = similarity(row.get("q"), row.get("r"), self.unit, self.norm)
        return {"unit": self.unit, "edit_distance": int(Levenshtein.distance(a, b)), "len_q": len(a), "len_r": len(b),
                "similarity": sim, "score": float(apply_mapping(self.mapping, [sim])[0]), "mapping": self.mapping["kind"]}


def _find_weights(weights_dir):
    cands = ([Path(weights_dir), Path(weights_dir) / "approach2"] if weights_dir else []) + \
            [_HERE / "weights", _HERE / "weights" / "approach2"]
    for c in cands:
        if (c / "approach2.json").exists():
            return c / "approach2.json"
    raise FileNotFoundError("weights/approach2.json not found")


def load_model(weights_dir, config=None, assets=None):
    # Loads the chosen setting and its fitted mapping; nothing is trained here.
    return Approach2Model(json.loads(_find_weights(weights_dir).read_text()))
