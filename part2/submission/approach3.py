"""Approach 3 (Baseline 2): TF-IDF vector similarity.

Tokens    : q and r are tokenised as SQL code: string literals, quoted identifiers, numbers, words and
            operators. Comments, repeated whitespace and the trailing semicolon are removed; keywords and
            identifiers are lower-cased and identifier quotes dropped; string literals are kept as written.
            Token n-grams are added when the chosen setting uses them (the submitted one uses single tokens).
Vectors   : TF-IDF with the scikit-learn formula idf = ln((1 + N) / (1 + df)) + 1 and, in the submitted
            setting, sublinear term frequency 1 + ln(tf). The IDF table is fitted on the training queries only;
            terms never seen in training are ignored. Vectors are L2-normalised.
Similarity: cosine similarity of the vectors of q and r.
Grade     : a monotone (isotonic) mapping from 1 - cosine to a grade, fitted on the training pairs.
Fallback  : no parsing is needed, so every row gets a prediction; an empty or unseen-terms-only query has
            cosine 0; if scoring a row fails, the mean training grade is returned.
Weights   : weights/approach3.json holds the vocabulary with its IDF values and the mapping
            (written by part2/approach3/train_approach3.py). Implemented with plain dictionaries, so no
            pickled scikit-learn object is needed at grading time. CV RMSE 19.52 on the shared folds.
No LLM, no network, no database access.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from a1_ast import tokens  # noqa: E402
from a1_model import apply_map  # noqa: E402


def terms(sql, ngram):
    t = tokens(sql)
    out = list(t)
    for n in range(2, ngram + 1):
        out += [" ".join(t[i:i + n]) for i in range(len(t) - n + 1)]
    return out


def fit_tfidf(docs, ngram=1, sublinear=False):
    df, n = Counter(), 0
    for d in docs:
        df.update(set(terms(d, ngram)))
        n += 1
    return {"ngram": ngram, "sublinear": sublinear, "n_docs": n,
            "idf": {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}}


def vector(model, sql):
    tf = Counter(t for t in terms(sql, model["ngram"]) if t in model["idf"])
    v = {t: ((1 + math.log(c)) if model["sublinear"] else c) * model["idf"][t] for t, c in tf.items()}
    norm = math.sqrt(sum(x * x for x in v.values()))
    return {t: x / norm for t, x in v.items()} if norm else {}


def cosine(model, q, r):
    a, b = vector(model, q), vector(model, r)
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return min(1.0, sum(x * b.get(t, 0.0) for t, x in a.items()))


def score(m, q, r):
    return float(apply_map(m["map"], [1 - cosine(m["tfidf"], q, r)])[0])


class Approach3Model:
    def __init__(self, cfg):
        self.cfg = cfg

    def predict(self, test_rows, questions=None):
        out = []
        for row in test_rows:
            try:
                s = score(self.cfg, row.get("q", row.get("text")), row.get("r"))
            except Exception:
                s = float(self.cfg.get("mean_grade", 73.0))
            if not math.isfinite(s):
                s = float(self.cfg.get("mean_grade", 73.0))
            out.append({"id": row["id"], "score": float(min(100.0, max(0.0, s)))})
        return out


def load_model(weights_dir=None, config=None, assets=None):
    path = (Path(weights_dir) if weights_dir else _HERE / "weights") / "approach3.json"
    if not path.exists():
        path = _HERE / "weights" / "approach3.json"
    return Approach3Model(json.loads(path.read_text()))
