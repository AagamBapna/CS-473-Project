"""Approach 3 (TF-IDF vector similarity): cross-validation on the shared folds and export.

  python part2/approach3/train_approach3.py

Settings compared: token n-gram range x sublinear term frequency x documents used for the IDF table x mapping
from (1 - cosine) to a grade. In cross-validation the IDF table and the mapping are fitted on the four training
folds only. The setting with the lowest CV RMSE is refitted on all 174 training pairs and written to
part2/submission/weights/approach3.json. Results: part2/approach3/results/.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PART2 = HERE.parent
sys.path.insert(0, str(PART2 / "submission"))
sys.path.insert(0, str(PART2 / "approach1" / "training"))
import a1_core as C  # noqa: E402  (isotonic / linear mapping fitters, shared with Approach 1)
import approach3 as A3  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
W = PART2 / "submission" / "weights"


def metrics(y, p):
    e = p - y
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                pearson=float(np.corrcoef(y, p)[0, 1]), under=int((e < 0).sum()), over=int((e > 0).sum()))


def fit(q, r, y, cfg):
    model = A3.fit_tfidf(q + r if cfg["docs"] == "qr" else r, cfg["ngram"], cfg["sublinear"])
    d = np.array([1 - A3.cosine(model, a, b) for a, b in zip(q, r)])
    mp = C.FITTERS[cfg["map"]](d, y) if cfg["map"] != "none" else {"kind": "none"}
    return dict(cfg, tfidf=model, map=mp, mean_grade=float(y.mean()))


def main():
    df = pd.read_csv(PART2 / "data" / "training_data_Part2.csv")
    fold = df["id"].map(pd.read_csv(PART2 / "folds.csv").set_index("id")["fold"]).to_numpy()
    y = df.manual_grade.to_numpy(float)
    Q, R = list(df.q), list(df.r)
    rows, best = [], None
    for ngram, sub, docs, mp in itertools.product((1, 2, 3), (False, True), ("qr", "r"), ("isotonic", "linear", "none")):
        cfg = dict(ngram=ngram, sublinear=sub, docs=docs, map=mp)
        p = np.zeros(len(y))
        for k in sorted(set(fold)):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            m = fit([Q[i] for i in tr], [R[i] for i in tr], y[tr], cfg)
            p[te] = [A3.score(m, Q[i], R[i]) for i in te]
        r = dict(setting=f"SQL tokens, n-grams 1..{ngram}, sublinear_tf={sub}, idf docs={docs}, map={mp}", **metrics(y, p))
        rows.append(r)
        if best is None or r["rmse"] < best[0]["rmse"]:
            best = (r, cfg, p)
    grid = pd.DataFrame(rows).sort_values("rmse")
    grid.to_csv(RES / "approach3_grid.csv", index=False, float_format="%.4f")
    r, cfg, p = best
    pd.DataFrame([r]).to_csv(RES / "approach3_cross_validation.csv", index=False, float_format="%.4f")
    pd.DataFrame({"id": df.id, "fold": fold, "manual_grade": y, "prediction": np.round(p, 3)}).to_csv(
        RES / "approach3_predictions.csv", index=False)
    folds = {f"fold{k}": float(np.sqrt(np.mean((p[fold == k] - y[fold == k]) ** 2))) for k in sorted(set(fold))}
    pd.DataFrame([folds]).to_csv(RES / "approach3_folds.csv", index=False, float_format="%.3f")
    m = fit(Q, R, y, cfg)
    m["cv"] = {k: r[k] for k in ("rmse", "mae", "pearson", "under", "over")}
    (W / "approach3.json").write_text(json.dumps(m, indent=1))
    pd.set_option("display.width", 250, "display.max_colwidth", 100)
    print(grid.head(8).to_string(index=False))
    print("per-fold RMSE:", {k: round(v, 2) for k, v in folds.items()})
    print("terms:", len(m["tfidf"]["idf"]), "documents:", m["tfidf"]["n_docs"])


if __name__ == "__main__":
    main()
