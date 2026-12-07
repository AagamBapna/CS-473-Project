"""Approach 2 (text edit distance): cross-validation of unit x normalisation x mapping, and export.

  python approach2/cv_approach2.py            (run from part2/; needs data/training_data_Part2.csv or CS473_PART2_DATA)

Folds: the team's shared folds, KFold(5, shuffle=True, random_state=42) on CSV row order (part2/folds.csv).
A mapping (linear or isotonic) is fitted on the four training folds and applied to the held-out fold; "raw"
(100 x similarity) has nothing to fit. The setting with the lowest CV RMSE is refitted on all graded pairs and
written to submission/weights/approach2.json. Writes approach2/results/approach2_{grid,cross_validation,
predictions}.csv. The notebook's own result files (approach2_*.csv next to it) are left as they are.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
PART2 = HERE.parent
sys.path.insert(0, str(PART2 / "submission"))
import approach2 as A2  # noqa: E402

DATA = Path(os.environ.get("CS473_PART2_DATA", PART2 / "data" / "training_data_Part2.csv"))
RES = HERE / "results"; RES.mkdir(exist_ok=True)
UNITS, NORMS, MAPS = ("char", "token"), ("max", "sum", "r"), ("raw", "linear", "isotonic")


def fit_mapping(kind, sim, y):
    if kind == "linear":
        slope, intercept = np.polyfit(sim, y, 1)
        return {"kind": "linear", "intercept": float(intercept), "slope": float(slope)}
    if kind == "isotonic":
        iso = IsotonicRegression(y_min=0, y_max=100, increasing=True, out_of_bounds="clip").fit(sim, y)
        return {"kind": "isotonic", "x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}
    return {"kind": "raw"}


def metrics(y, p):
    e = np.asarray(p, float) - np.asarray(y, float)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "Pearson": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"),
            "Underpredictions": int((e < 0).sum()), "Overpredictions": int((e > 0).sum()), "Exact predictions": int((e == 0).sum())}


df = pd.read_csv(DATA); y = df.manual_grade.values.astype(float); n = len(df)
fold = np.zeros(n, int)
for k, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n))):
    fold[va] = k
grid, oof, per_fold = [], {}, []
for unit in UNITS:
    for norm in NORMS:
        sim = np.array([A2.similarity(q, r, unit, norm) for q, r in zip(df.q, df.r)])
        for kind in MAPS:
            p = np.zeros(n)
            for k in range(5):
                p[fold == k] = A2.apply_mapping(fit_mapping(kind, sim[fold != k], y[fold != k]), sim[fold == k])
            grid.append({"unit": unit, "normalisation": norm, "mapping": kind, **metrics(y, p)})
            oof[(unit, norm, kind)] = (sim, p)
            for k in range(5):
                per_fold.append({"unit": unit, "normalisation": norm, "mapping": kind, "Fold": k + 1,
                                 "RMSE": metrics(y[fold == k], p[fold == k])["RMSE"]})
grid = pd.DataFrame(grid).sort_values("RMSE").reset_index(drop=True)
grid.to_csv(RES / "approach2_grid.csv", index=False)
pd.DataFrame(per_fold).to_csv(RES / "approach2_cross_validation.csv", index=False)
print(grid.round(3).to_string(index=False))

b = grid.iloc[0]; key = (b.unit, b.normalisation, b.mapping); sim, p = oof[key]
pd.DataFrame({"id": df.id, "hw_num": df.hw_num, "question_number": df.question_number, "fold": fold + 1, "manual_grade": y,
              "similarity": sim, "predicted_grade": p, "error": p - y}).to_csv(RES / "approach2_predictions.csv", index=False)
cfg = {"unit": b.unit, "norm": b.normalisation, "mapping": fit_mapping(b.mapping, sim, y), "y_mean": float(y.mean()),
       "preprocess": "strip, rstrip(';'), collapse whitespace", "n_train": int(n),
       "cv": {k: (float(b[k]) if k in ("RMSE", "MAE", "Pearson") else int(b[k])) for k in ("RMSE", "MAE", "Pearson", "Underpredictions", "Overpredictions")}}
out = PART2 / "submission" / "weights" / "approach2.json"
out.write_text(json.dumps(cfg, indent=1))
print(f"\nchosen: unit={b.unit} normalisation={b.normalisation} mapping={b.mapping}  CV RMSE {b.RMSE:.2f} -> {out.relative_to(PART2)}")
# the exported model must reproduce a refit on all data
m = A2.load_model(PART2 / "submission" / "weights")
got = np.array([d["score"] for d in m.predict([{"id": str(i), "q": q, "r": r} for i, q, r in zip(df.id, df.q, df.r)])])
assert np.allclose(got, A2.apply_mapping(cfg["mapping"], sim)), "exported model differs"
