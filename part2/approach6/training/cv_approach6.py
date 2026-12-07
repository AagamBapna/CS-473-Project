"""Cross-validation of Approach 6 through the exported grader path, on the team's shared folds.

  python approach6/training/cv_approach6.py   (run from part2/)
Writes approach6/results/approach6_{results,cross_validation,predictions,ablation,blend,robustness,shift}.csv
"""
import sys, tempfile, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
from sklearn.model_selection import GroupKFold
from rapidfuzz.distance import Levenshtein
from train_approach6 import fit_export
import approach6

df = load(); y = df.manual_grade.values.astype(float); n = len(df)
fold = shared_folds(n)
pd.DataFrame({"id": df.id, "fold": fold + 1}).to_csv(PART2 / "folds.csv", index=False)      # shared by every approach


def run(fold, features=None, params=None):
    """Out-of-fold predictions: train+export on the other folds, grade the held-out fold via load_model/predict."""
    blend, ridge, forest = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in np.unique(fold):
        tr, va = df[fold != k], df[fold == k]
        with tempfile.TemporaryDirectory() as tmp:
            fit_export(tr, tmp, params=params, features=features, check=(k == 0))
            m = approach6.load_model(tmp, {"interface_version": 4, "threads": 4}, {})
            test = [{kk: v for kk, v in r.items()} for r in rows(va)]            # no grade, no explanation
            got = {d["id"]: d["score"] for d in m.predict(test, {})}
            assert len(got) == len(va) and all(isinstance(v, float) and 0 <= v <= 100 for v in got.values())
            blend[fold == k] = [got[str(i)] for i in va.id]
            X, _ = m.matrix(test); ridge[fold == k] = m.ridge(X); forest[fold == k] = m.forest(X)        # unclipped
    return blend, ridge, forest


def row(name, p, **kw):
    m = metrics(y, p)
    return {"": name, "RMSE": m["rmse"], "MAE": m["mae"], "Pearson": m["pearson"], "Underpredictions": m["under"],
            "Overpredictions": m["over"], "Exact predictions": int((np.asarray(p) == y).sum()), **kw}


# ---------------------------------------------------------------- main result (shared folds)
blend, ridge, forest = run(fold)
mean_oof = np.zeros(n)
for k in range(5): mean_oof[fold == k] = y[fold != k].mean()
char = np.array([100 * Levenshtein.normalized_similarity(" ".join(str(a).split()).rstrip(";"), " ".join(str(b).split()).rstrip(";")) for a, b in zip(df.q, df.r)])
clip = lambda v: np.clip(v, 0, 100)
res = pd.DataFrame([row("Approach 6: ridge + forest blend", blend), row("  ridge only", clip(ridge)), row("  forest only", clip(forest)),
                    row("Reference: mean training grade", mean_oof), row("Reference: 100 x char-level similarity (uncalibrated)", char)])
res.to_csv(RES / "approach6_results.csv", index=False); print(res.round(3).to_string(index=False))
cvt = pd.DataFrame([{"Fold": k + 1, "n": int((fold == k).sum()), **{c: metrics(y[fold == k], p[fold == k])["rmse"] for c, p in
                    [("Approach 6 RMSE", blend), ("Ridge RMSE", clip(ridge)), ("Forest RMSE", clip(forest)), ("Mean-grade RMSE", mean_oof)]}} for k in range(5)])
cvt.to_csv(RES / "approach6_cross_validation.csv", index=False); print("\n", cvt.round(2).to_string(index=False))
print("mean of fold RMSEs:", cvt["Approach 6 RMSE"].mean().round(2), "± sd", cvt["Approach 6 RMSE"].std().round(2))
pd.DataFrame({"id": df.id, "hw_num": df.hw_num, "question_number": df.question_number, "fold": fold + 1, "manual_grade": y,
              "prediction": blend, "ridge": clip(ridge), "forest": clip(forest)}).to_csv(RES / "approach6_predictions.csv", index=False)

# ---------------------------------------------------------------- RQ3 (a): blend weight, everything else fixed
bl = pd.DataFrame([{"w_ridge": w, "w_forest": 1 - w, **{k: v for k, v in row("", np.clip(w * ridge + (1 - w) * forest, 0, 100)).items() if k}} for w in (0, .25, .5, .75, 1)])
bl.to_csv(RES / "approach6_blend.csv", index=False); print("\nBLEND WEIGHT\n", bl.round(3).to_string(index=False))

# ---------------------------------------------------------------- RQ3 (b): feature families, model fixed
fam = {"all 88 features (submitted)": None,
       "text / token only": lambda c: c.startswith("t_") or c.startswith("x_len"),
       "AST edit script only": lambda c: c.startswith("a_") or c.startswith("x_nodes"),
       "clause comparison only": lambda c: c.startswith("c_") or c == "a_parse_fail" or (c.startswith("x_") and not c.startswith(("x_len", "x_nodes"))),
       "without clause features": lambda c: not c.startswith("c_"),
       "without AST edit script": lambda c: not (c.startswith("a_") and c != "a_parse_fail"),
       "without text / token": lambda c: not c.startswith("t_")}
ab = []
for name, pred in fam.items():
    b = blend if pred is None else run(fold, features=pred)[0]
    ab.append({k if k else "features": v for k, v in row(name, b).items()})
ab = pd.DataFrame(ab); ab.to_csv(RES / "approach6_ablation.csv", index=False); print("\nFEATURE FAMILIES\n", ab.round(3).to_string(index=False))

# ---------------------------------------------------------------- robustness
gfold = np.zeros(n, int)
for k, (_, va) in enumerate(GroupKFold(n_splits=5).split(df, groups=df.question)): gfold[va] = k
gb = run(gfold)[0]
F = feature_frame(df); e = blend - y
rob = [{"slice": "all (shared folds)", "n": n, **metrics(y, blend)}, {"slice": "unseen questions (GroupKFold by hw:question)", "n": n, **metrics(y, gb)}]
def add(label, mask):
    if mask.sum() >= 3: rob.append({"slice": label, "n": int(mask.sum()), **metrics(y[mask], blend[mask]), "bias": float(e[mask].mean())})
for h in sorted(df.hw_num.unique()): add(f"homework {h}", (df.hw_num == h).values)
for d in sorted(df.db_instance_path.unique()): add(f"database {Path(d).name}", (df.db_instance_path == d).values)
add("q does not parse (token fallback)", (F.a_parse_fail == 1).values); add("q parses", (F.a_parse_fail == 0).values)
add("r has a sub-query", (F.x_inner_r > 0).values); add("r has no sub-query", (F.x_inner_r == 0).values)
add("r has a set operation", (F.x_set_r > 0).values); add("r has >= 2 joins", (F.x_join_r >= 2).values)
for lo, hi in [(0, 40), (40, 60), (60, 75), (75, 90), (90, 100)]: add(f"manual grade in ({lo}, {hi}]" if lo else "manual grade in [0, 40]", ((y > lo) & (y <= hi)) if lo else (y <= 40))
rob = pd.DataFrame(rob); rob.to_csv(RES / "approach6_robustness.csv", index=False); print("\nROBUSTNESS\n", rob.round(2).to_string(index=False))

# ---------------------------------------------------------------- under-prediction trade-off: add a constant to every prediction
sh = pd.DataFrame([{"shift": s, **metrics(y, np.clip(blend + s, 0, 100))} for s in (0, 1, 2, 3, 4, 5, 7.5, 10)])
sh["under_by_10+"] = [int(((np.clip(blend + s, 0, 100) - y) <= -10).sum()) for s in sh["shift"]]
sh.to_csv(RES / "approach6_shift.csv", index=False); print("\nSHIFT\n", sh.round(3).to_string(index=False))
