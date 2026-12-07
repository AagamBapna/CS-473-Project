"""Extra-credit experiment: does the LLM-written description of the student's query help?

Compares Approach 6 with and without the d_* features (description vs. question prompt). Same model, same
folds (seed 42 = shared folds, plus 9 reshuffles). The IDF of the description features is refitted on every
training fold. Writes results/approach6_description.csv.

  python approach6/training/explore_description.py      (run from part2/)
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from train_approach6 import PARAMS
from description_features import description_features, fit_idf

df = load(); y = df.manual_grade.values.astype(float); n = len(df)
assert DESC in df.columns, f"the training CSV has no {DESC} column"
BASE = feature_frame(df)
SEEDS = [42] + list(range(1, 10))


def blend(Xtr, ytr, Xva):
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    Xtr, Xva = np.where(np.isfinite(Xtr), Xtr, med), np.where(np.isfinite(Xva), Xva, med)
    keep = Xtr.std(0) > 0; Xtr, Xva = Xtr[:, keep], Xva[:, keep]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    r = RidgeCV(alphas=PARAMS["alphas"]).fit((Xtr - mu) / sd, ytr).predict((Xva - mu) / sd)
    f = RandomForestRegressor(PARAMS["n_trees"], min_samples_leaf=PARAMS["min_samples_leaf"], max_features=PARAMS["max_features"],
                              random_state=PARAMS["seed"], n_jobs=4).fit(Xtr, ytr).predict(Xva)
    return np.clip(0.5 * r + 0.5 * f, 0, 100)


def oof(variant, seed):
    fold = shared_folds(n, seed); p = np.zeros(n)
    for k in range(5):
        tr, va = fold != k, fold == k
        idf = fit_idf(list(df.question_prompt[tr]) + list(df[DESC][tr].astype(str)))                 # training fold only
        D = pd.DataFrame([description_features(a, b, idf) for a, b in zip(df.question_prompt, df[DESC])])
        X = {"base": BASE, "base + description": pd.concat([BASE, D], axis=1), "description only": D}[variant].values
        p[va] = blend(X[tr], y[tr], X[va])
    return p


out = []
for v in ("base", "base + description", "description only"):
    r = []
    for s in SEEDS:
        p = oof(v, s); r.append(metrics(y, p)["rmse"])
        if s == 42: m = metrics(y, p)
    out.append({"features": v, "RMSE": m["rmse"], "MAE": m["mae"], "Pearson": m["pearson"], "Underpredictions": m["under"],
                "Overpredictions": m["over"], "RMSE_10_reshuffles": np.mean(r), "SD_10_reshuffles": np.std(r),
                "reshuffles_better_than_base": int(np.sum(np.array(r) < np.array(base_r))) if v != "base" else 0})
    if v == "base": base_r = r
    print(f"{v:20s} shared {m['rmse']:.2f}   10x {np.mean(r):.2f} ± {np.std(r):.2f}", flush=True)
res = pd.DataFrame(out); res.to_csv(RES / "approach6_description.csv", index=False); print(res.round(3).to_string(index=False))
