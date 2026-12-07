"""Train Approach 6 and export it for the autograder (plain JSON + numpy arrays, no pickles).

  python approach6/training/train_approach6.py                 # fit on all labeled data -> part2/submission/weights/
  from train_approach6 import fit_export             # used by cv_approach6.py for every training fold
"""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor

PARAMS = {"w_ridge": 0.5, "alphas": [float(a) for a in np.logspace(-1, 4, 26)],
          "n_trees": 500, "min_samples_leaf": 3, "max_features": 0.33, "seed": 0}


def fit_export(df, out, params=None, features=None, check=True, extra=None, frame=None, name="approach6"):
    """Fit on the labeled frame df (columns of training_data_Part2.csv) and write the artifacts to out."""
    p = {**PARAMS, **(params or {})}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    F = feature_frame(df) if frame is None else frame       # frame: precomputed features (version 2 adds execution features)
    y = df.manual_grade.values.astype(float)
    names = [c for c in F.columns if F[c].nunique(dropna=True) > 1]        # drop constants (training only)
    if features is not None:
        names = [c for c in names if features(c)]
    X = F[names].values
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, med)
    mean, scale = X.mean(0), X.std(0)
    scale[scale == 0] = 1.0
    ridge = RidgeCV(alphas=p["alphas"]).fit((X - mean) / scale, y)
    rf = RandomForestRegressor(p["n_trees"], min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                               random_state=p["seed"], n_jobs=4).fit(X, y)
    L, R, Fe, T, V, roots, off = [], [], [], [], [], [], 0
    for est in rf.estimators_:
        t = est.tree_
        L.append(np.where(t.children_left >= 0, t.children_left + off, -1)); R.append(np.where(t.children_right >= 0, t.children_right + off, -1))
        Fe.append(np.maximum(t.feature, 0)); T.append(t.threshold); V.append(t.value[:, 0, 0]); roots.append(off); off += t.node_count
    np.savez_compressed(out / f"{name}_forest.npz", left=np.concatenate(L).astype(np.int32), right=np.concatenate(R).astype(np.int32),
                        feature=np.concatenate(Fe).astype(np.int32), threshold=np.concatenate(T).astype(np.float64),
                        value=np.concatenate(V).astype(np.float64), roots=np.array(roots, np.int32))
    meta = {"features": names, "median": med.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "ridge_coef": ridge.coef_.tolist(), "ridge_intercept": float(ridge.intercept_), "ridge_alpha": float(ridge.alpha_),
            "w_ridge": p["w_ridge"], "y_mean": float(y.mean()), "n_train": int(len(y)),
            "forest": {k: p[k] for k in ("n_trees", "min_samples_leaf", "max_features", "seed")},
            "versions": {"sqlglot": __import__("sqlglot").__version__, "sklearn": __import__("sklearn").__version__}}
    meta.update(extra or {})
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    if check:    # the exported numpy model must reproduce scikit-learn exactly
        import approach6
        m = approach6.Approach6Model(out, name)
        e1 = np.abs(m.ridge(X) - ridge.predict((X - mean) / scale)).max(); e2 = np.abs(m.forest(X) - rf.predict(X)).max()
        fp, fc = m.forest(X[:20], contributions=True)
        e3 = np.abs(np.mean(m.val[m.roots]) + fc.sum(1) - fp).max()
        assert e1 < 1e-8 and e2 < 1e-8 and e3 < 1e-8, (e1, e2, e3)
    return names


if __name__ == "__main__":
    df = load()
    out = WEIGHTS
    cv_path = RES / "approach6_results.csv"
    extra = {}
    if cv_path.exists():
        r = pd.read_csv(cv_path).iloc[0]
        extra = {"cv_shared_folds": {k: float(r[k]) for k in ("RMSE", "MAE", "Pearson")}}
    names = fit_export(df, out, extra=extra)
    meta = json.loads((out / "approach6.json").read_text())
    size = sum(f.stat().st_size for f in out.glob("approach6*"))
    print(f"trained on {len(df)} pairs, {len(names)} features, ridge alpha {meta['ridge_alpha']:.1f}; wrote {out} ({size/1e6:.2f} MB)")
