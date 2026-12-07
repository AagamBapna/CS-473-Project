"""Model comparison for Approach 6: shared folds (seed 42) + 9 more reshuffles, same features for every model."""
import sys, warnings, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, HuberRegressor, LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.dummy import DummyRegressor
warnings.filterwarnings("ignore")

df = load(); y = df.manual_grade.values
X = pd.read_csv(RES / "features.csv")
X = X[[c for c in X if X[c].nunique(dropna=True) > 1]]
HW = [c for c in X if c.startswith("x_hw")]
SETS = {"all": list(X.columns), "no_hw": [c for c in X if c not in HW],
        "text": [c for c in X if c.startswith("t_") or c.startswith("x_len")],
        "ast": [c for c in X if c.startswith("a_") or c.startswith("x_nodes")],
        "clause": [c for c in X if c.startswith("c_") or c in ("a_parse_fail",)]}
lin = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
tree = lambda m: make_pipeline(SimpleImputer(strategy="median"), m)
A = np.logspace(-1, 4, 26)
MODELS = {
    "mean": lambda: DummyRegressor(),
    "ols": lambda: lin(LinearRegression()),
    "ridge": lambda: lin(RidgeCV(alphas=A)),
    "lasso": lambda: lin(LassoCV(cv=5, n_alphas=40, max_iter=20000)),
    "enet": lambda: lin(ElasticNetCV(l1_ratio=[.2, .5, .8], cv=5, n_alphas=30, max_iter=20000)),
    "huber": lambda: lin(HuberRegressor(alpha=30, max_iter=2000)),
    "svr": lambda: lin(SVR(C=30, epsilon=5, gamma="scale")),
    "knn15": lambda: lin(KNeighborsRegressor(15, weights="distance")),
    "rf": lambda: tree(RandomForestRegressor(500, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=4)),
    "et": lambda: tree(ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=4)),
    "gbr": lambda: tree(GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.7,
                                                  min_samples_leaf=5, loss="huber", random_state=0)),
}
SEEDS = [42] + list(range(1, 10))
def oof(make, cols, seed):
    fold = shared_folds(len(y), seed); p = np.zeros(len(y))
    for k in range(5):
        m = make().fit(X.loc[fold != k, cols], y[fold != k])
        p[fold == k] = np.clip(m.predict(X.loc[fold == k, cols]), 0, 100)
    return p
out = []; P = {}
want = sys.argv[1:] or ["all"]
KEEP = set((__import__("os").environ.get("A6_MODELS") or ",".join(MODELS)).split(","))
MODELS = {k: v for k, v in MODELS.items() if k in KEEP}
for sname in want:
    for mname, make in MODELS.items():
        if mname == "mean" and sname != want[0]:
            continue
        t = time.time(); r = []
        for s in SEEDS:
            p = oof(make, SETS[sname], s); r.append(metrics(y, p)["rmse"])
            if s == 42: P[(sname, mname)] = p; m42 = metrics(y, p)
        out.append(dict(features=sname, model=mname, n_feat=len(SETS[sname]), rmse_shared=m42["rmse"], mae=m42["mae"],
                        pearson=m42["pearson"], under=m42["under"], over=m42["over"], rmse_10x=np.mean(r), sd_10x=np.std(r)))
        print(f"{sname:7s} {mname:6s} shared {m42['rmse']:.2f}  10x {np.mean(r):.2f} ± {np.std(r):.2f}  [{time.time()-t:.0f}s]", flush=True)
res = pd.DataFrame(out).sort_values("rmse_10x"); print(res.round(3).to_string(index=False))
res.to_csv(RES / f"explore_{'_'.join(want)}.csv", index=False)
# simple blends on the shared folds
for a, b in [("ridge", "rf"), ("ridge", "et"), ("ridge", "gbr"), ("rf", "gbr"), ("et", "svr")]:
    k1, k2 = (want[0], a), (want[0], b)
    if k1 in P and k2 in P:
        print(f"blend {a}+{b} shared: {metrics(y, (P[k1] + P[k2]) / 2)['rmse']:.2f}")
