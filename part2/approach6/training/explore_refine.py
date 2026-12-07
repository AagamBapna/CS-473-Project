"""Refinements for Approach 6, each judged on 10 reshuffled 5-fold CVs (seed 42 = shared folds)."""
import sys, warnings, time, itertools
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
from rapidfuzz.distance import Levenshtein
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
df = load(); y = df.manual_grade.values
X0 = pd.read_csv(RES / "features.csv")
X0 = X0[[c for c in X0 if X0[c].nunique(dropna=True) > 1 and not c.startswith("x_hw")]]
# variant: per-clause soft recall / precision instead of only the F-score loss
extra = []
for r in rows(df):
    f = {}
    tq, tr = a6_features.parse(r["q"]), a6_features.parse(r["r"])
    for c in a6_features.CLAUSES:
        f["c_rec_" + c] = f["c_pre_" + c] = np.nan
    if tq is not None and tr is not None:
        iq, ir = a6_features.clause_items(tq)[0], a6_features.clause_items(tr)[0]
        for c in a6_features.CLAUSES:
            a, b = iq[c], ir[c]
            if not a and not b: rec = pre = 1.0
            elif not a or not b: rec = pre = 0.0
            else:
                rec = sum(max(Levenshtein.normalized_similarity(x, z) for x in a) for z in b) / len(b)
                pre = sum(max(Levenshtein.normalized_similarity(x, z) for z in b) for x in a) / len(a)
            f["c_rec_" + c], f["c_pre_" + c] = rec, pre
    extra.append(f)
X1 = pd.concat([X0, pd.DataFrame(extra)], axis=1)
SEEDS = [42] + list(range(1, 10))
A = np.logspace(-1, 4, 26)
ridge = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=A))
def rf(leaf=3, mf=0.33, n=500): return lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n, min_samples_leaf=leaf, max_features=mf, random_state=0, n_jobs=4))
et = lambda: make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=4))
gbr = lambda: make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.7, min_samples_leaf=5, loss="huber", random_state=0))
_cache = {}
def oof(key, make, X, seed):
    k = (key, id(X), seed)
    if k not in _cache:
        fold = shared_folds(len(y), seed); p = np.zeros(len(y))
        for f in range(5):
            m = make().fit(X[fold != f], y[fold != f]); p[fold == f] = m.predict(X[fold == f])
        _cache[k] = p
    return _cache[k]
def score(parts, X, w=None):
    w = w or [1 / len(parts)] * len(parts); r = []
    for s in SEEDS:
        p = np.clip(sum(wi * oof(k, m, X, s) for wi, (k, m) in zip(w, parts)), 0, 100); r.append(metrics(y, p)["rmse"])
    return r[0], float(np.mean(r)), float(np.std(r))
def show(name, parts, X, w=None):
    a, b, c = score(parts, X, w); print(f"{name:46s} shared {a:6.2f}   10x {b:6.2f} ± {c:.2f}", flush=True); return b
R, F = ("ridge", ridge), ("rf3", rf())
print("== feature variant"); show("ridge              base", [R], X0); show("ridge              +rec/pre", [R], X1)
show("rf                 base", [F], X0); show("rf                 +rec/pre", [F], X1)
show("ridge+rf           base", [R, F], X0); show("ridge+rf           +rec/pre", [R, F], X1)
print("== forest settings (base features, blended 50/50 with ridge)")
for leaf, mf in itertools.product([2, 3, 5, 8], [0.2, 0.33, 0.5]):
    show(f"ridge+rf leaf={leaf} max_features={mf}", [R, (f"rf{leaf}_{mf}", rf(leaf, mf))], X0)
print("== blend weight of ridge (rest = rf)")
for w in [0, .25, .4, .5, .6, .75, 1]:
    show(f"w_ridge={w}", [R, F], X0, [w, 1 - w])
print("== other members"); show("ridge+et", [R, ("et", et)], X0); show("ridge+gbr", [R, ("gbr", gbr)], X0)
show("ridge+rf+gbr", [R, F, ("gbr", gbr)], X0); show("ridge+rf+et", [R, F, ("et", et)], X0)
