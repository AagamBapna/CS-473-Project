"""Part 2 - Approach 4: Dense Embedding Similarity.

Pipeline
  1. Preprocess q and r exactly like Approach 2 (strip, drop trailing ';', collapse whitespace).
  2. Embed q and r with a sentence-transformers model (L2-normalised, mean pooling).
  3. cos = cosine(emb(q), emb(r)).
  4. Map cos -> grade with a calibrator fitted ONLY on the training folds:
       raw      : 100 * cos                      (no learning, sanity baseline)
       linear   : grade = a + b * cos            (least squares)
       isotonic : monotone step function of cos  (sklearn IsotonicRegression)
     All predictions clipped to [0, 100].
  5. 5-fold CV with KFold(n_splits=5, shuffle=True, random_state=42) - the same folds
     Approach 2 uses in the team repo.

Models compared (general vs code-oriented):
  general : sentence-transformers/all-MiniLM-L6-v2 (384-d)
            sentence-transformers/all-mpnet-base-v2 (768-d)
            BAAI/bge-base-en-v1.5 (768-d)
  code    : jinaai/jina-embeddings-v2-base-code (768-d)
            microsoft/unixcoder-base (768-d, mean pooling added by sentence-transformers)

Usage (from the repo root; the CSV lives in part2/data/, which git ignores)
  pip install sentence-transformers scikit-learn scipy pandas numpy
  python part2/approach4/approach4_cv.py                 # CV over all models -> part2/approach4/results/
  python part2/approach4/approach4_cv.py --export        # fit MiniLM + linear on ALL training data and
                                                         # write part2/submission/weights/approach4.json

Why the submission uses MiniLM and not the CV winner (bge): the grader runs offline and only provides the
staff "minilm" encoder asset, so that is the only embedding model the leaderboard code can load.

Outputs (part2/approach4/results/)
  approach4_results.csv            one row per (model, calibrator): RMSE, MAE, Pearson, under/over
  approach4_cross_validation.csv   per-fold RMSE for every setting
  approach4_predictions.csv        out-of-fold predictions of the best setting
  approach4_by_db.csv              best setting broken down by database / homework
  best_setting.json                best model + calibrator fitted on all training data
  part2/approach4/embeddings_cache/*.npz   cached embeddings, git-ignored (re-runs are instant)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

DEFAULT_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "BAAI/bge-base-en-v1.5",
    "jinaai/jina-embeddings-v2-base-code",
    "microsoft/unixcoder-base",
]
CALIBRATORS = ["raw", "linear", "isotonic"]
SEED = 42
HERE = Path(__file__).resolve().parent                  # part2/approach4
PART2 = HERE.parent
CACHE = HERE / "embeddings_cache"
RES = HERE / "results"
DATA = PART2 / "data" / "training_data_Part2.csv"
SUB_WEIGHTS = PART2 / "submission" / "weights" / "approach4.json"
EXPORT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EXPORT_CALIBRATOR = "linear"


# ---------------------------------------------------------------- preprocessing
def preprocess(query):
    query = str(query).strip().rstrip(";")
    return re.sub(r"\s+", " ", query)


# ---------------------------------------------------------------- embeddings
def load_encoder(name):
    from sentence_transformers import SentenceTransformer
    kw = {"trust_remote_code": True} if "jina" in name else {}
    model = SentenceTransformer(name, device=None, **kw)
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    return model


def embed(name, texts, encoder=None):
    """Return L2-normalised embeddings; cached on disk per model."""
    CACHE.mkdir(exist_ok=True)
    key = re.sub(r"[^\w.-]", "_", name)
    path = CACHE / f"{key}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        cached = dict(zip(z["texts"].tolist(), z["vecs"]))
    else:
        cached = {}
    missing = [t for t in dict.fromkeys(texts) if t not in cached]
    if missing:
        encoder = encoder or load_encoder(name)
        vecs = encoder.encode(missing, batch_size=32, normalize_embeddings=True,
                              show_progress_bar=False)
        cached.update(zip(missing, vecs))
        np.savez(path, texts=np.array(list(cached), dtype=object),
                 vecs=np.stack(list(cached.values())))
    return np.stack([cached[t] for t in texts])


def cosine_scores(name, q_texts, r_texts):
    eq = embed(name, q_texts)
    er = embed(name, r_texts)
    return np.sum(eq * er, axis=1)  # already unit-norm


# ---------------------------------------------------------------- calibration
class Calibrator:
    def __init__(self, kind):
        self.kind = kind
        self.model = None

    def fit(self, cos, y):
        if self.kind == "linear":
            self.model = LinearRegression().fit(cos.reshape(-1, 1), y)
        elif self.kind == "isotonic":
            self.model = IsotonicRegression(y_min=0, y_max=100, out_of_bounds="clip",
                                            increasing=True).fit(cos, y)
        return self

    def predict(self, cos):
        if self.kind == "raw":
            p = 100 * cos
        elif self.kind == "linear":
            p = self.model.predict(cos.reshape(-1, 1))
        else:
            p = self.model.predict(cos)
        return np.clip(p, 0, 100)

    def to_json(self):
        if self.kind == "linear":
            return {"kind": "linear", "intercept": float(self.model.intercept_),
                    "slope": float(self.model.coef_[0])}
        if self.kind == "isotonic":
            return {"kind": "isotonic", "x": self.model.X_thresholds_.tolist(),
                    "y": self.model.y_thresholds_.tolist()}
        return {"kind": "raw"}


# ---------------------------------------------------------------- evaluation
def evaluate(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return {
        "RMSE": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "MAE": float(np.mean(np.abs(predicted - actual))),
        "Pearson": float(pearsonr(actual, predicted)[0]) if np.std(predicted) > 0 else float("nan"),
        "Underpredictions": int(np.sum(predicted < actual)),
        "Overpredictions": int(np.sum(predicted > actual)),
        "Exact predictions": int(np.sum(predicted == actual)),
    }


def cross_validate(cos, y, kind):
    """Out-of-fold predictions + per-fold RMSE, same folds as Approach 2."""
    oof = np.zeros_like(y, dtype=float)
    fold_rmse = []
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in kf.split(cos):
        cal = Calibrator(kind).fit(cos[tr], y[tr])
        oof[va] = cal.predict(cos[va])
        fold_rmse.append(float(np.sqrt(np.mean((oof[va] - y[va]) ** 2))))
    return oof, fold_rmse


# ---------------------------------------------------------------- main
def run_cv(df, models):
    y = df["manual_grade"].to_numpy(float)
    q, r = df["q_clean"].tolist(), df["r_clean"].tolist()
    rows, folds, oofs, coss = [], [], {}, {}

    for name in models:
        try:
            cos = cosine_scores(name, q, r)
        except Exception as e:  # a model that fails to download/load shouldn't kill the run
            print(f"[skip] {name}: {type(e).__name__}: {e}")
            continue
        coss[name] = cos
        print(f"{name}: cos mean={cos.mean():.3f} min={cos.min():.3f} max={cos.max():.3f} "
              f"| Pearson(cos, grade)={pearsonr(cos, y)[0]:.3f}")
        for kind in CALIBRATORS:
            oof, fr = cross_validate(cos, y, kind)
            m = evaluate(y, oof)
            rows.append({"Model": name, "Calibrator": kind, **m})
            folds += [{"Model": name, "Calibrator": kind, "Fold": i + 1, "RMSE": v}
                      for i, v in enumerate(fr)]
            oofs[(name, kind)] = oof

    if not rows:
        raise SystemExit("No model could be loaded - check internet access to huggingface.co.")
    RES.mkdir(exist_ok=True)
    res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    res.to_csv(RES / "approach4_results.csv", index=False)
    pd.DataFrame(folds).to_csv(RES / "approach4_cross_validation.csv", index=False)

    best = res.iloc[0]
    best_key = (best["Model"], best["Calibrator"])
    out = df[["id", "hw_num", "question_number", "db_instance_path", "manual_grade"]].copy()
    out["cosine"] = coss[best_key[0]]
    out["predicted_grade"] = oofs[best_key]
    out["error"] = out["predicted_grade"] - out["manual_grade"]
    out.to_csv(RES / "approach4_predictions.csv", index=False)

    by = [{"Group": f"db={k}", "n": len(g), **evaluate(g.manual_grade, g.predicted_grade)}
          for k, g in out.groupby("db_instance_path")]
    by += [{"Group": f"hw={k}", "n": len(g), **evaluate(g.manual_grade, g.predicted_grade)}
           for k, g in out.groupby("hw_num")]
    pd.DataFrame(by).to_csv(RES / "approach4_by_db.csv", index=False)

    # Fit the best calibrator on ALL training data for leaderboard / test-time use.
    final = Calibrator(best_key[1]).fit(coss[best_key[0]], y)
    json.dump({"encoder": best_key[0], "preprocess": "strip, rstrip(';'), collapse whitespace",
               "normalize_embeddings": True, "calibrator": final.to_json(),
               "cv_rmse": float(best["RMSE"])},
              open(RES / "best_setting.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print("\n=== 5-fold CV (sorted by RMSE) ===")
    print(res.round(3).to_string(index=False))
    print(f"\nBest: {best_key[0]} + {best_key[1]}")
    print(pd.DataFrame(by).round(3).to_string(index=False))
    print("\nLargest errors (best setting):")
    print(out.reindex(out.error.abs().sort_values(ascending=False).index)
          .head(5)[["id", "manual_grade", "cosine", "predicted_grade"]].round(3).to_string(index=False))


def export_submission(df):
    """Fit the submission setting (MiniLM + linear) on ALL training rows and write its weights."""
    y = df["manual_grade"].to_numpy(float)
    cos = cosine_scores(EXPORT_MODEL, df["q_clean"].tolist(), df["r_clean"].tolist())
    cal = Calibrator(EXPORT_CALIBRATOR).fit(cos, y)
    oof, _ = cross_validate(cos, y, EXPORT_CALIBRATOR)
    m = evaluate(y, oof)
    SUB_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"encoder": EXPORT_MODEL, "asset_key": "minilm",
               "preprocess": "strip, rstrip(';'), collapse whitespace",
               "normalize_embeddings": True, "max_seq_length": 256,
               "calibrator": cal.to_json(), "y_mean": float(y.mean()),
               "cv": {k: m[k] for k in ("RMSE", "MAE", "Pearson", "Underpredictions", "Overpredictions")}},
              open(SUB_WEIGHTS, "w"), indent=2)
    print(f"wrote {SUB_WEIGHTS}: {cal.to_json()} | CV RMSE {m['RMSE']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--export", action="store_true",
                    help="write part2/submission/weights/approach4.json (MiniLM + linear, fit on all rows)")
    a = ap.parse_args()
    df = pd.read_csv(a.data)
    df["q_clean"] = df["q"].map(preprocess)
    df["r_clean"] = df["r"].map(preprocess)
    if a.export:
        export_submission(df)
    else:
        run_cv(df, a.models)
