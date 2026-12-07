"""Approach 5 (Graph2Vec of SQL ASTs): cross-validation on the shared folds and export.

  python part2/approach5/train_approach5.py

Graph2Vec is fitted on the q and r graphs of the training folds only; the held-out fold is embedded with
Graph2Vec.infer. The cosine -> grade mapping and the token fallback are fitted on the training folds too.
The best setting is refitted on all 174 pairs and written to part2/submission/weights/approach5.*.
"""
import itertools
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
PART2 = HERE.parent
sys.path.insert(0, str(PART2 / "submission"))
sys.path.insert(0, str(PART2 / "approach1" / "training"))
import a1_ast  # noqa: E402
import a1_core as C  # noqa: E402
import approach5 as A5  # noqa: E402
from karateclub import Graph2Vec  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
W = PART2 / "submission" / "weights"


def metrics(y, p):
    e = p - y
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                pearson=float(np.corrcoef(y, p)[0, 1]), under=int((e < 0).sum()), over=int((e > 0).sum()))


def fit(q, r, y, cfg):
    graphs = [g for s in q + r for g in [A5.build_graph(s, cfg["label"])] if g is not None]
    g2v = Graph2Vec(wl_iterations=cfg["wl"], use_node_attribute="feature", dimensions=cfg["dim"], workers=1,
                    down_sampling=0.0, epochs=cfg["epochs"], learning_rate=0.025, min_count=cfg["min_count"], seed=42)
    g2v.fit(graphs)
    m = A5.Approach5Model(dict(cfg), g2v)
    d = m.distances(list(zip(q, r)))
    ok = np.isfinite(d)
    tok = np.array([a1_ast.token_similarity(a, b) for a, b in zip(q, r)])
    m.cfg.update(map=C.FITTERS[cfg["map"]](d[ok], y[ok]), fallback=C.fit_linear(tok, y), mean_grade=float(y.mean()),
                 n_graphs=len(graphs))
    return m


def main():
    df = pd.read_csv(PART2 / "data" / "training_data_Part2.csv")
    fold = df["id"].map(pd.read_csv(PART2 / "folds.csv").set_index("id")["fold"]).to_numpy()
    y = df.manual_grade.to_numpy(float)
    Q, R = list(df.q), list(df.r)
    rows, best = [], None
    grid = [dict(label=l, wl=w, dim=d, epochs=e, min_count=mc, map=mp)
            for l, w, d, e, mc, mp in itertools.product(("type", "full"), (2, 3), (64,), (20,), (1, 5), ("isotonic",))]
    grid += [dict(label="type", wl=2, dim=128, epochs=10, min_count=5, map="isotonic"),      # Karate Club defaults
             dict(label="type", wl=2, dim=64, epochs=20, min_count=1, map="linear")]
    for cfg in grid:
        p = np.zeros(len(y))
        for k in sorted(set(fold)):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            m = fit([Q[i] for i in tr], [R[i] for i in tr], y[tr], cfg)
            p[te] = [o["score"] for o in m.predict([{"id": i, "q": Q[i], "r": R[i]} for i in te])]
        r = dict(setting=" ".join(f"{k}={v}" for k, v in cfg.items()), **metrics(y, p))
        rows.append(r)
        print(r["setting"], round(r["rmse"], 3), flush=True)
        if best is None or r["rmse"] < best[0]["rmse"]:
            best = (r, cfg, p)
    g = pd.DataFrame(rows).sort_values("rmse")
    g.to_csv(RES / "approach5_grid.csv", index=False, float_format="%.4f")
    r, cfg, p = best
    pd.DataFrame([r]).to_csv(RES / "approach5_cross_validation.csv", index=False, float_format="%.4f")
    pd.DataFrame({"id": df.id, "fold": fold, "manual_grade": y, "prediction": np.round(p, 3)}).to_csv(
        RES / "approach5_predictions.csv", index=False)
    m = fit(Q, R, y, cfg)
    m.cfg["cv"] = {k: r[k] for k in ("rmse", "mae", "pearson", "under", "over")}
    m.cfg["versions"] = {"gensim": __import__("gensim").__version__, "numpy": np.__version__}
    (W / "approach5.json").write_text(json.dumps(m.cfg, indent=1))
    joblib.dump(m.g2v, W / "approach5_graph2vec.joblib", compress=3)
    print("best:", r)


if __name__ == "__main__":
    main()
