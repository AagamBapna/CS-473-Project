"""Cross-validate every Approach 1 setting on the team's shared folds, then export the best setting per option.

  python part2/approach1/training/cv_approach1.py            # grid + export to part2/submission/weights/

Folds: part2/folds.csv (KFold(5, shuffle=True, random_state=42) on CSV row order, shared by all approaches).
Everything fitted (IDF tables, distance -> grade mappings, rubric weights, the token fallback) is fitted on
the four training folds only. Predictions on the held-out fold go through Approach1Model.score_analysis,
the same code the grader runs. The setting with the lowest CV RMSE per option is then refitted on all 174
training pairs and written to submission/weights/approach1_option{1,2,3}.json.

Outputs (part2/approach1/results/): approach1_grid.csv (every setting), approach1_cross_validation.csv
(chosen setting per option), approach1_predictions.csv (out-of-fold predictions), approach1_folds.csv
(per-fold RMSE).
"""
import itertools
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a1_core as C  # noqa: E402
from a1_model import Approach1Model  # noqa: E402

PART2 = HERE.parents[1]
RES = HERE.parent / "results"
RES.mkdir(exist_ok=True)
CACHE = HERE.parent / "cache_analyses.pkl"      # parsed edit scripts (git-ignored, rebuilt in ~5 s)
WEIGHTS = PART2 / "submission" / "weights"
FILE = {"A": "approach1_option1.json", "B": "approach1_option2.json", "C": "approach1_option3.json"}


def load():
    df = pd.read_csv(PART2 / "data" / "training_data_Part2.csv")
    folds = pd.read_csv(PART2 / "folds.csv").set_index("id")["fold"]
    df["fold"] = df["id"].map(folds).astype(int)
    if CACHE.exists():
        an = pickle.loads(CACHE.read_bytes())
    else:
        an = {rm: [C.a1_ast.analyse(q, r, rm) for q, r in zip(df.q, df.r)] for rm in (True, False)}
        an["apted"] = [C.apted_distance(q, r) for q, r in zip(df.q, df.r)]
        CACHE.write_bytes(pickle.dumps(an))
    return df, an


def metrics(y, p):
    e = p - y
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                pearson=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"),
                under=int(np.sum(p < y)), over=int(np.sum(p > y)))


# ------------------------------------------------------------------------------------ fitting a setting
def fit_cfg(s, an, y):
    """Fit setting s on the analyses `an` with grades y; returns the JSON-able config Approach1Model reads."""
    ok = np.array([a["ok"] for a in an])
    tok = np.array([a["tok_sim"] for a in an])
    cfg = dict(s, mean_grade=float(y.mean()), fallback=C.fit_linear(tok, y))
    if s["option"] in ("B",) or (s["option"] == "C" and s.get("idf")):
        cfg["idf_full"] = C.fit_idf(an, "full", s.get("docs", "r"))
        cfg["idf_type"] = C.fit_idf(an, "type", s.get("docs", "r"))
    model = Approach1Model(cfg=cfg)
    idx = np.where(ok)[0]
    if s["option"] == "A":
        d = np.array([C.dist_a(an[i], s["w_mov"], 1.0, s["norm"]) for i in idx])
    elif s["option"] == "B":
        d = np.array([C.dist_b(an[i], cfg["idf_full"], cfg["idf_type"], s["scheme"], s["w_mov"], s["norm"])
                      for i in idx])
    else:
        X = np.array([C.op_shares(an[i], s["nested"], s["denom"], model._idf()) for i in idx])
        base, w = C.fit_rubric(X, y[idx], s["lam"])
        cfg.update(base=base, w=[float(v) for v in w], features=C.rubric_keys(s["nested"]))
        return cfg
    cfg["map"] = C.FITTERS[s["map"]](d, y[idx]) if s["map"] != "none" else {"kind": "none"}
    return cfg


def cv_setting(s, df, an, y):
    pred = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        tr, te = np.where(df.fold != k)[0], np.where(df.fold == k)[0]
        model = Approach1Model(cfg=fit_cfg(s, [an[i] for i in tr], y[tr]))
        for i in te:
            pred[i] = model.score_analysis(an[i], df.q[i], df.r[i])
    return pred


def label(s):
    return " ".join(f"{k}={v}" for k, v in s.items() if k != "option")


def main():
    df, AN = load()
    y = df.manual_grade.to_numpy(float)
    rows, preds, settings = [], {}, {}

    def record(option, setting_label, p, s=None):
        rows.append(dict(option=option, setting=setting_label, **metrics(y, p)))
        preds[(option, setting_label)] = p
        settings[(option, setting_label)] = s

    # ---------------- Option A: sqlglot.diff edit script, unit costs, one distance -> isotonic/linear map
    for rm, w_mov, norm, mp in itertools.product((True, False), (0.0, 0.5, 1.0), ("sum", "r", "log"),
                                                 ("isotonic", "linear", "none")):
        if mp == "none" and norm == "log":
            continue
        s = dict(option="A", root_match=rm, w_mov=w_mov, norm=norm, map=mp)
        record("A", "engine=sqlglot.diff " + label(s), cv_setting(s, df, AN[rm], y), s)

    # Option A alternative library (reported only): APTED tree edit distance, unit cost, no moves
    for norm, mp in itertools.product(("sum", "log"), ("linear", "isotonic")):
        p = np.zeros(len(df))
        an = AN[True]
        dist = np.array([np.nan if d is None else (d / (len(a["q_type"]) + len(a["r_type"])) if norm == "sum"
                                                   else math.log1p(d)) for a, d in zip(an, AN["apted"])])
        tok = np.array([a["tok_sim"] for a in an])
        for k in sorted(df.fold.unique()):
            tr, te = (df.fold != k).to_numpy(), (df.fold == k).to_numpy()
            okk = tr & np.isfinite(dist)
            m = C.FITTERS[mp](dist[okk], y[okk])
            fb = C.fit_linear(tok[tr], y[tr])
            for i in np.where(te)[0]:
                p[i] = C.apply_map(m, [dist[i]])[0] if np.isfinite(dist[i]) else C.apply_map(fb, [tok[i]])[0]
        record("A", f"engine=apted norm={norm} map={mp} (not exported)", p)

    # ---------------- Option B: IDF-weighted edit script -> isotonic/linear map
    for scheme, docs, w_mov, norm, mp in itertools.product(("full", "type", "mix"), ("qr", "r"), (0.0, 0.5, 1.0),
                                                           ("sum", "none"), ("isotonic", "linear")):
        s = dict(option="B", root_match=True, scheme=scheme, docs=docs, w_mov=w_mov, norm=norm, map=mp)
        record("B", label(s), cv_setting(s, df, AN[True], y), s)

    # ---------------- Option C: learned rubric, points per share of the query touched by each operation
    for nested, denom, idf, lam in itertools.product((False, True), ("sum", "q"), (None, "type", "mix"),
                                                     (1.0, 3.0, 10.0)):
        s = dict(option="C", root_match=True, nested=nested, denom=denom, idf=idf, docs="r", lam=lam)
        record("C", label(s), cv_setting(s, df, AN[True], y), s)

    # Option C variant (reported only): rubric per clause / per node role, log counts
    an = AN[True]
    ok = np.array([a["ok"] for a in an])
    tok = np.array([a["tok_sim"] for a in an])
    for scheme, lam in itertools.product(("clause", "role"), (1.0, 3.0, 10.0)):
        p = np.zeros(len(df))
        for k in sorted(df.fold.unique()):
            tr, te = (df.fold != k).to_numpy(), (df.fold == k).to_numpy()
            trok = tr & ok
            X = np.array([C.rubric_counts(an[i], scheme) for i in np.where(trok)[0]])
            b0, w = C.fit_rubric(X, y[trok], lam)
            fb = C.fit_linear(tok[tr], y[tr])
            for i in np.where(te)[0]:
                p[i] = np.clip(b0 - C.rubric_counts(an[i], scheme) @ w, 0, 100) if ok[i] \
                    else C.apply_map(fb, [tok[i]])[0]
        record("C", f"categories={scheme} x (missing/extra/changed) log-counts lam={lam} (not exported)", p)

    p = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        p[(df.fold == k).to_numpy()] = y[(df.fold != k).to_numpy()].mean()
    record("ref", "always predict the mean training grade", p)

    grid = pd.DataFrame(rows).sort_values(["option", "rmse"])
    grid.to_csv(RES / "approach1_grid.csv", index=False, float_format="%.4f")
    exportable = grid[[settings[(o, s)] is not None for o, s in zip(grid.option, grid.setting)]]
    best = pd.concat([exportable.groupby("option").head(1), grid[grid.option == "ref"]])
    best.to_csv(RES / "approach1_cross_validation.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 250, "display.max_colwidth", 110)
    for o in ("A", "B", "C"):
        print(grid[grid.option == o].head(6).to_string(index=False), "\n")
    print(best.to_string(index=False))

    out = pd.DataFrame({"id": df.id, "fold": df.fold, "manual_grade": y})
    fold_rows = []
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for _, r in best.iterrows():
        p = preds[(r.option, r.setting)]
        out[f"pred_{r.option}"] = np.round(p, 3)
        fold_rows.append({"option": r.option, **{f"fold{k}": float(np.sqrt(np.mean(
            (p[df.fold == k] - y[df.fold == k]) ** 2))) for k in sorted(df.fold.unique())}})
        s = settings[(r.option, r.setting)]
        if s is None:
            continue
        cfg = fit_cfg(s, AN[s["root_match"]], y)       # refit on all training pairs
        cfg["cv"] = {k: r[k] for k in ("rmse", "mae", "pearson", "under", "over")}
        (WEIGHTS / FILE[r.option]).write_text(json.dumps(cfg, indent=1))
        print(f"wrote weights/{FILE[r.option]}")
    out.to_csv(RES / "approach1_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RES / "approach1_folds.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
