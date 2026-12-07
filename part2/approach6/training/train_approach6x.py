"""Approach 6, version 2: the same ridge + forest blend with 27 execution features added (a6_exec.py).

  python approach6/training/train_approach6x.py      (run from part2/; needs part2/data/training_data_Part2.csv)

q and r are run on the course SQLite databases in part2/submission/weights/db/ and their result sets are
compared. Cross-validation goes through the exported artifacts and approach6.load_model / predict (the
grader's path) on the shared folds and on reshuffled folds, for the database-free model (version 1) and
version 2. Then version 2 is fitted on all training pairs and written to submission/weights/approach6x.*.
"""
import json, os, sys, tempfile, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
from train_approach6 import fit_export
import approach6, a6_exec

DBDIR = WEIGHTS / "db"
EXEC = {"max_calls": 6000, "hard_seconds": 8.0, "budget_seconds": 220.0}


def exec_frame(df):
    """Base features plus execution features for every training pair (NaN where the queries cannot be run)."""
    m = approach6.Approach6Exec.__new__(approach6.Approach6Exec)
    m.cfg = {**EXEC, "budget_seconds": 1e9, "db_by_hw": db_by_hw(df)}
    m.dbdir, m.clock, m.runners = DBDIR, {"spent": 0.0}, {}
    ex = pd.DataFrame([m.exec_features(r) for r in rows(df)], index=df.index).reindex(columns=a6_exec.NAMES)
    return pd.concat([feature_frame(df), ex], axis=1), ex


def db_by_hw(df):
    return {str(h): str(p).replace("\\", "/").split("/")[-1] for h, p in df.groupby("hw_num").db_instance_path.first().items()}


def export_both(tr, frame_tr, out, meta_exec, check=False):
    fit_export(tr, out, check=check)                                                  # version 1 (no database)
    fit_export(tr, out, check=check, frame=frame_tr, name="approach6x", extra={"exec": meta_exec})
    link = Path(out) / "db"
    if not link.exists():
        os.symlink(DBDIR, link)


def cv(df, frame, fold, meta_exec):
    y = df.manual_grade.values.astype(float)
    v1, v2 = np.zeros(len(df)), np.zeros(len(df))
    for k in np.unique(fold):
        tr, va = df[fold != k], df[fold == k]
        with tempfile.TemporaryDirectory() as tmp:
            export_both(tr, frame[fold != k], tmp, meta_exec)
            test = rows(va)
            m = approach6.load_model(tmp, {"interface_version": 4, "threads": 4}, {})
            assert isinstance(m, approach6.Approach6Exec)
            got = {d["id"]: d["score"] for d in m.predict(test, {})}
            v2[fold == k] = [got[str(i)] for i in va.id]
            got1 = {d["id"]: d["score"] for d in m.base.predict(test, {})}
            v1[fold == k] = [got1[str(i)] for i in va.id]
    return v1, v2


if __name__ == "__main__":
    df = load(); y = df.manual_grade.values.astype(float)
    frame, ex = exec_frame(df)
    meta_exec = {**EXEC, "db_by_hw": db_by_hw(df), "databases": sorted(set(db_by_hw(df).values())), "features": a6_exec.NAMES}
    print("pairs with execution features:", int(ex.e_ok.notna().sum()), "of", len(df))
    res, per_seed = [], []
    for seed in (42, 1, 2, 3, 4, 5):
        fold = shared_folds(len(df), seed)
        v1, v2 = cv(df, frame, fold, meta_exec)
        per_seed.append({"fold_seed": seed, "v1_rmse": metrics(y, v1)["rmse"], "v2_rmse": metrics(y, v2)["rmse"]})
        print(per_seed[-1], flush=True)
        if seed == 42:
            for name, p in (("Approach 6 v2: + execution features", v2), ("Approach 6 v1: no database", v1)):
                m = metrics(y, p)
                res.append({"": name, "RMSE": m["rmse"], "MAE": m["mae"], "Pearson": m["pearson"],
                            "Underpredictions": m["under"], "Overpredictions": m["over"]})
            pd.DataFrame({"id": df.id, "hw_num": df.hw_num, "question_number": df.question_number, "fold": fold + 1,
                          "manual_grade": y, "prediction_v2": v2, "prediction_v1": v1}).to_csv(RES / "approach6x_predictions.csv", index=False)
            shared = (v1, v2)
    ps = pd.DataFrame(per_seed); ps.to_csv(RES / "approach6x_reshuffles.csv", index=False)
    pd.DataFrame(res).to_csv(RES / "approach6x_results.csv", index=False)
    print(pd.DataFrame(res).round(3).to_string(index=False)); print("mean over fold seeds:", ps[["v1_rmse", "v2_rmse"]].mean().round(3).to_dict())
    meta_exec["cv_shared_folds"] = {"RMSE": res[0]["RMSE"], "MAE": res[0]["MAE"], "Pearson": res[0]["Pearson"]}
    fit_export(df, WEIGHTS, frame=frame, name="approach6x", extra={"exec": meta_exec})
    print("wrote", WEIGHTS / "approach6x.json")
