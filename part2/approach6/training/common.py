"""Shared training utilities for Part 2: data loading, shared folds, metrics, feature matrix."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold

import os
ROOT = Path(__file__).resolve().parent.parent          # part2/approach6
PART2 = ROOT.parent                                    # part2
SUB = PART2 / "submission"                             # the Gradescope ZIP root
WEIGHTS = SUB / "weights"
sys.path.insert(0, str(SUB))
# The course CSV is not committed (public repo): put it in part2/data/ or point CS473_PART2_DATA at it.
DATA = Path(os.environ.get("CS473_PART2_DATA", PART2 / "data" / "training_data_Part2.csv"))
RES = ROOT / "results"; RES.mkdir(exist_ok=True)
import a6_features  # noqa: E402


def load():
    df = pd.read_csv(DATA)
    df["question"] = df.hw_num.astype(str) + ":" + df.question_number.astype(str)
    return df


def shared_folds(n, seed=42):
    """Same folds as the team's other approaches: KFold(5, shuffle=True, random_state=42) on CSV row order."""
    fold = np.zeros(n, int)
    for k, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(n))):
        fold[va] = k
    return fold


DESC = "student_query_description"       # optional column of the updated course CSV; not used by the submitted model


def rows(df):
    return [{"id": str(r.id), "hw_num": str(r.hw_num), "question_number": str(r.question_number),
             "question_prompt": r.question_prompt, "q": r.q, "r": r.r, "db_instance_path": r.db_instance_path,
             "question": r.question, "text": r.q} for r in df.itertuples()]


def feature_frame(df):
    return pd.DataFrame([a6_features.extract(r) for r in rows(df)], index=df.index)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "pearson": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"),
            "under": int((e < 0).sum()), "over": int((e > 0).sum())}
