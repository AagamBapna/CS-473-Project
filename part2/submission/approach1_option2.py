"""Approach 1, Option B (IDF-weighted AST edits).

Weights   : every AST node gets a label (its node type, e.g. Join, Count, Having, EQ, Column) and the
            label's IDF over the repaired queries r of the training data:
            idf = log((N + 1) / (df + 1)) + 1. Labels never seen in training get the largest IDF.
            Common structure (Select, Column, From) is cheap; rarer structure (Having, Join, Window,
            a sub-query) is expensive.
Distance  : the same sqlglot.diff edit script as Option A, but an insert/remove costs the node's IDF,
            an update the mean IDF of old and new node, a move half the node's IDF; divided by the total
            IDF of all nodes of q and r.
Grade     : isotonic mapping from that distance to a grade, fitted on training data.
No leakage: IDF and mapping are fitted on training folds only in cross-validation.
CV RMSE   : 19.36 on the team's shared 5 folds.

Interface: load_model(weights_dir, config, assets) -> object with predict(test_rows, questions) returning
[{"id": ..., "score": float in [0, 100]}, ...]. Nothing is trained here; the fitted numbers are read from
weights/approach1_option2.json (written by part2/approach1/training/cv_approach1.py from the 174 training pairs).
Fallback: if q or r does not parse, the normalised token-level Levenshtein similarity is mapped to a grade
by a line fitted on the training pairs; if even that fails, the mean training grade is returned.
Imports only numpy, sqlglot and rapidfuzz. No network, no database, no LLM.
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from a1_model import Approach1Model  # noqa: E402


def load_model(weights_dir=None, config=None, assets=None):
    folder = Path(weights_dir) if weights_dir else _HERE / "weights"
    path = folder / "approach1_option2.json"
    if not path.exists():
        path = _HERE / "weights" / "approach1_option2.json"
    return Approach1Model(path)
