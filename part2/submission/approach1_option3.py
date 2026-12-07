"""Approach 1, Option C (custom rubric-weighted AST edits).

Rubric    : grade = base - sum over kinds of edit of (points per 10% of q touched by that kind of edit),
            with separate rates for nodes missing from q (inserted by the repair), nodes extra in q
            (removed), nodes changed in place (updated) and nodes in the wrong place (moved), each split
            into the outer query and nested sub-queries. The rates are fitted on the training pairs by
            non-negative ridge least squares (an edit can only cost points), so the rubric can be printed
            as a table of points per kind of edit; see Approach1Model.explain().
CV RMSE   : 17.30 on the team's shared 5 folds.

Interface: load_model(weights_dir, config, assets) -> object with predict(test_rows, questions) returning
[{"id": ..., "score": float in [0, 100]}, ...]. Nothing is trained here; the fitted numbers are read from
weights/approach1_option3.json (written by part2/approach1/training/cv_approach1.py from the 174 training pairs).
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
    path = folder / "approach1_option3.json"
    if not path.exists():
        path = _HERE / "weights" / "approach1_option3.json"
    return Approach1Model(path)
