"""Approach 1, Option A (library-provided AST edit distance).

Distance  : sqlglot.diff (ChangeDistiller) edit script between the ASTs of q and r, with the two root
            SELECTs pre-matched. Every inserted, removed or updated node costs 1; moves cost 0 (the
            chosen setting: counting moves did not help in cross-validation). The count is divided by
            the number of nodes of r (identifier leaves excluded, as sqlglot.diff ignores them).
Grade     : a non-increasing (isotonic) mapping from that distance to a grade, fitted on training data.
CV RMSE   : 19.58 on the team's shared 5 folds (mean-grade reference 21.65).

Interface: load_model(weights_dir, config, assets) -> object with predict(test_rows, questions) returning
[{"id": ..., "score": float in [0, 100]}, ...]. Nothing is trained here; the fitted numbers are read from
weights/approach1_option1.json (written by part2/approach1/training/cv_approach1.py from the 174 training pairs).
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
    path = folder / "approach1_option1.json"
    if not path.exists():
        path = _HERE / "weights" / "approach1_option1.json"
    return Approach1Model(path)
