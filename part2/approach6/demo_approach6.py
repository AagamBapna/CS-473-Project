"""Demo of the Approach 6 prediction tool (no training): grade one (q, r) pair and explain the grade.

  python approach6/demo_approach6.py --id 6                         # a pair from the training CSV
  python approach6/demo_approach6.py --q "SELECT ..." --r "SELECT ..."
"""
import argparse, sys
from pathlib import Path
PART2 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PART2 / "submission"))
import approach6

ap = argparse.ArgumentParser()
ap.add_argument("--id", type=int); ap.add_argument("--q"); ap.add_argument("--r")
ap.add_argument("--csv", default=str(PART2 / "data" / "training_data_Part2.csv"))
a = ap.parse_args()
manual = None
if a.id is not None:
    import pandas as pd
    r = pd.read_csv(a.csv).set_index("id").loc[a.id]
    a.q, a.r, manual = r.q, r.r, r.manual_grade
    print(f"Question (hw {r.hw_num}, q{r.question_number}): {r.question_prompt}\n")
model = approach6.load_model(PART2 / "submission" / "weights", {}, {})
row = {"id": "demo", "q": a.q, "r": a.r}
ex = model.explain(row)
print("Student query q :", " ".join(str(a.q).split()))
print("Repaired query r:", " ".join(str(a.r).split()))
print(f"\nPredicted partial credit: {ex['score']:.1f} / 100" + (f"      (manual grade: {manual})" if manual is not None else ""))
if not ex.get("parsed", True):
    print("  note: q could not be parsed; only token-level features were used")
print(f"\n  {ex['if_identical']:6.1f}  what this repair would score if q had been identical to it")
for label, pts in ex["deductions"]:
    if abs(pts) >= 0.25:
        print(f"  {pts:+6.1f}  {label}")
print(f"  ------\n  {ex['raw']:6.1f}  predicted grade" + ("  (clipped to the 0-100 range)" if ex["raw"] != ex["score"] else ""))
print("\nLargest single measurements (value for q vs. value if identical to r):")
for name, value, ref, pts in ex["features"]:
    print(f"  {pts:+6.2f}  {name:22s} = {value:.3g}  (identical: {ref:.3g})")
