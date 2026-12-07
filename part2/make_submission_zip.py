"""Build the Gradescope ZIP for Part 2 from part2/submission/ and report whether it is complete.

  python part2/make_submission_zip.py            # writes part2/submission.zip

Everything in part2/submission/ goes to the ZIP root (entrypoints, helper modules, weights/), except
caches and OS files. A complete submission needs approach1_option1.py, approach1_option2.py,
approach6.py and at least two of approach2.py .. approach5.py. Approach 6 version 2 also needs the two course
databases in part2/submission/weights/db/ (ignored by git); the script warns when they are missing.
"""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "submission", HERE / "submission.zip"
REQUIRED = ("approach1_option1.py", "approach1_option2.py", "approach6.py")
BASELINES = ("approach2.py", "approach3.py", "approach4.py", "approach5.py")
SKIP_DIRS = {"__pycache__", ".part2-validation", ".ipynb_checkpoints"}
SKIP_FILES = {".DS_Store", "demo_model.py", "local_test.py", "demo_training_sample.csv"}

files = sorted(p for p in SRC.rglob("*") if p.is_file() and not (set(p.relative_to(SRC).parts) & SKIP_DIRS)
               and p.name not in SKIP_FILES and p.suffix != ".pyc")
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(SRC).as_posix())
size = sum(p.stat().st_size for p in files)
names = {p.relative_to(SRC).as_posix() for p in files}
print(f"wrote {OUT}  ({len(files)} files, {size / 1e6:.2f} MB uncompressed; limits: 256 files, 100 MB)")
for n in REQUIRED:
    print(f"  {'ok     ' if n in names else 'MISSING'}  {n}  (required)")
have = [n for n in BASELINES if n in names]
print(f"  {'ok     ' if len(have) >= 2 else 'MISSING'}  baselines present: {', '.join(have) or 'none'}  (need 2 of approach2..5)")
missing_db = [n for n in ("weights/db/instacart_stu.db", "weights/db/spy.db") if n not in names]
if missing_db:
    print(f"  WARNING  {', '.join(missing_db)} not in the ZIP: Approach 6 will grade every row with version 1 "
          "(no execution features). Copy the course databases into part2/submission/weights/db/ (see part2/README.md).")
else:
    print("  ok       course databases for Approach 6 version 2 are in weights/db/")
if "credentials.py" in names:
    print("  note: credentials.py is in the ZIP (only needed if approach6 calls the GenAI API). Never commit it.")
complete = all(n in names for n in REQUIRED) and len(have) >= 2
print("COMPLETE: the grader should report Valid submission = 1" if complete else
      "INCOMPLETE: uploading this ZIP scores the approaches present, but Valid submission will be 0")
sys.exit(0 if complete else 1)
