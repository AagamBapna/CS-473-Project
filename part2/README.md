# Part 2 — SQL Partial Credit Prediction

Predict a 0-100 partial-credit grade for an incorrect student SQL query `q` from its repaired version `r`.
Leaderboard metric: RMSE over all evaluation pairs (lower is better).

## Layout

```text
part2/
├── submission/              exactly what goes into the Gradescope ZIP (ZIP root = this folder)
│   ├── approach1_option1.py     AST edit distance, Option A (library diff) entrypoint
│   ├── approach1_option2.py     AST edit distance, Option B (IDF-weighted) entrypoint
│   ├── approach1_option3.py     AST edit distance, Option C (learned rubric, optional) entrypoint
│   ├── a1_ast.py, a1_model.py   helper modules for Approach 1
│   ├── approach4.py             dense embedding similarity entrypoint
│   ├── approach6.py             Open Approach entrypoint
│   ├── a6_features.py           helper module for Approach 6
│   └── weights/                 saved artifacts of every approach
├── make_submission_zip.py   builds submission.zip and says whether it is complete
├── folds.csv                shared 5-fold assignment (training id -> fold), use it for every approach
├── approach1/               Approach 1 (AST edit distance, options A/B/C): README, training/CV code, results
├── approach2/               Approach 2 (text edit distance): notebook, cross-validation script and results
├── approach4/               Approach 4 (dense embedding similarity): cross-validation script and results
└── approach6/               Approach 6: README, training code, results, demo
```

## Status

| Gradescope file | Method | Required? | Status |
|---|---|---|---|
| `approach1_option1.py` | AST edit distance, library diff (Option A) | Required | **Done**, in `submission/`. CV RMSE 19.58 |
| `approach1_option2.py` | IDF-weighted AST edits (Option B) | Required | **Done**, in `submission/`. CV RMSE 19.36 |
| `approach1_option3.py` | Learned rubric-weighted AST edits (Option C) | Optional | **Done**, in `submission/`. CV RMSE 17.30 |
| `approach2.py` | Text edit distance (character level, normalised by the repair's length, isotonic mapping) | Two of 2-5 | **Done**, in `submission/`. CV RMSE 20.08 |
| `approach4.py` | Dense embedding similarity (MiniLM, linear mapping to a grade) | Two of 2-5 | **Done**, in `submission/`. CV RMSE 18.98 |
| `approach3.py` / `approach5.py` | TF-IDF / Graph2Vec | Two of 2-5 | Not in the repo |
| `approach6.py` | Open Approach: learned regression on AST, clause and text features | Required | **Done**, in `submission/`. CV RMSE 15.81 |

A submission is complete (`Valid submission = 1` on the leaderboard, and eligible for extra credit) only when both
Approach 1 options, two of Approaches 2-5, and Approach 6 all run successfully. All five required files are now in
`submission/`. Approach 4 needs the staff MiniLM encoder, so check its column on the leaderboard after uploading.

## Adding an approach to the submission

1. Put the entrypoint in `submission/` with the exact filename from the table above.
2. It must export `load_model(weights_dir, config, assets)` returning an object with
   `predict(test_rows, questions)`, which returns `[{"id": row["id"], "score": <float in [0, 100]>}, ...]` with one entry
   per input row. `submission/approach6.py` is a working example.
3. Save everything fitted (IDF, vocabularies, distance-to-grade mapping, regressors) under `submission/weights/` and
   load it in `load_model()` through `weights_dir`. The grader never trains and has no training CSV.
4. Put helper modules next to the entrypoint in `submission/`.
5. Return a prediction even when a query does not parse.

## Build, check and submit

```bash
python part2/make_submission_zip.py
```

```bash
python local_environment/local_test.py --submission-dir part2/submission --csv training_data_Part2.csv
```

The second command is the course checker from `local_environment.zip` (not in this repository). It prints
`Valid submission: 1` when the combination is complete. Then upload `part2/submission.zip` to the Part 2 Gradescope
assignment, enter the team's assigned anonymous leaderboard name exactly, and add all group members. Six uploads per
day are allowed.

## Shared conventions

- **Folds.** `KFold(n_splits=5, shuffle=True, random_state=42)` on the CSV row order, as in `folds.csv`. Fit anything
  learned on the training folds only.
- **Metrics per approach.** RMSE, MAE, Pearson correlation, and the number of under- and overpredictions.
- **Data.** The course CSV `training_data_Part2.csv` is not committed, because this repository is public. Put it in
  `part2/data/` (ignored by git). Use the updated file with the tenth column `student_query_description`; its other
  nine columns are identical to the first release.
- **Environment.** Python 3.12 with the grader's versions: numpy 1.26.4, scipy 1.12.0, scikit-learn 1.6.1,
  pandas 2.2.3, sqlglot 26.16.4, rapidfuzz 3.13.0. Use `local_environment/create_environment.py` for the full set.
- **Secrets.** Never commit `credentials.py`.

## Results so far (5-fold CV on the shared folds)

| Approach | RMSE | MAE | Pearson | Under | Over |
|---|---|---|---|---|---|
| 1A: AST edit distance, sqlglot.diff unit costs, isotonic mapping | 19.58 | 15.05 | 0.414 | 99 | 75 |
| 1B: IDF-weighted AST edits, isotonic mapping | 19.36 | 14.75 | 0.435 | 96 | 78 |
| 1C: AST edits with a learned rubric (points per kind of edit) | 17.30 | 13.77 | 0.592 | 98 | 76 |
| 2: text edit distance, character level, normalised by the repair's length, isotonic mapping (submitted) | 20.08 | 15.69 | 0.362 | 98 | 76 |
| 2: same distance without a fitted mapping, `100 x (1 - distance / max length)`, character / token level (notebook) | 26.68 / 27.32 | 20.53 / 20.79 | 0.363 / 0.363 | 53 / 56 | 121 / 118 |
| 4: dense embedding similarity (all-MiniLM-L6-v2), linear mapping to a grade | 18.98 | 14.96 | 0.468 | 97 | 77 |
| 6: learned regression on AST, clause and text features | **15.81** | 12.24 | 0.681 | 93 | 81 |
| Reference: always predict the mean training grade | 21.66 | 16.56 | n/a | 104 | 70 |

Details for Approach 1 (options A/B/C, RQ2) are in [`approach1/README.md`](approach1/README.md). Details for Approach 6, including ablations, robustness, explainability and manipulation tests, are in
[`approach6/README.md`](approach6/README.md).

**Extra-credit experiment (description of the student's query).** Tried inside Approach 6: seven features comparing
the LLM-written `student_query_description` with the question prompt. They did not improve RMSE (15.94 with, 15.81
without), so the submitted model does not use them. Method, numbers and discussion are in
[`approach6/README.md`](approach6/README.md#extra-credit-the-description-of-the-students-query).
