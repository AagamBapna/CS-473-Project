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
│   ├── a1_ast.py, a1_model.py   helper modules for Approach 1 (also imported by Approaches 3 and 5)
│   ├── approach2.py             text edit distance entrypoint
│   ├── approach3.py             TF-IDF vector similarity entrypoint
│   ├── approach4.py             dense embedding similarity entrypoint
│   ├── approach5.py             Graph2Vec of SQL ASTs entrypoint
│   ├── approach6.py             Open Approach entrypoint
│   ├── a6_features.py           helper module for Approach 6: AST, clause and text features
│   ├── a6_exec.py               helper module for Approach 6: runs q and r on the course database
│   └── weights/                 saved artifacts of every approach
│       └── db/                  the two course SQLite databases used by Approach 6 (ignored by git, see below)
├── make_submission_zip.py   builds submission.zip and says whether it is complete
├── .gitignore               keeps the course data and databases out of the public repository
├── folds.csv                shared 5-fold assignment (training id -> fold), use it for every approach
├── approach1/               Approach 1 (AST edit distance, options A/B/C): README, training/CV code, results
├── approach2/               Approach 2 (text edit distance): notebook, cross-validation script and results
├── approach3/               Approach 3 (TF-IDF vector similarity): README, training/CV script, results
├── approach4/               Approach 4 (dense embedding similarity): cross-validation script and results
├── approach5/               Approach 5 (Graph2Vec of SQL ASTs): README, training/CV script, results
└── approach6/               Approach 6: README, training code, results, demo
```

## Status

| Gradescope file | Method | Required? | Status |
|---|---|---|---|
| `approach1_option1.py` | AST edit distance, library diff (Option A) | Required | **Done**, in `submission/`. CV RMSE 19.58 |
| `approach1_option2.py` | IDF-weighted AST edits (Option B) | Required | **Done**, in `submission/`. CV RMSE 19.36 |
| `approach1_option3.py` | Learned rubric-weighted AST edits (Option C) | Optional | **Done**, in `submission/`. CV RMSE 17.30 |
| `approach2.py` | Text edit distance (character level, normalised by the repair's length, isotonic mapping) | Two of 2-5 | **Done**, in `submission/`. CV RMSE 20.08 |
| `approach3.py` | TF-IDF cosine similarity over SQL tokens, isotonic mapping | Two of 2-5 | **Done**, in `submission/`. CV RMSE 19.52 |
| `approach4.py` | Dense embedding similarity (MiniLM, linear mapping to a grade) | Two of 2-5 | **Done**, in `submission/`. CV RMSE 18.98 |
| `approach5.py` | Graph2Vec of SQL ASTs (Karate Club), isotonic mapping | Two of 2-5 | **Done**, in `submission/`. CV RMSE 20.29 |
| `approach6.py` | Open Approach: learned regression on AST, clause, text and execution features (version 2) | Required | **Done**, in `submission/`. CV RMSE 15.08 (version 1, without execution features: 15.81) |

A submission is complete (`Valid submission = 1` on the leaderboard, and eligible for extra credit) only when both
Approach 1 options, two of Approaches 2-5, and Approach 6 all run successfully. All eight entrypoints are now in
`submission/` (the handout needs two of Approaches 2-5; all four are implemented). Approach 4 needs the staff MiniLM
encoder, so check its column on the leaderboard after uploading.

**The course databases.** Approach 6 version 2 runs q and r on the two course SQLite databases. They must be in
`part2/submission/weights/db/` as `instacart_stu.db` and `spy.db` (from the course's
`HW1_HW2_Instacart_Database.zip` and `HW3_HW4_Spy_Database.zip`) when the ZIP is built. They are ignored by git
(`part2/.gitignore`) because this repository is public. `make_submission_zip.py` warns when they are missing;
Approach 6 then still runs but uses version 1 for every row.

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
  pandas 2.2.3, sqlglot 26.16.4, rapidfuzz 3.13.0. Approach 5 also needs networkx 3.4.2, gensim 4.4.0, joblib 1.5.3
  and Karate Club 1.3.4 at the course's pinned commit. Approach 6 uses Python's built-in `sqlite3`.
  Use `local_environment/create_environment.py` for the full set.
- **Secrets.** Never commit `credentials.py`.

## Results (5-fold CV on the shared folds, and the leaderboard)

| Approach | CV RMSE | MAE | Pearson | Under | Over | Leaderboard RMSE (test set) |
|---|---|---|---|---|---|---|
| 1A: AST edit distance, sqlglot.diff unit costs, isotonic mapping | 19.58 | 15.05 | 0.414 | 99 | 75 | 21.27 |
| 1B: IDF-weighted AST edits, isotonic mapping | 19.36 | 14.75 | 0.435 | 96 | 78 | 21.31 |
| 1C: AST edits with a learned rubric (points per kind of edit) | 17.30 | 13.77 | 0.592 | 98 | 76 | 19.47 |
| 2: text edit distance, character level, normalised by the repair's length, isotonic mapping (submitted) | 20.08 | 15.69 | 0.362 | 98 | 76 | not uploaded yet |
| 2: same distance without a fitted mapping, `100 x (1 - distance / max length)`, character / token level (notebook) | 26.68 / 27.32 | 20.53 / 20.79 | 0.363 / 0.363 | 53 / 56 | 121 / 118 | |
| 3: TF-IDF cosine similarity over SQL tokens, isotonic mapping | 19.52 | 14.86 | 0.419 | 91 | 83 | 21.28 |
| 4: dense embedding similarity (all-MiniLM-L6-v2), linear mapping to a grade | 18.98 | 14.96 | 0.468 | 97 | 77 | 21.74 |
| 5: Graph2Vec of SQL ASTs, isotonic mapping | 20.29 | 15.86 | 0.343 | 95 | 79 | 23.47 |
| 6 v1: learned regression on AST, clause and text features | 15.81 | 12.24 | 0.681 | 93 | 81 | |
| 6 v2: v1 + execution features (submitted) | **15.08** | 11.21 | 0.715 | 96 | 78 | **17.08** |
| Reference: always predict the mean training grade | 21.65 | 16.56 | n/a | 104 | 70 | |

Leaderboard column: the team's upload of December 7, 2026 (Salkians, rank 5 at the time, `Valid submission = 1`,
Best RMSE 17.08). That upload contained an earlier variant of Approach 2, so the version in this repository has
no leaderboard number yet. Every method scores 1.7 to 3.2 points worse on the test set than in cross-validation,
Approach 6 and Option C stay the best two and Graph2Vec stays the weakest, which points to a harder test set, not to
one method overfitting.

Details per approach: [`approach1/README.md`](approach1/README.md) (options A/B/C, RQ2),
[`approach2/README.md`](approach2/README.md), [`approach3/README.md`](approach3/README.md),
[`approach5/README.md`](approach5/README.md), and [`approach6/README.md`](approach6/README.md) (version 2 with
execution features, ablations, robustness, explainability and manipulation tests).

**Extra-credit experiment (description of the student's query).** Tried inside Approach 6: seven features comparing
the LLM-written `student_query_description` with the question prompt. They did not improve RMSE (15.94 with, 15.81
without), so the submitted model does not use them. Method, numbers and discussion are in
[`approach6/README.md`](approach6/README.md#extra-credit-the-description-of-the-students-query).
