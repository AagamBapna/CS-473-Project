# CS 473 Part 2 — Approach 6 (Open Approach)

A learned regression on AST, clause and text features of the pair (q, r). No LLM, no network, no database access.

## Files

| Where | What |
|---|---|
| `../submission/approach6.py` | Grader entrypoint: `load_model()` and `predict()`, plus `explain()` |
| `../submission/a6_features.py` | Feature extraction (helper module, must be in the ZIP) |
| `../submission/weights/approach6.json`, `approach6_forest.npz` | Fitted model as plain JSON and numpy arrays (250 kB), no pickled scikit-learn objects |
| `training/` | Training, cross-validation, stress tests, model selection, figure |
| `results/` | Tables, out-of-fold predictions, logs, figure |
| `demo_approach6.py` | Grade and explain one pair without training (for the presentation demo) |

The submitted files only import `numpy`, `sqlglot` and `rapidfuzz`, all in the grader environment.

## Method

**Idea.** Each similarity method (Approaches 1-5) reduces a pair to one number. The graders' explanations show that
points are awarded per clause, separately for the outer and inner query, with penalties for extra joins and
unnecessary complexity. Approach 6 therefore describes each pair by 88 named measurements and learns from the graded
training pairs how they combine into a grade.

**Features** (`../submission/a6_features.py`):

| Family | Count | What it measures |
|---|---|---|
| Text / token (`t_*`) | 13 | Normalised character and token Levenshtein similarity; number of inserted, deleted and substituted tokens, split by keyword / identifier / literal / operator; share of r's tokens already in q; share of q's tokens not in r |
| AST edit script (`a_*`) | 30 | SQLGlot `diff(q, r)`: share of nodes kept, normalised edit-script length, counts of inserts / removes / updates / moves, and the nodes missing from q or extra in q by kind (column, table, join, literal, aggregate, function, logical connector, predicate, sub-query, clause) |
| Clause comparison (`c_*`) | 26 | For SELECT list, FROM tables, JOIN conditions, WHERE, GROUP BY, HAVING, ORDER BY and LIMIT: a soft overlap of the clause's items in q and r, and whether the clause is missing from q or extra in q. Items of the outer query and of inner queries are kept apart. Plus the number and share of clauses that changed, the mean clause agreement, and the worst clause |
| Size / complexity (`x_*`) | 19 | Query length and AST size; number of sub-queries, joins, aggregates and set operations in r; how many more of each q has |

Preprocessing: comments and repeated whitespace are removed, keywords and identifiers are lower-cased, and identifier
quoting (`"x"`, `` `x` ``, `[x]`) is dropped. String literals are kept as written. Queries are parsed with SQLGlot's
SQLite dialect, then MySQL, then the generic dialect. No alias or join-order canonicalisation is done, because r is a
minimal repair of q.

The homework and question identity are deliberately not features. A grade then depends only on how the query differs
from its repair, and the method applies to questions it has never seen.

**Model.** The average of a ridge regression on standardised features (regularisation strength chosen by leave-one-out
on the training data) and a random forest (500 trees, at least 3 samples per leaf, a third of the features per split).
The prediction is clipped to [0, 100].

**Fallback.** r parses for every training pair. q fails to parse for 4 of 174 (real syntax errors). In that case the
AST and clause features are replaced by training medians, a "q does not parse" flag is set, and the prediction comes
from the token features. If feature extraction fails altogether, the mean training grade is returned.

**No test leakage.** Every fitted quantity (medians, scaling, ridge weights and strength, forest) is fitted on training
folds only. Cross-validation runs through the exported artifacts and `load_model` / `predict`, the grader's own path.

## Results (5-fold CV, the team's shared folds: `KFold(5, shuffle=True, random_state=42)` on CSV row order)

| Method | RMSE | MAE | Pearson | Under | Over |
|---|---|---|---|---|---|
| **Approach 6: ridge + forest blend** | **15.81** | 12.24 | 0.681 | 93 | 81 |
| ridge only | 16.18 | 12.66 | 0.661 | 95 | 79 |
| forest only | 16.15 | 12.50 | 0.660 | 95 | 79 |
| Reference: always predict the mean training grade | 21.66 | 16.56 | n/a | 104 | 70 |
| Reference: 100 x character similarity, uncalibrated | 26.68 | 20.53 | 0.363 | 53 | 121 |

Per-fold RMSE: 16.45, 13.51, 15.20, 18.88, 14.41 (mean 15.69, SD 2.09). Averaged over ten different reshuffles of the
folds the RMSE is 16.46 (SD 0.53), so the shared-fold number is slightly on the lucky side of typical.

Fold assignment per training id is in `../folds.csv`. Out-of-fold predictions are in
`results/approach6_predictions.csv`. Figure: `results/approach6_figure.png`.

### Design choices (material for RQ3), everything else held constant

Blend weight:

| Ridge weight | 0 | 0.25 | **0.5** | 0.75 | 1 |
|---|---|---|---|---|---|
| RMSE | 16.15 | 15.87 | **15.81** | 15.92 | 16.18 |

Feature families, same model:

| Features | RMSE | MAE | Pearson |
|---|---|---|---|
| All 88 (submitted) | 15.81 | 12.24 | 0.681 |
| AST edit script only | 15.97 | 12.41 | 0.672 |
| Text / token only | 16.72 | 12.95 | 0.628 |
| Clause comparison only | 17.05 | 13.32 | 0.615 |
| Without clause features | 15.97 | 12.24 | 0.670 |
| Without AST edit script | 16.23 | 12.60 | 0.659 |
| Without text / token | 15.75 | 12.24 | 0.685 |

Reading: the AST edit script carries most of the signal. Text features add nothing once AST and clause features are
present. Differences below about 0.5 RMSE are within the fold-to-fold noise of 174 pairs, so only the ordering
"combined, then AST, then text, then clause" is reliable. Other regressors tried on the same folds (lasso, elastic net,
Huber, SVR, k-nearest neighbours, extra trees, gradient boosting) scored between 16.3 and 17.3.

### Robustness

| Slice | n | RMSE | Mean error |
|---|---|---|---|
| Unseen questions (every question of a fold absent from training) | 174 | 16.61 | |
| Homework 1 / 2 / 3 / 4 | 39 / 44 / 47 / 44 | 16.7 / 17.8 / 16.2 / 12.0 | +0.4 / -1.3 / +4.4 / -2.4 |
| Instacart database / Spy database | 83 / 91 | 17.3 / 14.3 | -0.5 / +1.1 |
| r has a sub-query / has none | 107 / 63 | 15.1 / 17.3 | +0.8 / 0.0 |
| q does not parse (token fallback) | 4 | 8.2 | -7.3 |
| Manual grade 0-40 | 16 | 31.5 | +27.1 |
| Manual grade 40-60 | 25 | 18.7 | +17.5 |
| Manual grade 60-75 | 41 | 12.5 | 0.0 |
| Manual grade 75-90 | 63 | 10.0 | -6.7 |
| Manual grade 90-100 | 29 | 14.6 | -13.3 |

The method works across both databases, all four homeworks and unseen questions. Its weakness is compression toward
the middle: it never predicts below 23, so the 16 lowest-graded answers are overpredicted by 27 points on average and
the highest are underpredicted by 13. Part of the remaining error is label noise. For hw 3 question 9, two students
joined the same three unnecessary tables and counted a column; one received 0 and the other 89.

A one- or two-token fix still averages a grade of 77 (SD 14), and four token-identical pairs were graded 80 to 95.
Similarity to the repair is therefore a weak proxy for the grade on its own, which is why the uncalibrated baselines
do worse than predicting the mean.

### Underprediction

93 of 174 predictions are below the manual grade, 46 of them by 10 points or more. Adding a constant to every
prediction trades RMSE for fewer underpredictions:

| Added points | 0 | +2 | +4 | +5 | +10 |
|---|---|---|---|---|---|
| RMSE | 15.81 | 15.98 | 16.39 | 16.68 | 18.87 |
| Underpredictions | 93 | 88 | 76 | 73 | 46 |
| Underpredicted by 10+ | 46 | 33 | 26 | 22 | 8 |

The submitted model uses no shift, because the leaderboard metric is RMSE.

### Explainability

`Approach6Model.explain(row)` gives an exact additive breakdown, verified on all 174 pairs to 1e-13:

```text
score(q, r) = score(r, r) + sum over feature groups of deduction
```

`score(r, r)` is what the same repair would get if the student's query had matched it. Run
`python approach6/demo_approach6.py --id 1` from `part2/` for an example. The breakdown is defensible at the level of "your FROM/JOIN
part differs from the repair, and that cost about 5 points".

Limits, stated plainly:

- The deductions are learned, not a published rubric. They cannot be listed in a syllabus as fixed point values the
  way an AST rule can.
- Features overlap, so a single group can carry a counterintuitive sign. Training pair 6 has a wrong logical operator
  in WHERE, yet the WHERE group shows +0.8 while "AST edit distance" shows -8.5. The total is right; the attribution
  to one clause is not reliable.
- Half of the prediction comes from a forest of 500 trees. Its contributions are exact but not something a student
  can verify by hand.

### Manipulation

Measured on the training pairs with the submitted model, applying the same change to q and r:

| Change | Mean effect on the predicted grade |
|---|---|
| Keywords stuffed into a comment | 0.0 |
| Extra whitespace, letter case, trailing semicolon | 0.0 |
| Wrapping both in `SELECT * FROM (...)` | +1.4 |
| 1 / 3 / 10 / 30 tautologies (`1 = 1`) added to WHERE | +1.1 / +2.8 / +7.0 / +10.5 |

Padding works because several features are shares of the query, so redundant content that survives the repair dilutes
the real mistake. A student who pads the exam answer with harmless clauses, or a repair that keeps them, gains credit.
Defences: require the repair to be minimal and validated, strip constant predicates before comparison, and have a
grader review answers with unusually long queries. Submitting r equal to q would score 86 on average, but such an r
fails the correctness validation the workflow requires.

### Extra credit: the description of the student's query

The updated course CSV adds `student_query_description`, an LLM-written description of what the student's query does.
The idea, after the SQL-to-text back-translation check of GBV-SQL, is to compare it with the instructor's question
prompt: if the description does not say what the question asks for, the student answered a different question.

**What we tried.** Seven features comparing the two texts after lower-casing, removing stop words and stripping plural
endings: an IDF-weighted bag-of-words cosine, the IDF-weighted share of the question's words found in the description
and the reverse, word-set Jaccard overlap, the share of the question's numeric constants that appear in the
description, a character-level similarity of the two word sets, and the log ratio of their lengths. The IDF is fitted
on the prompts and descriptions of the training folds only. The features were added to Approach 6's 88 features with
the model unchanged (`training/explore_description.py`, `training/description_features.py`).

| Features | RMSE (shared folds) | MAE | Pearson | RMSE over 10 reshuffles |
|---|---|---|---|---|
| Approach 6 (88 features, submitted) | **15.81** | 12.24 | 0.681 | 16.46 |
| Approach 6 + 7 description features | 15.94 | 12.35 | 0.674 | 16.59 |
| Description features only | 20.30 | 15.60 | 0.328 | 20.71 |
| Reference: mean training grade | 21.66 | 16.56 | n/a | 21.62 |

**Finding.** The description features did not help. Adding them made RMSE slightly worse on the shared folds and on
every one of ten reshuffles, so they are not in the submitted model. On their own they beat the mean-grade reference
by 1.4 RMSE, and most of that comes from the length ratio, which mirrors query length. Each overlap feature correlates
with the manual grade at 0.07 or less.

**Why.** Three reasons, visible in the data:

- More than half of the descriptions (94 of 174) are literal verbalisations of the SQL ("agent ID from X, matched with
  languages where language ID from l equals ..."), not statements of intent. Their overlap with the question's wording
  is low whether the query is nearly right or badly wrong.
- A wrong query usually still talks about the right tables and columns. The mistake is in one operator, aggregate or
  join, which changes one or two words of a 100-word description.
- Word overlap cannot see meaning. "Add up the order IDs" versus "count the orders" is the whole error in training
  pair 1, and the two share almost no decisive words.

**What would be worth trying next.** Comparing the two texts with a sentence-embedding model or asking an LLM whether
the description satisfies the question, and generating a description of the repaired query r as well, so that the two
descriptions can be compared with each other instead of with the question.

The course checker distributed with the starter package passes only seven fixed columns to `predict()`, so a submitted
model could not rely on this column without a fallback.

### Cost

Training takes about 3 seconds on a laptop CPU. Loading the model takes 3 ms and prediction about 6 ms per pair. A pair
with 9,000 tokens takes about 0.3 s.

## Reproduce

Run from `part2/`, in an environment with the grader's library versions (see `../README.md`). The course CSV is not in
this repository: put `training_data_Part2.csv` in `part2/data/` or set `CS473_PART2_DATA` to its path.

```bash
python approach6/training/cv_approach6.py        # CV through the grader path, ablations, robustness -> approach6/results/
python approach6/training/train_approach6.py     # fit on all 174 pairs -> submission/weights/
python approach6/training/stress_approach6.py    # edge cases, invariances, manipulation, cost
python approach6/training/plot_approach6.py      # approach6/results/approach6_figure.png
python approach6/demo_approach6.py --id 1        # grade and explain one pair
```

`training/explore_models.py` and `training/explore_refine.py` are the model-selection runs.
`training/explore_description.py` is the extra-credit experiment with the description column (needs the updated
course CSV with `student_query_description`).
