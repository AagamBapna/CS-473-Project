# CS 473 Part 2 — Approach 1 (SQL AST Edit Distance)

Three options, all built on the same SQLGlot edit script between the ASTs of the student query q and its repair r.
No LLM, no network, no database access.

## Files

| Where | What |
|---|---|
| `../submission/approach1_option1.py` | Option A entrypoint (library edit distance) |
| `../submission/approach1_option2.py` | Option B entrypoint (IDF-weighted edits) |
| `../submission/approach1_option3.py` | Option C entrypoint (learned rubric weights, optional) |
| `../submission/a1_ast.py` | Parsing, node labels, clause of a node, the edit script (helper, must be in the ZIP) |
| `../submission/a1_model.py` | Distances, mappings, rubric, `predict()` and `explain()` for all three options (helper, must be in the ZIP) |
| `../submission/weights/approach1_option{1,2,3}.json` | Fitted numbers, plain JSON (1 kB, 16 kB, 1 kB) |
| `training/cv_approach1.py` | Cross-validates every setting on the shared folds, picks the best per option, refits on all data and writes the weights |
| `training/a1_core.py` | Fitting code (mappings, IDF, rubric solver) and the APTED alternative |
| `results/` | `approach1_grid.csv` (all 166 settings and the mean-grade reference), `approach1_cross_validation.csv` (chosen settings), `approach1_predictions.csv` (out-of-fold), `approach1_folds.csv` (per-fold RMSE) |

Re-run everything (about 15 s): `python part2/approach1/training/cv_approach1.py` (needs `part2/data/training_data_Part2.csv`).

## Method

**Preprocessing and parsing.** Comments and repeated whitespace are removed, the trailing semicolon is dropped, and
identifiers are lower-cased and unquoted (`"Order"` = `` `order` `` = `order`). String literals are kept as written.
SQLGlot parses with the SQLite dialect, then MySQL, then the generic dialect. There is no alias or join-order
canonicalisation, because r is a minimal repair of q. r parses for all 174 training pairs; q fails for 4 (real syntax
errors: ids 83, 162, 166, 172).

**Edit script.** `sqlglot.diff(q, r)` (ChangeDistiller) matches the nodes of q's tree to r's and returns one
operation per node:

| Operation | Meaning | Example |
|---|---|---|
| Insert (node of r) | missing from q, the repair added it | a missing `GROUP BY`: the Group node and its Column |
| Remove (node of q) | extra or wrong in q, the repair dropped it | an extra `NATURAL JOIN`: the Join and its Table |
| Update (q node -> r node) | matched leaf whose value changed | `SUM(order_id)` -> `SUM(price)`: Column order_id -> price |
| Move | matched node whose parent changed | a condition moved from WHERE to HAVING |

Each node counts separately, so inserting a whole sub-query counts every node in it. A changed operator like
`>` -> `>=` is a Remove of GT plus an Insert of GTE. SQLGlot ignores Identifier leaves (a renamed column is an
Update of its Column node), so they are also left out of node counts.

One change to the library default: **the two root SELECTs are pre-matched** (`matchings=[(q_root, r_root)]`).
Without it, ChangeDistiller often deletes and re-inserts the whole top-level query when several clauses change, then
reports every clause as "moved". Pair 1 has 19 edits without pre-matching and 13 with it, and the 13 are the real
changes (SUM -> COUNT(*), extra join removed, extra WHERE removed). At Option A's chosen setting, pre-matching lowers the CV RMSE from 20.92 to 19.58.

**Option A: library edit distance.** Every inserted, removed or updated node costs 1, a moved node costs w_mov.
The count is divided by the size of the trees. A monotone, non-increasing (isotonic) mapping fitted on the training
folds turns this distance into a grade. Chosen setting: w_mov = 0, divide by the number of nodes in r.

**Option B: IDF-weighted edits.** Every node gets a label, its node type (`Join`, `Count`, `Having`, `EQ`,
`Column`, ...), and the label's IDF over the training queries, one document per repaired query r:
`idf = log((N + 1) / (df + 1)) + 1`. Labels never seen in training get the largest IDF. An insert or remove costs the
node's IDF, an update the mean IDF of the old and new node, a move w_mov x IDF. The sum is divided by the total IDF of
both trees, then the same isotonic mapping gives a grade. In the fitted table, `Select`, `From`, `Table` and `Column`
have IDF 1.0, `Join` 1.2, `Where` 1.3, while `Between`, `LT`, `Union`, `Or`, `Limit`, `NEQ` and `CTE` are
between 3.6 and 4.2. So a wrong `LIMIT` or a missing `UNION` costs about four times a wrong column.
**No leakage:** in cross-validation the IDF table and the mapping are fitted on the four training folds only. The
grader uses a table fitted on all 174 training pairs, stored in the JSON file.

Chosen setting: node-type labels (better than type+value labels such as `Column=order_dow`, which are too sparse
with 174 pairs), IDF over the r queries, w_mov = 0.5.

**Option C: rubric-weighted edits (optional).** A rubric with a rate per kind of edit:

```text
grade = base - sum over kinds k of  w_k x (share of q's nodes touched by edits of kind k, per 10%)
```

There are eight kinds: insert / remove / update / move, each in the outer query or in a nested sub-query. The
rates are fitted on the training pairs by ridge least squares with every w_k >= 0, so an edit can only cost points
(scipy `lsq_linear`, penalty 10). The fitted rubric, on all 174 pairs:

| Edit (per 10% of q's nodes) | outer query | sub-query |
|---|---|---|
| node missing from q (inserted) | 2.8 points | 1.6 |
| node extra in q (removed) | 2.7 | 0.0 |
| node changed in place (updated) | 4.1 | 0.0 |
| node in the wrong place (moved) | 4.6 | 3.7 |

Base grade 82.5. It reads directly as a syllabus statement: "a query that matches the repair gets about 82; each 10%
of your query that has to change costs up to 4.6 points depending on the kind of change; mistakes inside a sub-query
cost less."

**Fallback (all options).** If q or r does not parse, the normalised token-level Levenshtein similarity is mapped
to a grade by a line fitted on the training pairs. If even that fails, the mean training grade is returned.
Every output is a finite float clipped to [0, 100].

## Results (5-fold CV, shared folds `part2/folds.csv`)

| Method | CV RMSE | MAE | Pearson | Under | Over | Leaderboard RMSE (test set) |
|---|---|---|---|---|---|---|
| **Option A**: sqlglot.diff, unit costs, isotonic map | 19.58 | 15.05 | 0.414 | 99 | 75 | 21.27 |
| **Option B**: IDF-weighted sqlglot.diff, isotonic map | 19.36 | 14.75 | 0.435 | 96 | 78 | 21.31 |
| **Option C**: learned rubric per kind of edit | **17.30** | 13.77 | 0.592 | 98 | 76 | **19.47** |
| Reference: always predict the mean training grade | 21.65 | 16.56 | n/a | 104 | 70 | |

The leaderboard column is the team's upload of December 7, 2026. All three options score about 2 points worse on the
test set than in cross-validation. Option C keeps its lead of about 2 points; A and B are level there (21.27 and
21.31), which fits the reading below that the IDF gain is within noise.

Per-fold RMSE (fold 1-5): A 20.0 / 18.2 / 18.3 / 22.3 / 18.8; B 19.9 / 18.7 / 17.6 / 21.8 / 18.4;
C 16.7 / 15.5 / 16.9 / 20.6 / 16.3; mean reference 24.7 / 17.2 / 20.5 / 24.6 / 20.2. C beats A and B on every fold.
B beats A on 4 of 5 folds, but the 0.2 gap is well within fold-to-fold noise.

### RQ2: which graph distance is better?

| Design choice (everything else at the chosen setting) | RMSE |
|---|---|
| A: uncalibrated `100 x (1 - distance)` | 33.66 |
| A: linear mapping instead of isotonic (outlying distances pull the line) | 23.07 |
| A: library default (no root pre-matching) | 20.92 |
| A: APTED tree edit distance instead of sqlglot.diff (insert/delete/rename, unit cost, no moves; best APTED setting) | 20.11 |
| **A: chosen** | **19.58** |
| B: labels = node type + value (`Column=order_dow`) | 19.57 |
| B: mean of the type and type + value IDF | 19.53 |
| B: no normalisation (log of the weighted cost) | 20.05 |
| **B: chosen** | **19.36** |
| C: one rate per operation, no outer / sub-query split | 17.89 |
| C: outer / sub-query split, shares of q + r instead of q | 17.72 |
| C: rates per clause (SELECT, FROM/JOIN, WHERE, ...) x missing / extra / changed, log counts | 20.18 |
| C: rates per node role (column, table, join, aggregate, ...) x missing / extra / changed | 19.75 |
| C: chosen, plus IDF weighting of each edit (node-type IDF) | 17.32 |
| **C: chosen** | **17.30** |

Reading:

- **IDF weighting (B vs A) helps a little** (19.58 -> 19.36): rarer structures do mark the skill a question tests.
  The gain is within noise, so it is a tendency, not a demonstrated improvement.
- **Learning separate costs per kind of edit (C) is what helps** (about -2 RMSE, on every fold). Unit costs treat a
  removed node, an inserted node and a moved node alike. In the data they are not alike: removals are the most common
  edit (2,271 of 4,352), and rewriting a whole clause costs more than adding to it. Mistakes inside sub-queries
  cost less than in the outer query. A rubric by SQL clause, closer to the graders' explanations (`SELECT = 25,
  FROM = 25, GROUP BY = 50`), did worse: with 174 pairs and 24 rates it overfits, and the explanations' points
  are tied to the instructor's query, not to q and r.
- **A distance alone needs calibration.** Uncalibrated `100 x (1 - distance)` (33.7) is far worse than predicting the
  mean, because a 5% edit already deserves about 80, not 95. A straight line is also poor (23.1); the isotonic map
  flattens out for large distances.

### Robustness

| Slice | A | B | C |
|---|---|---|---|
| Instacart database (hw 1-2, n = 83), RMSE | 22.0 | 21.3 | 18.3 |
| Spy database (hw 3-4, n = 91), RMSE | 17.1 | 17.4 | 16.4 |
| Grade < 40 (n = 16), mean error | +41.1 | +40.4 | +24.6 |
| Grade >= 90 (n = 29), mean error | -16.2 | -15.8 | -16.0 |
| Underpredicted by 10 or more points | 60 | 54 | 57 |
| q does not parse (n = 4, fallback), errors | -18.6, -16.0, -11.6, -15.8 | same | same |
| Range of predictions | 54 to 92 | 51 to 93 | 0 to 82.5 |

All three compress toward the middle. A and B never predict below about 51, so the lowest grades are overpredicted
by about 40 points. C can go to 0 but never above its base grade 82.5, so every grade of 90+ is underpredicted. The
token fallback for unparseable q underpredicts all 4 cases by 12 to 19 points: a query with a syntax error is
usually a small slip, while its token similarity to the repair is moderate.

### Explainability

`Approach1Model.explain(row)` prints the edit script and, for C, the deduction per kind of edit. Pair 1 (manual 70):

```text
Option C: predicted grade 64.1
edit script: 3 inserted, 10 removed, 0 updated, 0 moved; q has 19 nodes, r has 12
base grade 82.5
  -  4.4  ins:outer: 15.8% of the query x 2.8 points per 10%
  - 14.0  rem:outer: 52.6% of the query x 2.7 points per 10%
```

- **A and B** can be stated in a syllabus: "your query is compared with its repair node by node; the more of it that
  must be changed, the lower the grade, following this table." Each edit maps to a concrete clause of the query.
  B's IDF table is published with the model.
- **C** is the most transparent of the three: eight published rates and a base grade, and the deduction is exactly
  the sum shown above.
- **Where the explanation misleads.** A node-level edit script is not always the edit a person would describe. An
  extra `WHERE x IS NOT NULL` is 5 removed nodes. Wrapping a correct query in a sub-query or reordering
  a long SELECT list can show as many moves. The ChangeDistiller matcher is heuristic, so a big rewrite can be
  reported as delete-everything-insert-everything. Points are per share of the query, so the same mistake costs more
  in a short query than in a long one.

### Manipulation

All three options divide by query size, so by construction they reward a q that is large relative to what had to
change. Padding that the repair keeps (for example redundant `AND 1 = 1` predicates, or an outer
`SELECT * FROM (...)` wrapper present in both q and r) adds unchanged nodes and dilutes the share of edited
nodes, which raises the grade. Padding that the repair removes is counted as extra nodes and costs points (in C
only in the outer query; extra nodes inside a sub-query cost nothing). Defences: require a minimal, validated
repair that also removes padding, strip constant predicates before comparison, and review unusually long answers.
Superficial changes (comments, whitespace, letter case, identifier quoting) have no effect because of the
preprocessing.
