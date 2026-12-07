# Part 2 — Approach 3: TF-IDF Vector Similarity

q and r are each turned into a TF-IDF vector over SQL tokens; their cosine similarity is mapped to a grade.

| File | What |
|---|---|
| `../submission/approach3.py` | Grader entrypoint: tokens, TF-IDF vectors, cosine, mapping (`load_model` / `predict`) |
| `../submission/weights/approach3.json` | Vocabulary with IDF values (482 terms), the chosen setting and its fitted mapping (17 kB, plain JSON) |
| `train_approach3.py` | Cross-validation of every setting on the shared folds, export of the best one |
| `results/` | `approach3_grid.csv` (36 settings), `approach3_cross_validation.csv` (chosen setting), `approach3_folds.csv` (per-fold RMSE), `approach3_predictions.csv` (out-of-fold) |

The entrypoint imports `a1_ast.py` (tokeniser) and `a1_model.py` (mapping) from `../submission/`, so both must be in
the ZIP. The training script uses the mapping fitters in `../approach1/training/a1_core.py`.

## Method

**Tokenisation.** Comments, repeated whitespace and the trailing semicolon are removed. The query is split into
string literals, quoted identifiers, numbers, words and operators (`>=`, `<=`, `<>`, `!=`, `==`, `||` stay whole).
Keywords and identifiers are lower-cased and identifier quotes dropped (`"Order"` = `` `order` `` = `order`); string
literals are kept as written. Keywords, identifiers, operators and literals are all kept as terms.

**Vectors.** TF-IDF with the scikit-learn formula `idf = ln((1 + N) / (1 + df)) + 1`, sublinear term frequency
`1 + ln(tf)`, and L2 normalisation. One document is one training query (q and r: N = 348). Terms not seen in
training are ignored at prediction time. `select` and `from` have IDF 1.0, `join` 1.25, and a constant or alias
that occurs in a single query 6.16.

**Similarity and grade.** `1 - cosine(q, r)` is mapped to a grade by a monotone (isotonic) mapping fitted on the
training pairs, so a more similar query never gets a lower grade.

**No test leakage.** In cross-validation the IDF table and the mapping are fitted on the four training folds only.
The exported file is fitted on all 174 training pairs. The grader never trains.

**Fallback.** No parsing is needed, so every row gets a prediction. A query that is empty or has only unseen terms
has cosine 0. If scoring a row fails, the mean training grade is returned.

## Results (5-fold CV, shared folds)

| Setting | RMSE | MAE | Pearson | Under | Over |
|---|---|---|---|---|---|
| **Token unigrams, sublinear tf, IDF over q and r, isotonic mapping (submitted)** | **19.52** | 14.86 | 0.419 | 91 | 83 |
| Same, IDF over r only | 19.58 | 14.97 | 0.415 | 97 | 77 |
| Same, raw term frequency | 19.67 | 15.23 | 0.405 | 92 | 82 |
| Unigrams + bigrams | 19.84 | 15.27 | 0.396 | 94 | 80 |
| Unigrams to trigrams | 20.19 | 15.50 | 0.376 | 95 | 79 |
| Token unigrams, linear mapping | 21.32 | 16.25 | 0.131 | 99 | 75 |
| Token unigrams, `100 x cosine`, no fitted mapping | 28.42 | 22.19 | 0.244 | 24 | 150 |
| Reference: always predict the mean training grade | 21.65 | 16.56 | n/a | 104 | 70 |

Per-fold RMSE of the submitted setting: 20.21, 19.31, 17.50, 22.43, 17.70. On the leaderboard (test set, upload of
December 7, 2026) it scores 21.28.

Reading:

- **A fitted mapping is what matters** (28.42 without, 19.52 with). Used directly, `100 x cosine` is worse than
  predicting the mean, because 72% of the pairs have a cosine above 0.9 (median 0.97) while grades average 73.
- **The mapping must be flexible.** A straight line (21.32) barely beats the mean: the relation is steep near
  cosine 1 and flat below it, which the isotonic mapping follows.
- **N-grams do not help.** With 174 pairs, longer n-grams are mostly unique to one query, so they add noise to the
  IDF table. The settings with an isotonic mapping lie within 0.7 RMSE of each other, inside the fold-to-fold
  noise, so the choice among them is not significant.

**Limits.** TF-IDF cosine ignores where a token sits: moving a column from SELECT to GROUP BY, or a condition from
WHERE to HAVING, costs nothing. The fitted mapping only predicts between 58 and 89, so low grades are overpredicted
and the highest underpredicted.

**Explainability.** The grade is one number, the cosine similarity, passed through a published monotone table, and
the terms that differ can be listed with their IDF weights. It is easy to game in the same way as Approach 2:
padding q and r with the same harmless tokens raises the cosine without fixing anything.

## Reproduce

```bash
python approach3/train_approach3.py     # from part2/, with data/training_data_Part2.csv in place
```
