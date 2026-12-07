# Part 2 — Approach 2: Text Edit Distance

q and r are compared as plain text with the Levenshtein edit distance.

| File | What |
|---|---|
| `Approach2-TextEditDistance.ipynb`, `approach2_*.csv` | The original analysis: preprocessing, tokenizer, character- and token-level distance, `100 x (1 - distance / max length)` as the grade |
| `../submission/approach2.py` | The same preprocessing, tokenizer and distance behind the grader interface, plus a fitted distance-to-grade mapping |
| `../submission/weights/approach2.json` | The chosen setting and its fitted mapping |
| `cv_approach2.py` | Cross-validation of unit x normalisation x mapping on the shared folds, and export |
| `results/` | Grid, per-fold RMSE, out-of-fold predictions of the chosen setting |

## Why a mapping

The handout asks to investigate a normalisation before converting distance into a grade. Used directly as a grade,
`100 x similarity` scores worse than always predicting the mean grade (26.68 against 21.66), because similar-looking
queries are not graded near 100: a one- or two-token fix averages a grade of about 77. A mapping fitted on the training
folds corrects that scale. It is monotone, so a more similar query never gets a lower grade.

## Results (5-fold CV, shared folds)

| Unit | Normalised by | Mapping | RMSE | MAE | Pearson | Under | Over |
|---|---|---|---|---|---|---|---|
| character | length of r | isotonic (**submitted**) | **20.08** | 15.69 | 0.362 | 98 | 76 |
| token | length of r | isotonic | 20.27 | 15.93 | 0.341 | 99 | 75 |
| token | max length | isotonic | 20.33 | 15.91 | 0.340 | 100 | 74 |
| character | max length | isotonic | 20.35 | 15.81 | 0.339 | 96 | 77 |
| token | max length | linear | 20.59 | 15.85 | 0.292 | 99 | 75 |
| character | max length | linear | 20.61 | 15.85 | 0.289 | 99 | 75 |
| character | max length | none (notebook) | 26.68 | 20.53 | 0.363 | 53 | 121 |
| token | max length | none (notebook) | 27.32 | 20.79 | 0.363 | 56 | 118 |
| Reference: mean training grade | | | 21.66 | 16.56 | n/a | 104 | 70 |

All 18 combinations are in `results/approach2_grid.csv`. The fitted settings lie within about 1 RMSE of each other,
which is inside the fold-to-fold noise of 174 pairs, so the choice among them is not significant. What matters is
fitting a mapping at all (about 6 RMSE). Text edit distance stays a weak predictor: Pearson is about 0.36 for every
setting, because the cost of a mistake depends on what was changed, not on how many characters changed.

Explainability is high: the grade is one number, the share of the repair's characters that had to be edited, passed
through a published monotone table. It is easy to game: padding q and r with the same harmless text lowers the
normalised distance without fixing anything.

## Reproduce

```bash
python approach2/cv_approach2.py     # from part2/, with data/training_data_Part2.csv in place
```
