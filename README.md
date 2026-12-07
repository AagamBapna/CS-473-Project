# CS 473 Project — Automated Grading

Course project for CS 47300 (Web Information Search and Management), Fall 2026.

| Part | Task | Metric | Folder |
|---|---|---|---|
| 1 | Predict the grade of a short-answer response from graded examples | Quadratic Weighted Kappa, per question, averaged | [`part1/`](part1/) |
| 2 | Predict partial credit for an incorrect SQL query from its repaired version | RMSE | [`part2/`](part2/) |

## Layout

```text
part1/    Part 1 submission: three approaches and their saved weights
part2/    Part 2: submission folder (Gradescope ZIP root), per-approach code and results
```

Each part has its own README with the methods, results and how to run them. Part 1's experiments
(comparison of approaches, learning curves, clustering) and the Approach 3 training code are on the
[`experiments`](../../tree/experiments) branch.

Course data, the staff's local test packages and API credentials are not in this repository.
