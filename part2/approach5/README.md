# CS 473 Part 2 — Approach 5 (Graph2Vec of SQL ASTs)

| Where | What |
|---|---|
| `../submission/approach5.py` | Entrypoint: graph construction, reproducible Graph2Vec inference, mapping to a grade |
| `../submission/weights/approach5.json` | Settings, cosine -> grade mapping, token fallback |
| `../submission/weights/approach5_graph2vec.joblib` | Fitted Karate Club Graph2Vec model (1.2 MB; karateclub 1.3.4 at the course's pinned commit, gensim 4.4.0, numpy 1.26.4) |
| `train_approach5.py` | Cross-validation on the shared folds and export (`PYTHONHASHSEED=0 python part2/approach5/train_approach5.py`, about 5 minutes) |
| `results/` | `approach5_grid.csv`, `approach5_cross_validation.csv`, `approach5_predictions.csv` |

## Method

**Graph.** One undirected graph per query: the nodes are the SQLGlot AST nodes, and an edge joins each node to
its parent. Each node carries the attribute `feature`, its node type (`Select`, `Join`, `Column`, `EQ`,
`Literal`, `Count`, ...). Parsing and cleaning are the same as in Approach 1.

**Embedding.** Karate Club `Graph2Vec(wl_iterations=2, use_node_attribute="feature", dimensions=128, epochs=10,
min_count=5, down_sampling=0, workers=1, seed=42)`: Weisfeiler-Lehman subtree features of each graph are the
"words" of a document, and Doc2Vec (PV-DBOW) learns one vector per graph. The model is fitted on the graphs of
the **training** queries only (q and r, 344 graphs). New graphs are embedded by inference with the trained
model held fixed, so evaluation queries never change the embedding space.

**Reproducible inference.** `Graph2Vec.infer` in Karate Club is not repeatable: gensim seeds the start vector
with Python's per-process string hash, and the model's random state advances from graph to graph. The
entrypoint runs the same Weisfeiler-Lehman + Doc2Vec inference, but seeds the start vector with a CRC of the
document and resets the random state before every graph. A graph then always gets the same vector, in any
process and any row order (checked).

**Grade.** `1 - cosine(emb(q), emb(r))` is mapped to a grade by an isotonic mapping fitted on the training pairs.

**Fallback.** If q or r does not parse (4 of 174 training pairs), the normalised token-level Levenshtein
similarity is mapped to a grade by a line fitted on the training pairs. If the model file cannot be loaded,
every row uses that fallback.

## Results (5-fold CV, shared folds)

| Setting | RMSE | MAE | Pearson | Under | Over |
|---|---|---|---|---|---|
| **Node-type labels, 2 WL iterations, 128 dimensions, 10 epochs, min_count 5 (Karate Club defaults; submitted)** | **20.29** | 15.86 | 0.343 | 95 | 79 |
| Node-type labels, 3 WL iterations, 64 dimensions, 20 epochs, min_count 5 | 20.32 | | | | |
| Type + value labels (`Column=order_dow`), 2 WL iterations, 64 dimensions, min_count 5 | 20.36 | | | | |
| Node-type labels, 2 WL iterations, 64 dimensions, min_count 1 | 20.62 | | | | |
| Same, linear mapping instead of isotonic | 21.25 | | | | |
| Reference: always predict the mean training grade | 21.65 | | | | |

On the leaderboard (test set, upload of December 7, 2026) the submitted setting scores 23.47, the weakest of the
team's methods there too.

The nine settings with the isotonic mapping are within 0.8 RMSE of each other (20.29 to 21.09), so the
choice among them is within noise. Graph2Vec is the weakest of the approaches: 344 small graphs are very little
data for Doc2Vec, the embedding of a graph is dominated by its common subtrees, and a one-node change (the usual
size of a graded mistake) moves the vector very little. The AST edit script of Approach 1 uses the same trees
and keeps exactly the information Graph2Vec averages away.
