# Part 1 — Short Answer Grade Prediction

The submission that was graded on Gradescope. Each file exports `load_model(weights_dir, config, assets)`; the returned
object's `predict(test_rows, questions)` gives one grade per response. Nothing is trained at grading time.

| File | Approach | Leaderboard QWK |
|---|---|---|
| `approach1.py` | KNN with TF-IDF: Porter stemming, edit-distance spelling normalisation, cosine similarity, K = 5 | 0.406 |
| `approach2.py` | KNN with sentence embeddings (`all-MiniLM-L6-v2`), question-centred cosine similarity | 0.409 |
| `approach3.py` with `a3_infer.py`, `a3_small.py`, `a3_llm.py` | Open approach: per-question stacked grader, a cross-question model for small questions, and a few-shot LLM stage through Purdue GenAI Studio | 0.624 |

`weights/` holds the saved artifacts of each approach. `genai_wrapper.py` is the course's GenAI client; Approach 3's LLM
stage also needs a `credentials.py` with a GenAI key, which is never committed.

Experiments 1-3 with their figures and the Approach 3 training code are on the `experiments` branch.
