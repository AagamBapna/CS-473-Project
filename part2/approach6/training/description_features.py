"""Extra-credit experiment: features comparing the instructor's question prompt with the LLM-written
description of what the student's query does (column `student_query_description`).

Idea (after GBV-SQL's SQL-to-text back-translation check): if the description of q does not say what the
question asks for, the student answered a different question and should get less credit.
Not part of the submitted model: see explore_description.py for the measured effect.
"""
import math
import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

NAN = float("nan")
_WORD = re.compile(r"[a-z]+(?:_[a-z]+)*|\d+(?:\.\d+)?")
STOP = set("""a an the of to in on for and or by with from as is are be that this which each every all any it its their
at into than then there who whom whose has have had do does not no only one per also can may must should will would
list find show display return give get include note e g i""".split())
DESC_FEATURES = ("d_cos", "d_recall", "d_precision", "d_jaccard", "d_num_recall", "d_fuzz", "d_len_ratio")


def words(text):
    """Content words of a prompt / description: lower-cased, stop words dropped, plural 's' stripped."""
    out = []
    for w in _WORD.findall(str(text).lower().replace("-", " ")):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss") and not w[0].isdigit():
            w = w[:-1]
        out.append(w)
    return out


def description_features(prompt, desc, idf=None):
    """How well does the description of what q does match what the question asks for?
    idf: optional {word: weight} fitted on training prompts and descriptions (unseen words get idf[""])."""
    P, D = Counter(words(prompt)), Counter(words(desc))
    if not P or not D:
        return {k: NAN for k in DESC_FEATURES}
    default = (idf or {}).get("", 1.0)
    w = (lambda t: idf.get(t, default)) if idf else (lambda t: 1.0)
    dot = sum(P[t] * D[t] * w(t) ** 2 for t in P if t in D)
    n1 = math.sqrt(sum((c * w(t)) ** 2 for t, c in P.items()))
    n2 = math.sqrt(sum((c * w(t)) ** 2 for t, c in D.items()))
    sp, sd = set(P), set(D)
    both = sp & sd
    nums = [t for t in sp if t[0].isdigit()]
    return {
        "d_cos": dot / (n1 * n2) if n1 and n2 else 0.0,                       # IDF-weighted bag-of-words cosine
        "d_recall": sum(w(t) for t in both) / sum(w(t) for t in sp),          # share of what the question asks that q does
        "d_precision": sum(w(t) for t in both) / sum(w(t) for t in sd),       # share of what q does that the question asks
        "d_jaccard": len(both) / len(sp | sd),
        "d_num_recall": sum(1 for t in nums if t in sd) / len(nums) if nums else 1.0,   # the question's constants in q
        "d_fuzz": Levenshtein.normalized_similarity(" ".join(sorted(sp)), " ".join(sorted(sd))),
        "d_len_ratio": math.log((sum(D.values()) + 1) / (sum(P.values()) + 1)),         # description longer than the question
    }


def fit_idf(texts):
    """Smoothed IDF over prompts and descriptions (training rows only). "" holds the weight of unseen words."""
    docs = [set(words(t)) for t in texts if t]
    n = len(docs)
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
    idf[""] = math.log(1 + n) + 1
    return idf
