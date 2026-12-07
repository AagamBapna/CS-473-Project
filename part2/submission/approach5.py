"""Approach 5 (Baseline 4): Graph2Vec of SQL ASTs.

Graph     : one undirected labeled graph per query. Nodes are the SQLGlot AST nodes, an edge joins each node
            to its parent. The node attribute "feature" is the node type (Select, Join, Column, EQ, Literal,
            Count, ...); the chosen setting may add the value of leaves (Column=order_dow, Literal=3).
Embedding : Karate Club Graph2Vec (Weisfeiler-Lehman subtree features + Doc2Vec PV-DBOW), fitted on the
            graphs of the training queries only. Graphs of new queries are embedded with Graph2Vec.infer,
            which keeps the trained model fixed, so evaluation queries never influence the embedding space.
Similarity: cosine similarity of the embeddings of q and r.
Grade     : a monotone (isotonic) mapping from 1 - cosine to a grade, fitted on the training pairs.
Fallback  : if q or r does not parse, the normalised token-level Levenshtein similarity is mapped to a grade
            by a line fitted on the training pairs; if the model cannot be loaded, the mean training grade.
Artifacts : weights/approach5.json (settings, mapping) and weights/approach5_graph2vec.joblib (the fitted
            Karate Club model; karateclub 1.3.4, gensim 4.4.0), written by part2/approach5/train_approach5.py.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import a1_ast  # noqa: E402
from a1_model import apply_map  # noqa: E402

MAX_NODES = 4000


def build_graph(sql, label="type"):
    """networkx graph of the AST with consecutive integer nodes and the attribute 'feature', or None."""
    import networkx as nx
    tree = a1_ast.parse(sql)
    if tree is None:
        return None
    g = nx.Graph()
    index = {}
    for n in tree.walk():
        if len(index) >= MAX_NODES:
            return None
        index[id(n)] = len(index)
        g.add_node(index[id(n)], feature=a1_ast.full_label(n) if label == "full" else a1_ast.type_label(n))
        if n.parent is not None and id(n.parent) in index:
            g.add_edge(index[id(n.parent)], index[id(n)])
    if g.number_of_nodes() == 1:
        g.add_edge(0, 0)
    return g


def embed(g2v, graphs):
    """Graph2Vec.infer, made reproducible: the same Weisfeiler-Lehman documents and Doc2Vec inference as
    Karate Club, but the start vector is seeded with a CRC of the document (gensim's default uses Python's
    per-process string hash) and the model's random state is reset before every graph, so a graph always
    gets the same embedding regardless of the process, the batch or the order of the rows."""
    import zlib
    import gensim.models.doc2vec as d2v
    from gensim.models import keyedvectors as kv
    from karateclub.utils.treefeatures import WeisfeilerLehmanHashing

    def weak(size, seed_string=None, hashfxn=hash):
        return kv.pseudorandom_weak_vector(size, seed_string=seed_string,
                                           hashfxn=lambda t: zlib.crc32(t.encode("utf-8")))
    old = d2v.pseudorandom_weak_vector
    d2v.pseudorandom_weak_vector = weak
    try:
        out = []
        for g in graphs:
            doc = WeisfeilerLehmanHashing(graph=g, wl_iterations=g2v.wl_iterations,
                                          use_node_attribute=g2v.use_node_attribute,
                                          erase_base_features=g2v.erase_base_features).get_graph_features()
            g2v.model.random.seed(g2v.seed)
            out.append(g2v.model.infer_vector(doc, alpha=g2v.learning_rate, min_alpha=0.00001, epochs=g2v.epochs))
    finally:
        d2v.pseudorandom_weak_vector = old
    return np.asarray(out, float)


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


class Approach5Model:
    def __init__(self, cfg, g2v):
        self.cfg, self.g2v = cfg, g2v

    def distances(self, pairs):
        """1 - cosine for each (q, r) pair, NaN where a query does not parse."""
        graphs, where = [], []
        for i, (q, r) in enumerate(pairs):
            try:
                gq, gr = build_graph(q, self.cfg["label"]), build_graph(r, self.cfg["label"])
            except Exception:
                gq = gr = None
            if gq is not None and gr is not None:
                where.append(i)
                graphs += [gq, gr]
        d = np.full(len(pairs), np.nan)
        if graphs and self.g2v is not None:
            e = embed(self.g2v, graphs)
            for k, i in enumerate(where):
                d[i] = 1 - cosine(e[2 * k], e[2 * k + 1])
        return d

    def predict(self, test_rows, questions=None):
        pairs = [(row.get("q", row.get("text")), row.get("r")) for row in test_rows]
        try:
            d = self.distances(pairs)
        except Exception:
            d = np.full(len(pairs), np.nan)
        out = []
        for row, (q, r), di in zip(test_rows, pairs, d):
            try:
                if math.isfinite(di):
                    s = float(apply_map(self.cfg["map"], [di])[0])
                else:
                    s = float(apply_map(self.cfg["fallback"], [a1_ast.token_similarity(q, r)])[0])
            except Exception:
                s = float(self.cfg["mean_grade"])
            if not math.isfinite(s):
                s = float(self.cfg["mean_grade"])
            out.append({"id": row["id"], "score": float(min(100.0, max(0.0, s)))})
        return out


def load_model(weights_dir=None, config=None, assets=None):
    folder = Path(weights_dir) if weights_dir else _HERE / "weights"
    if not (folder / "approach5.json").exists():
        folder = _HERE / "weights"
    cfg = json.loads((folder / "approach5.json").read_text())
    try:
        import joblib
        g2v = joblib.load(folder / "approach5_graph2vec.joblib")
    except Exception:
        g2v = None
    return Approach5Model(cfg, g2v)
