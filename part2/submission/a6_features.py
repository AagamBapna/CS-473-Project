"""Feature extraction for Approach 6 (Open Approach): compares a student's query q with its repair r.

Every feature is a named, human-readable measurement of how q differs from r, in three families:
  t_*  text/token level   (always available, also when q does not parse)
  a_*  AST edit script    (SQLGlot diff: inserts, removes, updates, moves, by kind of node)
  c_*  clause level       (SELECT, FROM/JOIN, JOIN condition, WHERE, GROUP BY, HAVING, ORDER BY, LIMIT),
                          the unit the graders' rubric awards points for; outer-query and inner-query
                          items are kept apart so an outer clause is never matched to an inner one
  x_*  size / complexity  (query length, number of sub-queries / joins / aggregates in r, and how many
                          more of each q has: "extra join", "unnecessary complexity")

The homework / question identity is deliberately NOT a feature: a grade should depend only on how the
query differs from its repair, and the method then also applies to questions it has never seen.

Fallback: r always parses in the training data; when q (or r) does not parse, the a_* and c_* features
are left missing (NaN) and `a_parse_fail` is 1; the model imputes them from training medians, so a
prediction is still produced from the token features.

Only depends on sqlglot, rapidfuzz and the standard library (both are in the grader environment).
"""
import logging
import math
import re
from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.diff import diff, Insert, Remove, Move, Update, Keep
from rapidfuzz.distance import Levenshtein

logging.getLogger("sqlglot").setLevel(logging.CRITICAL)     # no parser warnings in the grader's captured output
NAN = float("nan")

# --------------------------------------------------------------------------------------- tokens
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`[^`]*`|\[[^\]]*\]|>=|<=|<>|!=|==|\|\||\d+(?:\.\d+)?|\w+|[^\w\s]")
KEYWORDS = set("""select from where group by having order limit offset join inner left right full outer cross natural
on using as distinct union intersect except all and or not in exists between like is null case when then else end
asc desc with count sum avg min max round coalesce cast over partition""".split())


def clean(sql):
    sql = _COMMENT.sub(" ", "" if sql is None else str(sql))
    return re.sub(r"\s+", " ", sql).strip().rstrip(";").strip()


def tokens(sql):
    """SQL tokens, lower-cased; identifier quotes ("x", `x`, [x]) are dropped, string literals kept as is."""
    out = []
    for t in _TOKEN.findall(clean(sql)):
        if t[0] in '"`[' and len(t) >= 2:
            t = t[1:-1].lower()
        elif t[0] != "'":
            t = t.lower()
        if t != ";":
            out.append(t)
    return out


def token_kind(t):
    if t in KEYWORDS:
        return "kw"
    if t[0] == "'" or t[0].isdigit():
        return "lit"
    if t[0].isalpha() or t[0] == "_":
        return "id"
    return "op"


def token_features(q, r):
    tq, tr = tokens(q), tokens(r)
    cq, cr = " ".join(tq), " ".join(tr)
    nq, nr = len(tq), len(tr)
    f = {}
    f["t_char_sim"] = Levenshtein.normalized_similarity(cq, cr)
    f["t_tok_sim"] = Levenshtein.normalized_similarity(tq, tr)
    ops = Levenshtein.opcodes(tq, tr)
    ins = dele = sub = 0
    kinds = Counter()
    for op in ops:
        if op.tag == "equal":
            continue
        a, b = tq[op.src_start:op.src_end], tr[op.dest_start:op.dest_end]
        if op.tag == "insert":
            ins += len(b)
        elif op.tag == "delete":
            dele += len(a)
        else:
            sub += max(len(a), len(b))
        for t in a + b:
            kinds[token_kind(t)] += 1
    f["t_ins"] = math.log1p(ins)            # tokens the repair had to add (missing from q)
    f["t_del"] = math.log1p(dele)           # tokens the repair removed (extra / wrong in q)
    f["t_sub"] = math.log1p(sub)            # tokens the repair replaced
    f["t_edits"] = math.log1p(ins + dele + sub)
    for k in ("kw", "id", "lit", "op"):
        f["t_edit_" + k] = math.log1p(kinds[k])
    mq, mr = Counter(tq), Counter(tr)
    common = sum((mq & mr).values())
    f["t_recall"] = common / nr if nr else 0.0      # share of the repair's tokens q already had
    f["t_extra"] = 1 - common / nq if nq else 0.0   # share of q's tokens that are not in the repair
    f["x_len_q"] = math.log1p(nq)
    f["x_len_r"] = math.log1p(nr)
    f["x_len_signed"] = (nq - nr) / (nq + nr) if nq + nr else 0.0   # > 0: q longer than its repair
    f["x_len_ratio"] = min(nq, nr) / max(nq, nr) if max(nq, nr) else 1.0
    f["t_identical"] = float(tq == tr)
    return f


# --------------------------------------------------------------------------------------- AST
def parse(sql):
    """SQLGlot AST or None. Tries the SQLite dialect (both course databases are SQLite), then MySQL
    (back-quoted names), then the generic dialect; finally from the first SELECT/WITH keyword on."""
    s = clean(sql)
    cands = [s]
    m = re.search(r"\b(with|select)\b", s, re.I)
    if m and m.start() > 0:
        cands.append(s[m.start():])
    for cand in cands:
        for d in ("sqlite", "mysql", None):
            try:
                t = sqlglot.parse_one(cand, read=d)
            except Exception:
                continue
            if t is not None and t.find(exp.Select) is not None:
                for node in t.find_all(exp.Identifier):       # "Order" == `order` == order
                    node.set("this", str(node.this).lower())
                    node.set("quoted", False)
                return t
    return None


def node_kind(n):
    if isinstance(n, exp.Identifier):
        p = n.parent
        return "table" if isinstance(p, (exp.Table, exp.TableAlias)) else "alias" if isinstance(p, exp.Alias) else "column"
    if isinstance(n, exp.Column):
        return "column"
    if isinstance(n, exp.Table):
        return "table"
    if isinstance(n, exp.Join):
        return "join"
    if isinstance(n, (exp.Literal, exp.Boolean, exp.Null)):
        return "literal"
    if isinstance(n, exp.AggFunc):
        return "agg"
    if isinstance(n, exp.Func) and not isinstance(n, exp.Connector):
        return "func"
    if isinstance(n, exp.Connector):
        return "logic"
    if isinstance(n, (exp.Predicate, exp.Not)):
        return "pred"
    if isinstance(n, (exp.Select, exp.Subquery, exp.CTE, exp.With, exp.SetOperation)):
        return "query"
    if isinstance(n, (exp.Where, exp.Group, exp.Having, exp.Order, exp.Ordered, exp.Limit, exp.From, exp.Distinct)):
        return "clause"
    return "other"


EDIT_KINDS = ("column", "table", "join", "literal", "agg", "func", "logic", "pred", "query", "clause")


MAX_NODES = 4000      # guard: the diff is skipped (fallback to token features) for enormous trees


def ast_features(tq, tr):
    nq = sum(1 for _ in tq.walk())
    nr = sum(1 for _ in tr.walk())
    if nq > MAX_NODES or nr > MAX_NODES:
        raise ValueError("query too large for the AST diff")
    script = diff(tq, tr, delta_only=False)
    cnt = Counter()
    miss, extra = Counter(), Counter()       # by node kind: inserted by the repair / removed by the repair
    for e in script:
        if isinstance(e, Keep):
            cnt["keep"] += 1
        elif isinstance(e, Insert):
            cnt["ins"] += 1
            miss[node_kind(e.expression)] += 1
        elif isinstance(e, Remove):
            cnt["rem"] += 1
            extra[node_kind(e.expression)] += 1
        elif isinstance(e, Update):
            cnt["upd"] += 1
            miss[node_kind(e.target)] += 0.5
            extra[node_kind(e.source)] += 0.5
        elif isinstance(e, Move):
            cnt["mov"] += 1
    edits = cnt["ins"] + cnt["rem"] + cnt["upd"] + cnt["mov"]
    f = {}
    f["a_keep"] = 2 * cnt["keep"] / (nq + nr)                # share of nodes matched and unchanged
    f["a_dist"] = edits / (nq + nr)                          # normalised edit-script length
    f["a_recall"] = 1 - (cnt["ins"] + cnt["upd"]) / nr       # share of the repair's nodes q already had
    f["a_extra"] = (cnt["rem"] + cnt["upd"]) / nq            # share of q's nodes the repair dropped/changed
    for k in ("ins", "rem", "upd", "mov"):
        f["a_" + k] = math.log1p(cnt[k])
    f["a_edits"] = math.log1p(edits)
    for k in EDIT_KINDS:
        f["a_miss_" + k] = math.log1p(miss[k])
        f["a_extra_" + k] = math.log1p(extra[k])
    f["x_nodes_q"] = math.log1p(nq)
    f["x_nodes_r"] = math.log1p(nr)
    return f


# --------------------------------------------------------------------------------------- clauses
CLAUSES = ("select", "from", "joincond", "where", "group", "having", "order", "limit")


def _sql(e):
    """Canonical text of one clause item; nested sub-queries are replaced by a placeholder so that a
    change inside a sub-query is charged to the sub-query's own clauses, not to the enclosing clause."""
    e = e.copy()
    for sub in list(e.find_all(exp.Subquery, exp.Select)):
        if sub is not e and sub.parent is not None:
            try:
                sub.replace(exp.var("SUBQ"))
            except Exception:
                pass
    try:
        return e.sql(comments=False).lower()
    except Exception:
        return str(e).lower()


def _conj(cond):
    return list(cond.flatten()) if isinstance(cond, exp.And) else [cond]


def clause_items(tree):
    """{clause: [item strings]}; every item is prefixed O: (outer query) or I: (inner query)."""
    items = {c: [] for c in CLAUSES}
    n_sel = n_inner = n_join = n_agg = 0
    for s in tree.find_all(exp.Select):
        inner = s.find_ancestor(exp.Select) is not None
        tag = "I:" if inner else "O:"
        n_sel += 1
        n_inner += inner
        for e in s.expressions:
            items["select"].append(tag + _sql(e.unalias()))
        if s.args.get("distinct"):
            items["select"].append(tag + "distinct")
        srcs = []
        if s.args.get("from"):
            srcs.append(s.args["from"].this)
        for j in s.args.get("joins") or []:
            n_join += 1
            srcs.append(j.this)
            kind = " ".join(x for x in (j.method, j.side, j.kind) if x).lower()
            if kind and kind != "inner":
                items["joincond"].append(tag + "kind " + kind)
            if j.args.get("on") is not None:
                for p in _conj(j.args["on"]):
                    items["joincond"].append(tag + _sql(p))
            for u in j.args.get("using") or []:
                items["joincond"].append(tag + "using " + _sql(u))
        for t in srcs:
            items["from"].append(tag + (t.name.lower() if isinstance(t, exp.Table) else "(subquery)"))
        if s.args.get("where") is not None:
            for p in _conj(s.args["where"].this):
                items["where"].append(tag + _sql(p))
        if s.args.get("group") is not None:
            for e in s.args["group"].expressions:
                items["group"].append(tag + _sql(e))
        if s.args.get("having") is not None:
            for p in _conj(s.args["having"].this):
                items["having"].append(tag + _sql(p))
        if s.args.get("order") is not None:
            for e in s.args["order"].expressions:
                items["order"].append(tag + _sql(e))
        if s.args.get("limit") is not None:
            items["limit"].append(tag + _sql(s.args["limit"]))
    n_agg = sum(1 for _ in tree.find_all(exp.AggFunc))
    n_set = sum(1 for _ in tree.find_all(exp.SetOperation))
    return items, {"sel": n_sel, "inner": n_inner, "join": n_join, "agg": n_agg, "set": n_set}


def _soft(a, b):
    """Soft overlap of two item lists in [0, 1]: each item is matched to its most similar counterpart."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    rec = sum(max(Levenshtein.normalized_similarity(x, y) for x in a) for y in b) / len(b)
    pre = sum(max(Levenshtein.normalized_similarity(x, y) for y in b) for x in a) / len(a)
    return 2 * rec * pre / (rec + pre) if rec + pre else 0.0


def clause_features(tq, tr):
    iq, sq = clause_items(tq)
    ir, sr = clause_items(tr)
    f = {}
    sims, present, weights = [], 0, []
    for c in CLAUSES:
        a, b = iq[c], ir[c]
        sim = _soft(a, b)
        there = bool(a or b)
        f["c_loss_" + c] = 1 - sim                              # 0 = clause identical (or absent in both)
        f["c_miss_" + c] = float(bool(b) and not a)             # the repair has it, q does not
        f["c_extra_" + c] = float(bool(a) and not b)            # q has it, the repair does not
        if there:
            present += 1
            sims.append(sim)
            weights.append(max(len(a), len(b)))
    f["c_n"] = present
    f["c_changed"] = sum(1 for s in sims if s < 0.999)
    f["c_frac_changed"] = f["c_changed"] / present if present else 0.0
    f["c_rubric"] = sum(sims) / present if present else 1.0                 # equal weight per clause
    tot = sum(weights)
    f["c_rubric_w"] = sum(s * w for s, w in zip(sims, weights)) / tot if tot else 1.0   # weight = clause size
    f["c_min"] = min(sims) if sims else 1.0                                 # the worst clause
    for k in ("sel", "inner", "join", "agg", "set"):
        f["x_" + k + "_r"] = sr[k]
        f["x_" + k + "_d"] = sq[k] - sr[k]                # > 0: q has more (extra joins, extra sub-queries ...)
    f["x_join_extra"] = max(0, sq["join"] - sr["join"])
    f["x_sel_extra"] = max(0, sq["sel"] - sr["sel"])
    f["x_from_extra"] = max(0, len(iq["from"]) - len(ir["from"]))
    return f


# --------------------------------------------------------------------------------------- all
_AST_TEMPLATE = None


def ast_feature_names():
    global _AST_TEMPLATE
    if _AST_TEMPLATE is None:
        t = parse("select a from t where b = 1")
        _AST_TEMPLATE = sorted(set(ast_features(t, t)) | set(clause_features(t, t)))
    return _AST_TEMPLATE


def extract(row):
    """All features of one (q, r) pair as a dict of floats (NaN = not available)."""
    q, r = row.get("q", ""), row.get("r", "")
    f = token_features(q, r)
    f["a_parse_fail"] = 0.0
    done = False
    try:
        tq, tr = parse(q), parse(r)
        if tq is not None and tr is not None:
            f.update(ast_features(tq, tr))
            f.update(clause_features(tq, tr))
            done = True
    except Exception:
        done = False
    if not done:
        f["a_parse_fail"] = 1.0
        for k in ast_feature_names():
            f[k] = NAN
    return {k: float(v) for k, v in f.items()}
