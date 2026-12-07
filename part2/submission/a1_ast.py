"""Shared AST helpers for Approach 1 (SQL AST edit distance): parsing, node labels and the edit script.

Used by approach1_option1.py (Option A), approach1_option2.py (Option B) and approach1_option3.py (Option C).
Only depends on the standard library, sqlglot and rapidfuzz (all in the grader environment).

Preprocessing (same for q and r): comments and repeated whitespace removed, trailing semicolon dropped,
identifiers lower-cased and unquoted ("Order" == `order` == order). String literals are kept as written.
Parsing tries the SQLite dialect (both course databases are SQLite), then MySQL, then the generic dialect,
then the text from the first SELECT/WITH keyword on. No alias or join-order canonicalisation, because r is
meant to be a minimal repair of q.

Edit script: sqlglot.diff (ChangeDistiller-style) matches the nodes of q's tree to r's tree and returns one
operation per node:
  Insert(node of r)   the node is missing from q (the repair had to add it)
  Remove(node of q)   the node is extra / wrong in q (the repair dropped it)
  Update(q -> r)      a matched leaf whose value changed (e.g. '>' -> '>=' shows up as GT removed /
                      GTE inserted, a renamed column as an Update of its Identifier)
  Move(node)          a matched node whose parent changed (e.g. a condition moved from WHERE to HAVING)
  Keep(node)          matched and unchanged
Each node is counted on its own, so inserting a whole JOIN counts the Join node and every node under it.
"""
import logging
import re

import sqlglot
from sqlglot import exp
from sqlglot.diff import diff, Insert, Remove, Move, Update, Keep
from rapidfuzz.distance import Levenshtein

logging.getLogger("sqlglot").setLevel(logging.CRITICAL)

MAX_NODES = 4000     # guard: enormous trees skip the diff and use the token fallback

_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`[^`]*`|\[[^\]]*\]|>=|<=|<>|!=|==|\|\||\d+(?:\.\d+)?|\w+|[^\w\s]")


def clean(sql):
    sql = _COMMENT.sub(" ", "" if sql is None else str(sql))
    return re.sub(r"\s+", " ", sql).strip().rstrip(";").strip()


def tokens(sql):
    out = []
    for t in _TOKEN.findall(clean(sql)):
        if t[0] in '"`[' and len(t) >= 2:
            t = t[1:-1].lower()
        elif t[0] != "'":
            t = t.lower()
        if t != ";":
            out.append(t)
    return out


def token_similarity(q, r):
    """Fallback signal when q does not parse: normalised token-level Levenshtein similarity in [0, 1]."""
    return float(Levenshtein.normalized_similarity(tokens(q), tokens(r)))


def parse(sql):
    """SQLGlot AST or None."""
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
                for node in t.find_all(exp.Identifier):
                    node.set("this", str(node.this).lower())
                    node.set("quoted", False)
                return t
    return None


# ------------------------------------------------------------------------------------ node labels
def role(n):
    """Coarse role of a node, used for type labels and the clause rubric."""
    if isinstance(n, exp.Identifier):
        p = n.parent
        if isinstance(p, (exp.Table, exp.TableAlias)):
            return "table"
        if isinstance(p, exp.Alias):
            return "alias"
        return "column"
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
    if isinstance(n, exp.Connector):
        return "logic"
    if isinstance(n, exp.Func):
        return "func"
    if isinstance(n, (exp.Predicate, exp.Not)):
        return "pred"
    if isinstance(n, (exp.Select, exp.Subquery, exp.CTE, exp.With, exp.SetOperation)):
        return "query"
    return "other"


def type_label(n):
    """Node type only, e.g. 'Column', 'EQ', 'Count', 'Identifier.table'."""
    name = type(n).__name__
    if isinstance(n, exp.Identifier):
        return name + "." + role(n)
    return name


def full_label(n):
    """Node type plus its value for leaves: 'Identifier.column=order_dow', 'Literal=3', 'Count'."""
    t = type_label(n)
    if isinstance(n, exp.Identifier):
        return t + "=" + str(n.this)
    if isinstance(n, (exp.Column, exp.Table)):
        return t + "=" + str(n.name).lower()
    if isinstance(n, exp.Alias):
        return t + "=" + str(n.alias).lower()
    if isinstance(n, exp.Literal):
        return t + "=" + str(n.this).lower()
    if isinstance(n, exp.Boolean):
        return t + "=" + str(n.this)
    return t


CLAUSE_OF = ((exp.Where, "where"), (exp.Group, "group"), (exp.Having, "having"), (exp.Order, "order"),
             (exp.Limit, "limit"), (exp.Offset, "limit"), (exp.Join, "join"), (exp.From, "from"),
             (exp.Distinct, "select"))


def clause(n):
    """Clause the node belongs to in its own (innermost) query, and whether that query is nested.
    Returns e.g. ('where', False) or ('select', True)."""
    c = None
    cur, child = n, None
    while cur is not None:
        if c is None:
            for cls, name in CLAUSE_OF:
                if isinstance(cur, cls):
                    c = name
                    break
            if c is None and isinstance(cur, exp.Select) and child is not None and child.arg_key == "expressions":
                c = "select"
            if c is None and isinstance(cur, (exp.Select, exp.SetOperation)) and child is None:
                c = "query"
        if isinstance(cur, (exp.Select, exp.SetOperation)) and child is not None and c is not None:
            break
        child, cur = cur, cur.parent
    # nested if any Select/SetOperation above the one that owns the clause
    nested = False
    while cur is not None:
        cur = cur.parent
        if isinstance(cur, (exp.Select, exp.SetOperation, exp.Subquery)):
            nested = True
            break
    return (c or "other"), nested


def walk(tree):
    """Nodes the diff works on: sqlglot.diff ignores Identifier leaves (a renamed column is an Update of
    its Column node), so they are left out of node counts and IDF statistics too."""
    return [n for n in tree.walk() if not isinstance(n, exp.Identifier)]


# ------------------------------------------------------------------------------------ edit script
def edit_script(tq, tr, root_match=True):
    """List of edits: dicts with op ('ins','rem','upd','mov'), the node's type/full label(s) and clause.
    Keeps are counted but not listed. Returns (edits, n_keep)."""
    nq, nr = len(walk(tq)), len(walk(tr))
    if nq > MAX_NODES or nr > MAX_NODES:
        raise ValueError("query too large for the AST diff")
    edits, keep = [], 0
    # Pre-matching the two root SELECTs stops the heuristic matcher from deleting and re-inserting the
    # whole query (and then "moving" every clause) when much of the top level changed.
    pre = [(tq, tr)] if root_match and type(tq) is type(tr) else None
    for e in diff(tq, tr, matchings=pre, delta_only=False):
        if isinstance(e, Keep):
            keep += 1
            continue
        if isinstance(e, Insert):
            n = e.expression
            edits.append(dict(op="ins", type=type_label(n), full=full_label(n), role=role(n), clause=clause(n)))
        elif isinstance(e, Remove):
            n = e.expression
            edits.append(dict(op="rem", type=type_label(n), full=full_label(n), role=role(n), clause=clause(n)))
        elif isinstance(e, Update):
            s, t = e.source, e.target
            edits.append(dict(op="upd", type=type_label(t), full=full_label(t), role=role(t), clause=clause(t),
                              src_type=type_label(s), src_full=full_label(s)))
        elif isinstance(e, Move):
            n = e.target
            edits.append(dict(op="mov", type=type_label(n), full=full_label(n), role=role(n), clause=clause(n)))
    return edits, keep


def analyse(q, r, root_match=True):
    """Everything Approach 1 needs about a pair. 'ok' is False when q or r does not parse."""
    out = {"tok_sim": token_similarity(q, r), "ok": False}
    try:
        tq, tr = parse(q), parse(r)
        if tq is None or tr is None:
            return out
        edits, keep = edit_script(tq, tr, root_match)
        nodes_q, nodes_r = walk(tq), walk(tr)
        out.update(ok=True, edits=edits, keep=keep,
                   q_type=[type_label(n) for n in nodes_q], r_type=[type_label(n) for n in nodes_r],
                   q_full=[full_label(n) for n in nodes_q], r_full=[full_label(n) for n in nodes_r])
    except Exception:
        out["ok"] = False
    return out
