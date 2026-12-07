"""Execution features for Approach 6: q and r are run on the course SQLite database shipped with the
submission (read-only, in process) and their result sets are compared.

The limit per query is a number of SQLite virtual-machine steps, not seconds, so the features do not depend on
the speed of the machine. A wall-clock budget is only a safety net. If the database is missing, r does not run,
or the budget is used up, the features are NaN and Approach 6 falls back to its model without execution features.
Supplementary signal: result sets alone are a weak basis for partial credit (see the handout), and in
cross-validation they score 18.4 RMSE on their own.
"""
import math
import sqlite3
import time
from collections import Counter
from pathlib import Path

NAN = float("nan")
STEP = 20000                 # VM instructions between progress callbacks
_CACHE = {}


_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def _read_only(action, *_args):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


class Runner:
    def __init__(self, path, max_calls=6000, hard_seconds=8.0, budget=200.0, max_rows=20000, clean=None, clock=None):
        self.con = None
        try:
            uri = Path(path).resolve().as_uri() + "?mode=ro&immutable=1"      # as_uri() quotes spaces, '?', '#'
            self.con = sqlite3.connect(uri, uri=True, check_same_thread=False)
            for pragma in ("temp_store=MEMORY", "hard_heap_limit=1500000000", "query_only=ON"):
                try:
                    self.con.execute("PRAGMA " + pragma).fetchall()
                except Exception:
                    pass
            self.con.execute("select 1").fetchall()
            self.con.set_authorizer(_read_only)      # student SQL may only read: no ATTACH, PRAGMA, writes
        except Exception:
            self.con = None
        self.max_calls, self.hard, self.budget, self.max_rows = max_calls, hard_seconds, budget, max_rows
        self.clock = clock if clock is not None else {"spent": 0.0}      # wall-clock budget shared by all runners
        # results are cached per database file, so a query that appears twice is run once
        self.cache = _CACHE.setdefault(str(getattr(path, "name", path)), {})
        self.clean = clean or (lambda s: str(s or "").strip().rstrip(";"))

    def run(self, sql):
        """(status, ncol, rows, detail); status in ok / error / timeout / skipped."""
        key = self.clean(sql)
        if key in self.cache:
            return self.cache[key]
        if self.con is None or self.clock["spent"] > self.budget or not key:
            return ("skipped", None, None, "")
        t0 = time.time()
        state = {"n": 0, "wall": False}

        def tick():
            state["n"] += 1
            if state["n"] > self.max_calls:
                return 1
            if state["n"] % 50 == 0 and time.time() - t0 > self.hard:
                state["wall"] = True
                return 1
            return 0
        self.con.set_progress_handler(tick, STEP)
        try:
            cur = self.con.execute(key)
            rows = cur.fetchmany(self.max_rows)
            ncol = len(cur.description) if cur.description else 0
            res = ("ok", ncol, rows, "")
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            res = ("timeout", None, None, "wall" if state["wall"] else "steps") if "interrupt" in msg else ("error", None, None, msg)
        except Exception as e:
            res = ("error", None, None, str(e).lower())
        finally:
            try:
                self.con.set_progress_handler(None, 0)
            except Exception:
                pass
        self.clock["spent"] += time.time() - t0
        self.cache[key] = res
        return res


def _norm(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, str):
        return v.strip().lower()
    return v


def _table(rows):
    return [tuple(_norm(v) for v in row) for row in rows]


def _jacc_c(a, b):
    u = sum((a | b).values())
    return sum((a & b).values()) / u if u else 1.0


def _jacc_s(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0


NAMES = ["e_ok", "e_err_syntax", "e_err_name", "e_timeout", "e_rows_ratio", "e_rows_abs", "e_rows_equal",
         "e_ncol_diff", "e_ncol_extra", "e_ncol_missing", "e_same", "e_same_order", "e_same_unordered",
         "e_row_jacc", "e_set_jacc", "e_row_recall", "e_row_prec", "e_col_recall", "e_col_prec",
         "e_col_recall_set", "e_col_prec_set", "e_col_soft_recall", "e_col_soft_prec", "e_proj_recall",
         "e_proj_prec", "e_empty_q", "e_rows_r"]


def compare(x, y):
    """Features comparing the student's result x with the repaired query's result y."""
    f = {}
    if y[0] != "ok":
        return f
    f["e_ok"] = 1.0 if x[0] == "ok" else 0.0
    f["e_timeout"] = 1.0 if x[0] == "timeout" else 0.0
    f["e_err_syntax"] = 1.0 if x[0] == "error" and "syntax" in x[3] else 0.0
    f["e_err_name"] = 1.0 if x[0] == "error" and ("no such" in x[3] or "ambiguous" in x[3]) else 0.0
    f["e_rows_r"] = math.log1p(len(y[2]))
    if x[0] != "ok":
        return f
    nx, ny = x[1], y[1]
    tx, ty = _table(x[2]), _table(y[2])
    f["e_rows_ratio"] = math.log((len(tx) + 1) / (len(ty) + 1))
    f["e_rows_abs"] = abs(f["e_rows_ratio"])
    f["e_rows_equal"] = float(len(tx) == len(ty))
    f["e_empty_q"] = float(len(tx) == 0)
    f["e_ncol_diff"] = float(nx - ny)
    f["e_ncol_extra"] = float(max(0, nx - ny))
    f["e_ncol_missing"] = float(max(0, ny - nx))
    cx, cy = Counter(tx), Counter(ty)
    same_n = nx == ny
    f["e_same"] = float(same_n and cx == cy)
    f["e_same_order"] = float(same_n and tx == ty)
    f["e_same_unordered"] = float(same_n and Counter(tuple(sorted(map(str, r))) for r in tx) ==
                                  Counter(tuple(sorted(map(str, r))) for r in ty))
    f["e_row_jacc"] = _jacc_c(cx, cy) if same_n else 0.0
    f["e_set_jacc"] = _jacc_s(set(cx), set(cy)) if same_n else 0.0
    inter = sum((cx & cy).values()) if same_n else 0
    f["e_row_recall"] = inter / len(ty) if ty else float(not tx)
    f["e_row_prec"] = inter / len(tx) if tx else float(not ty)
    # columns as multisets of values (exact) and as sets of values (ignores duplicates / row multiplicity)
    colx = [[r[j] for r in tx] for j in range(nx)]
    coly = [[r[j] for r in ty] for j in range(ny)]
    hx = Counter(hash(tuple(sorted(map(str, c)))) for c in colx)
    hy = Counter(hash(tuple(sorted(map(str, c)))) for c in coly)
    common = sum((hx & hy).values())
    f["e_col_recall"] = common / ny if ny else 1.0
    f["e_col_prec"] = common / nx if nx else 1.0
    sx, sy = [frozenset(c) for c in colx], [frozenset(c) for c in coly]
    f["e_col_recall_set"] = sum(1 for c in sy if c in sx) / ny if ny else 1.0
    f["e_col_prec_set"] = sum(1 for c in sx if c in sy) / nx if nx else 1.0
    best_y = [max((_jacc_s(c, d) for d in sx), default=0.0) for c in sy]
    best_x = [max((_jacc_s(c, d) for c in sy), default=0.0) for d in sx]
    f["e_col_soft_recall"] = sum(best_y) / ny if ny else 1.0
    f["e_col_soft_prec"] = sum(best_x) / nx if nx else 1.0
    # rows projected on greedily matched columns (handles extra / missing / reordered columns)
    pairs, used = [], set()
    for j, c in enumerate(sy):
        cand = [(_jacc_s(c, d), i) for i, d in enumerate(sx) if i not in used]
        if cand:
            s, i = max(cand)
            if s >= 0.5:
                pairs.append((i, j))
                used.add(i)
    if pairs:
        px = Counter(tuple(r[i] for i, _ in pairs) for r in tx)
        py = Counter(tuple(r[j] for _, j in pairs) for r in ty)
        it = sum((px & py).values())
        f["e_proj_recall"] = it / len(ty) if ty else float(not tx)
        f["e_proj_prec"] = it / len(tx) if tx else float(not ty)
    else:
        f["e_proj_recall"] = f["e_proj_prec"] = 0.0
    return f


def exec_features(runner, q, r):
    if runner is None or runner.con is None:
        return {}
    rr = runner.run(r)
    if rr[0] != "ok":
        return {}
    return compare(runner.run(q), rr)
