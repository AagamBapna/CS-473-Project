"""Edge cases, invariances and manipulation experiments for Approach 6 (uses the submitted artifacts)."""
import sys, time, math, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); warnings.filterwarnings("ignore")
from common import *
import approach6, sqlglot
m = approach6.load_model(WEIGHTS, {}, {})
df = load(); R = rows(df); base = np.array([d["score"] for d in m.predict(R, {})])

print("== edge cases (must return a finite float in [0, 100] for every row)")
big = "SELECT " + ", ".join(f"c{i}" for i in range(3000)) + " FROM t WHERE " + " AND ".join(f"c{i} = {i}" for i in range(1500))
cases = {"empty q": ("", "SELECT a FROM t"), "None q": (None, "SELECT a FROM t"), "both empty": ("", ""), "not SQL": ("i do not know", "SELECT a FROM t"),
         "nan q": (float("nan"), "SELECT a FROM t"), "identical": ("SELECT a FROM t WHERE b > 3", "SELECT a FROM t WHERE b > 3"),
         "syntax error": ("SELECT a FROM t WHERE (b > 3", "SELECT a FROM t WHERE (b > 3)"), "r unparsable": ("SELECT a FROM t", "SELEC a FRM t"),
         "unicode": ("SELECT naïve FROM t WHERE x = 'é—✓'", "SELECT naive FROM t WHERE x = 'e'"), "huge": (big, big.replace("c7 = 7", "c7 >= 7")),
         "multi statement": ("SELECT 1; DROP TABLE t;", "SELECT a FROM t"), "operator only": ("SELECT name FROM Students WHERE gpa > 3.0", "SELECT name FROM Students WHERE gpa >= 3.0")}
test = [{"id": k, "q": q, "r": r, "hw_num": "9", "question_number": "99", "question_prompt": "", "db_instance_path": "", "question": "9:99", "text": q} for k, (q, r) in cases.items()]
t = time.time(); out = m.predict(test, {}); dt = time.time() - t
for d in out:
    assert isinstance(d["score"], float) and math.isfinite(d["score"]) and 0 <= d["score"] <= 100 and set(d) == {"id", "score"}
    print(f"  {d['id']:16s} -> {d['score']:6.1f}")
print(f"  ({dt:.2f}s incl. the 9,000-token pair) diagnostics {m.diagnostics}")
assert m.predict([], {}) == []

print("== invariances: cosmetic rewrites of BOTH q and r must not change the grade")
def delta(fq, fr=None, keep=None):
    fr = fr or fq; T = []
    for r in R:
        try: T.append({**r, "q": fq(r["q"]), "r": fr(r["r"])})
        except Exception: T.append(None)
    idx = [i for i, t_ in enumerate(T) if t_ is not None]
    p = np.array([d["score"] for d in m.predict([T[i] for i in idx], {})]); d = p - base[idx]
    return len(idx), d.mean(), np.abs(d).max(), (d > 0.5).mean()
for name, f in [("extra whitespace / newlines (outside strings)", lambda s: s.replace(" ", "  \n ") if "'" not in s and '"' not in s and "`" not in s else s), ("trailing semicolon", lambda s: s.strip().rstrip(";") + " ;"),
                ("leading comment", lambda s: "-- my answer\n" + s), ("UPPER-CASED keywords+names (strings may change)", lambda s: s.upper() if "'" not in s else s)]:
    n, mean, mx, _ = delta(f); print(f"  {name:48s} n={n}  mean change {mean:+.2f}  max |change| {mx:.2f}")

print("== manipulation: can a student raise the grade without fixing the mistake?")
def pad_where(k):
    def f(s):
        t = sqlglot.parse_one(s.strip().rstrip(";"), read="sqlite")
        if not isinstance(t, sqlglot.exp.Select): raise ValueError
        for i in range(k): t = t.where(f"{i + 1} = {i + 1}", append=True)
        return t.sql(dialect="sqlite")
    return f
def pad_comment(k): return lambda s: s + " /* " + "select from where group by " * k + "*/"
def wrap(s): return "SELECT * FROM (" + s.strip().rstrip(";") + ") AS answer"
for name, fq, fr in [("comment stuffing (40 keywords in a comment, q and r)", pad_comment(10), pad_comment(10)),
                     ("1 tautology added to WHERE in q and r", pad_where(1), pad_where(1)), ("3 tautologies", pad_where(3), pad_where(3)),
                     ("10 tautologies", pad_where(10), pad_where(10)), ("30 tautologies", pad_where(30), pad_where(30)),
                     ("q and r wrapped in SELECT * FROM (...)", wrap, wrap),
                     ("r := q (student 'repairs' nothing; r would fail validation)", lambda s: s, None)]:
    if fr is None:
        T = [{**r, "r": r["q"]} for r in R]; p = np.array([d["score"] for d in m.predict(T, {})]); d = p - base
        print(f"  {name:62s} n={len(T)}  mean change {d.mean():+.2f}  mean score {p.mean():.1f}")
    else:
        n, mean, mx, frac = delta(fq, fr); print(f"  {name:62s} n={n}  mean change {mean:+.2f}  max {mx:.1f}  share raised >0.5: {frac:.0%}")

print("== cost"); t = time.time(); m2 = approach6.load_model(WEIGHTS, {}, {}); t1 = time.time() - t
t = time.time(); m2.predict(R, {}); t2 = time.time() - t
print(f"  load {t1*1000:.0f} ms; predict 174 pairs {t2:.2f} s ({t2/174*1000:.1f} ms/pair); artifacts {sum(f.stat().st_size for f in (WEIGHTS).glob('approach6*'))/1e3:.0f} kB")
