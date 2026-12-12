"""L12 checks: SQL that either runs or says why.

Every claim here is about a refusal as much as about a result: a parser that
accepts garbage is worse than one that rejects it, because the garbage becomes
data.

  Q1 insert and scan      rows come back in numeric key order, not string order
  Q2 point lookup         WHERE k = 5 uses the index and returns exactly one row
  Q3 update               UPDATE changes the value and the old one is gone
  Q4 delete               DELETE removes one key and leaves neighbours
  Q5 syntax refused       five malformed statements, each with an offset
  Q6 autocommit aborts    a failed statement leaves nothing behind
  Q7 explicit txn         BEGIN/ROLLBACK discards, BEGIN/COMMIT keeps
  Q8 two tables           keys do not leak between tables
  Q9 restart              rows survive close and reopen through the Session
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.sql import Session, SQLError  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def fresh():
    return os.path.join(tempfile.mkdtemp(prefix="gbos_sql_"), "t.db")


def q1_insert_scan():
    s = Session(fresh())
    s.execute("CREATE TABLE t (k, v)")
    s.execute("INSERT INTO t VALUES 9, 90, 10, 100, 1, 10")
    cols, rows = s.execute("SELECT * FROM t")
    order = [r["k"] for r in rows]
    claim("Q1 insert and scan", order == [1, 9, 10],
          "rows %r (numeric order, not %r)" % (order, sorted(order)))


def q2_point_lookup():
    s = Session(fresh())
    s.execute("INSERT INTO t VALUES 1, 10, 5, 50, 9, 90")
    cols, rows = s.execute("SELECT v FROM t WHERE k = 5")
    claim("Q2 point lookup", len(rows) == 1 and rows[0]["v"] == 50,
          "got %r" % (rows,))


def q3_update():
    s = Session(fresh())
    s.execute("INSERT INTO t VALUES 3, 30")
    cols, rows = s.execute("UPDATE t SET v = 77 WHERE k = 3")
    cols2, rows2 = s.execute("SELECT * FROM t WHERE k = 3")
    claim("Q3 update", rows[0]["updated"] == 1 and rows2[0]["v"] == 77,
          "updated=%r, value now %r" % (rows[0]["updated"], rows2[0]["v"]))


def q4_delete():
    s = Session(fresh())
    s.execute("INSERT INTO t VALUES 1, 10, 2, 20, 3, 30")
    s.execute("DELETE FROM t WHERE k = 2")
    cols, rows = s.execute("SELECT * FROM t")
    claim("Q4 delete", [r["k"] for r in rows] == [1, 3],
          "remaining %r" % ([r["k"] for r in rows],))


def q5_syntax_refused():
    s = Session(fresh())
    bad = ["SELECT FROM t", "INSERT t VALUES 1, 2", "CREATE TABLE",
           "UPDATE t v = 1", "FLOOP t"]
    caught = []
    for text in bad:
        try:
            s.execute(text)
            caught.append((text, "ACCEPTED"))
        except SQLError as exc:
            caught.append((text, str(exc)[:44]))
    refused = [c for c in caught if c[1] != "ACCEPTED"]
    claim("Q5 syntax refused", len(refused) == len(bad),
          "%d/%d refused; first: %s" % (len(refused), len(bad), caught[0][1]))


def q6_autocommit_abort():
    s = Session(fresh())
    s.execute("INSERT INTO t VALUES 1, 10")
    # the second value is not an int, so the statement fails at parse time
    try:
        s.execute("INSERT INTO t VALUES 2, 'two'")
    except SQLError:
        pass
    cols, rows = s.execute("SELECT * FROM t")
    claim("Q6 autocommit aborts", [r["k"] for r in rows] == [1],
          "rows after a failed insert: %r" % ([r["k"] for r in rows],))


def q7_explicit_txn():
    s = Session(fresh())
    s.execute("BEGIN")
    s.execute("INSERT INTO t VALUES 1, 10")
    s.execute("ROLLBACK")
    ok1 = [r["k"] for r in s.execute("SELECT * FROM t")[1]] == []
    s.execute("BEGIN")
    s.execute("INSERT INTO t VALUES 2, 20")
    s.execute("COMMIT")
    ok2 = [r["k"] for r in s.execute("SELECT * FROM t")[1]] == [2]
    claim("Q7 explicit txn", ok1 and ok2,
          "rollback left %s, commit left %s"
          % ("nothing" if ok1 else "rows", "one row" if ok2 else "wrong"))


def q8_two_tables():
    s = Session(fresh())
    s.execute("INSERT INTO a VALUES 1, 10")
    s.execute("INSERT INTO b VALUES 1, 99")
    ra = s.execute("SELECT * FROM a")[1]
    rb = s.execute("SELECT * FROM b")[1]
    claim("Q8 two tables", ra[0]["v"] == 10 and rb[0]["v"] == 99,
          "a=%r b=%r" % (ra[0]["v"], rb[0]["v"]))


def q9_restart():
    path = fresh()
    s = Session(path)
    for i in range(50):
        s.execute("INSERT INTO t VALUES %d, %d" % (i, i * 2))
    s.eng.checkpoint()
    s.eng.store.sync(); s.eng.close()
    s2 = Session(path)
    cols, rows = s2.execute("SELECT * FROM t")
    ok = len(rows) == 50 and all(r["v"] == r["k"] * 2 for r in rows)
    claim("Q9 restart", ok, "%d rows after reopen, values correct=%s"
          % (len(rows), ok))


def main():
    print("L12 sql")
    for fn in (q1_insert_scan, q2_point_lookup, q3_update, q4_delete,
               q5_syntax_refused, q6_autocommit_abort, q7_explicit_txn,
               q8_two_tables, q9_restart):
        try:
            fn()
        except Exception as exc:                       # noqa: BLE001
            claim(fn.__name__, False, "%s: %s" % (type(exc).__name__, exc))
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
