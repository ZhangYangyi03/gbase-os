"""A demo you can run: it is a database, so type at it or run a script.

    python tools/demo.py            interactive prompt
    python tools/demo.py script     the scripted walkthrough below
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.sql import Session, repl  # noqa: E402
from gbos.mvcc import LockConflict, SerializationError  # noqa: E402


SCRIPT = [
    ("CREATE TABLE users (k, v)", "declare the table (a no-op on disk: a table is a key prefix)"),
    ("INSERT INTO users VALUES 1, 100, 2, 200, 3, 300", "three rows, one statement"),
    ("SELECT * FROM users", "full scan, in numeric key order"),
    ("SELECT v FROM users WHERE k = 2", "point lookup through the index"),
    ("UPDATE users SET v = 250 WHERE k = 2", "an update appends a version"),
    ("SELECT * FROM users", "the new value"),
    ("DELETE FROM users WHERE k = 1", "a delete writes a tombstone version"),
    ("SELECT * FROM users", "one row gone"),
    ("BEGIN", "an explicit transaction"),
    ("INSERT INTO users VALUES 9, 900", "visible to this transaction only"),
    ("ROLLBACK", "and now it is not"),
    ("SELECT * FROM users", "unchanged"),
    ("INSERT INTO orders VALUES 1, 111, 2, 222", "a second table"),
    ("SELECT users.k, orders.v FROM users JOIN orders ON users.k = orders.k",
     "a join -- the L2 cost model picks the algorithm and prints it"),
    ("SELECT COUNT(*) FROM users", "row count"),
    ("SELECT * FROM users ORDER BY k DESC LIMIT 2", "the top two, newest first"),
    ("GC", "reclaim dead versions"),
    ("CHECKPOINT", "make the data file durable and cut the redo log"),
]


def run_script():
    d = tempfile.mkdtemp(prefix="gbos_demo_")
    path = os.path.join(d, "demo.db")
    s = Session(path)
    print("gbos demo -- %s\n" % path)
    for text, why in SCRIPT:
        print("gbos> %s" % text)
        print("       (%s)" % why)
        try:
            cols, rows = s.execute(text)
        except Exception as exc:                       # noqa: BLE001
            print("  error: %s" % exc)
            continue
        if cols is None:
            print("  ok")
        elif not rows:
            print("  (0 rows)")
        else:
            print("  " + " ".join("%8s" % c for c in cols))
            for r in rows:
                print("  " + " ".join("%8s" % r.get(c, "") for c in cols))
        plan = getattr(s, "last_plan", None)
        if plan is not None:
            print("  plan: %s at %.0f (candidates %s)"
                  % (plan["algo"], plan["cost"], plan["candidates"]))
        print()
    # a second writer, in the same process, against a live transaction
    print("gbos> -- two writers on one row")
    a = s.eng.begin(); s.eng.put(a, "users\x000000000004", 4)
    b = s.eng.begin()
    try:
        s.eng.put(b, "users\x000000000004", 5)
        print("  second writer won (wrong)")
    except (LockConflict, SerializationError) as exc:
        print("  second writer refused: %s" % type(exc).__name__)
    s.forget_tx = None
    s.eng.abort(b); s.eng.commit(a)
    print()
    print("  gc ->  %r" % (s.eng.gc(),))
    print("  checkpoint -> offset %d, truncated %d"
          % s.eng.checkpoint())
    s.eng.close()
    print("\nreopening %s ..." % path)
    s2 = Session(path)
    cols, rows = s2.execute("SELECT * FROM users")
    print("  %d rows survive the reopen: %r" % (len(rows), [r["k"] for r in rows]))
    s2.eng.close()
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "script":
        return run_script()
    d = tempfile.mkdtemp(prefix="gbos_demo_")
    return repl(os.path.join(d, "demo.db"))


if __name__ == "__main__":
    sys.exit(main())
