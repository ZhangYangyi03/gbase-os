"""L9 checks: two writers on the same row, and two writers on different rows.

The point of row locks is the asymmetry: the same row must serialise, different
rows must not. A lock manager that gets the first right and the second wrong is
worse than none, because it has taught the caller to serialise everything.

  W1 same row conflicts   the second writer is told who holds it -- it is not
                          silently newer
  W2 other rows parallel  two transactions write different keys and both commit
  W3 lock released        after commit the next transaction can take the lock
  W4 abort releases       an aborted transaction's locks do not leak
  W5 deadlock detected    two transactions each waiting on the other raises
                          DeadlockError instead of hanging
  W6 lost update gone     read-then-write in two transactions: one wins, the
                          other is refused, and the ledger adds up
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.mvcc import (DeadlockError, LockConflict, MVCCEngine,  # noqa: E402
                       SerializationError)

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def fresh():
    return os.path.join(tempfile.mkdtemp(prefix="gbos_lock_"), "t.db")


def w1_same_row():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "r", 1); e.commit(t)
    a = e.begin(); e.put(a, "r", 2)
    b = e.begin()
    kind = None
    try:
        e.put(b, "r", 3)
    except (LockConflict, DeadlockError, SerializationError) as exc:
        kind = type(exc).__name__
    e.abort(b)
    e.commit(a)
    t = e.begin(); v = e.get(t, "r"); e.commit(t)
    claim("W1 same row conflicts", kind in ("LockConflict", "SerializationError")
          and v == 2, "second writer got %s, final %r" % (kind, v))


def w2_other_rows():
    e = MVCCEngine(fresh())
    a = e.begin(); b = e.begin()
    e.put(a, "left", 1)
    e.put(b, "right", 2)          # different key, must be allowed
    e.commit(a); e.commit(b)
    t = e.begin()
    got = (e.get(t, "left"), e.get(t, "right")); e.commit(t)
    claim("W2 other rows parallel", got == (1, 2),
          "both committed, values %r" % (got,))


def w3_lock_released():
    e = MVCCEngine(fresh())
    a = e.begin(); e.put(a, "x", 1); e.commit(a)
    b = e.begin(); e.put(b, "x", 2)      # must not raise: a released on commit
    e.commit(b)
    t = e.begin(); v = e.get(t, "x"); e.commit(t)
    claim("W3 lock released", v == 2, "next txn wrote and read %r" % (v,))


def w4_abort_releases():
    e = MVCCEngine(fresh())
    a = e.begin(); e.put(a, "y", 1); e.abort(a)
    b = e.begin()
    ok = True
    try:
        e.put(b, "y", 2)
    except Exception:                                  # noqa: BLE001
        ok = False
    e.commit(b)
    t = e.begin(); v = e.get(t, "y"); e.commit(t)
    claim("W4 abort releases", ok and v == 2, "lock free after abort, value %r" % (v,))


def w5_deadlock():
    """Two writers, two rows, opposite order.

    one holds a, two holds b. two wants a: refused, and two is now WAITING on
    one. one then wants b: holder is two, and two waits on one -- a cycle. A
    manager that only refuses and forgets the wait edge cannot see it, and any
    caller that retries will retry forever.
    """
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "a", 0); e.put(t, "b", 0); e.commit(t)
    one = e.begin(); two = e.begin()
    e.put(one, "a", 1)
    e.put(two, "b", 1)
    first = None
    try:
        e.put(two, "a", 2)
    except LockConflict:
        first = "LockConflict"
    except DeadlockError:
        first = "DeadlockError"
    cyc = None
    try:
        e.put(one, "b", 2)
    except DeadlockError as exc:
        cyc = str(exc)
    except LockConflict:
        cyc = None
    claim("W5 deadlock detected", first == "LockConflict" and cyc is not None,
          "first refused as %s, cycle -> %s"
          % (first, (cyc or "NOT DETECTED")[:56]))


def w6_ledger():
    """The classic: both read 100, both subtract. Exactly one may win."""
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "acct", 100); e.commit(t)
    a = e.begin(); seen_a = e.get(a, "acct")
    b = e.begin(); seen_b = e.get(b, "acct")
    e.put(a, "acct", seen_a - 40)
    refused = False
    try:
        e.put(b, "acct", seen_b - 30)
    except (LockConflict, SerializationError, DeadlockError):
        refused = True
    e.abort(b); e.commit(a)
    t = e.begin(); final = e.get(t, "acct"); e.commit(t)
    claim("W6 lost update gone", refused and final == 60,
          "both saw 100, one refused=%s, final %r (60 correct, 30 lost update)"
          % (refused, final))


def main():
    print("L9 row locks")
    for fn in (w1_same_row, w2_other_rows, w3_lock_released, w4_abort_releases,
               w5_deadlock, w6_ledger):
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
