"""L4 checks: snapshot isolation, and the anomalies it is supposed to stop.

Each claim is written as an anomaly with a name, because "MVCC works" is not
testable and "a reader does not see a commit that happened after its snapshot"
is.

  C1 version chain grows   an update appends; the old version keeps its bytes
  C2 repeatable read       two reads in one txn agree even if another commits
                           between them (read skew is what this kills)
  C3 no lost update        two txns writing the same key: the second raises
                           SerializationError instead of silently winning
  C4 delete visibility     a deleted row stays visible to an older snapshot
  C5 abort                 an aborted txn leaves nothing behind, including no
                           half-appended chain
  C6 restart               committed versions survive; chains still decode
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.mvcc import (LockConflict, MVCCEngine, SerializationError,  # noqa: E402
                       check_consistency)

results = []


def claim(name, ok, detail=""):
    results.append((name, ok, detail))
    print("  %-24s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def fresh(name="m.db"):
    d = tempfile.mkdtemp(prefix="gbos_mvcc_")
    return os.path.join(d, name)


def c1_chain():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "k", 1); e.commit(t)
    n1 = e.chain_len("k")
    for i in range(2, 6):
        t = e.begin(); e.put(t, "k", i); e.commit(t)
    n5 = e.chain_len("k")
    t = e.begin(); got = e.get(t, "k"); e.commit(t)
    claim("C1 chain grows", n1 == 1 and n5 == 5 and got == 5,
          "chain %d -> %d, value %r" % (n1, n5, got))


def c2_repeatable_read():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "x", 100); e.commit(t)
    reader = e.begin()
    first = e.get(reader, "x")            # 100
    writer = e.begin(); e.put(writer, "x", 999); e.commit(writer)
    second = e.get(reader, "x")           # must still be 100
    e.commit(reader)
    fresh_tx = e.begin(); third = e.get(fresh_tx, "x"); e.commit(fresh_tx)
    claim("C2 repeatable read",
          first == 100 and second == 100 and third == 999,
          "reader saw %r then %r; a new txn sees %r" % (first, second, third))


def c3_lost_update():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "acct", 100); e.commit(t)
    a = e.begin(); e.put(a, "acct", 60)     # a withdraws 40, uncommitted
    b = e.begin()
    # Which layer refuses depends on what is checked first, and the order is
    # deliberate: the row lock fires before the version check, so a caller that
    # retried would be retrying against a live writer rather than against data
    # it can never reconcile. Either refusal is correct; a silent overwrite is
    # the failure. L9 tests the lock in isolation.
    caught = None
    try:
        e.put(b, "acct", 10)                # b would clobber a's write
    except (SerializationError, LockConflict) as exc:
        caught = type(exc).__name__
    # b is rolled back by closing it without commit. Note the honest limit:
    # the undo image is process-wide, so an abort takes back the last
    # uncommitted span of the whole process, not just b's writes. Here b wrote
    # nothing (it raised), so the span is a's and the abort is a no-op.
    e.abort(b)
    e.commit(a)
    t = e.begin(); final = e.get(t, "acct"); e.commit(t)
    claim("C3 no lost update", caught is not None and final == 60,
          "second writer refused by %s, final value %r" % (caught, final))


def c4_delete_visibility():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "gone", 7); e.commit(t)
    old = e.begin()
    assert e.get(old, "gone") == 7
    d = e.begin(); okdel = e.delete(d, "gone"); e.commit(d)
    still = e.get(old, "gone")            # older snapshot: still there
    e.commit(old)
    t2 = e.begin(); after = e.get(t2, "gone"); e.commit(t2)
    claim("C4 delete visibility",
          okdel and still == 7 and after is None,
          "delete=%s old snapshot %r, new snapshot %r" % (okdel, still, after))


def c5_abort():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "keep", 1); e.commit(t)
    t = e.begin(); e.put(t, "keep", 2); e.put(t, "new", 3)
    e.abort(t)
    t = e.begin()
    rows = dict(e.scan(t)); e.commit(t)
    claim("C5 abort leaves nothing", rows == {"keep": 1}, "table=%r" % (rows,))


def c6_restart():
    path = fresh()
    e = MVCCEngine(path)
    t = e.begin(); e.put(t, "a", 1); e.commit(t)
    for i in range(2, 5):
        t = e.begin(); e.put(t, "a", i); e.commit(t)
    bad = check_consistency(e)
    e.store.sync()
    e.close()
    e2 = MVCCEngine(path)
    t = e2.begin(); got = e2.get(t, "a"); e2.commit(t)
    bad2 = check_consistency(e2)
    claim("C6 restart", got == 4 and not bad and not bad2,
          "value %r, consistency %s, chain %d" % (got, bad2 or "clean",
                                                  e2.chain_len("a")))


def main():
    print("L4 MVCC")
    c1_chain(); c2_repeatable_read(); c3_lost_update()
    c4_delete_visibility(); c5_abort(); c6_restart()
    ok = sum(1 for _n, o, _d in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
