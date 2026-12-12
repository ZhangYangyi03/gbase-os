"""L6 checks: the assembled engine -- MVCC over pages, with a redo log.

The claim is the whole point of L5:

    a transaction whose commit() returned survives a process kill, even when
    none of its data pages reached the file.

L3 could not make that claim (undo only => back to the last commit point, and
the commit point was an fsync of the data file). L5 proved the log works in
isolation. This proves the two are wired together -- which is a different claim,
because the wiring is where ordering bugs live.

  E1 durability     kill after commit, replay, row is there with the right value
  E2 rollout        kill inside a txn, the txn is gone, earlier commits survive
  E3 snapshot       a read view taken before a commit does not see it, after reopen
  E4 chain on disk  versions survive a reopen and visibility still resolves
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.mvcc import MVCCEngine, check_consistency  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-20s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


CHILD = r"""
import os, sys
sys.path.insert(0, %r)
from gbos.mvcc import MVCCEngine
path = sys.argv[1]
mode = sys.argv[2]
e = MVCCEngine(path)
for i in range(5):
    t = e.begin(); e.put(t, "k%%d" %% i, i * 10); e.commit(t)
if mode == "commit-then-die":
    # rows are committed; the data pages were written through the pool but the
    # data file was never fsynced. Only the log is durable.
    os._exit(9)
if mode == "mid-txn":
    t = e.begin()
    e.put(t, "k2", 999)          # uncommitted
    e.put(t, "brand-new", 1)
    os._exit(9)
os._exit(0)
"""


def run_child(path, mode):
    return subprocess.run([sys.executable, "-c", CHILD % HERE, path, mode],
                          capture_output=True, text=True)


def e1_durability():
    d = tempfile.mkdtemp(prefix="gbos_l6_")
    path = os.path.join(d, "t.db")
    r = run_child(path, "commit-then-die")
    e = MVCCEngine(path)
    t = e.begin()
    vals = {k: e.get(t, k) for k in ("k0", "k1", "k2", "k3", "k4")}
    e.commit(t)
    ok = vals == {"k%d" % i: i * 10 for i in range(5)}
    claim("E1 durability", ok,
          "child %d, replayed %d pages from xids %s, rows %r"
          % (r.returncode, e.replayed[0], e.replayed[1], vals))


def e2_rollout():
    d = tempfile.mkdtemp(prefix="gbos_l6b_")
    path = os.path.join(d, "t.db")
    r = run_child(path, "mid-txn")
    e = MVCCEngine(path)
    t = e.begin()
    rows = dict(e.scan(t))
    e.commit(t)
    ok = (rows.get("k0") == 0 and "brand-new" not in rows)
    claim("E2 rollout", ok,
          "child %d, %d rows, brand-new present=%s"
          % (r.returncode, len(rows), "brand-new" in rows))


def e3_snapshot_across_restart():
    d = tempfile.mkdtemp(prefix="gbos_l6c_")
    path = os.path.join(d, "t.db")
    e = MVCCEngine(path)
    t = e.begin(); e.put(t, "s", 1); e.commit(t)
    old = e.begin()
    assert e.get(old, "s") == 1
    t2 = e.begin(); e.put(t2, "s", 2); e.commit(t2)
    # the old view must still say 1 while this process lives
    still = e.get(old, "s")
    e.commit(old)
    e.store.sync()
    e.close()
    e2 = MVCCEngine(path)
    t3 = e2.begin(); now = e2.get(t3, "s"); e2.commit(t3)
    claim("E3 snapshot", still == 1 and now == 2,
          "old view %r, after reopen %r" % (still, now))


def e4_chain_on_disk():
    d = tempfile.mkdtemp(prefix="gbos_l6d_")
    path = os.path.join(d, "t.db")
    e = MVCCEngine(path)
    for i in range(1, 7):
        t = e.begin(); e.put(t, "c", i); e.commit(t)
    bad1 = check_consistency(e)
    e.store.sync(); e.close()
    e2 = MVCCEngine(path)
    t = e2.begin(); v = e2.get(t, "c"); e2.commit(t)
    bad2 = check_consistency(e2)
    claim("E4 chain on disk", v == 6 and not bad1 and not bad2,
          "value %r, chain %d, consistency %s"
          % (v, e2.chain_len("c"), bad2 or "clean"))


def main():
    print("L6 assembled engine")
    e1_durability(); e2_rollout(); e3_snapshot_across_restart(); e4_chain_on_disk()
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
