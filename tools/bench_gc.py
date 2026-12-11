"""The cost of L7 and L8, measured rather than assumed.

A garbage collector and a checkpoint are both "should be cheap" features. The
numbers that matter are:

  gc after N updates of one row     how long a chain walk costs to reclaim
  gc with M live keys                the full-table scan inside gc (there is no
                                    version GC without scanning: the heap has no
                                    per-key dirty list)
  checkpoint                        page-file fsync plus a log rewrite
  log growth per committed txn       what has to be checkpointed, and how often

Printed as a table so the README can quote it and a reader can re-run it.
"""
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.mvcc import MVCCEngine  # noqa: E402


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def hot_row(updates):
    d = tempfile.mkdtemp(prefix="gbos_b1_")
    e = MVCCEngine(os.path.join(d, "t.db"))
    for i in range(updates):
        t = e.begin(); e.put(t, "hot", i); e.commit(t)
    dt, st = timed(e.gc)
    return dt, st, e


def many_keys(keys, per_key):
    d = tempfile.mkdtemp(prefix="gbos_b2_")
    e = MVCCEngine(os.path.join(d, "t.db"))
    for k in range(keys):
        for v in range(per_key):
            t = e.begin(); e.put(t, "k%05d" % k, v); e.commit(t)
    size = os.path.getsize(os.path.join(d, "t.db.redo"))
    dt, st = timed(e.gc)
    return dt, st, size, e


def cp():
    d = tempfile.mkdtemp(prefix="gbos_b3_")
    path = os.path.join(d, "t.db")
    e = MVCCEngine(path)
    for i in range(500):
        t = e.begin(); e.put(t, "c%03d" % (i % 50), i); e.commit(t)
    lg = path + ".redo"
    before = os.path.getsize(lg)
    samples = []
    for _ in range(5):
        dt, _r = timed(e.checkpoint)
        samples.append(dt)
    after = os.path.getsize(lg)
    return statistics.median(samples), before, after, e


def main():
    print("L7/L8 cost")
    print()
    print("  %-34s %10s %10s" % ("case", "seconds", "detail"))
    dt, st, _e = hot_row(2000)
    print("  %-34s %10.4f %10s" % ("gc: 2000 versions of one row", dt,
                                   "reclaimed %d" % st["reclaimed"]))
    dt, st, size, _e = many_keys(300, 4)     # 1200 versions over 300 keys
    print("  %-34s %10.4f %10s" % ("gc: 300 keys x 4 versions", dt,
                                   "reclaimed %d" % st["reclaimed"]))
    dt, st, size, _e = many_keys(300, 12)
    print("  %-34s %10.4f %10s" % ("gc: 300 keys x 12 versions", dt,
                                   "reclaimed %d" % st["reclaimed"]))
    med, before, after, _e = cp()
    print("  %-34s %10.4f %10s" % ("checkpoint (median of 5)", med,
                                   "log %d -> %d" % (before, after)))
    print()
    print("  log bytes per committed single-row txn: %d"
          % (size // (300 * 12)))
    print("  (a page image per touched page -- 4 KiB each, so the log grows by")
    print("   page writes, not by rows. Checkpointing often is what keeps it")
    print("   bounded, and that is why checkpoint has to be cheap.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
