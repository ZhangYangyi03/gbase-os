"""L8 checks: reclaiming dead versions without losing a row anybody can see.

Garbage collection is the one layer where being wrong is silent. A wrong
answer here does not raise: the row reads as missing, or reads as an OLD value,
and both look like ordinary data.

  G1 chain shrinks      100 updates leave 100 versions; after gc, one
  G2 newest stays       the tombstone of a deleted key is never reclaimed, or
                        the key would come back to life after gc
  G3 old snapshot wins  a view taken before the deletes keeps seeing its rows,
                        and gc REFUSES to touch the versions it needs
  G4 index repointed    when the reclaimed version is the chain head, the index
                        must follow -- otherwise the key reads as missing
  G5 across restart     after gc, a reopen still resolves every visible row
  G6 space returned     the heap reports fewer live records, not just a shorter
                        chain (the versions really left the page)
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.mvcc import MVCCEngine, check_consistency  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def fresh():
    return os.path.join(tempfile.mkdtemp(prefix="gbos_gc_"), "t.db")


def g1_chain_shrinks():
    e = MVCCEngine(fresh())
    for i in range(100):
        t = e.begin(); e.put(t, "hot", i); e.commit(t)
    before = e.chain_len("hot")
    st = e.gc()
    after = e.chain_len("hot")
    t = e.begin(); v = e.get(t, "hot"); e.commit(t)
    claim("G1 chain shrinks", before == 100 and after == 1 and v == 99,
          "chain %d -> %d, value %r, reclaimed %d" % (before, after, v, st["reclaimed"]))


def g2_newest_stays():
    e = MVCCEngine(fresh())
    for i in range(5):
        t = e.begin(); e.put(t, "k", i); e.commit(t)
    t = e.begin(); e.delete(t, "k"); e.commit(t)
    st = e.gc()
    t = e.begin(); gone = e.get(t, "k"); e.commit(t)
    # the tombstone is the newest version and must survive: one version left
    after = e.chain_len("k")
    claim("G2 newest stays", gone is None and after == 1,
          "value after gc %r, chain %d, reclaimed %d"
          % (gone, after, st["reclaimed"]))


def g3_old_snapshot():
    e = MVCCEngine(fresh())
    for i in range(4):
        t = e.begin(); e.put(t, "s", i); e.commit(t)
    old = e.begin()                     # snapshot at xid 5
    assert e.get(old, "s") == 3
    for i in range(10, 14):
        t = e.begin(); e.put(t, "s", i); e.commit(t)
    st = e.gc()                         # old view still open: must be refused
    still = e.get(old, "s")
    e.commit(old)
    t = e.begin(); now = e.get(t, "s"); e.commit(t)
    claim("G3 old snapshot wins", still == 3 and now == 13,
          "open view saw %r (expected 3), new view %r, gc reclaimed %d, "
          "horizon %s" % (still, now, st["reclaimed"], st["horizon"]))


def g4_head_repointed():
    """The reclaimed version is the FIRST in the chain, which is the one the
    index points at. If the index is not repointed, the key is gone."""
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "h", 0); e.commit(t)
    for i in range(1, 6):
        t = e.begin(); e.put(t, "h", i); e.commit(t)
    before = e.chain_len("h")
    e.gc()
    t = e.begin(); v = e.get(t, "h"); e.commit(t)
    bad = check_consistency(e)
    claim("G4 index repointed", v == 5 and not bad and e.chain_len("h") == 1,
          "chain %d -> %d, value %r, consistency %s"
          % (before, e.chain_len("h"), v, bad or "clean"))


def g5_across_restart():
    path = fresh()
    e = MVCCEngine(path)
    keys = ["k%02d" % i for i in range(30)]
    for k in keys:
        for v in range(4):
            t = e.begin(); e.put(t, k, v); e.commit(t)
    e.gc()
    expect = {k: 3 for k in keys}
    e.checkpoint()
    e.store.sync(); e.log.close()
    e2 = MVCCEngine(path)
    t = e2.begin(); got = {k: e2.get(t, k) for k in keys}; e2.commit(t)
    bad = check_consistency(e2)
    claim("G5 across restart", got == expect and not bad,
          "30 keys after reopen, mismatches %d, consistency %s"
          % (sum(1 for k in keys if got[k] != expect[k]), bad or "clean"))


def g6_space_returned():
    e = MVCCEngine(fresh())
    for i in range(60):
        t = e.begin(); e.put(t, "one", i); e.commit(t)
    t = e.begin(); live_before = e.heap.live_records(); e.commit(t)
    e.gc()
    t = e.begin(); live_after = e.heap.live_records(); e.commit(t)
    claim("G6 space returned", live_after < live_before,
          "live record slots %d -> %d" % (live_before, live_after))


def main():
    print("L8 dead-version gc")
    for fn in (g1_chain_shrinks, g2_newest_stays, g3_old_snapshot,
               g4_head_repointed, g5_across_restart, g6_space_returned):
        try:
            fn()
        except Exception as exc:                     # noqa: BLE001
            claim(fn.__name__, False, "%s: %s" % (type(exc).__name__, exc))
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
