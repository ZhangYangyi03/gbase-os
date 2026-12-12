"""L10 checks: does freed space actually get handed out again?

The claim is narrow and it is the one thing L8 did not do: gc reclaimed versions
and the bytes stayed where they were, so a table that delete-and-inserts forever
grew forever. This measures the file, not the intention.

  S1 file stops growing   delete/insert the same key 300 times: after gc the
                          page count must plateau instead of rising
  S2 no dangling read     a new record landing in a freed region must not be
                          readable through any old slot id
  S3 splice before free   gc must not release bytes a surviving chain walks
                          through -- checked by reading every key afterwards
  S4 reuse is real        free_space() drops after an insert consumes it
  S5 across restart       a reopened file still resolves every key after
                          regions have been reused
  S6 fragment reuse       the tail of a partially used region is registered as
                          its own freed slot, so a big row followed by small
                          ones does not orphan the difference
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
    return os.path.join(tempfile.mkdtemp(prefix="gbos_space_"), "t.db")


def s1_file_plateaus():
    path = fresh()
    e = MVCCEngine(path)
    pages = []
    for i in range(300):
        t = e.begin(); e.put(t, "cycle", i); e.commit(t)
        if i % 50 == 49:
            e.gc()
            pages.append(e.store.npages())
    claim("S1 file plateaus", pages[-1] <= pages[0] + 4,
          "page count at each gc: %s (300 update cycles)"
          % (pages,))


def s2_no_dangling_read():
    e = MVCCEngine(fresh())
    t = e.begin(); e.put(t, "keep", 1); e.commit(t)
    for i in range(2, 6):
        t = e.begin(); e.put(t, "keep", i); e.commit(t)
    # The newest version is NOT stale: gc keeps it deliberately (it is the value
    # every reader resolves to). The stale set is the reclaimed prefix.
    chain = [rid for rid, _v in e._versions(e.index.search(e._key_id("keep")))]
    stale = chain[:-1]
    e.gc()
    # write a pile of new rows; some of them may land in the freed regions
    for i in range(200):
        t = e.begin(); e.put(t, "fill%03d" % i, i); e.commit(t)
    leaked = []
    for rid in stale:
        rec = e.heap.read(rid)
        if rec is not None:
            leaked.append(rid)
    t = e.begin(); v = e.get(t, "keep"); e.commit(t)
    claim("S2 no dangling read", not leaked and v == 5,
          "%d reclaimed slot ids, %d still readable, keep=%r"
          % (len(stale), len(leaked), v))


def s3_splice_before_free():
    e = MVCCEngine(fresh())
    keys = ["k%02d" % i for i in range(40)]
    for rnd in range(6):
        for k in keys:
            t = e.begin(); e.put(t, k, rnd); e.commit(t)
        e.gc()
    t = e.begin()
    got = {k: e.get(t, k) for k in keys}
    e.commit(t)
    bad = [k for k in keys if got[k] != 5]
    claim("S3 splice before free", not bad,
          "%d keys, %d wrong after 6 gc rounds" % (len(keys), len(bad)))


def s4_reuse_is_real():
    e = MVCCEngine(fresh())
    for i in range(40):
        t = e.begin(); e.put(t, "hot", i); e.commit(t)
    e.gc()
    before = e.free_space()
    for i in range(30):
        t = e.begin(); e.put(t, "new%02d" % i, i); e.commit(t)
    after = e.free_space()
    claim("S4 reuse is real", after < before,
          "reusable bytes %d -> %d after 30 inserts" % (before, after))


def s5_across_restart():
    path = fresh()
    e = MVCCEngine(path)
    for rnd in range(5):
        for i in range(50):
            t = e.begin(); e.put(t, "k%03d" % i, rnd); e.commit(t)
        e.gc()
    expect = {"k%03d" % i: 4 for i in range(50)}
    bad_before = check_consistency(e)
    e.checkpoint()
    e.store.sync(); e.close()
    e2 = MVCCEngine(path)
    t = e2.begin()
    got = {k: e2.get(t, k) for k in expect}
    e2.commit(t)
    bad = check_consistency(e2)
    wrong = sum(1 for k in expect if got[k] != expect[k])
    claim("S5 across restart", wrong == 0 and not bad and not bad_before,
          "50 keys, %d wrong, consistency %s" % (wrong, bad or "clean"))


def s6_fragment_reuse():
    """A 300-byte row is reclaimed, then 40-byte rows are written into it. The
    first 40 bytes are the new row; the remaining 260 must be a freed slot, not
    dust. Measured by the number of distinct reusable regions on the page and by
    the fact that 7 more 40-byte rows land without the file growing."""
    e = MVCCEngine(fresh())
    big = "x" * 300
    t = e.begin(); e.put(t, "big", 1); e.commit(t)
    t = e.begin(); e.put(t, "big", 2); e.commit(t)
    e.gc()
    pid = e.index.search(e._key_id("big"))[0]
    before = len(e.heap._page(pid).reusable())
    pages_before = e.store.npages()
    for i in range(8):
        t = e.begin(); e.put(t, "small%02d" % i, i); e.commit(t)
    pages_after = e.store.npages()
    t = e.begin()
    vals = [e.get(t, "small%02d" % i) for i in range(8)]
    e.commit(t)
    claim("S6 fragment reuse", pages_after == pages_before
          and vals == list(range(8)) and before >= 1,
          "reusable regions before=%d, pages %d -> %d, small rows %r"
          % (before, pages_before, pages_after, vals))


def main():
    print("L10 free space reuse")
    for fn in (s1_file_plateaus, s2_no_dangling_read, s3_splice_before_free,
               s4_reuse_is_real, s5_across_restart, s6_fragment_reuse):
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
