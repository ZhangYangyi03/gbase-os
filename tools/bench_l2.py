"""L2 bench: three claims, each allowed to fail on the number.

  1 buffer pool   LRU-K(k=2) beats LRU on a skewed, scan-polluted trace
  2 eviction      the pool never serves a page it did not read, and a torn
                  page is refused rather than silently zeroed
  3 cost model    `choose()` picks the plan that actually wins, and where it
                  does not, that row is printed rather than smoothed over

Run: python tools/bench_l2.py
"""
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.executor import choose, estimate, run  # noqa: E402
from gbos.pager import BODY, PAGE_SIZE, LRUKPool, LRUPool, PageStore  # noqa: E402


# ------------------------------------------------------------------ claim 1
def trace_skew_scan(n=4000, npages=64, seed=3):
    """Zipf-ish hot set, with periodic one-shot scans in between.

    This is the shape LRU fails on: a scan touches every page exactly once and
    evicts the hot set on its way through. LRU-K should keep the hot pages
    because their 2nd-most-recent access is recent, while scan pages have only
    one access.
    """
    rng = random.Random(seed)
    hot = list(range(0, max(2, npages // 8)))
    tr = []
    for i in range(n):
        if i % 500 == 499:
            tr.extend(range(npages))                  # one-shot scan
        else:
            tr.append(rng.choice(hot) if rng.random() < 0.9
                      else rng.randrange(npages))
    return tr


def claim1():
    d = tempfile.mkdtemp(prefix="gbos_b1_")
    path = os.path.join(d, "pages.db")
    st = PageStore(path)
    for pid in range(64):
        st.write(pid, bytes([pid]) * BODY)
    st.sync()
    tr = trace_skew_scan()
    rows = []
    for name, pool in (("LRU (k=1)", LRUPool(st, capacity=16)),
                       ("LRU-K (k=2)", LRUKPool(st, capacity=16))):
        for pid in tr:
            pool.get(pid)
        rows.append((name, pool.hit_rate(), pool.evictions))
    st.close()
    print("claim 1  buffer pool, %d accesses, 64 pages, capacity 16" % len(tr))
    for name, hr, ev in rows:
        print("   %-12s hit rate %6.1f%%   evictions %d" % (name, hr * 100, ev))
    lru, lruk = rows[0][1], rows[1][1]
    win = lruk > lru
    print("   -> %s (%+.1f points)" % ("LRU-K wins" if win else
                                       "LRU-K LOSES -- the claim is wrong",
                                       (lruk - lru) * 100))
    return win, (lru, lruk)


# ------------------------------------------------------------------ claim 2
def claim2():
    d = tempfile.mkdtemp(prefix="gbos_b2_")
    path = os.path.join(d, "pages.db")
    st = PageStore(path)
    st.write(0, b"a" * BODY)
    st.write(1, b"b" * BODY)
    st.sync()
    pool = LRUKPool(st, capacity=2)
    ok = True
    # a hit must never have gone to disk: reads counter is the proof
    pool.get(0)
    r0 = st.reads
    pool.get(0)
    if st.reads != r0:
        print("   FAIL hit went to disk")
        ok = False
    # flip one byte inside page 1's body
    st.close()
    with open(path, "r+b") as f:
        f.seek(1 * PAGE_SIZE + 64)
        f.write(b"\xff")
    st2 = PageStore(path)
    try:
        st2.read(0)
        pass
    except ValueError as exc:
        print("   FAIL page 0 rejected: %s" % exc)
        ok = False
    try:
        st2.read(1)
        print("   FAIL torn page 1 was served without complaint")
        ok = False
    except ValueError:
        pass
    st2.close()
    print("claim 2  page store: hits stay in memory, torn page refused -> %s"
          % ("PASS" if ok else "FAIL"))
    return ok


# ------------------------------------------------------------------ claim 3
def make_rel(n, keymod, key="k", seed=1):
    rng = random.Random(seed)
    return [{key: rng.randrange(keymod), "v": i} for i in range(n)]


def timeit(fn, *a, reps=3, **kw):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        out = fn(*a, **kw)
        best = min(best, time.perf_counter() - t)
    return best, out


def claim3():
    # (n, m, left_sorted, right_sorted, need_sorted)
    shapes = [
        (50, 50, False, False, False),
        (200, 2000, False, False, False),
        (2000, 200, False, False, False),
        (1000, 1000, False, False, False),
        (500, 500, True, True, True),
        (3000, 3000, True, True, True),
        (20, 20000, False, False, False),
    ]
    print("claim 3  cost model vs measured winner")
    print("   %-18s %-12s %-12s %-9s %s" %
          ("shape(n,m)", "model pick", "measured", "agree", "costs"))
    agree = 0
    for n, m, ls, rs, ns in shapes:
        # Cardinality matters more than row count: 20000x20000 on 40 distinct
        # keys is 10M output rows and a MemoryError, not a bad plan. Skip those
        # shapes instead of crashing the bench -- but say so.
        if n * m // 40 > 3_000_000:
            print("   %-18s skipped: ~%d result rows" % (
                "%dx%d" % (n, m), n * m // 40))
            continue
        left = make_rel(n, 40, seed=n)
        right = make_rel(m, 40, seed=m)
        if ls:
            left.sort(key=lambda r: r["k"])
        if rs:
            right.sort(key=lambda r: r["k"])
        best, cost, cands = choose(n, m, ls, rs, need_sorted=ns, card=40)
        times = {}
        outs = {}
        for algo in ("nested_loop", "hash", "sort_merge"):
            if algo == "nested_loop" and n * m > 4_000_000:
                times[algo] = float("inf")       # do not hang the bench
                continue
            if ns:
                # the requirement is part of the work: whoever returns
                # unordered output has to sort it, and that is timed too
                t, o = timeit(lambda a: _ordered(a, left, right, ns), algo, reps=3)
            else:
                t, o = timeit(run, algo, left, right, "k", "k", reps=3)
            times[algo] = t
            outs[algo] = o
        # correctness first: all plans must agree before their times compare
        sig = {a: len(o) for a, o in outs.items()}
        if len(set(sig.values())) != 1:
            print("   FAIL plans disagree on row count:", sig)
            return False
        measured = min(times, key=lambda k: times[k])
        good = best == measured
        agree += good
        print("   %-18s %-12s %-12s %-9s %s" %
              ("%dx%d%s%s" % (n, m, " sorted" if ls else "",
                              " +ordered" if ns else ""), best, measured,
               "yes" if good else "NO",
               " ".join("%s=%.3fms" % (k, v * 1000) for k, v in times.items())))
    print("   -> model agreed on %d/%d shapes" % (agree, len(shapes)))
    return agree, len(shapes)


def _ordered(algo, left, right, need_sorted):
    out = run(algo, left, right, "k", "k")
    if need_sorted:
        out = sorted(out, key=lambda p: p[0]["k"])
    return out


def main():
    print("=" * 72)
    c1, rates = claim1()
    print()
    c2 = claim2()
    print()
    c3, total = claim3()
    print()
    print("=" * 72)
    print("summary")
    print("   LRU-K > LRU            %s  (%.1f%% vs %.1f%%)" %
          ("yes" if c1 else "NO", rates[1] * 100, rates[0] * 100))
    print("   page integrity         %s" % ("yes" if c2 else "NO"))
    print("   cost model accuracy    %d/%d shapes" % (c3, total))
    return 0 if (c1 and c2 and c3 >= total - 1) else 1


if __name__ == "__main__":
    sys.exit(main())
