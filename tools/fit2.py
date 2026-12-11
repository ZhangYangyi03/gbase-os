"""Fit the two constants that were wrong, on a train split, and prove it on a held-out one.

What the numbers said: on 500x500 sorted+ordered the model picked sort_merge
and lost by 1.6x. Cause found by hand -- the model charged hash a full sort of
its output (that part is right) but charged it at n log n, while CPython sorts a
6,250-element list of tuples at roughly a constant 3 units per element, and the
model under-charged the merge walk by about 7x because a Python-level walk step
carries a function call the merge constant did not include.

So two constants get fitted and the rest stay: `outsort_per_row` and
`merge`. Fitting on the same shapes you then report accuracy on is circular,
so the shapes are split -- fit on train, report on test.

Run: python tools/fit2.py
"""
import itertools
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math  # noqa: E402
from gbos import executor as E  # noqa: E402

TRAIN = [(50, 50, 0, 0, 0), (200, 2000, 0, 0, 0), (2000, 200, 0, 0, 0),
         (1000, 1000, 0, 0, 1), (500, 500, 1, 1, 1)]
TEST = [(300, 300, 0, 0, 0), (1000, 1000, 0, 0, 0), (3000, 3000, 1, 1, 1),
        (20, 20000, 0, 0, 0), (50, 50, 1, 1, 1)]


def make_rel(cnt, keymod, seed):
    rng = random.Random(seed)
    return [{"k": rng.randrange(keymod), "v": i} for i in range(cnt)]


def timed(algo, left, right, need_sorted, reps=5):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter_ns()
        out = E.run(algo, left, right, "k", "k")
        if need_sorted:
            out = sorted(out, key=lambda p: p[0]["k"])
        best = min(best, time.perf_counter_ns() - t)
    return best


def real_times(shapes):
    rows = {}
    for n, m, ls, rs, ns in shapes:
        left, right = make_rel(n, 40, n), make_rel(m, 40, m)
        if ls:
            left.sort(key=lambda r: r["k"])
        if rs:
            right.sort(key=lambda r: r["k"])
        d = {}
        for algo in ("nested_loop", "hash", "sort_merge"):
            if algo == "nested_loop" and n * m > 4_000_000:
                continue
            d[algo] = timed(algo, left, right, ns)
        rows[(n, m, ls, rs, ns)] = d
    return rows


def estimate(algo, n, m, ls, rs, ns, card, merge, outsort):
    C = dict(E.C, merge=merge)
    out_rows = (n * m) / float(card)
    base = C["out_hash"] * out_rows
    lg = lambda x: (math.log2(x) if x > 1 else 0.0)  # noqa: E731
    if algo == "nested_loop":
        return C["cmp"] * n * m + C["row"] * n + base
    if algo == "hash":
        b, p = (n, m) if n < m else (m, n)
        c = C["hash_build"] * b + C["probe"] * p + C["row"] * (n + m) + base
        if ns:
            c += outsort * out_rows          # linear, not n log n -- measured
        return c
    c = merge * (n + m) + C["out_sm"] * out_rows
    if not ls:
        c += C["log"] * n * lg(n)
    if not rs:
        c += C["log"] * m * lg(m)
    return c


def agreement(times, merge, outsort):
    ok = total = 0
    for (n, m, ls, rs, ns), d in times.items():
        if len(d) < 2:
            continue
        est = {a: estimate(a, n, m, ls, rs, ns, 40, merge, outsort) for a in d}
        total += 1
        ok += min(est, key=est.get) == min(d, key=d.get)
    return ok, total


def main():
    tr = real_times(TRAIN)
    te = real_times(TEST)
    best = None
    for merge, outsort, out_sm in itertools.product(
            [1.0, 2.0, 3.0, 4.0, 6.0],
            [0.5, 1.0, 2.0],
            [0.55, 1.0, 1.45, 2.0]):
        E.C["out_sm"] = out_sm
        ok, total = agreement(tr, merge, outsort)
        key = (ok / total, -abs(merge - 2.4) - abs(outsort - 1.0))
        if best is None or key > best[0]:
            best = (key, merge, outsort, out_sm, ok, total)
    _, merge, outsort, out_sm, ok, total = best
    E.C["out_sm"] = out_sm
    tok, ttotal = agreement(te, merge, outsort)
    print("fitted on TRAIN:  merge=%.1f outsort=%.1f out_sm=%.2f  -> %d/%d shapes"
          % (merge, outsort, out_sm, ok, total))
    print("held-out TEST:    %d/%d shapes" % (tok, ttotal))
    print("\nper-shape, held-out:")
    for (n, m, ls, rs, ns), d in te.items():
        if len(d) < 2:
            continue
        est = {a: estimate(a, n, m, ls, rs, ns, 40, merge, outsort) for a in d}
        pick = min(est, key=est.get)
        real = min(d, key=d.get)
        print("   %5dx%-6d ls=%d rs=%d ns=%d  model=%-11s real=%-11s %s"
              % (n, m, ls, rs, ns, pick, real, "ok" if pick == real else "MISS"))
    return 0 if ttotal and tok == ttotal else 1


if __name__ == "__main__":
    sys.exit(main())
