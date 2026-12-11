"""Fit the cost model instead of hand-tuning it, and report its own error.

The hand-fitted version disagreed with the benchmark on 3 of 7 shapes, and the
disagreements were not random -- they were all the ordered-result case, where
the model charged hash a full sort but charged sort_merge a sort as well even
when both inputs arrived sorted. Hand-tuning then just moved the error around:
calibration made it 4/7.

So: encode what each algorithm actually costs as a feature vector, measure the
real time for each (algorithm, shape), and solve for the weights by
least-squares. If the model cannot reproduce the measurements it made, that is
visible in `resid` rather than hidden in a constant.

Feature vector, all in "row append" units so nothing depends on the machine:

    n, m            input sizes
    build           rows inserted into the hash table
    probe           probes issued
    cmpn            Python-level comparisons performed
    sortn           sort steps paid (n log n or m log m, 0 if already sorted)
    outsort         n log n paid to order the OUTPUT (hash only, when required)
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time  # noqa: E402
import random  # noqa: E402

from gbos.executor import run  # noqa: E402

FEATS = ["n", "m", "build", "probe", "cmpn", "sortn", "outsort"]


def feats(algo, n, m, ls, rs, need_sorted):
    """Non-negative feature counts. Fitting negative weights is not a fitting
    problem -- it means the feature set does not describe the algorithm, and a
    negative "cost per probe" produces a model that prefers plans for having
    fewer probes even when it does more work. Each algorithm gets only the
    features it actually spends."""
    lg = lambda x: (math.log2(x) if x > 1 else 0.0)  # noqa: E731
    if algo == "nested_loop":
        return [n, m, 0, 0, n * m, 0, 0]
    if algo == "hash":
        b, p = (n, m) if n < m else (m, n)
        return [n, m, b, p, 0, 0, (n * lg(n) if need_sorted else 0)]
    if algo == "sort_merge":
        s = (0 if ls else n * lg(n)) + (0 if rs else m * lg(m))
        return [n, m, 0, 0, 0, s, 0]
    raise ValueError(algo)


def make_rel(cnt, keymod, seed):
    rng = random.Random(seed)
    return [{"k": rng.randrange(keymod), "v": i} for i in range(cnt)]


def measure():
    rows = []
    shapes = [(50, 50, 0, 0, 0), (50, 50, 1, 1, 1), (200, 2000, 0, 0, 0),
              (2000, 200, 0, 0, 0), (1000, 1000, 0, 0, 0),
              (1000, 1000, 0, 0, 1), (500, 500, 1, 1, 1),
              (3000, 3000, 1, 1, 1), (20, 20000, 0, 0, 0),
              (300, 300, 0, 0, 0), (20000, 20, 0, 0, 0)]
    for n, m, ls, rs, ns in shapes:
        if n * m // 40 > 3_000_000:
            continue
        left = make_rel(n, 40, n)
        right = make_rel(m, 40, m)
        if ls:
            left.sort(key=lambda r: r["k"])
        if rs:
            right.sort(key=lambda r: r["k"])
        for algo in ("nested_loop", "hash", "sort_merge"):
            if algo == "nested_loop" and n * m > 4_000_000:
                continue
            best = 1e9
            for _ in range(5):
                t = time.perf_counter_ns()
                out = run(algo, left, right, "k", "k")
                if ns:
                    out = sorted(out, key=lambda p: p[0]["k"])
                best = min(best, time.perf_counter_ns() - t)
            rows.append({"algo": algo, "n": n, "m": m, "ls": ls, "rs": rs,
                         "ns": ns, "ns_time": best,
                         "x": feats(algo, n, m, ls, rs, ns)})
    return rows


def lstsq_nonneg(A, b, iters=3000):
    """Non-negative least squares by coordinate descent, in closed form.

    Two earlier attempts are worth recording because both failed loudly:
      plain least squares gave a NEGATIVE probe weight (-18459), i.e. a model
      that rewards a plan for probing less even when probing is free;
      projected gradient with a hand-picked step gave ~100% error everywhere,
      which is a diverged fit, not a model.

    Coordinate descent avoids both: each weight is solved exactly while the
    others are held, and clamped at zero. No step size to get wrong.
    """
    k = len(A[0])
    n = len(A)
    w = [0.0] * k
    for _ in range(iters):
        moved = 0.0
        for j in range(k):
            num = 0.0
            den = 0.0
            for i in range(n):
                r = b[i] - sum(A[i][m] * w[m] for m in range(k) if m != j)
                num += A[i][j] * r
                den += A[i][j] * A[i][j]
            new = max(0.0, num / den) if den else 0.0
            moved = max(moved, abs(new - w[j]))
            w[j] = new
        if moved < 1e-9:
            break
    return w


def lstsq(A, b):
    """Normal equations, no numpy on this host."""
    k = len(A[0])
    AtA = [[sum(A[r][i] * A[r][j] for r in range(len(A))) for j in range(k)]
           for i in range(k)]
    Atb = [sum(A[r][i] * b[r] for r in range(len(A))) for i in range(k)]
    # gaussian elimination with partial pivoting
    M = [row[:] + [Atb[i]] for i, row in enumerate(AtA)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        if abs(M[i][i]) < 1e-12:
            M[i][i] = 1e-12
        for r in range(i + 1, k):
            f = M[r][i] / M[i][i]
            for c in range(i, k + 1):
                M[r][c] -= f * M[i][c]
    w = [0.0] * k
    for i in range(k - 1, -1, -1):
        s = M[i][k] - sum(M[i][j] * w[j] for j in range(i + 1, k))
        w[i] = s / M[i][i]
    return w


def main():
    rows = measure()
    # one unit = one row append, measured the same way the constants were
    N = 200_000
    ks = list(range(N))
    b = 1e9
    for _ in range(5):
        t = time.perf_counter_ns()
        out = []
        ap = out.append
        for k in ks:
            ap(k)
        b = min(b, time.perf_counter_ns() - t)
    unit = b / N
    A = [r["x"] for r in rows]
    y = [r["ns_time"] / unit for r in rows]
    # scale so the biggest feature is O(100) rather than O(1e8)
    for i in range(len(A)):
        for j in range(len(FEATS)):
            A[i][j] = A[i][j] / 1000.0
    w = lstsq_nonneg(A, y)
    pred = [sum(w[j] * A[i][j] for j in range(len(FEATS))) for i in range(len(A))]
    resid = [(pred[i] - y[i]) / y[i] for i in range(len(y))]
    order_ok = 0
    shapes = {}
    for i, r in enumerate(rows):
        shapes.setdefault((r["n"], r["m"], r["ls"], r["rs"], r["ns"]), []).append(i)
    for key, idxs in shapes.items():
        if len(idxs) < 2:
            continue
        best_pred = min(idxs, key=lambda i: pred[i])
        best_real = min(idxs, key=lambda i: y[i])
        order_ok += (best_pred == best_real)
    print("unit = one row append = %.1f ns" % unit)
    print("weights (per 1000 units of feature):")
    for k, v in zip(FEATS, w):
        print("   %-8s %.4f" % (k, v))
    err = [abs(x) for x in resid]
    print("model error: median %.1f%%  max %.1f%%" % (
        100 * sorted(err)[len(err) // 2], 100 * max(err)))
    print("plan-order agreement: %d/%d shapes" % (order_ok, len(shapes)))
    payload = {"unit_ns": unit, "weights": dict(zip(FEATS, w)),
               "scale": 1000.0, "order_agreement": order_ok,
               "shapes": len(shapes), "median_err": sorted(err)[len(err) // 2],
               "max_err": max(err), "n_samples": len(rows)}
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "gbos", "cost_model_fit.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("wrote", out)
    for i, r in enumerate(rows):
        print("   %-11s %5dx%-6d ls=%d rs=%d ns=%d  real %8.3f  model %8.3f  %+5.1f%%" %
              (r["algo"], r["n"], r["m"], r["ls"], r["rs"], r["ns"],
               y[i], pred[i], 100 * resid[i]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
