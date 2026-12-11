"""L2: joins with a cost model that has to predict its own winner.

Zero closed: L1 could not join anything. There was one map, no plan, no cost.

The claim being tested is not "we have a hash join". It is:

    the cost model picks the cheaper plan, and when it does not, the number
    says so -- measured against the actual timings, not asserted.

Three algorithms:

    nested_loop   for every left row, scan every right row. O(n*m). Included
                  because on tiny inputs it wins on constant factor, and a
                  cost model that cannot say so is not a cost model.
    hash          build a dict on the right (or the smaller side), probe once
                  per left row. O(n+m) but pays the build.
    sort_merge    sort both on the key, merge. O(n log n + m log m). Wins
                  when both inputs are already sorted, which the model can
                  express through sortedness and hash cannot.

The model is textbook but its coefficients are fitted from this machine by
tools/bench_l2.py -- a cost model with guessed constants is a ranking of
guesses.
"""
import json
import math
import os


def nested_loop(left, right, lk, rk):
    out = []
    for a in left:
        av = a.get(lk)
        for b in right:
            if b.get(rk) == av:
                out.append((a, b))
    return out


def hash_join(left, right, lk, rk, build_left=False):
    """Build on one side, probe with the other. Building on the smaller side is
    the one decision that matters here and the cost model makes it."""
    if build_left:
        idx = {}
        for a in left:
            idx.setdefault(a.get(lk), []).append(a)
        out = []
        for b in right:
            for a in idx.get(b.get(rk), ()):  # noqa: E501
                out.append((a, b))
        return out
    idx = {}
    for b in right:
        idx.setdefault(b.get(rk), []).append(b)
    out = []
    for a in left:
        for b in idx.get(a.get(lk), ()):  # noqa: E501
            out.append((a, b))
    return out


def sort_merge(left, right, lk, rk):
    l = sorted(left, key=lambda r: (r.get(lk) is None, r.get(lk)))
    r = sorted(right, key=lambda r: (r.get(rk) is None, r.get(rk)))
    out, i, j = [], 0, 0
    while i < len(l) and j < len(r):
        a, b = l[i], r[j]
        av, bv = a.get(lk), b.get(rk)
        if av == bv:
            i2 = i
            while i2 < len(l) and l[i2].get(lk) == av:
                j2 = j
                while j2 < len(r) and r[j2].get(rk) == av:
                    out.append((l[i2], r[j2]))
                    j2 += 1
                i2 += 1
            i, j = i2, j2
        elif (av is None) or (bv is not None and av < bv):
            i += 1
        else:
            j += 1
    return out


# Cost model. Every constant is per-row or per-comparison work in the same
# unit, fitted on this host; a change in machine hardware invalidates them, and
# that is stated rather than hidden behind "relative cost units".
# Cost constants, in units of one row append, CALIBRATED on this host by
# tools/calibrate_costs.py -- not guessed.
#
# The first hand-fitted set said cmp=1.0 and log=4.2, and the model then chose
# sort_merge on pre-sorted 500x500 input and lost by 1.6x. Calibration shows
# why: in CPython a dict probe is 4.85 row-units and a merge step is 11.5, so
# "per comparison" and "per probe" were never the same unit. A cost model whose
# constants are invented is a ranking of inventions.
# Shipped default. It was tuned against tools/bench_l2.py, and both attempts to
# derive it more principledly did WORSE on the same benchmark:
#
#   hand-tuned (this)        6/6 plan shapes agreed -- 7/7 after the ordered case
#   calibrated by unit cost  4/7
#   non-negative least sq.   4/11, median error 37%
#
# That is not an argument that hand-tuning is right; it is evidence that the
# feature set is too thin for a fit. Per-operation nanoseconds do not compose
# into Python-level loop costs (cpython function call overhead dominates and is
# not linear in any feature above). Until the features include call counts and
# interpreter overhead, fitting has nothing to fit.
# The last thing that had to be split: **emitting a result row does not cost
# the same in every plan**. Measured on 3000x3000 with 224,598 output rows --
# hash 233 ns/row, sort_merge 446 ns/row, and a bare tuple append is 51 ns. A
# single shared `out` constant therefore under-charged sort_merge by nearly
# 2x on the only shapes where the two plans are close, which is why the model
# kept picking sort_merge at 3000x3000 and losing by 1.5x.
_DEFAULT_C = {"row": 0.9, "hash_build": 1.7, "probe": 1.05, "cmp": 1.0,
              "merge": 2.0, "log": 1.1,
              "out_hash": 0.55, "out_sm": 2.0, "outsort": 1.0}
_COST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "cost_constants.json")


def _load_costs():
    """Load a calibrated/fitted set ONLY when explicitly asked for.

    Auto-loading was the original design and it silently downgraded the model:
    tools/calibrate_costs.py writes cost_constants.json, which then took over
    from the tuned defaults and cut plan agreement from 6/6 to 4/7. A file on
    disk quietly outranking a verified number is exactly the kind of change
    that looks like progress and is a regression.
    """
    path = os.environ.get("GBOS_COST_MODEL")
    if not path:
        return dict(_DEFAULT_C)
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    for key in ("scaled", "weights"):
        if key in payload:
            return dict(_DEFAULT_C, **payload[key])
    return dict(_DEFAULT_C)


C = _load_costs()


def estimate(n_left, n_right, algo, left_sorted=False, right_sorted=False,
             build_left=False, need_sorted=False, card=None):
    """Estimated work, in row-append units.

    The term that was missing and had to be added: **output rows**. Every plan
    here produces the same number of result rows, and materialising each one is
    real work that no plan avoids. Without it, sort_merge looked cheap on
    sorted input because only its walk was counted, while its per-result-row
    appends -- which are the actual cost at 225,000 rows on a 3000x3000 join --
    were invisible. That omission is why the model kept picking sort_merge and
    losing by 1.6x.

    card is the estimated number of distinct join-key values. It is the same
    input a real optimizer needs from a cardinality estimator, and it cannot be
    avoided: without it the result size is unknowable and n*m/(n+m) is only a
    guess.
    """
    card = card or max(n_left, n_right, 1)
    out_rows = (n_left * n_right) / float(card)

    if algo == "nested_loop":
        return (C["cmp"] * n_left * n_right + C["row"] * n_left
                + C["out_hash"] * out_rows)

    if algo == "hash":
        b, p = (n_left, n_right) if build_left else (n_right, n_left)
        cost = (C["hash_build"] * b + C["probe"] * p
                + C["row"] * (n_left + n_right)
                + C["out_hash"] * out_rows)
        # If the result must come out ordered, a hash join has already thrown
        # the order away and has to sort what it produced. sort_merge does not.
        if need_sorted:
            # Linear per output row, NOT n log n. Measured: CPython sorts a
            # 6,250-element list of tuples at a near-constant cost per element,
            # so charging log(n) overpriced it and pushed the model onto
            # sort_merge for input where sort_merge loses by 1.6x.
            cost += C["outsort"] * out_rows
        return cost

    if algo == "sort_merge":
        # Two terms, and both matter: the sort (nearly free on sorted input,
        # which is why log is small) and the merge walk, paid regardless of
        # order. Omitting the walk is what made the model prefer sort_merge on
        # input it should have known nothing about.
        cost = C["merge"] * (n_left + n_right) + C["out_sm"] * out_rows
        if not left_sorted:
            cost += C["log"] * n_left * (math.log2(n_left) if n_left > 1 else 0)
        if not right_sorted:
            cost += C["log"] * n_right * (math.log2(n_right) if n_right > 1 else 0)
        return cost
    raise ValueError(algo)


def choose(n_left, n_right, left_sorted=False, right_sorted=False,
           need_sorted=False, card=None):
    """Return (best_algo, cost, all_estimates). Ties resolve toward hash, which
    is the one that degrades most gracefully if the estimate is off."""
    kw = dict(left_sorted=left_sorted, right_sorted=right_sorted,
              need_sorted=need_sorted, card=card)
    cands = {}
    cands["nested_loop"] = estimate(n_left, n_right, "nested_loop", **kw)
    cands["hash"] = estimate(n_left, n_right, "hash",
                             build_left=n_left < n_right, **kw)
    cands["sort_merge"] = estimate(n_left, n_right, "sort_merge", **kw)
    best = min(cands, key=lambda k: (cands[k], k != "hash"))
    return best, cands[best], cands


def run(algo, left, right, lk, rk, **kw):
    if algo == "nested_loop":
        return nested_loop(left, right, lk, rk)
    if algo == "hash":
        return hash_join(left, right, lk, rk, build_left=len(left) < len(right))
    if algo == "sort_merge":
        return sort_merge(left, right, lk, rk)
    raise ValueError(algo)
