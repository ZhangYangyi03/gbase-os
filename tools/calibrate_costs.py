"""Calibrate the cost model constants from this machine, instead of guessing them.

The hand-fitted constants were wrong in a way that mattered: the model kept
choosing sort_merge on pre-sorted input and losing by 1.6x. The reason is
CPython, not algorithms -- a dict lookup is C, the merge loop below is Python,
so a "per comparison" and a "per probe" are not the same unit at all.

So measure them:

    row         appending one row to a list
    probe       one dict lookup with the key present
    hash_build  one dict insert
    cmp         one Python-level comparison (function call + <)
    merge       one iteration of the merge walk (2 compares + return path)
    log         one timsort step on an unsorted list, per element

Writes gbos/cost_constants.json next to the module; executor.py reads it if it
is there and falls back to the compiled-in numbers if it is not.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "gbos", "cost_constants.json")


def best_of(fn, reps=7):
    b = 1e9
    for _ in range(reps):
        t = time.perf_counter_ns()
        n = fn()
        b = min(b, (time.perf_counter_ns() - t) / max(1, n))
    return b


def measure():
    rng = random.Random(5)
    N = 200_000
    keys = [rng.randrange(N) for _ in range(N)]
    d = {k: k for k in keys}

    def row_append():
        out = []
        ap = out.append
        for k in keys:
            ap(k)
        return N
    row = best_of(row_append)

    def probe_hit():
        get = d.get
        c = 0
        for k in keys:
            if get(k) is not None:
                c += 1
        return c
    probe = best_of(probe_hit)

    def build():
        dd = {}
        sp = dd.setdefault
        for k in keys:
            sp(k, []).append(1)
        return N
    hash_build = best_of(build)

    def compare():
        c = 0
        for k in keys:
            if k < N // 2:
                c += 1
        return c
    cmp_ = best_of(compare)

    def merge_walk():
        a = sorted(keys)
        b = sorted(keys[: N // 2])
        i = j = c = 0
        while i < len(a) and j < len(b):
            if a[i] == b[j]:
                i += 1
                j += 1
            elif a[i] < b[j]:
                i += 1
            else:
                j += 1
            c += 1
        return c
    merge = best_of(merge_walk)

    def sort_unsorted():
        xs = list(keys)
        random.Random(9).shuffle(xs)
        xs.sort()
        return N
    log = best_of(sort_unsorted)
    return {"row": row, "probe": probe, "hash_build": hash_build,
            "cmp": cmp_, "merge": merge, "log": log}


def main():
    raw = measure()
    # express everything in units of one "row" so the numbers stay comparable
    # to the compiled-in defaults and a human can read the ratio
    base = raw["row"]
    scaled = {k: round(v / base, 3) for k, v in raw.items()}
    payload = {"unit": "one list append", "raw_ns": raw, "scaled": scaled,
               "host": sys.platform, "python": sys.version.split()[0]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("raw ns per unit:")
    for k, v in raw.items():
        print("   %-11s %8.1f ns" % (k, v))
    print("scaled (row = 1.0):", scaled)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
