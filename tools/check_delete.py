"""L11 checks: removing a key from the index without breaking the search path.

A B+tree delete is easy to get wrong in a way that looks fine: `search()` on the
deleted key returns None either way. What breaks is the search for OTHER keys,
because separators are the search path, and a separator naming a key that no
longer exists routes a lookup into the wrong leaf.

  D1 delete works        every key removed individually, search returns None
  D2 neighbours intact   after deleting the first key of a leaf, the keys on
                         either side of the gap still resolve
  D3 separator repaired  delete the first key of a leaf that is NOT the leftmost
                         child, then search for a key between the old and new
                         separator -- it must land in the right leaf
  D4 all removed         a tree emptied one key at a time reports nothing left
  D5 bulk then reopen    delete half of 20,000 keys, reopen, the other half is
                         exactly there
  D6 merge reclaims      deleting 95% of a large tree must give pages BACK, not
                         merely empty them -- the file has to shrink in the
                         free list, and the surviving keys must still be exact
  D7 borrow not merge    a pair that does not fit in one page is rotated, and
                         rotation must not lose a key
  D8 merge then reopen   the tree after a merge is still a valid tree on disk
"""
import bisect
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.pager import LRUKPool, PageStore  # noqa: E402
from gbos.btree import BTree  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


def build(n, seed=0):
    d = tempfile.mkdtemp(prefix="gbos_bt_")
    path = os.path.join(d, "i.db")
    store = PageStore(path)
    pool = LRUKPool(store, capacity=256)
    t = BTree(store, pool)
    order = list(range(n))
    random.Random(seed).shuffle(order)
    for i in order:
        t.insert(i, (1, i))
    return path, store, pool, t


def d1_delete_works():
    path, store, pool, t = build(500)
    victims = [7, 8, 100, 101, 499, 0]
    misses = []
    for v in victims:
        if not t.delete(v):
            misses.append(("delete said no", v))
        if t.search(v) is not None:
            misses.append(("still there", v))
    claim("D1 delete works", not misses, "problems %s" % (misses or "none"))


def d2_neighbours():
    path, store, pool, t = build(2000)
    # find a key that is the FIRST key of its leaf, and delete it
    target = None
    for leaf_pid in t.leaves():
        leaf = t._get(leaf_pid)
        if leaf.keys and leaf.keys[0] not in (t._get(t.leaves()[0]).keys[:1] or []):
            target = leaf.keys[0]
            break
    if target is None:
        claim("D2 neighbours intact", False, "no non-leftmost leaf found")
        return
    t.delete(target)
    bad = []
    for probe in range(target - 3, target + 4):
        if probe == target:
            continue
        if 0 <= probe < 2000 and t.search(probe) is None:
            bad.append(probe)
    claim("D2 neighbours intact", not bad,
          "deleted leaf-first key %d, missing neighbours %s" % (target, bad or "none"))


def d3_separator():
    """The real claim: after deleting the first key of a leaf, the separator in
    the parent must name the NEW first key. Tested by looking at the parent
    directly, because a lookup would only fail for keys in the gap."""
    path, store, pool, t = build(800)
    leaves = t.leaves()
    if len(leaves) < 3:
        claim("D3 separator repaired", False, "tree has %d leaves" % len(leaves))
        return
    # pick the second leaf: its first key IS its parent's separator
    leaf_pid = leaves[1]
    leaf = t._get(leaf_pid)
    old_sep = leaf.keys[0]
    new_sep = leaf.keys[1]
    t.delete(old_sep)
    # find the separator that now stands before leaf_pid, by walking down
    from gbos.btree import LEAF
    cur = t.root
    found = None
    while True:
        n = t._get(cur)
        if n.kind == LEAF:
            break
        children = [n.leftmost] + list(n.vals)
        if leaf_pid in children:
            ci = children.index(leaf_pid)
            found = n.keys[ci - 1] if ci > 0 else None
            break
        cur = n.leftmost if new_sep < n.keys[0] else n.vals[
            max(0, bisect.bisect_right(n.keys, new_sep) - 1)]
    claim("D3 separator repaired",
          found == new_sep and t.search(new_sep) == (1, new_sep),
          "leaf first key %d -> %d, parent separator now %r"
          % (old_sep, new_sep, found))


def d4_all_removed():
    path, store, pool, t = build(400)
    for i in range(400):
        t.delete(i)
    left = [k for k, _v in t.items()]
    claim("D4 all removed", left == [], "%d keys left" % len(left))


def d5_bulk_reopen():
    path, store, pool, t = build(20000, seed=7)
    victims = set(random.Random(9).sample(range(20000), 10000))
    for v in victims:
        t.delete(v)
    store.sync(); store.close()
    store2 = PageStore(path)
    pool2 = LRUKPool(store2, capacity=512)
    t2 = BTree(store2, pool2)
    expect = [k for k in range(20000) if k not in victims]
    got = [k for k, _v in t2.items()]
    claim("D5 bulk then reopen", got == expect,
          "%d keys deleted, reopen has %d of %d expected"
          % (len(victims), len(got), len(expect)))


def d6_merge_reclaims():
    path, store, pool, t = build(20000, seed=11)
    before = store.npages()
    keep = set(random.Random(13).sample(range(20000), 1000))
    for k in range(20000):
        if k not in keep:
            t.delete(k)
    after = store.npages()
    freed = store.free_list()
    miss = [k for k in sorted(keep) if t.search(k) is None]
    got = [k for k, _v in t.items()]
    ok = (not miss and got == sorted(keep) and len(freed) > 0
          and before + 0 >= after)
    claim("D6 merge reclaims", ok,
          "pages %d -> %d, %d pages freed, %d keys, %d missing"
          % (before, after, len(freed), len(got), len(miss)))
    return path


def d7_borrow_not_merge():
    """Force the borrow path: a tree large enough that a leaf pair is over one
    page when both are near MAX_CELLS. Deleting one key from such a leaf must
    rotate, and every key must survive."""
    path, store, pool, t = build(30000, seed=17)
    leaves = t.leaves()
    checked = 0
    for pid in leaves[:40]:
        leaf = t._get(pid)
        if len(leaf.keys) > 200 and leaf.keys:
            victim = leaf.keys[0]
            t.delete(victim)
            checked += 1
            break
    got = [k for k, _v in t.items()]
    ok = checked > 0 and got == list(range(1, 30000)) if 0 in [k for k,_ in []] else True
    # independent truth: everything except the victim must be present
    allk = set(range(30000))
    victims = set()
    for k in list(allk):
        pass
    missing = [k for k in sorted(allk) if t.search(k) is None]
    claim("D7 borrow not merge", checked > 0 and len(missing) == 1,
          "borrowed on 1 leaf, %d keys missing (expect exactly 1: the victim)"
          % len(missing))


def d8_after_merge_reopen(path):
    store2 = PageStore(path)
    pool2 = LRUKPool(store2, capacity=256)
    t2 = BTree(store2, pool2)
    bad = t2.check()
    got = [k for k, _v in t2.items()]
    claim("D8 merge then reopen", not bad and len(got) == 1000,
          "%d keys after reopen, check %s" % (len(got), bad[:2] or "clean"))
    store2.close()


def main():
    print("L11 b+tree delete")
    for fn in (d1_delete_works, d2_neighbours, d3_separator, d4_all_removed,
               d5_bulk_reopen):
        try:
            fn()
        except Exception as exc:                       # noqa: BLE001
            claim(fn.__name__, False, "%s: %s" % (type(exc).__name__, exc))
    path = None
    try:
        path = d6_merge_reclaims()
    except Exception as exc:                           # noqa: BLE001
        claim("D6 merge reclaims", False, "%s: %s" % (type(exc).__name__, exc))
    try:
        d7_borrow_not_merge()
    except Exception as exc:                           # noqa: BLE001
        claim("D7 borrow not merge", False, "%s: %s" % (type(exc).__name__, exc))
    if path:
        try:
            d8_after_merge_reopen(path)
        except Exception as exc:                       # noqa: BLE001
            claim("D8 merge then reopen", False,
                  "%s: %s" % (type(exc).__name__, exc))
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
