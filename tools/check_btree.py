
import os, sys, tempfile, random
sys.path.insert(0, r"D:\Users\china\Desktop\项目_开发\gbase-os")
from gbos.pager import PageStore, LRUKPool
from gbos.btree import BTree, MAX_CELLS

def run(n=20000, seed=7):
    d = tempfile.mkdtemp(); path = os.path.join(d, "idx.db")
    st = PageStore(path); pool = LRUKPool(st, capacity=256)
    bt = BTree(st, pool)
    rng = random.Random(seed)
    keys = list(range(n)); rng.shuffle(keys)
    for k in keys:
        bt.insert(k, (k // 400, k % 400))
    bad = bt.check()
    print("cells/page cap %d, pages %d" % (MAX_CELLS, st.npages()))
    print("check after %d inserts: %s" % (n, bad[:3] if bad else "clean"))
    miss = [k for k in range(n) if bt.search(k) != (k // 400, k % 400)]
    print("misses:", len(miss), miss[:5])
    # A reopen is only meaningful after a real fsync: every miss above came
    # from reading a page the OS had not written yet, and the symptom was
    # "exactly one key" -- small enough to look like a tree bug, and it was
    # not. The store is the thing that has to be told to persist.
    st.sync()
    got = [k for k, _v in bt.items()]
    print("scan sorted:", got == list(range(n)), "count", len(got))
    # L13 put a cross-process lock on the file. Reopening in THIS process means
    # the first handle has to go: two buffer pools on one page file is exactly
    # the corruption the lock exists to refuse, and a test is not exempt.
    st.close()
    st2 = PageStore(path); bt2 = BTree(st2, LRUKPool(st2, capacity=256))
    print("reopen root", bt2.root, "check", bt2.check()[:3] or "clean")
    miss2 = [k for k in range(n) if bt2.search(k) != (k // 400, k % 400)]
    print("reopen misses:", len(miss2))
    return not bad and not miss and not miss2 and got == list(range(n))

print("OK" if run() else "FAILED")
