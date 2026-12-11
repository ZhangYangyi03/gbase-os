
import os, sys, tempfile
sys.path.insert(0, r"D:\Users\china\Desktop\项目_开发\gbase-os")
from gbos.pager import PageStore, BODY, LRUKPool
from gbos.heap import SlottedPage, Heap

d = tempfile.mkdtemp(prefix="gbos_heap_")
path = os.path.join(d, "heap.db")
st = PageStore(path)
pool = LRUKPool(st, capacity=8)
hp = Heap(st, pool)

# 1 一条记录能穿过 页->盘->页 回来
rid = hp.insert(b"hello world")
assert hp.read(rid) == b"hello world", hp.read(rid)
print("routing ok", rid)

# 2 跨页：塞满第一页，第二条必须落到新页
big = b"x" * 300
n = 0
rids = [rid]
for i in range(50):
    rids.append(hp.insert(big + bytes([i % 256])))
print("pages used", st.npages(), "records", len(rids))

# 3 每条都能原样读回
for i, r in enumerate(rids):
    got = hp.read(r)
    assert got is not None and len(got) == (11 if i == 0 else 301), (i, len(got) if got else None)
print("all %d records round-trip" % len(rids))

# 4 delete 之后读到 None，且槽号不变（这是索引能活下来的前提）
hp.kill(rids[3])
assert hp.read(rids[3]) is None
assert hp.read(rids[4]) is not None and hp.read(rids[2]) is not None
print("kill leaves neighbours intact")

# 5 关掉重开：所有记录还在，靠的是磁盘不是内存
pool2 = LRUKPool(st, capacity=8)
hp2 = Heap(st, pool2)
for i, r in enumerate(rids):
    got = hp2.read(r)
    if i == 3:
        assert got is None
    else:
        assert got is not None, i
print("reopen: %d records survived, page count %d" % (len(rids) - 1, st.npages()))

# 6 一条页内更新：短了能原地写，长了必须拒绝（否则会踩到别的槽）
page = SlottedPage()
s0 = page.insert(b"abcdefghij")
assert page.update_in_place(s0, b"abc")
assert page.read(s0) == b"abc"
assert not page.update_in_place(s0, b"0123456789ABCDEF")
print("in-place update refuses to grow")
print("HEAP OK")
