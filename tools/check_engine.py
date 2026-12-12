
import os, sys, tempfile, random
sys.path.insert(0, r"D:\Users\china\Desktop\项目_开发\gbase-os")
from gbos.engine import Engine

d = tempfile.mkdtemp(); path = os.path.join(d, "t.db")
e = Engine(path)
rng = random.Random(3)
for i in range(3000):
    e.put("k%05d" % i, i * 7)
print("put 3000, pages", e.store.npages())
print("verify:", e.verify()[:3] or "clean")
print("get k00042 ->", e.get("k00042"), "expect", 42 * 7)
print("scan count", sum(1 for _ in e.scan()))
print("range k00100..k00199", len(list(e.range("k00100", "k00199"))))
# 幂等更新
for i in range(0, 3000, 3):
    e.put("k%05d" % i, i * 11)
print("after 1000 updates verify:", e.verify()[:3] or "clean")
print("k00003 ->", e.get("k00003"), "expect", 33)
# 长度变化（值不变长度，但键长度变化走新 RID）
e.put("k00005-extra-long-key", 1)
print("odd key ->", e.get("k00005-extra-long-key"))
print("final verify:", e.verify()[:3] or "clean")
# fsync before reopening. Reading an unflushed page is not a durability test,
# it is a race against the OS writeback thread, and it fails intermittently.
e.store.sync()
e.store.close()                  # L13: the lock has to be dropped before reopening
e2 = Engine(path)
print("reopen verify:", e2.verify()[:3] or "clean")
print("reopen scan count", sum(1 for _ in e2.scan()), "k00042", e2.get("k00042"))
