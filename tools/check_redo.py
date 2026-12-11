"""L5 checks: does a commit that returned survive a crash?

The test that matters is the one L3 could not pass: kill the process AFTER
commit() returned but BEFORE the data pages reached the file, then reopen and
expect the row. To make that happen deterministically, the child disables data
page fsync and calls os._exit() -- the data file on disk is therefore behind the
log, which is exactly the situation a redo log exists for.

  R1 replay fills the gap   committed rows are back after a crash that lost
                            the data pages
  R2 uncommitted gone       a txn with pages in the log but no commit marker is
                            not replayed
  R3 torn tail              a half-written record at the end stops the scan
                            instead of replaying garbage
  R4 idempotent             replaying twice gives the same result
"""
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.pager import PageStore, PAGE_SIZE, PHDR  # noqa: E402
from gbos.redo import RedoLog  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


CHILD = r"""
import os, sys
sys.path.insert(0, %r)
from gbos.pager import PageStore, LRUKPool, BODY
from gbos.redo import RedoLog
data, log = sys.argv[1], sys.argv[2]
st = PageStore(data); pool = LRUKPool(st, capacity=16)
lg = RedoLog(log)
pool.redo = lg
committed = int(sys.argv[3])
# The data page is deliberately NEVER written. This is the case a redo log
# exists for: the commit is durable in the log, the data file is behind, and
# only replay can reconstruct it. Writing the page here (as the first version of
# this test did) made "before" already equal to the final value, i.e. the test
# passed without testing anything.
for i in range(committed):
    body = bytearray(BODY)
    body[0:4] = (i + 1).to_bytes(4, "little")
    lg.append(1, 0, bytes(body))
    lg.commit(1)
os._exit(9)
"""


def r1_replay():
    d = tempfile.mkdtemp(prefix="gbos_redo_")
    data, log = os.path.join(d, "d.db"), os.path.join(d, "d.log")
    st = PageStore(data); st.alloc(bytes(4096 - PHDR.size)); st.sync(); st.close()
    r = subprocess.run([sys.executable, "-c", CHILD % HERE, data, log, "6"],
                       capture_output=True, text=True)
    lg = RedoLog(log)
    applied, xids, torn = lg.replay(lambda pid, body: None)
    back = PageStore(data)
    before = int.from_bytes(back.read(0)[0:4], "little")
    lg2 = RedoLog(log)
    lg2.replay(lambda pid, body: back.write(pid, body))
    back.sync()
    after = int.from_bytes(back.read(0)[0:4], "little")
    back.close(); lg.close(); lg2.close()
    claim("R1 replay fills gap", after == 6,
          "child exited %d, page before %d, after replay %d, %d records, torn=%s"
          % (r.returncode, before, after, applied, torn))


def r2_uncommitted():
    d = tempfile.mkdtemp(prefix="gbos_redo2_")
    log = os.path.join(d, "u.log")
    lg = RedoLog(log)
    body = bytes([9]) * (4096 - PHDR.size)
    lg.append(1, 0, body)              # page record...
    lg.commit(1)                       # ...committed
    lg.append(2, 0, bytes([7]) * (4096 - PHDR.size))   # never committed
    lg.close()
    wrote = []
    lg2 = RedoLog(log)
    n, xids, _t = lg2.replay(lambda pid, b: wrote.append(pid))
    claim("R2 uncommitted dropped", xids == [1] and n == 1,
          "replayed %d records from xids %s" % (n, xids))


def r3_torn_tail():
    d = tempfile.mkdtemp(prefix="gbos_redo3_")
    log = os.path.join(d, "t.log")
    lg = RedoLog(log)
    body = bytes([1]) * (4096 - PHDR.size)
    lg.append(1, 0, body); lg.commit(1)
    lg.close()
    size = os.path.getsize(log)
    with open(log, "ab") as f:
        f.write(struct_len_probe())    # a length header, then nothing
    lg = RedoLog(log)
    n, xids, torn = lg.replay(lambda pid, b: None)
    ok = xids == [1] and torn is not None
    lg.close()
    claim("R3 torn tail stops scan", ok,
          "replayed %d, torn at %s (file %d -> %d bytes)"
          % (n, torn, size, os.path.getsize(log)))


def struct_len_probe():
    import struct
    return struct.pack("<I", 900)      # claims 900 bytes, provides none


def r4_idempotent():
    d = tempfile.mkdtemp(prefix="gbos_redo4_")
    data, log = os.path.join(d, "i.db"), os.path.join(d, "i.log")
    st = PageStore(data); st.alloc(bytes(4096 - PHDR.size)); st.sync()
    lg = RedoLog(log)
    body = bytearray(st.read(0)); body[0:4] = (42).to_bytes(4, "little")
    lg.append(1, 0, bytes(body)); lg.commit(1); lg.close()
    for _ in range(3):
        lg = RedoLog(log)
        lg.replay(lambda pid, b: st.write(pid, b))
        lg.close()
    st.sync()
    got = int.from_bytes(st.read(0)[0:4], "little")
    st.close()
    claim("R4 replay idempotent", got == 42, "value after 3 replays %d" % got)


def main():
    print("L5 redo log")
    r1_replay(); r2_uncommitted(); r3_torn_tail(); r4_idempotent()
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
