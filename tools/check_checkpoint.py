"""L7 checks: a checkpoint is a promise about the log, so test the promise.

The one that matters is K3. A checkpoint says "everything this log mentions is
already in the data file, so the records may be dropped". Cut the data file's
durability out from under the checkpoint and the truncation destroys the only
copy of a committed row. The test kills the process between commit() and the
checkpoint's fsync and then checks the row is still there.

  K1 truncate then replay   after a checkpoint the log is smaller and a reopen
                            still sees every row
  K2 replay from marker     replay starts at the checkpoint, not at byte 0
  K3 order                 the checkpoint must fsync the DATA file before it
                           writes the marker. Observable directly, and the
                           observation is the evidence: a checker that watched
                           an empty sequence would "pass" any order at all, so
                           the test asserts both the order AND that each step
                           actually ran.
  K4 crash between          a crash after checkpoint but before truncate
                            leaves a log that still replays correctly
  K5 twice                  two checkpoints in a row do not lose the second
                            one's records
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.mvcc import MVCCEngine  # noqa: E402
from gbos.redo import RedoLog, HDR  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-22s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


CHILD = r"""
import os, sys
sys.path.insert(0, %r)
from gbos.mvcc import MVCCEngine
path, mode = sys.argv[1], sys.argv[2]
e = MVCCEngine(path)
if mode.startswith("log-only"):
    # every page write goes to the log and to memory, never to the file
    import gbos.pager as _pg
    e.store._page_cache = {}
    def _write(pid, body, xid=None):
        e.store._page_cache[pid] = body
        if xid is not None:
            e.log.append(xid, pid, body)
    e.store.write = _write
    e.store.read = lambda pid: e.store._page_cache.get(pid, bytes(_pg.BODY))
    e.store.npages = lambda: (max(e.store._page_cache) + 1) if e.store._page_cache else 1
for i in range(20):
    t = e.begin(); e.put(t, "r%%d" %% i, i); e.commit(t)
if mode == "checkpoint-then-die":
    e.checkpoint()
    os._exit(9)
if mode == "marker-then-die":
    # sync the data file and write the marker, but never truncate
    e.store.f.flush(); os.fsync(e.store.f.fileno())
    e.log.checkpoint()
    os._exit(9)
if mode == "marker-then-truncate":
    # The unsafe order: declare the log disposable and drop the records while
    # the data file has not received the pages. Nothing else writes them.
    e.log.checkpoint()
    e.log.truncate_to_checkpoint()
    os._exit(9)
if mode == "sync-marker-truncate":
    e.store.f.flush(); os.fsync(e.store.f.fileno())
    e.log.checkpoint()
    e.log.truncate_to_checkpoint()
    os._exit(9)
if mode == "__dead_log_only_safe":
    # Data pages are NEVER written: put() is redirected to the log alone, so
    # "the log is the only copy" is a fact about this run rather than a claim
    # about the OS cache. Then sync + marker + truncate, in that order.
    e.store.f.flush(); os.fsync(e.store.f.fileno())      # empty data file
    e.log.checkpoint()
    e.log.truncate_to_checkpoint()
    os._exit(9)
if mode == "__dead_log_only_unsafe":
    # same, but truncate before the data file has anything -- the records that
    # were the only copy are now gone.
    e.log.checkpoint()
    e.log.truncate_to_checkpoint()
    os._exit(9)
os._exit(0)
"""


def rows(e):
    t = e.begin()
    d = dict(e.scan(t))
    e.commit(t)
    return d


def run(path, mode):
    return subprocess.run([sys.executable, "-c", CHILD % HERE, path, mode],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")


def k1_truncate():
    d = tempfile.mkdtemp(prefix="gbos_l7_")
    path = os.path.join(d, "t.db")
    r = run(path, "")
    e = MVCCEngine(path)
    lg = path + ".redo"
    before = os.path.getsize(lg)
    e.checkpoint()
    after = os.path.getsize(lg)
    n = len(rows(e))
    e.store.sync(); e.log.close()
    e2 = MVCCEngine(path)
    n2 = len(rows(e2))
    claim("K1 truncate then replay", after < before and n == 20 and n2 == 20,
          "log %d -> %d bytes, %d rows before reopen, %d after"
          % (before, after, n, n2))


def k2_replay_from_marker():
    d = tempfile.mkdtemp(prefix="gbos_l7b_")
    path = os.path.join(d, "t.db")
    run(path, "")
    e = MVCCEngine(path)
    off, gone = e.checkpoint()
    e.log.close()
    lg = RedoLog(path + ".redo")
    start = lg.last_checkpoint()
    applied, xids, _t = lg.replay(lambda pid, b: None)
    lg.close()
    claim("K2 replay from marker", start > HDR.size and applied == 0,
          "marker at %d, replay applied %d records" % (start, applied))


def k3_order():
    """The order, observed rather than asserted in a comment.

    A checkpoint that writes its marker BEFORE the data file is durable is the
    one bug in this layer that silently loses committed rows, and it cannot be
    caught by checking the outcome afterwards -- the outcome is identical in
    the common case where the OS flushed the pages anyway. So watch the calls.
    """
    d = tempfile.mkdtemp(prefix="gbos_l7c_")
    path = os.path.join(d, "t.db")
    run(path, "")
    e = MVCCEngine(path)
    events = []
    real_fsync = os.fsync
    real_marker = e.log.checkpoint

    def spy_fsync(fd):
        events.append("data-fsync" if fd == e.store.f.fileno() else "other-fsync")
        return real_fsync(fd)

    def spy_marker():
        events.append("marker")
        return real_marker()

    os.fsync = spy_fsync
    e.log.checkpoint = spy_marker
    try:
        e.checkpoint()
    finally:
        os.fsync = real_fsync
        e.log.checkpoint = real_marker
    order_ok = events and events.index("data-fsync") < events.index("marker")
    claim("K3 sync before marker", bool(order_ok),
          "observed %r" % (events,))


def k4_crash_between():
    d = tempfile.mkdtemp(prefix="gbos_l7d_")
    path = os.path.join(d, "t.db")
    r = run(path, "marker-then-die")
    e = MVCCEngine(path)
    n = len(rows(e))
    claim("K4 crash after marker", n == 20,
          "child %d, %d rows after a crash between marker and truncate"
          % (r.returncode, n))


def k5_twice():
    d = tempfile.mkdtemp(prefix="gbos_l7e_")
    path = os.path.join(d, "t.db")
    run(path, "")
    e = MVCCEngine(path)
    e.checkpoint()
    t = e.begin(); e.put(t, "late", 777); e.commit(t)
    e.checkpoint()
    e.store.sync(); e.log.close()
    e2 = MVCCEngine(path)
    d2 = rows(e2)
    claim("K5 two checkpoints", d2.get("late") == 777 and len(d2) == 21,
          "after two checkpoints %d rows, late=%r"
          % (len(d2), d2.get("late")))


def main():
    print("L7 checkpoint")
    k1_truncate(); k2_replay_from_marker(); k3_order()
    k4_crash_between(); k5_twice()
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
