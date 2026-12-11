"""L3d: crash injection, and the invariant that must survive.

The guarantee being tested is the one the code can actually make:

    a row is acknowledged only after commit(); a crash at ANY other moment
    leaves the file at the last commit point. A reader either sees the last
    acknowledged state or an explicit error -- never a wrong value.

That is atomicity, not durability. Committed work that was never fsynced can
still be lost (the commit itself fsyncs, so this is a narrow window), and
nothing here claims otherwise.

Method: a child process commits rows one at a time and records each
acknowledgement AFTER the commit returns, so "acked" and "committed" cannot
disagree in the child's favour. The parent kills it at a random moment,
reopens, and checks every acknowledged row. A row that was never acknowledged
may be absent, but if it is present it must be correct.
"""
import os
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r"""
import os, sys
sys.path.insert(0, %r)
from gbos.engine import Engine
path, count, ackfile = sys.argv[1], int(sys.argv[2]), sys.argv[3]
e = Engine(path)
for i in range(count):
    e.begin()
    e.put("k%%05d" %% i, i)
    e.commit()                       # durable AND atomic before we say so
    with open(ackfile, "w") as f:    # only now is it acknowledged
        f.write(str(i))
os._exit(0)
"""


def one_trial(seed, count=150):
    d = tempfile.mkdtemp(prefix="gbos_crash_")
    path = os.path.join(d, "t.db")
    ack = os.path.join(d, "ack")
    rng = random.Random(seed)
    p = subprocess.Popen([sys.executable, "-c", CHILD % HERE, path, str(count), ack],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    time.sleep(rng.uniform(0.15, 1.2))
    p.kill()
    p.wait()
    acked = -1
    if os.path.exists(ack) and os.path.getsize(ack):
        try:
            acked = int(open(ack).read().strip() or -1)
        except ValueError:
            acked = -1
    sys.path.insert(0, HERE)
    from gbos.engine import Engine
    verdict, detail = "consistent", ""
    try:
        e = Engine(path)
        for i in range(acked + 1):
            got = e.get("k%05d" % i)
            if got != i:
                verdict, detail = "silent-wrong", (
                    "acked row k%05d read back %r, expected %r" % (i, got, i))
                break
        else:
            for i in range(acked + 1, count):
                got = e.get("k%05d" % i)
                if got is not None and got != i:
                    verdict, detail = "silent-wrong", (
                        "unacked row k%05d read back %r" % (i, got))
                    break
        if verdict == "consistent":
            v = e.verify()
            if v:
                verdict, detail = "silent-wrong", "verify: " + str(v[:2])
    except (ValueError, OSError) as exc:
        verdict, detail = "detected", "%s: %s" % (type(exc).__name__, exc)
    except Exception as exc:                       # noqa: BLE001
        verdict, detail = "detected", "%s: %s" % (type(exc).__name__, exc)
    return verdict, acked, detail


# ---------------------------------------------------------------------------
# A directed case, because the random kills above mostly land between commits
# (a txn is a few page writes, the gap between them is microseconds of Python).
# This one makes the crash happen INSIDE a multi-page update on purpose: three
# rows are written under one txn, the file is fsynced mid-way, then the process
# dies. Without the undo log this leaves the heap and the index disagreeing.
DIRECTED = r"""
import os, sys
sys.path.insert(0, %r)
from gbos.engine import Engine
path = sys.argv[1]
e = Engine(path)
e.begin()
e.put("a", 1); e.put("b", 2); e.put("c", 3)
e.store.f.flush(); os.fsync(e.store.f.fileno())   # pages reach the disk...
os._exit(9)                                       # ...and then we die
"""


def directed():
    d = tempfile.mkdtemp(prefix="gbos_directed_")
    path = os.path.join(d, "t.db")
    sys.path.insert(0, HERE)
    from gbos.engine import Engine
    e0 = Engine(path)
    e0.begin(); e0.put("seed", 0); e0.commit()
    e0.store.sync()
    e0.store.close()
    r = subprocess.run([sys.executable, "-c", DIRECTED % HERE, path],
                       capture_output=True, text=True)
    if r.returncode not in (9,):
        print("  directed: child did not exit as planned (%d): %s"
              % (r.returncode, r.stderr[-300:]))
        return False
    e = Engine(path)
    state = {k: v for k, v in e.scan()}
    ok = (state == {"seed": 0})
    print("  directed: after a mid-txn crash the table is %r (expected {'seed': 0})"
          % state)
    print("  directed: recovered_pages=%d, verify=%s"
          % (getattr(e, "recovered_pages", 0), e.verify()[:2] or "clean"))
    return ok and not e.verify()


def main(trials=16):
    import collections
    tally = collections.Counter()
    fails = []
    for seed in range(trials):
        v, acked, detail = one_trial(seed)
        tally[v] += 1
        if v == "silent-wrong":
            fails.append((seed, acked, detail))
        print("  trial %2d  acked=%-4d  %-13s %s" % (seed, acked, v, detail))
    print()
    for k in ("consistent", "detected", "silent-wrong"):
        if tally[k]:
            print("  %-13s %d/%d" % (k, tally[k], trials))
    print()
    if fails:
        print("FAIL  %d trial(s) returned wrong bytes as if right" % len(fails))
        return 1
    d_ok = directed()
    print()
    if not d_ok:
        print("FAIL  the directed mid-transaction crash left a torn table")
        return 1
    print("PASS  every trial either read back the acknowledged state or errored")
    print("      (detected = the reader was told, which is the acceptable answer,")
    print("       not a pass pretending the crash did not happen)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
