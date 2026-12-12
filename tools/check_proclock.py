"""L13 checks: two processes, one file.

The claim is a refusal, and refusals are the easiest thing to fake: a lock that
is never contested "works" in every single-process test. So this test always
starts a second, real process and asks it to open the same file.

  P1 second process refused   a child opens the same file, gets StoreLocked
  P2 lock released on close   after the parent closes, a child opens fine
  P3 no lock in the child     the child's refusal does not wedge the file
  P4 different files          two processes on two files both work
  P5 lock file is separate    the data file itself is not the lock target
                              (which is what makes page writes safe)
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from gbos.mvcc import MVCCEngine  # noqa: E402
from gbos.pager import StoreLocked  # noqa: E402

results = []


def claim(name, ok, detail=""):
    results.append((name, ok))
    print("  %-26s %s  %s" % (name, "PASS" if ok else "FAIL", detail))


CHILD = r"""
import sys
sys.path.insert(0, %r)
from gbos.pager import PageStore, StoreLocked
path = sys.argv[1]
try:
    st = PageStore(path)
    print("OPENED")
    st.close()
except StoreLocked as exc:
    print("LOCKED")
except Exception as exc:
    print("OTHER:%%s:%%s" %% (type(exc).__name__, exc))
"""


def run_child(path):
    r = subprocess.run([sys.executable, "-c", CHILD % HERE, path],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "NO-OUTPUT"


def p1_second_refused():
    d = tempfile.mkdtemp(prefix="gbos_lock_")
    path = os.path.join(d, "t.db")
    e = MVCCEngine(path)
    t = e.begin(); e.put(t, "k", 1); e.commit(t)
    out = run_child(path)
    claim("P1 second refused", out == "LOCKED", "child said %r" % (out,))
    e.store.close()                 # releases the sidecar lock
    return path


def p2_released(path):
    out = run_child(path)
    claim("P2 released on close", out == "OPENED", "child said %r" % (out,))


def p3_not_wedged(path):
    # p2's child opened and closed the file, so this must still be openable
    e = MVCCEngine(path)
    t = e.begin(); v = e.get(t, "k"); e.commit(t)
    out = run_child(path)
    claim("P3 not wedged", v == 1 and out == "LOCKED",
          "parent read %r, child %r" % (v, out))
    e.store.close()


def p4_different_files():
    d = tempfile.mkdtemp(prefix="gbos_lock4_")
    a, b = os.path.join(d, "a.db"), os.path.join(d, "b.db")
    ea = MVCCEngine(a)
    child = subprocess.run([sys.executable, "-c", CHILD % HERE, b],
                           capture_output=True, text=True, encoding="utf-8")
    claim("P4 different files", child.stdout.strip() == "OPENED",
          "child on a second file said %r" % (child.stdout.strip(),))
    ea.store.close()


def p5_lock_is_separate():
    """The lock must be a sidecar, not the data file. If it were the data file,
    the byte-range lock would be moved or dropped by page seeks -- and the
    protection would vanish exactly when a write happened, which is when it is
    needed."""
    d = tempfile.mkdtemp(prefix="gbos_lock5_")
    path = os.path.join(d, "t.db")
    e = MVCCEngine(path)
    t = e.begin(); e.put(t, "k", 7); e.commit(t)
    side = path + ".lock"
    exists = os.path.exists(side)
    out = run_child(path)                       # still refused while held
    claim("P5 lock is separate", exists and out == "LOCKED",
          "sidecar %s exists=%s, child %r"
          % (os.path.basename(side), exists, out))
    e.store.close()


def main():
    print("L13 cross-process lock")
    path = p1_second_refused()
    p2_released(path)
    p3_not_wedged(path)
    p4_different_files()
    p5_lock_is_separate()
    ok = sum(1 for _n, o in results if o)
    print()
    print("  %d/%d claims hold" % (ok, len(results)))
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
