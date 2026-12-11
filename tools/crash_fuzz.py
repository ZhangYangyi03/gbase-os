"""Crash fuzzer: the claim is a binary invariant, so test it as one.

The engine promises exactly one thing:
    every transaction whose COMMIT was acknowledged before the crash is still
    there after recovery, and no transaction that was not acknowledged is
    half-there.

So for every crash offset -- not a sample, every single byte boundary of the
WAL -- we replay and check:

    I1  committed-before-crash  =>  value present and equal, for every key
    I2  not-committed-before    =>  key absent (or at its earlier committed value)
    I3  recovery is a function  =>  recovering twice gives the same state
    I4  no resurrection         =>  a torn tail never yields a phantom commit

If any offset breaks any of them, the offset is printed. A pass is therefore
"all N offsets held", not "it worked once".
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbos.storage import Engine, WAL, HDR  # noqa: E402


def build(path):
    """A workload whose uncommitted half CLOBBERS committed data on purpose.

    This is the asymmetry that makes the fuzz meaningful. An earlier version
    of this workload only wrote fresh keys inside the uncommitted transaction
    ("ghost*"), so redoing it produced keys nobody checked, and a mutant that
    redid *every* frame -- the classic recovery bug -- passed all 2040 cases.
    Measured, then fixed here: t3 now overwrites k3 and deletes k4, both of
    which t1 had already committed. A correct engine keeps v1-3/v1-4; one that
    redoes uncommitted work shows ghost-3 and loses k4.
    """
    e = Engine(path)
    acked = {}
    e.begin("t1")
    for i in range(5):
        e.put("t1", "k%d" % i, "v1-%d" % i)
    e.commit("t1")
    acked.update({"k%d" % i: "v1-%d" % i for i in range(5)})

    e.begin("t2")                       # committed, overwrites k0
    e.put("t2", "k0", "v2-0")
    e.put("t2", "k5", "v2-5")
    e.commit("t2")
    acked["k0"] = "v2-0"
    acked["k5"] = "v2-5"

    e.begin("t3")                       # never committed: must vanish
    for i in range(3):
        e.put("t3", "ghost%d" % i, "should-not-survive")
    e.put("t3", "k1", "clobbered")
    e.put("t3", "k3", "ghost-3")        # overwrite of committed data
    e.delete("t3", "k4")                # delete of committed data

    e.begin("t4")                       # committed, deletes k2
    e.delete("t4", "k2")
    e.commit("t4")
    acked.pop("k2", None)
    e.close()
    return acked


def state(path):
    e = Engine(path)
    e.recover()
    out = {k: e.get(k) for k in list(e.versions)}
    e.close()
    return out, e.recovered


def main():
    d = tempfile.mkdtemp(prefix="gbos_fuzz_")
    ref = os.path.join(d, "ref.wal")
    acked = build(ref)
    full = open(ref, "rb").read()
    print("workload: %d keys acked, WAL %d bytes" % (len(acked), len(full)))

    # Corruption, not just truncation. A prefix cut leaves a log whose every
    # remaining frame is intact, so a reader that skips bad frames instead of
    # stopping passes it -- measured: the "skip and continue" mutant survived
    # all 1773 truncation offsets. Real torn writes are worse than a cut: a
    # block boundary lands mid-frame and the bytes *after* it can still look
    # valid. So each offset is tested twice, clean cut and flipped byte.
    fails = []
    # A flipped or cut byte only matters if it lands inside a COMMIT frame --
    # that is the one place where "keep going past the damage" can turn a
    # transaction the client was told had failed into a durable one. Uniform
    # corruption misses it: measured, a byte-flip sweep at stride 7 did not
    # catch the skip-and-continue mutant at all. So the offsets are targeted.
    commit_spans = []
    pos = 0
    while pos < len(full):
        magic, lsn, blen, crc, _t = HDR.unpack(full[pos:pos + HDR.size])
        body = full[pos + HDR.size:pos + HDR.size + blen]
        if b'"op":4' in body:
            commit_spans.append((pos, pos + HDR.size + blen))
        pos += HDR.size + blen
    targeted = []
    for a, b in commit_spans:
        targeted += list(range(a, b))                       # every byte of every commit frame
    cases = [(cut, None) for cut in range(len(full) + 1)]
    for off in targeted:
        cases.append((off, off))
    offsets = cases
    for cut, flip in offsets:
        p = os.path.join(d, "cut.wal")
        data = bytearray(full[:cut])
        if flip is not None and cut < len(full):
            data = bytearray(full[:cut + 1])
            data[flip] ^= 0xFF
        with open(p, "wb") as f:
            f.write(bytes(data))
        try:
            got, info = state(p)
        except Exception as exc:  # noqa: BLE001 - a crash we cannot survive is a failure
            fails.append(((cut, flip), "raised %s: %s" % (type(exc).__name__, exc)))
            continue
        # I1: a key whose commit frame is inside the surviving prefix must hold
        # its acked value. Which commits survived is read from the WAL itself,
        # so the expected set is derived, not assumed.
        frames, bad = WAL.read(p)
        committed = {f["txn"] for f in frames if f["op"] == 4}
        expected = {}
        for txn in ("t1", "t2", "t4"):
            if txn not in committed:
                continue
            if txn == "t1":
                expected.update({"k%d" % i: "v1-%d" % i for i in range(5)})
            elif txn == "t2":
                expected.update({"k0": "v2-0", "k5": "v2-5"})
            elif txn == "t4":
                expected.pop("k2", None)
        for k, v in expected.items():
            if got.get(k) != v:
                fails.append(((cut, flip), "I1 %s = %r, want %r" % (k, got.get(k), v)))
        # I2: uncommitted work never appears
        for i in range(3):
            if got.get("ghost%d" % i) is not None:
                fails.append(((cut, flip), "I2 ghost%d resurrected (%r)" % (i, got.get("ghost%d" % i))))
        for bad_val in ("clobbered", "ghost-3"):
            if bad_val in got.values():
                fails.append(((cut, flip),
                              "I2 uncommitted value %r resurrected" % bad_val))
        # I2b: an uncommitted DELETE must not remove committed data. This is
        # the direction the "redo everything" bug gets wrong in the other way.
        # Guarded on t1 having survived, or every offset before t1's commit
        # would fail for the trivial reason that nothing was committed yet.
        if "t1" in committed and got.get("k4") != "v1-4":
            fails.append(((cut, flip),
                          "I2b k4 = %r, an uncommitted delete ate it" % (got.get("k4"),)))
        if got.get("k3") not in (None, "v1-3"):
            fails.append(((cut, flip), "I2b k3 = %r" % (got.get("k3"),)))
        # I3: recovery is deterministic
        got2, _ = state(p)
        if got2 != got:
            fails.append(((cut, flip), "I3 recovery not a function"))
        # I4: every surviving value must be one the workload ever wrote
        legit = set(acked.values()) | {"v1-%d" % i for i in range(5)} | {"v2-0", "v2-5"}
        for k, v in got.items():
            if v is not None and v not in legit:
                fails.append(((cut, flip), "I4 phantom value %s=%r" % (k, v)))
        if len(fails) > 12:
            break

    n = len(offsets)
    print("cases tested: %d (clean cuts + single-byte corruptions)" % n)
    if fails:
        print("FAIL %d" % len(fails))
        for (cut, flip), why in fails[:12]:
            print("  cut=%d flip=%s  %s" % (cut, flip, why))
        return 1
    print("PASS  I1..I4 held at every one of %d crash cases" % n)

    # And one end-to-end: no crash at all must equal the acknowledged state.
    final, info = state(ref)
    clean = {k: v for k, v in final.items() if v is not None}
    if clean != acked:
        print("FAIL clean replay mismatch")
        print("  got ", sorted(clean.items()))
        print("  want", sorted(acked.items()))
        return 1
    print("PASS  clean replay == acknowledged state (%d keys)" % len(clean))
    print("recovery stats:", info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
