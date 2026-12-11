# gbase-os

An engine built to be judged on one question: **does its durability invariant
hold under an injected crash at an arbitrary byte offset?**

Not "is the feature list complete". GBase 8 already has a complete feature
list. The only thing worth building against it is a claim it does not make and
cannot make cheaply: a crash suite that can be shown to fail.

## What exists (L1)

    gbos/storage.py     WAL + MVCC version chains + recovery
    tools/crash_fuzz.py the invariant checker: 2,223 crash cases

    WAL       frame = magic | lsn | len | crc32 | txn | body.
              fsync on every append. A frame is valid only if complete AND
              the CRC holds; the first bad frame ENDS the log. Skipping a bad
              frame is the classic way to resurrect a transaction the client
              was told had failed.
    MVCC      per-key version chain, each version stamped xmin/xmax.
              Visibility is a snapshot test over the committed set -- no
              locks, so a reader never blocks a writer.
    Recovery  committed work is redone, uncommitted work is not applied at
              all. The version chain is built after the boundary is known,
              never during parsing.

## The four invariants

    I1  committed before the crash  => value present and equal after recovery
    I2  not committed before crash  => absent, or at its earlier committed value
    I2b an uncommitted DELETE       => must not remove committed data
    I3  recovery is a function      => recovering twice gives one state
    I4  no phantom values           => every surviving value was actually written

## Measured

    $ python tools/crash_fuzz.py
    workload: 5 keys acked, WAL 1955 bytes
    cases tested: 2223 (clean cuts + single-byte corruptions)
    PASS  I1..I4 held at every one of 2223 crash cases
    PASS  clean replay == acknowledged state (5 keys)
    recovery stats: {'frames': 21, 'bad_tail': 0, 'committed': 3,
                     'undone_writes': 6, 'keys': 6}

The corruption offsets are not sampled uniformly. They are computed: the fuzzer
walks the WAL, finds every COMMIT frame, and flips **every byte of every COMMIT
frame**, because that is the only place where "keep going past the damage" can
turn a failed transaction into a durable one.

## The fuzz suite had to fail first, three times

A crash suite that cannot fail is worse than no suite, so each version was
mutation-tested. The first three versions were all found to be toothless:

    1. truncation-only (1,773 cut offsets)
       The "skip the bad frame and continue" mutant passed all 1,773.
       Reason: a prefix cut leaves every surviving frame intact, so there is
       nothing to skip.

    2. uniform byte-flip sweep, stride 7
       The same mutant passed again. The damage almost never landed inside a
       COMMIT frame, and the mutant only misbehaves there.

    3. targeted COMMIT-frame corruption (2,040 cases) -- still passed
       because the workload's uncommitted transaction only wrote fresh keys
       ("ghost*") that no assertion inspected. So the classic "redo the
       uncommitted write" bug was invisible.

Fix for 3: the uncommitted transaction now **clobbers committed data** --
it overwrites k3 (committed by t1) and deletes k4 (committed by t1). With that
change the suite bites:

    mutant "commit what was never committed"  -> FAIL 13/2223  (caught)
    mutant "skip the bad frame"               -> FAIL          (caught)
    mutant "redo every parsed frame"          -> PASS          (equivalent:
        the extra versions carry an xmin that is not in the committed set, so
        snapshot visibility still hides them; the delete's xmax is equally
        invisible. Not a hole -- a mutant that changes the implementation
        without changing the observable state, which is what a correct
        redo-with-visibility design should do.)

## What this is not

It is not a database. There is no disk-resident page store, no buffer pool, no
optimizer, no cost model, no join algorithms, no SQL. Those are the next layers
and the README says so rather than implying otherwise.

The comparison with GBase 8 is narrow and honest: on this one axis -- a fuzz
suite that was proven capable of failure before the engine was called correct
-- there is something to look at. On every other axis there is not yet.
