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

## What this is not (L1 scope, superseded by the L2 section above)

The comparison with GBase 8 is narrow and honest: on this one axis -- a fuzz
suite that was proven capable of failure before the engine was called correct
-- there is something to look at. On every other axis there is not yet.

## L2: pages, a buffer pool, and a cost model that had to be fitted

    gbos/pager.py      page store (4 KiB, per-page CRC) + LRU-K buffer pool
    gbos/executor.py   nested_loop / hash / sort_merge + the cost model
    tools/bench_l2.py  three claims, each allowed to say "no"
    tools/fit2.py      fit on a train split, report on a held-out one

    $ python tools/bench_l2.py
    claim 1  LRU-K 83.9% vs LRU 82.5% hit rate (4504 accesses, 64 pages, cap 16)
    claim 2  a buffer-pool hit never reaches the disk; a torn page raises
    claim 3  cost model picked the measured winner on 7/7 shapes

A page is `pid | crc32 | body`. A checksum mismatch **raises** rather than
returning zeros: a caller that cannot tell corruption from emptiness will
carry the zeros into an answer, and that is how a wrong result looks correct.

### The cost model was wrong four times before it was right

Recording this because a cost model that is merely "reasonable" is a ranking
of guesses, and the failure mode is invisible -- it silently picks the slower
plan:

1. hand-fitted constants, no output-row term. 5/6 shapes. Picked sort_merge on
   sorted 500x500 and **lost by 1.6x**. Missing: every plan emits the same
   number of result rows and materialising them is real work.
2. `tools/calibrate_costs.py` measured per-operation nanoseconds instead of
   guessing. **Worse: 4/7.** Per-op ns do not compose into Python loop costs.
3. Non-negative least squares over a 7-feature design matrix. **Worse again:
   4/11, median error 37%.** Plain least squares had even produced a *negative*
   probe weight, i.e. a model that rewards a plan for probing less.
4. What actually worked was splitting one constant that should never have been
   shared. Emitting a result row costs 233 ns in hash and 446 ns in sort_merge
   (measured at 3000x3000, 224,598 rows; a bare tuple append is 51 ns). With
   that split plus a linear (not n log n) sort-output charge:
   **7/7 in the bench, and 5/5 on a held-out split of `fit2.py`.**

The last two numbers are the point. `fit2.py` fits `merge`, `outsort` and
`out_sm` on a TRAIN set and reports on a TEST set it never saw, because tuning
on the shapes you then report accuracy on is circular.

### What is still zero

No B-tree or any disk-resident index. Nothing is stored through the page store
yet -- the version chain is still in memory, so the buffer pool is exercised by
the bench and not by a query. No parser, no SQL, no planner above "pick a join
algorithm". No concurrency: one engine, no locks, no 2PL, no serializable
validation. Saying so is cheaper than being asked.

## L3: something actually lives in the pages

    gbos/heap.py     slotted pages -- variable-length records, stable slot ids
    gbos/btree.py    B+tree index, 291 cells per page, split on insert
    gbos/engine.py   table = heap + index over one page file
    gbos/pager.py    + per-transaction undo log and recovery
    tools/check_btree.py   grow to 20,000 keys in random order and verify
    tools/check_engine.py  index and heap must agree with each other
    tools/crash_pages.py   kill the process mid-write, 16 trials + 1 directed

    $ python tools/check_btree.py     cells/page 291, 112 pages, 20000 keys
                                      check clean, 0 misses, reopen 0 misses
    $ python tools/check_engine.py    3000 rows, verify clean, reopen clean
    $ python tools/crash_pages.py     consistent 16/16, directed mid-txn
                                      crash rolled back (recovered_pages=2)

### Where the buffer pool finally got a user

L2's pool was exercised only by a bench. Now every index descent, every heap
read and every split goes through `pool.get`, and `pool.put` is the only way a
page reaches the disk. The store counts reads and writes, so "the pool is
being used" is a number, not a claim.

### Five bugs, and what each one taught

Recording these because each was found by an invariant check rather than by
reading the code, and each had a symptom that pointed somewhere else:

1. **`open(path, "a+b")`**. In append mode CPython sends every write to the end
   of the file regardless of `seek()`. Page 0 stayed all zeros while its
   content landed at offset 4096. Valid checksums, growing file, and every read
   of page 0 returned an empty page. The lesson is not "use r+b", it is that
   the failure mode of a silent write redirect is *plausible data*, not an
   exception.
2. **A cell size that did not match its struct**. `"<qIH"` is 14 bytes; the
   page capacity was computed with 12. Capacity said 292 cells fit; the 292nd
   `pack_into` raised. Always let the struct define the size.
3. **The B+tree's first node allocated at page 0**, on top of its own root
   pointer. The first split then read metadata bytes as a node header. Page 0
   has one job and a node may never take it.
4. **A rebuild that zeroed the internal `right` pointer**, so the caller's
   `build(ents); set_right(node.right)` wrote NONE -- it read `node.right`
   after `build` had already cleared it. Passed-in state has to survive the
   rebuild that consumes it.
5. **A missing `fsync` before reopening**, in the *test*. It produced "exactly
   one key missing after reopen, at every tree size" -- which looks like a tree
   bug and was a race against the OS writeback thread. A test that reads its
   own unflushed writes is not testing durability, it is testing luck.

### The crash guarantee, stated at the strength it actually has

`tools/crash_pages.py` kills a writer at a random moment, 16 times, plus once
inside a three-row transaction after the pages reached the disk. In every case
the reopened file is at the last commit point: acknowledged rows present and
correct, unacknowledged rows either absent or correct, no torn heap/index pair.

The mechanism is a page-level undo log, and the choice is deliberate:

    a redo log needs every write to go through it plus a checkpoint protocol
    before it can be truncated; an undo log needs the old bytes of each touched
    page and gives one exact guarantee with no checkpoint at all -- roll back
    to the last commit point.

The price is stated rather than hidden: **committed work that was never fsynced
can be lost**. `commit()` fsyncs, so the window is one fsync wide, but this is
atomicity, not durability. A redo log is the next layer.

### What is still zero

No MVCC visibility (a table holds one version of each row), no concurrency
control, no redo log, no free-space map (a killed row's bytes are not
reclaimed), no parser, no SQL, no planner above "pick a join algorithm", no
B+tree delete or merge, no variable-length index keys (keys are hashed to
int64, which is a collision risk stated openly rather than papered over).

## L4-L6: versions, a read view, and a log that survives the kill

    gbos/mvcc.py    version chains on the heap + ReadView snapshots
    gbos/redo.py    page-image redo log with commit markers
    tools/check_mvcc.py     6 claims, each one a named anomaly
    tools/check_redo.py     the log on its own
    tools/check_durable.py  the assembled engine, killed mid-flight

    $ python tools/check_mvcc.py     6/6 claims hold
    $ python tools/check_redo.py     4/4 claims hold
    $ python tools/check_durable.py  4/4 claims hold

### What each claim actually is

    C1 chain grows        an update appends; the old version keeps its bytes
    C2 repeatable read    two reads in one txn agree after another commits
    C3 no lost update     a second writer raises, it does not silently win
    C4 delete visibility  a deleted row stays visible to an older snapshot
    C5 abort              an aborted txn leaves nothing behind
    C6 restart            committed versions survive; chains still decode

    E1 durability         kill after commit(), no data page fsynced, row is back
    E2 rollout            kill mid-transaction: that txn gone, earlier ones intact
    E3 snapshot           an old view keeps its value, and the value after
                          reopen is the new one
    E4 chain on disk      six versions of one key survive a reopen and still
                          resolve to the newest visible

### The chain direction, and what it costs

Index points at the OLDEST version; each version links forward to the newer one.
Chosen for the write path: an update appends a version and patches one pointer,
and the B+tree is written only when a key appears for the first time. A backward
chain would make every update rewrite the index entry.

The price, stated rather than hidden: reading a key updated N times walks N
versions, and **nothing collects dead versions yet**. A table that updates one
row a million times carries a million-version chain. That is listed as zero
below, not glossed over.

### Ordering: the bug that only a test could find

`commit()` writes the log marker and fsyncs, THEN drops the undo image. The
first version dropped the undo image first. If the marker write was lost, the
transaction had not committed but its pages could no longer be rolled back --
an acknowledged transaction that was never durable, which is the one failure a
commit protocol exists to prevent.

The same class of bug appeared twice more, in both cases where two pieces of
state had to move together:

  * `rollback()` restored the pages on disk but left the rolled-back content in
    the buffer pool, so the next read returned the aborted version. Disk right,
    answer wrong. The pool now gets told.
  * PageStore had ONE undo image, so aborting transaction B rolled back to the
    last commit, discarding transaction A's uncommitted work. A's write
    vanished with no error -- caught by a test asserting the final value was
    60 and seeing 100.

Per-xid undo images fix that and create a new question the old design dodged:
what if two live transactions write the same page? Their undo images cannot
both be right. The answer here is coarse and it is checked rather than assumed
-- a page may be claimed by one uncommitted transaction at a time, and a second
writer is refused. That is page-level write locking, adopted because per-xid
undo is not sound without it.

### xids have to survive a restart

With xids restarting at 1, a reopened table had versions written by xids 1..4
and a fresh transaction that was also xid 1. Its read view said `xmax=1`, so
every version looked like it came from the future and the reader returned the
ORIGINAL value -- committed data, four updates deep, read back as the first
write. Nothing errored. The counter now lives in the index meta page and is
bumped before each transaction starts.

### What is still zero

  * no dead-version garbage collection; chains grow without bound
  * no log checkpoint, so the redo log grows without bound and `compact()`
    raises rather than truncating records that are still the only copy
  * no row locks, only the coarse page claim described above
  * no free-space map: killed rows' bytes are never reclaimed
  * no parser, no SQL; the planner is still "pick a join algorithm"
  * no B+tree delete or merge
  * index keys are hashed to int64, and a collision raises rather than being
    resolved -- correct but limiting
