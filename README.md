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

### L10: freed space comes back, and the splice that had to come first

L8's own README said the honest thing about it: gc reclaimed versions and the
bytes stayed where they were, so a table that delete-and-inserts forever grew
forever. This layer hands the bytes back.

    S1 file plateaus        300 update cycles: page count 3, 3, 3, 3, 3, 3
    S2 no dangling read     4 reclaimed slot ids, 0 still readable
    S3 splice before free   40 keys x 6 gc rounds, 0 wrong
    S4 reuse is real        reusable bytes 3858 -> 2928 after 30 inserts
    S5 across restart       50 keys, consistency clean after reopen
    S6 fragment reuse       tail of a partly used region becomes its own freed
                            slot: 8 small rows land in 1 big one's space, file
                            does not grow

Two bugs fell out of this, and both were the kind that returns a wrong answer
instead of an error.

The first: gc removed versions from a chain and never wrote the survivor's
`nxt` pointer. `_versions()` stops at the first record it cannot read, so a hole
in the middle SILENTLY TRUNCATED the walk and handed the reader the newest value
*behind* the hole -- a stale read with no exception. The splice now happens
before anything is killed, and the bytes are released last, because releasing a
region a surviving chain still walks through is how a new record lands inside an
old row.

The second: a freed slot kept a non-zero length, so `reusable()` handed the same
byte region out on the next insert. Two live slots pointed at one offset and the
newer record overwrote the older. It presented as "hash collision: key k000 and
k049 share index key" and, once chains were involved, as "version chain cycles"
-- one double-allocation wearing two masks. A consumed region now retires its
slot id; the region is reused under a NEW slot id, never the old one, because a
stale pointer reading somebody else's row is worse than an error.

Leftover bytes inside a partially used region are registered as their own freed
slot when they are at least 24 bytes. That needs no format change -- a region is
just (offset, length) in a slot -- so the free list IS the slot array, at one
5-byte slot per fragment. Fragments below the threshold are dropped on purpose:
spending a slot to remember dust would fill the slot array (which grows down
toward the records) before the page ran out of bytes.

### L11: deleting from the index

    D1 delete works        every key removed individually, search returns None
    D2 neighbours intact   delete a leaf's first key, neighbours still resolve
    D3 separator repaired  leaf first key 202 -> 203, parent separator now 203
    D4 all removed         400 keys gone one at a time, nothing left
    D5 bulk then reopen    10,000 of 20,000 deleted, reopen exact
    D6 merge reclaims      delete 19,000 of 20,000: 97 pages go on the free
                           list, the surviving 1,000 keys are exact
    D7 borrow not merge     a pair too big for one page is rotated, 0 keys lost
    D8 merge then reopen    1,000 keys after reopen, check clean

L11 shipped without a merge and said so. L11b has it, and the order inside a
delete is the whole argument: repair the separator FIRST (correctness -- a
separator naming a dead key routes the search into the wrong leaf), merge SECOND
(space), free the page THIRD (a page still pointed at by a parent is not free).

The merge threshold is 40% of capacity, not half. At half a tree merges on one
delete and splits on the next insert, which is worse than a page three-quarters
empty. Merging is about reclaiming pages, not about full ones.

Freed page ids go in a sidecar `.free` file, because the page format has no
header slot to spare and inventing one would break every file already written.
`alloc()` never hands out an id at or beyond the end of the file, even if the
list names one: a list file that outlived its data file would otherwise put a
new page in the middle of a live one.

The bug this layer cost the most: ROTATION IS MIRRORED, and copying one
direction into the other produced a tree whose pages each looked well formed
while key order across them reversed -- "page 1: keys not ascending", scan
returning 399, 398, 397 after 146 deletes. And the separator between a leaf pair
is the RIGHT leaf's first key; the code had `short` and `donor` swapped there
and every leaf renamed itself to its neighbour's first key. Both were found by
reading a 400-key tree page by page, not by staring at the merge code.

The separator repair is the real fix. `search()` descends by comparing against
separators, so a separator naming a key that no longer exists routes a lookup
into the wrong leaf. Deleting the first key of a leaf without updating its
parent leaves the tree returning the right answer for the deleted key (None) and
the wrong one for the key next to it.

### L12: SQL, bounded and said so

    SELECT a.k, b.v FROM a JOIN b ON a.k = b.k ORDER BY b.v DESC LIMIT 3
    SELECT COUNT(*) FROM a

    CREATE TABLE t (k, v)                    -- no types; a value is a u32
    INSERT INTO t VALUES 1, 10, 2, 20
    SELECT * FROM t
    SELECT v FROM t WHERE k = 5
    UPDATE t SET v = 99 WHERE k = 5
    DELETE FROM t WHERE k = 1
    BEGIN / COMMIT / ROLLBACK / CHECKPOINT / GC

    Q1 insert and scan     numeric key order, not string order ([1, 9, 10])
    Q2 point lookup        WHERE k = 5 returns exactly one row
    Q3 update              updated=1, value 77
    Q4 delete              neighbours left, sorter still sorted
    Q5 syntax refused      5/5 malformed statements, each with an offset
    Q6 autocommit aborts   a failed statement leaves nothing behind
    Q7 explicit txn        ROLLBACK discards, COMMIT keeps
    Q8 two tables          keys do not leak between tables
    Q9 restart             50 rows survive close and reopen
    Q10 join               two tables joined on k, both sides projected
    Q11 join plan          400 x 20 picks hash at 843 (nested_loop 8371,
                           sort_merge 880) -- the model's numbers, printed
    Q12 count              COUNT(*) is the row count
    Q13 order and limit    ORDER BY k DESC LIMIT 3 = [5, 4, 3]
    Q14 join miss refused  3/3 unknown-column statements refused with a list
                           of the columns that do exist

The join is not a new join: it is L2's `executor.choose()` called with the true
sizes and the true sortedness, and the plan it names is the plan that runs. A
wrong plan therefore shows up as a wrong PLAN (printed, with every candidate's
cost) and never as a wrong ANSWER. That is the one thing worth inheriting from
L2, and it is inherited rather than re-decided by habit.

Projection rules, stated because a join makes them visible:

  * the bare `k` and `v` after a JOIN are the FROM-clause-first table's, so
    `SELECT *` means what it meant without a join
  * both sides are also kept under their REAL table names -- the first version
    hard-coded `a.k`/`b.k` and failed on `users.k`, which is the shortest proof
    that an alias is not a name
  * an unknown column is an error listing the columns that do exist, never a
    NULL, because a NULL is how a typo gets into a report

Not here and not claimed: GROUP BY, expressions, strings as values, NULL,
user-declared indexes, more than two tables per join, non-equi joins.

Three refusals worth naming, because a parser that fills in what you meant is a
parser that hides typos:

  * `SELECT FROM t` was ACCEPTED by the first version -- the column list became
    optional as soon as the next word happened to be FROM, so it silently
    supplied `*` for a statement the user got wrong. It is now an error with an
    offset.
  * the unknown-statement message listed `from, into, set, values, where` as
    things you could start a statement with. Statement keywords and reserved
    words are now two sets.
  * `DELETE` and `UPDATE` without `WHERE` are refused rather than read as "all
    rows". A scan-and-write-everything loop inside one transaction is a
    different operation and deserves to be asked for.

The planner is one line of honesty: there is exactly one access path, the index
on the key, so planning is deciding whether the WHERE clause can use it.
`SELECT *` is a scan and `WHERE k = 5` is a point lookup. A cost comparison
between one option is decoration.

Keys are `table \x00 %010d` -- zero padded, because without it `10` sorts before
`9` and a scan comes back shuffled in a way that reads like a sort bug.

### L13: two processes, one file

    P1 second refused     a real child process opens the same file, gets refused
    P2 released on close  after close, a child opens fine
    P3 not wedged         the refusal leaves the holder working
    P4 different files    two processes, two files, both fine
    P5 lock is separate   the data file is not the lock target

Two processes on one page file is not a slow case, it is a corruption case: each
has its own buffer pool (dirty pages invisible to the other) and its own undo
image (a rollback writes stale pages over the other's commits). The lock is a
refusal, not a queue -- a queue would need a scheduler and a timeout.

A sidecar `.lock` file, not the data file. On Windows `msvcrt.locking` locks a
byte RANGE from the current position, and page writes seek all over the file, so
locking the data file means the protection moves or breaks every time a write
happens -- exactly when it is needed. The sidecar is locked once at open and
never seeked.

The lock is dropped in `close()`, not in `__del__`. A file that refuses to reopen
until the garbage collector runs looks permanently wedged to the next process,
and the symptom is that process's crash rather than this one's.

There is no shared-read mode. A reader would still need the pool and the undo
image to be coherent, and that is the corruption this exists to prevent.

### What is still zero

  * no per-key dirty list, so gc scans the whole table
  * no shared read locks, no lock escalation, no lock timeout
  * no blocking wait -- a conflict is a refusal, not a queue
  * no free list inside a page: a partially used freed region orphans its tail
  * no online rebalance scheduling: a merge runs inside the delete that caused
    it, one level at a time, up to 12 rounds
  * no JOIN, ORDER BY, GROUP BY, expressions, strings, NULL, user indexes
  * index keys hash to int64; a collision raises rather than resolving
  * one writer process. The lock makes a second one refuse; it does not make it
    work. Shared access needs a lock manager outside the process

### How to see it

    python tools/demo.py script     the scripted walkthrough
    python tools/demo.py            a prompt: gbos> SELECT * FROM t

    16 verification scripts, every one green:

        crash_fuzz  bench_l2  _smoke_heap  check_btree  check_engine
        crash_pages  check_mvcc  check_redo  check_durable  check_checkpoint
        check_gc  check_locks  check_space  check_delete  check_sql
        check_proclock
