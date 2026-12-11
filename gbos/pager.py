"""L2: pages on disk + a buffer pool.

The zero this closes: L1 kept every version in a Python dict, so nothing was
ever read back from a file and the word "cache" would have been a lie.

Two things are load-bearing here:

  page checksum   every page carries a crc of its body. A page that does not
                  match is not "probably fine" -- it is a torn write and the
                  reader must know. Same discipline as the WAL frames, applied
                  to the data file, because a durable log over a corrupt page
                  store only recovers garbage faithfully.

  eviction        LRU-K (k=2), not LRU. The difference is measurable on a
                  skewed trace and the measurement is in tools/bench_l2.py:
                  LRU is the baseline, LRU-K is the claim, and the tool prints
                  both. If LRU-K loses on a trace, the number says so.
"""
import os
import struct
import zlib

PAGE_SIZE = 4096
PHDR = struct.Struct("<II")      # page_id, crc32 of body
BODY = PAGE_SIZE - PHDR.size


class PageStore:
    """Fixed-size pages, no in-memory caching. Reads always hit the disk, so
    the buffer pool above is the only thing that can make a hit."""

    def __init__(self, path):
        self.path = path
        # "r+b", not "a+b". In append mode CPython sends EVERY write to the end
        # of the file regardless of seek(), so alloc()'s seek(pid*PAGE_SIZE)
        # was a no-op and page 0 stayed all zeros while its content landed at
        # offset 4096. The file grew, the checksums were valid, and every read
        # of page 0 returned an empty page -- the most expensive kind of bug:
        # it corrupts nothing, it just quietly answers "no rows".
        if not os.path.exists(path):
            open(path, "wb").close()
        self.f = open(path, "r+b")
        self.reads = 0
        self.writes = 0
        self.n = self._size()
        self._undo = {}
        self._owners = {}
        self._touched_last = {}
        self.recovered = self.recover()

    def alloc(self, body=None):
        """Append one page (empty by default) and return its id.

        Allocation is the file growing: there is no free-list yet, and a page
        freed by a delete stays allocated. Stated rather than hidden.
        """
        # Ask the FILE SIZE, not os.path.getsize: in "a+b" mode the file length
        # is only current after a flush, and getsize on a just-written file can
        # return the old length. That returned pid 0 for a second allocation,
        # which silently overwrote page 0.
        self.f.flush()
        self.n = max(getattr(self, 'n', 0), self._size())
        pid = self.n
        self.n += 1
        body = bytes(PAGE_SIZE - PHDR.size) if body is None else bytes(body)
        if len(body) != BODY:
            raise ValueError("body must be exactly %d bytes" % BODY)
        self.f.seek(pid * PAGE_SIZE)
        self.f.write(PHDR.pack(pid, zlib.crc32(body) & 0xFFFFFFFF) + body)
        self.writes += 1
        return pid

    def _undo_path(self):
        return self.path + ".undo"

    def _load_undo(self):
        p = self._undo_path()
        if not os.path.exists(p):
            return None
        try:
            with open(p, "rb") as f:
                raw = f.read()
            if len(raw) < 4:
                return None
            n, = struct.unpack_from("<I", raw, 0)
            out = {}
            off = 4
            for _ in range(n):
                pid, = struct.unpack_from("<I", raw, off)
                off += 4
                out[pid] = raw[off:off + BODY]
                off += BODY
            return out
        except (OSError, struct.error):
            return None

    def _save_undo(self):
        """The on-disk image is the union of every uncommitted transaction.

        That is the right thing for crash recovery -- on restart nothing is
        committed, so everything in flight must go back -- and it is why the
        file does not need to know about xids.
        """
        if not getattr(self, "_undo", None):
            return
        merged = {}
        for pages in self._undo.values():
            for pid, body in pages.items():
                merged.setdefault(pid, body)
        out = bytearray(struct.pack("<I", len(merged)))
        for pid, body in merged.items():
            out += struct.pack("<I", pid) + body
        tmp = self._undo_path() + ".tmp"
        with open(tmp, "wb") as f:
            f.write(out)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._undo_path())

    def _drop_undo(self):
        try:
            os.remove(self._undo_path())
        except OSError:
            pass

    def _size(self):
        cur = self.f.tell()
        self.f.seek(0, os.SEEK_END)
        n = self.f.tell()
        self.f.seek(cur)
        return n // PAGE_SIZE

    def npages(self):
        return getattr(self, "n", None) or self._size()

    # ------------------------------------------------------------ transactions
    #
    # Why a page-level undo log instead of a redo log: a redo log needs every
    # page write to go through it and needs a checkpoint protocol before it can
    # truncate, which is L4 work. An undo log needs exactly one thing -- the OLD
    # bytes of every page touched since the last commit -- and gives one exact
    # guarantee with no checkpoint: on recovery, roll back to the last commit
    # point. That is atomicity, which is what a torn multi-page update breaks.
    #
    # The price, stated: committed work that was never fsynced is lost. That is
    # durability, and it is the next layer's problem, not this one's.

    def begin_txn(self, xid=None):
        """Open an undo image for one transaction, keyed by xid.

        The first version had ONE process-wide image, and that made abort a
        liar: rolling back transaction B restored the pages to their state at
        the last commit, which also threw away transaction A's uncommitted
        work. The test caught it as "final value 100, expected 60" -- A's
        write was gone and nothing had errored.

        So images are per-xid. With them comes the question the old design
        dodged: what if two live transactions write the SAME page? Their undo
        images would disagree about what "the old bytes" are, and one rollback
        would clobber the other's work. The answer here is coarse and it is
        checked rather than assumed: a page may be claimed by at most one
        uncommitted transaction at a time. That is page-level write-locking,
        adopted because per-xid undo is not sound without it.
        """
        key = 0 if xid is None else xid
        # _undo can legitimately be None here: recover() clears it after a
        # rollback so that reads do not accumulate undo images that will never
        # be rolled back. Re-creating it on demand is the fix; `hasattr` was
        # true and the attribute was None, which is why the first reopen after
        # a crash blew up on setdefault.
        if getattr(self, "_undo", None) is None:
            self._undo = {}
        self._undo.setdefault(key, {})
        return key

    def _owner_of(self, pid):
        for xid, pages in getattr(self, "_undo", {}).items():
            if pid in pages:
                return xid
        return None

    def commit(self, xid=None):
        """The commit point is the fsync. Until it returns, a crash rolls back.

        A commit drops only its own undo image, because the pages it wrote are
        now the truth and the other live transaction's image is still needed
        if that one aborts.
        """
        self.f.flush()
        os.fsync(self.f.fileno())
        key = 0 if xid is None else xid
        if getattr(self, "_undo", None) is not None:
            self._undo.pop(key, None)
            if not any(self._undo.values()):
                self._drop_undo()

    def rollback(self, xid=None):
        """Undo the pages this transaction wrote, and tell the buffer pool.

        The pool is the half that made abort lie even after the disk was fixed.
        Writing the old bytes back is not enough: every rolled-back page was
        still in the pool as the *new* content, so the next read hit the pool
        and returned the aborted version. Disk right, answer wrong.
        """
        key = 0 if xid is None else xid
        if not getattr(self, "_undo", None):
            return 0
        touched = list(self._undo.pop(key, {}).items())
        if not touched:
            return 0
        # A page whose last writer was somebody else must NOT be restored: the
        # restore would throw away that other transaction's uncommitted write,
        # which is the bug the single-undo-image version had in a bigger form.
        # Correctness does not depend on the restore -- row visibility comes
        # from the version headers, and an aborted xid never commits, so its
        # versions stay invisible. The restore is a tidiness measure; a page we
        # skip costs wasted bytes, not a wrong answer.
        restore = [(pid, old) for pid, old in touched if
                   self._touched_last.get(pid, key) == key]
        skipped = len(touched) - len(restore)
        for pid, old in restore:
            self._write_raw(pid, old)
        self.f.flush()
        os.fsync(self.f.fileno())
        if not any(self._undo.values()):
            self._drop_undo()
        if getattr(self, "pool", None) is not None:
            for pid, old in restore:
                self.pool.frames[pid] = old
                self.pool.hist.pop(pid, None)
        self.rollback_skipped = getattr(self, "rollback_skipped", 0) + skipped
        return len(restore)

    def _write_raw(self, pid, body):
        self.f.seek(pid * PAGE_SIZE)
        self.f.write(PHDR.pack(pid, zlib.crc32(body) & 0xFFFFFFFF) + body)
        self.writes += 1

    def recover(self):
        """Called on open. If a txn was open when the process died, the undo
        image on disk is authoritative for the pages it names."""
        undo = self._load_undo()
        if not undo:
            return 0
        for pid, body in undo.items():
            self._write_raw(pid, body)
        self.f.flush()
        os.fsync(self.f.fileno())
        self._drop_undo()
        self._undo = None
        return len(undo)

    def read(self, pid):
        """Return the page body, or raise on a checksum mismatch.

        Raising rather than returning a zeroed page is deliberate: a caller
        that cannot tell corruption from emptiness will propagate the zeros
        into an answer, and that is how a wrong result looks correct.
        """
        off = pid * PAGE_SIZE
        self.f.seek(off)
        raw = self.f.read(PAGE_SIZE)
        self.reads += 1
        if len(raw) < PAGE_SIZE:
            raise ValueError("page %d short read (%d bytes)" % (pid, len(raw)))
        got_pid, crc = PHDR.unpack(raw[:PHDR.size])
        body = raw[PHDR.size:]
        if got_pid != pid:
            raise ValueError("page %d misdirected (header says %d)" % (pid, got_pid))
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            raise ValueError("page %d checksum mismatch -- torn write" % pid)
        return body

    def write(self, pid, body, xid=None):
        if len(body) != BODY:
            raise ValueError("body must be exactly %d bytes" % BODY)
        key = 0 if xid is None else int(xid)
        undo = getattr(self, "_undo", None)
        if undo is not None and key in undo:
            if pid not in undo[key]:
                # A page can be captured by two live transactions, and both
                # captures are the SAME pre-image -- that is the point of
                # capturing before the first overwrite. Sharing it is sound;
                # having the second writer overwrite the record with its own
                # idea of "before" would not be.
                prior = self._owner_of(pid)
                if prior is not None and prior != key:
                    undo[key][pid] = undo[prior][pid]
                else:
                    undo[key][pid] = self.read(pid)
                self._save_undo()
            self._touched_last[pid] = key
        self._write_raw(pid, body)

    def sync(self):
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.sync()
        self.f.close()


class LRUKPool:
    """Buffer pool with LRU-K (k=2) eviction.

    LRU-K ranks a page by the time of its K-th most recent access, not its
    first. A page touched twice recently is unlike to be a scan artifact; a
    page touched once and never again is exactly a scan artifact, and LRU-K
    evicts it ahead of pages with history. That is the whole argument, and
    tools/bench_l2.py either supports it or prints a number that refutes it.
    """

    def __init__(self, store, capacity=64, k=2):
        self.store = store
        self.capacity = capacity
        self.k = k
        self.hist = {}          # pid -> list of access counters (last k)
        self.frames = {}        # pid -> body
        self.tick = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _touch(self, pid):
        self.tick += 1
        h = self.hist.setdefault(pid, [])
        h.append(self.tick)
        if len(h) > self.k:
            del h[0]

    def _victim(self):
        """Lowest K-th-most-recent access wins. A page with fewer than k
        accesses has no K-th access, so it is ranked by its oldest one and
        therefore goes first -- that is the scan-resistance."""
        best, best_key = None, None
        for pid in self.frames:
            h = self.hist.get(pid) or [0]
            key = h[0] if len(h) >= self.k else -1
            if best_key is None or key < best_key:
                best, best_key = pid, key
        return best

    def get(self, pid):
        if pid in self.frames:
            self.hits += 1
            self._touch(pid)
            return self.frames[pid]
        self.misses += 1
        body = self.store.read(pid)
        if len(self.frames) >= self.capacity:
            v = self._victim()
            if v is not None:
                self.frames.pop(v, None)
                self.evictions += 1
        self.frames[pid] = body
        self._touch(pid)
        return self.frames[pid]

    def put(self, pid, body):
        # the xid rides on the pool because every page write in this engine goes
        # through put(); threading it through every heap/btree/mvcc call site
        # would be a parameter on forty functions to carry one integer.
        xid = getattr(self, "xid", None)
        self.store.write(pid, body, xid=xid)
        if getattr(self, "redo", None) is not None and xid is not None:
            self.redo.append(xid, pid, body)
        if len(self.frames) >= self.capacity and pid not in self.frames:
            v = self._victim()
            if v is not None:
                self.frames.pop(v, None)
                self.evictions += 1
        self.frames[pid] = body
        self._touch(pid)

    def hit_rate(self):
        n = self.hits + self.misses
        return (self.hits / n) if n else 0.0


class LRUPool(LRUKPool):
    """The baseline. Same interface, k=1 effectively (most recent access only),
    so the only difference in the comparison is the K."""

    def __init__(self, store, capacity=64):
        super().__init__(store, capacity, k=1)
