"""L3a: slotted pages. The thing L2 was missing -- somewhere for records to live.

L2 had a page store and a buffer pool with no user. This is the user: variable
length records packed into fixed size pages, addressed by (page_id, slot), with
deletes leaving a tombstone slot rather than compacting, because an MVCC reader
may still need the old bytes and compaction under a live snapshot is how version
chains get corrupted.

Layout of a page body:

    +0   u16  nslots        number of slots ever allocated
    +2   u16  free_end      offset where free space begins (grows down)
    +4   u16  live          number of live slots
    +6   ..   slot array    nslots x (u16 off, u16 len, u8 flags)
    ...       free space
    end  ..   records, packed from the end backwards

A slot with flag DEAD is a tombstone: a version no snapshot can see, but one a
chain may still point at. Slot numbers stay stable through DEAD, which is the
whole reason an index into a heap can survive MVCC.

A slot with flag FREED is different, and the difference is the point of L10:

    DEAD   the record is invisible, but its bytes are still there and a chain
           pointer into it is legitimate. Compacting it would corrupt a walk.
    FREED  gc has spliced the chain so NOTHING points here any more. The bytes
           may be handed to a new record.

The slot ID is not reused even when FREED. Reusing it would make a stale
pointer read somebody else's row -- the classic dangling-pointer bug, and one
that returns wrong data instead of an error. What gets reused is the byte
region, under a brand new slot id.

Reuse is only ever granted by Heap.free(rid), and only MVCCEngine.gc calls
that, after it has moved its chain links off the rid. A heap that reclaimed on
its own would be reclaiming space it cannot prove is unreferenced.
"""
import struct

from .pager import BODY

HDR = struct.Struct("<HHH")
SLOT = struct.Struct("<HHB")
DEAD, LIVE, FREED = 0, 1, 2
# A fragment smaller than this is not worth a 5-byte slot to remember. Chosen
# against the record header MVCC writes (a handful of u32s), not against the
# page size: a fragment that cannot hold a row is not free space, it is dust.
MIN_FRAGMENT = 24


class SlottedPage:
    __slots__ = ("buf",)

    def __init__(self, buf=None):
        self.buf = bytearray(buf if buf is not None else bytes(BODY))
        if buf is None:
            HDR.pack_into(self.buf, 0, 0, BODY, 0)

    def nslots(self):
        return HDR.unpack_from(self.buf, 0)[0]

    def live(self):
        return HDR.unpack_from(self.buf, 0)[2]

    def _free_end(self):
        return HDR.unpack_from(self.buf, 0)[1]

    def _slot(self, i):
        off = HDR.size + i * SLOT.size
        return SLOT.unpack_from(self.buf, off)

    def _set_slot(self, i, off, ln, flags):
        SLOT.pack_into(self.buf, HDR.size + i * SLOT.size, off, ln, flags)

    def free(self):
        n = self.nslots()
        return self._free_end() - (HDR.size + n * SLOT.size)

    def insert(self, rec):
        """Append a record. Returns slot id, or None if it does not fit."""
        n = self.nslots()
        ln = len(rec)
        if self.free() < ln + SLOT.size:
            return None
        newoff = self._free_end() - ln
        self.buf[newoff:newoff + ln] = rec
        self._set_slot(n, newoff, ln, LIVE)
        HDR.pack_into(self.buf, 0, n + 1, newoff, self.live() + 1)
        return n

    def read(self, slot):
        off, ln, flags = self._slot(slot)
        if flags != LIVE or ln == 0:
            return None
        return bytes(self.buf[off:off + ln])

    def update_in_place(self, slot, rec):
        """Overwrite a live slot only if the new record fits in the old bytes.
        Otherwise the caller must insert a new slot: in-place growth would move
        bytes other slots are pointing at."""
        off, ln, flags = self._slot(slot)
        if flags != LIVE or len(rec) > ln:
            return False
        self.buf[off:off + len(rec)] = rec
        if len(rec) != ln:
            self._set_slot(slot, off, len(rec), LIVE)
        return True

    def kill(self, slot):
        """Make a slot invisible but keep its length.

        The length has to survive: a FREED region is a (offset, length) pair a
        new record has to fit inside, and an earlier version zeroed the length
        here, which made every reclaimable region look 0 bytes wide.
        """
        off, ln, flags = self._slot(slot)
        if flags != LIVE:
            return False
        self._set_slot(slot, off, ln, DEAD)
        n = self.nslots()
        HDR.pack_into(self.buf, 0, n, self._free_end(), max(0, self.live() - 1))
        return True

    def release(self, slot):
        """DEAD -> FREED: the chain no longer references these bytes."""
        off, ln, flags = self._slot(slot)
        if flags != DEAD:
            return 0
        self._set_slot(slot, off, ln, FREED)
        return ln

    def reusable(self):
        """Freed regions as (offset, length), largest first.

        Recomputed from the slot array on every insert rather than kept in a
        page-level list. Cost: an O(nslots) scan, nslots <= ~340. Benefit: no
        change to the on-disk page format, so pages written by the previous
        layer still parse. That trade is taken deliberately and it is the one
        thing here that would have to change at a different scale.
        """
        out = []
        for i in range(self.nslots()):
            off, ln, flags = self._slot(i)
            if flags == FREED and ln:
                out.append((off, ln, i))
        out.sort(key=lambda t: -t[1])
        return out

    def insert_into(self, slot, rec):
        """Put rec where slot's bytes used to be, and RETIRE that slot.

        Retiring is not bookkeeping. Without it the freed slot still reads as
        FREED with a non-zero length, so `reusable()` hands the same region out
        again on the very next insert; two live slots then point at one offset
        and the newer record overwrites the older one. Observed as a hash
        "collision" between k000 and k049 -- one index entry pointing at another
        key's bytes -- and, once chains were involved, as "version chain cycles".
        Both were the same double allocation wearing two masks.
        """
        off, ln, flags = self._slot(slot)
        if flags != FREED or ln < len(rec):
            return None
        n = self.nslots()
        self.buf[off:off + len(rec)] = rec
        self._set_slot(slot, off, 0, FREED)      # consumed: no longer reusable
        self._set_slot(n, off, len(rec), LIVE)
        HDR.pack_into(self.buf, 0, n + 1, self._free_end(), self.live() + 1)
        # The tail of a partially used region is registered as its OWN freed
        # slot instead of being orphaned. No format change is needed for this --
        # a region is just (offset, length) in a slot -- so the free list is
        # the slot array itself, and it costs one 5-byte slot per fragment.
        #
        # The condition matters: registering a fragment smaller than the
        # smallest useful record would spend a slot to store nothing, and the
        # slot array grows down toward the records, so a page full of dust
        # fragments would run out of slot space before it ran out of bytes.
        tail = ln - len(rec)
        if tail >= MIN_FRAGMENT and self.free() >= SLOT.size:
            t = self.nslots()
            self._set_slot(t, off + len(rec), tail, FREED)
            HDR.pack_into(self.buf, 0, t + 1, self._free_end(), self.live())
        return n

    def free_bytes(self):
        """What a new record of any size up to this can be placed here."""
        tail = self.free()
        for off, ln, _i in self.reusable():
            tail = max(tail, ln)
        return tail


class Heap:
    """Records across pages, addressed by RID = (page_id, slot)."""

    def __init__(self, store, pool, first_free=0):
        self.store = store
        self.pool = pool
        # The LAST page is where the next insert goes. Without this, reopening
        # a file started at page first_free and every subsequent insert went to
        # page 0 -- which then reported full because page 0 really was full.
        # The store knows how many pages exist; the heap has to ask it.
        self._start = first_free
        self.np = store.npages()
        self._last = self.np - 1
        self._space = {}          # page_id -> free bytes, popped on write

    def _page(self, pid):
        return SlottedPage(bytes(self.pool.get(pid)))

    def _find_region(self, ln):
        """(page_id, slot) of the smallest freed region that can host `ln`.

        The search order deliberately skips the newest page first: a freed
        region there is about to be adjacent to the append point, and best-fit
        across the file is what keeps an old page from staying half empty
        forever.
        """
        best = None
        for pid in range(self._start, self.store.npages()):
            page = self._page(pid)
            for off, size, slot in page.reusable():
                if size >= ln and (best is None or size < best[2]):
                    best = (pid, slot, size)
                    break
        return None if best is None else (best[0], best[1])

    def _last_page_id(self):
        """Highest page id this heap owns. It must be *asked of the store* every
        time, not cached. The counter was the bug: alloc() writes page ids
        through a path that can create a page while the heap's cached counter
        still says "no pages yet", and the next insert then wrote into page 0
        with a fresh header -- wiping every record already there."""
        if self._last >= self._start:
            return self._last
        cur = self.store.npages() - 1
        if cur >= self._start:
            self._last = cur
        return self._last

    def alloc_page(self):
        """A page is initialised BEFORE its id is handed to the pool, and the id
        comes back from the store -- not from a counter. An earlier version kept
        its own counter and trusted it; on reopening a file the counter started
        at the caller's guess and the second insert landed on a byte offset
        inside page 0. The store is the authority on how many pages exist."""
        page = SlottedPage()
        pid = self.store.alloc(bytes(page.buf))
        self.pool.put(pid, bytes(page.buf))
        self.np = self.store.npages()
        return pid

    def live_records(self):
        """Count of live slots across every page. Exposed so a test can assert
        that gc returned bytes to the page rather than merely shortening a
        chain of pointers."""
        total = 0
        for pid in range(self._start, self.store.npages()):
            total += self._page(pid).live()
        return total

    def insert(self, rec):
        # Best-fit into an already-freed region anywhere in the file, before
        # appending. Without this the heap only ever grew: gc shortened version
        # chains and the pages stayed full of unreachable bytes, so a table that
        # delete-and-inserted forever grew without bound. That was the honest
        # "no free-space map" line in the README, and this is the map.
        hit = self._find_region(len(rec))
        if hit is not None:
            pid, oslot = hit
            page = self._page(pid)
            slot = page.insert_into(oslot, rec)
            if slot is not None:
                self.pool.put(pid, bytes(page.buf))
                self._space.pop(pid, None)
                self._last = max(self._last, pid)
                return (pid, slot)
        last = self._last_page_id()
        if last >= self._start:
            page = self._page(last)
            slot = page.insert(rec)
            if slot is not None:
                self.pool.put(last, bytes(page.buf))
                self._space.pop(last, None)
                return (last, slot)
        pid = self.alloc_page()
        self._last = pid
        page = self._page(pid)
        slot = page.insert(rec)
        if slot is None:
            raise ValueError("record %d bytes does not fit one page" % len(rec))
        self.pool.put(pid, bytes(page.buf))
        return (pid, slot)

    def read(self, rid):
        pid, slot = rid
        return self._page(pid).read(slot)

    def kill(self, rid):
        pid, slot = rid
        page = self._page(pid)
        ok = page.kill(slot)
        self.pool.put(pid, bytes(page.buf))
        return ok

    def free(self, rid):
        """Hand a dead version's bytes back. Called by gc AFTER splicing, and
        the ordering is the safety argument: release before splice would leave a
        chain pointing into bytes a new record could occupy."""
        pid, slot = rid
        page = self._page(pid)
        n = page.release(slot)
        if n:
            self.pool.put(pid, bytes(page.buf))
            self._space.pop(pid, None)
        return n

    def scan(self):
        for pid in range(self._start, self.np):
            page = self._page(pid)
            for slot in range(page.nslots()):
                rec = page.read(slot)
                if rec is not None:
                    yield (pid, slot), rec
