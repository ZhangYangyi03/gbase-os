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

A slot with len=0 and flag DEAD is a tombstone: the space is not reclaimed, so
slot numbers stay stable and an index entry pointing at slot 7 keeps pointing at
the same *thing* even after 7 is overwritten by a new version of the same key.
That stability is the whole reason an index into a heap can survive MVCC.
"""
import struct

from .pager import BODY

HDR = struct.Struct("<HHH")
SLOT = struct.Struct("<HHB")
DEAD, LIVE = 0, 1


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
        off, ln, flags = self._slot(slot)
        if flags != LIVE:
            return False
        self._set_slot(slot, off, 0, DEAD)
        n = self.nslots()
        HDR.pack_into(self.buf, 0, n, self._free_end(), max(0, self.live() - 1))
        return True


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

    def _page(self, pid):
        return SlottedPage(bytes(self.pool.get(pid)))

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
        last = self._last_page_id()
        if last >= self._start:
            page = self._page(last)
            slot = page.insert(rec)
            if slot is not None:
                self.pool.put(last, bytes(page.buf))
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

    def scan(self):
        for pid in range(self._start, self.np):
            page = self._page(pid)
            for slot in range(page.nslots()):
                rec = page.read(slot)
                if rec is not None:
                    yield (pid, slot), rec
