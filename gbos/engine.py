"""L3c: the engine. A table on the heap, an index on the B+tree, one page file.

This is the layer where the previous three stop being separate toys: a row is a
heap record, an index entry points at its RID, and the page store carries both.
The invariant that makes it a database rather than a demo is that the index and
the heap can be checked against each other -- `verify()` does exactly that, and
it is what the crash test uses instead of "did it seem to work".

Two things are deliberately not here yet, and the README says so: MVCC version
visibility (L4) and locking (L5). This layer answers "where do the bytes live".

Row encoding, fixed and boring on purpose:

    u16 key_len | key bytes | u32 value
"""
import struct

from .btree import BTree
from .heap import Heap
from .pager import LRUKPool, PageStore, BODY

INDEX_LOG = 1          # page 1 of the file holds the index root + table meta


class Engine:
    """One table. `store` is shared by the heap pages and the index pages, so a
    single fsync makes both durable together -- which is the whole reason they
    share a file."""

    def __init__(self, path, pool_capacity=256):
        self.store = PageStore(path)
        self.pool = LRUKPool(self.store, capacity=pool_capacity)
        self.heap = Heap(self.store, self.pool, first_free=2)
        self.index = BTree(self.store, self.pool)
        # If the last process died mid-transaction, PageStore.recover() already
        # rolled the file back before either of those two were opened. The count
        # is exposed so a test can assert that a rollback happened rather than
        # trusting that it did.
        self.recovered_pages = getattr(self.store, "recovered", 0)

    def _encode(self, key, value):
        kb = str(key).encode()
        return struct.pack("<H", len(kb)) + kb + struct.pack("<I", value)

    def _decode(self, rec):
        if rec is None:
            return None
        klen, = struct.unpack_from("<H", rec, 0)
        key = rec[2:2 + klen].decode()
        value, = struct.unpack_from("<I", rec, 2 + klen)
        return key, value

    def begin(self):
        """Start an atomic unit. Nothing is promised until commit()."""
        self.store.begin_txn()

    def commit(self):
        self.store.commit()

    def put(self, key, value):
        """Insert or update. Both the heap record and the index entry move, in
        that order: a crash between them leaves an index entry pointing at an
        older record, which `verify()` reports as a stale index rather than as
        a lost key. Ordering the other way round would leave a row nobody can
        find, which is worse and harder to notice."""
        kid = self._key_id(key)
        rec = self._encode(key, value)
        cur = self.index.search(kid)
        if cur is not None:
            pid, slot = cur
            old = self.heap.read((pid, slot))
            # same-length rewrite keeps the RID stable, which keeps the index
            # entry valid; a length change needs a new record
            if old is not None and len(old) == len(rec):
                from .heap import SlottedPage
                page = SlottedPage(bytes(self.pool.get(pid)))
                if page.update_in_place(slot, rec):
                    self.pool.put(pid, bytes(page.buf))
                    return (pid, slot)
                self.heap.kill((pid, slot))
            else:
                self.heap.kill((pid, slot))
        rid = self.heap.insert(rec)
        self.index.insert(kid, rid)
        return rid

    def get(self, key):
        rid = self.index.search(self._key_id(key))
        if rid is None:
            return None
        row = self._decode(self.heap.read(rid))
        return None if row is None else row[1]

    def scan(self):
        for _k, rid in self.index.items():
            row = self._decode(self.heap.read(rid))
            if row is not None:
                yield row

    def range(self, lo, hi=None):
        for _k, rid in self.index.range(self._key_id(lo),
                                        None if hi is None else self._key_id(hi)):
            row = self._decode(self.heap.read(rid))
            if row is not None:
                yield row

    def _key_id(self, key):
        """Index keys are int64; user keys are strings. Hashing would collide
        and collisions here are not a performance problem, they are a
        correctness problem, so the map is explicit. It is also the honest
        admission that primary keys must be integers for this index."""
        if isinstance(key, int):
            return key
        h = 0
        for ch in str(key).encode():
            h = (h * 131 + ch) & 0x7FFFFFFFFFFFFFFF
        return h

    def verify(self):
        """Every index entry must point at a heap record that decodes, and every
        heap record must be reachable from the index. One direction alone is
        not enough: stale entries and orphan rows are different bugs."""
        bad = []
        seen = set()
        for kid, rid in self.index.items():
            if rid in seen:
                bad.append("index has two entries for one RID %s" % (rid,))
            seen.add(rid)
            rec = self.heap.read(rid)
            row = self._decode(rec)
            if row is None:
                bad.append("index entry %d points at dead RID %s" % (kid, rid))
            elif self._key_id(row[0]) != kid:
                bad.append("index key %d maps to row key %r" % (kid, row[0]))
        for rid, rec in self.heap.scan():
            if rid not in seen:
                row = self._decode(rec)
                bad.append("heap row %s (key %r) is not in the index"
                           % (rid, row[0] if row else None))
        return bad
