"""L4: MVCC -- versions on pages, and a read view that decides what you see.

The engine stops having "a row" and starts having "the versions of a row".
Three things have to hold together, or this is a cache with extra steps:

  1 every version carries (xmin, xmax): who wrote it, who deleted it
  2 a reader holds a snapshot and sees exactly the versions committed before
    that snapshot -- not "whatever is newest on the page"
  3 an update does not overwrite. It writes a NEW version and marks the old
    one's xmax. A reader holding an older snapshot keeps seeing the old bytes.

Record layout, all fixed width in the header so that patching xmax or the chain
link on an existing version is a same-length in-place rewrite:

    +0   u8   flags      1 = written by a committed txn
    +1   u32  xmin
    +5   u32  xmax       0 = not deleted
    +9   u32  nxt_page   next (newer) version, 0xFFFFFFFF = end of chain
    +13  u16  nxt_slot
    +15  u16  key_len
    +17  ..   key bytes
    ...  u32  value

Because every version of one key has the same key length and the value is a
fixed u32, every version of a key is byte-identical in length. That is what
makes in-place patching safe, and it is a deliberate consequence of pinning the
value type rather than an accident.

Chain direction: **index -> oldest -> newer -> newest**. The reason is the write
path: with a forward chain an update appends a version and patches one pointer,
and the index is written only when a key appears for the first time. A backward
chain would make every update rewrite the B+tree entry. The cost is stated
openly: reading a key updated N times walks N versions, and nothing here
collects dead ones yet.
"""
import os
import struct

from .btree import BTree
from .heap import Heap, SlottedPage
from .pager import LRUKPool, PageStore
from .redo import RedoLog

COMMITTED = 1
HDRLEN = 17
NONE_PAGE = 0xFFFFFFFF
HDR = struct.Struct("<BIIIHH")     # flags, xmin, xmax, nxt_page, nxt_slot, klen
NXT = struct.Struct("<IH")


class SerializationError(Exception):
    """Two writers touched the same key and the second one's view no longer
    matched reality. Raising is the point: the alternative is to overwrite and
    have the first writer's work vanish with no error anywhere."""


class ReadView:
    __slots__ = ("xmax", "active", "owner")

    def __init__(self, xmax, active, owner):
        self.xmax = xmax
        self.active = frozenset(active)
        self.owner = owner

    def sees(self, xmin, xdel):
        """Is version (xmin, xdel) visible to this snapshot?

        xmin: visible if its writer committed before my snapshot and was not
              still running when I took it.
        xdel: still visible if its deleter had not committed by my snapshot --
              a delete I cannot see is a delete that has not happened.
        """
        if xmin == self.owner:
            mine = True
        else:
            mine = xmin < self.xmax and xmin not in self.active
        if not mine:
            return False
        if xdel == 0:
            return True
        if xdel == self.owner:
            return False
        return not (xdel < self.xmax and xdel not in self.active)

    def __repr__(self):
        return "<ReadView xmax=%d active=%s owner=%d>" % (
            self.xmax, sorted(self.active), self.owner)


class Tx:
    __slots__ = ("xid", "view", "done", "_eng")

    def __init__(self, xid, view, eng):
        self.xid, self.view, self.done, self._eng = xid, view, False, eng

    def __repr__(self):
        return "<Tx %d %r%s>" % (self.xid, self.view, " done" if self.done else "")


class MVCCEngine:
    def __init__(self, path, pool_capacity=256, redo=True):
        self.store = PageStore(path)
        self.pool = LRUKPool(self.store, capacity=pool_capacity)
        self.store.pool = self.pool      # rollback has to reach into the pool
        # The redo log is optional so that the L3/L4 tests keep exercising the
        # undo-only path -- those two paths have different failure modes and
        # testing only the newer one would leave the older one unmeasured.
        self._log_xid = None
        self.log = RedoLog(path + ".redo") if redo else None
        self.pool.redo = self.log
        if self.log is not None:
            self.replayed = self._recover_redo()
        else:
            self.replayed = (0, [], None)
        self.heap = Heap(self.store, self.pool, first_free=2)
        self.index = BTree(self.store, self.pool)
        self.recovered_pages = getattr(self.store, "recovered", 0)
        self._active = set()
        self._next_xid = self._load_xid()
        # A restart forgets which xids were in flight. Replaying the committed
        # set from disk is L5 work; for now the honest statement is that xids
        # are per-process, and tests that span a restart start a fresh one.
        self._committed = set()

    # ------------------------------------------------------------ transactions
    def _recover_redo(self):
        """Replay committed transactions before anything else touches the file.

        Order matters: the undo image (from a crash mid-transaction) is applied
        by PageStore.__init__ first, then redo replay puts back what committed.
        Doing it the other way round would let a stale undo image overwrite a
        committed page -- and the row would vanish with no error.
        """
        done = []

        def write(pid, body):
            self.store._write_raw(pid, body)
            self.pool.frames[pid] = body

        n, xids, torn = self.log.replay(write)
        if n:
            self.store.f.flush()
            os.fsync(self.store.f.fileno())
        return (n, xids, torn)

    def _log_page(self, pid, body):
        if self.log is not None and self._log_xid is not None:
            self.log.append(self._log_xid, pid, body)

    def _load_xid(self):
        """Transaction ids have to survive a restart, and this is why.

        With xids reset to 1 each run, a reopened table had versions written by
        xids 1..4 and a fresh txn that was also xid 1. Its read view said
        "xmax=1", so every version with xmin >= 1 looked like the future and
        the reader returned the OLDEST version -- committed data, four updates
        deep, read back as the original value. Nothing errored.

        The counter lives in the index meta page at offset 4; the B+tree root
        is the u32 at offset 0.
        """
        raw = self.store.read(0)
        cur, = struct.unpack_from("<I", raw, 4)
        if cur == 0 or cur == NONE_PAGE:
            return 1
        return cur

    def _save_xid(self, xid):
        raw = bytearray(self.store.read(0))
        struct.pack_into("<I", raw, 4, xid)
        self.pool.put(0, bytes(raw))

    def begin(self):
        """Open a transaction and take its snapshot NOW. Taking it lazily on
        first read would let one txn have two different snapshots depending on
        statement order, which is the very anomaly a snapshot exists to stop."""
        xid = self._next_xid
        self._next_xid += 1
        self._save_xid(self._next_xid)
        view = ReadView(xid, set(self._active), xid)
        self._active.add(xid)
        self.store.begin_txn(xid)
        return Tx(xid, view, self)

    def _use(self, tx):
        """Every page write while this txn is live must be attributed to it, or
        its undo image stays empty and its abort undoes nothing."""
        self.pool.xid = tx.xid
        self._log_xid = tx.xid

    def commit(self, tx):
        """The durability point is the log's fsync, not the data file's.

        Undo image dropped only after the log marker is durable: if the marker
        write is lost, the transaction did not commit and its pages must roll
        back. Doing it in the other order is the classic "acknowledged a
        transaction that was never durable".
        """
        if tx.done:
            raise RuntimeError("transaction already closed")
        self.pool.xid = tx.xid
        self._log_xid = tx.xid
        if self.log is not None:
            self.log.commit(tx.xid)
        self.store.commit(tx.xid)
        self.pool.xid = None
        self._log_xid = None
        self._active.discard(tx.xid)
        self._committed.add(tx.xid)
        tx.done = True

    def abort(self, tx):
        if tx.done:
            raise RuntimeError("transaction already closed")
        self.pool.xid = tx.xid
        n = self.store.rollback(tx.xid)
        self.pool.xid = None
        self._active.discard(tx.xid)
        tx.done = True

    # ---------------------------------------------------------------- encoding
    def _enc(self, xmin, xmax, key, value, nxt=(NONE_PAGE, 0), flags=COMMITTED):
        kb = str(key).encode()
        return (HDR.pack(flags, xmin, xmax, nxt[0], nxt[1], len(kb))
                + kb + struct.pack("<I", value))

    def _dec(self, rec):
        if rec is None or len(rec) < HDRLEN:
            return None
        flags, xmin, xmax, np, ns, klen = HDR.unpack_from(rec, 0)
        if len(rec) < HDRLEN + klen + 4:
            return None
        key = rec[HDRLEN:HDRLEN + klen].decode(errors="replace")
        value, = struct.unpack_from("<I", rec, HDRLEN + klen)
        return {"flags": flags, "xmin": xmin, "xmax": xmax,
                "key": key, "value": value, "nxt": (np, ns),
                "end": np == NONE_PAGE}

    def _key_id(self, key):
        if isinstance(key, int):
            return key
        h = 0
        for ch in str(key).encode():
            h = (h * 131 + ch) & 0x7FFFFFFFFFFFFFFF
        return h

    # ------------------------------------------------------------ page helpers
    def _patch(self, rid, rec):
        """In-place rewrite of a fixed-length version record."""
        pid, slot = rid
        page = SlottedPage(bytes(self.pool.get(pid)))
        if not page.update_in_place(slot, rec):
            raise SerializationError(
                "version %s cannot be patched in place (len %d)"
                % (rid, len(rec)))
        self.pool.put(pid, bytes(page.buf))

    def _link(self, rid, nxt):
        """Point an existing version at a newer one."""
        pid, slot = rid
        page = SlottedPage(bytes(self.pool.get(pid)))
        rec = page.read(slot)
        if rec is None:
            raise SerializationError("cannot link a dead version %s" % (rid,))
        rec = rec[:9] + NXT.pack(*nxt) + rec[15:]
        page.update_in_place(slot, rec)
        self.pool.put(pid, bytes(page.buf))

    # ------------------------------------------------------------------- walk
    def _versions(self, head):
        """Yield (rid, version) from oldest to newest, following the chain.

        A visited set bounds the walk: a chain is data on disk, and a corrupted
        or cyclic chain must surface as an error rather than an infinite loop
        inside a read."""
        rid = head
        seen = set()
        while rid is not None and rid not in seen:
            seen.add(rid)
            v = self._dec(self.heap.read(rid))
            if v is None:
                return
            yield rid, v
            rid = None if v["end"] else v["nxt"]
        if rid is not None:
            raise SerializationError("version chain cycles at %s" % (rid,))

    def _newest(self, head):
        last = None
        for rid, v in self._versions(head):
            last = (rid, v)
        return last

    def _visible(self, head, tx):
        best = None
        for rid, v in self._versions(head):
            if not v["flags"]:
                continue
            if tx.view.sees(v["xmin"], v["xmax"]):
                if best is None or v["xmin"] >= best[1]["xmin"]:
                    best = (rid, v)
        return best

    # ------------------------------------------------------------------- write
    def put(self, tx, key, value):
        if tx.done:
            raise RuntimeError("transaction already closed")
        self._use(tx)
        kid = self._key_id(key)
        head = self.index.search(kid)
        if head is None:
            rid = self.heap.insert(self._enc(tx.xid, 0, key, value))
            self.index.insert(kid, rid)
            return rid
        newest = self._newest(head)
        if newest is None:
            rid = self.heap.insert(self._enc(tx.xid, 0, key, value))
            self.index.insert(kid, rid)
            return rid
        nrid, nv = newest
        if nv["key"] != key:
            raise SerializationError(
                "hash collision: key %r and %r share index key %d"
                % (key, nv["key"], kid))
        if nv["xmin"] == tx.xid:
            # my own uncommitted version: rewrite it rather than stacking
            # invisible versions nobody will ever read
            self._patch(nrid, self._enc(tx.xid, 0, key, value, nv["nxt"]))
            return nrid
        if nv["xmin"] != tx.xid and nv["xmin"] in self._active:
            # The newest version was written by a transaction that has not
            # committed. Stacking my version on top of it means my new value
            # would be reachable only through a version that may yet vanish.
            # This is the case a "look at xmax" check misses entirely, because
            # an uncommitted writer's own version has xmax = 0.
            raise SerializationError(
                "write conflict on %r: newest version %s is from in-flight "
                "xid %d" % (key, nrid, nv["xmin"]))
        if nv["xmax"] != 0 and nv["xmax"] != tx.xid:
            # Somebody else has already marked the newest version deleted and
            # has not committed yet. Whether *I* can see their delete is beside
            # the point: appending on top of it is the lost update, and the
            # first version I would stack on would belong to a transaction
            # that may still abort. The check that matters is "is the newest
            # version's deleter still running", not "does my snapshot show the
            # delete" -- an earlier version asked the latter and let the
            # double write through.
            if nv["xmax"] in self._active:
                raise SerializationError(
                    "write conflict on %r: version %s already deleted by "
                    "in-flight xid %d" % (key, nrid, nv["xmax"]))
            if not tx.view.sees(nv["xmin"], nv["xmax"]):
                raise SerializationError(
                    "write conflict on %r: version %s was deleted by xid %d "
                    "after my snapshot" % (key, nrid, nv["xmax"]))
        # mark the old version deleted by me, then append the new one
        self._patch(nrid, self._enc(nv["xmin"], tx.xid, nv["key"], nv["value"],
                                    nv["nxt"], nv["flags"]))
        rid = self.heap.insert(self._enc(tx.xid, 0, key, value))
        self._link(nrid, rid)
        return rid

    def delete(self, tx, key):
        if tx.done:
            raise RuntimeError("transaction already closed")
        self._use(tx)
        kid = self._key_id(key)
        head = self.index.search(kid)
        if head is None:
            return False
        vis = self._visible(head, tx)
        if vis is None:
            return False
        rid, v = vis
        self._patch(rid, self._enc(v["xmin"], tx.xid, v["key"], v["value"],
                                   v["nxt"], v["flags"]))
        return True

    # -------------------------------------------------------------------- read
    def get(self, tx, key):
        self._use(tx)
        kid = self._key_id(key)
        head = self.index.search(kid)
        if head is None:
            return None
        vis = self._visible(head, tx)
        return None if vis is None else vis[1]["value"]

    def scan(self, tx):
        self._use(tx)
        rows = {}
        for _kid, head in self.index.items():
            for _rid, v in self._versions(head):
                if not v["flags"] or not tx.view.sees(v["xmin"], v["xmax"]):
                    continue
                cur = rows.get(v["key"])
                if cur is None or v["xmin"] >= cur["xmin"]:
                    rows[v["key"]] = v
        for k in sorted(rows):
            yield k, rows[k]["value"]

    def chain_len(self, key):
        """How many versions one key carries. Exposed so the test can assert
        that an update really appended rather than overwrote."""
        kid = self._key_id(key)
        head = self.index.search(kid)
        return 0 if head is None else sum(1 for _ in self._versions(head))


def check_consistency(eng):
    """Every index entry must decode as a version chain, and every visible
    version's key must hash back to the index key it was found under."""
    bad = []
    for kid, head in eng.index.items():
        try:
            n = 0
            for _rid, v in eng._versions(head):
                n += 1
                if eng._key_id(v["key"]) != kid:
                    bad.append("index %d holds key %r" % (kid, v["key"]))
            if n == 0:
                bad.append("index %d points at an unreadable chain" % kid)
        except SerializationError as exc:
            bad.append(str(exc))
    return bad
