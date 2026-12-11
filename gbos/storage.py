"""gbase-os L1: the durable core.

Three pieces, each with the property that makes it hard:
  WAL      every mutation is a frame with a CRC, a page, an LSN and a txn id.
           A frame is not valid until it is fully written, so a torn tail is
           DROPPED rather than half-applied. That is the only rule that matters
           on recovery and the one most homegrown engines get wrong.
  MVCC     a version chain per key, each version stamped with xmin (creator)
           and xmax (deleter). Visibility is a snapshot test, never a lock.
           This is what lets a reader and a writer touch the same row.
  RECOVERY analysis -> redo -> undo, ARIES order. Committed transactions are
           redone; uncommitted ones are undone; the boundary is the last frame
           whose CRC holds.

Why this shape: the assertion is not "it runs", it is "an invariant holds under
an injected crash at an arbitrary byte offset". So every frame is self-checking
and recovery never trusts the tail.
"""
import os
import struct
import zlib
import json

MAGIC = b"GBOS"
HDR = struct.Struct("<4sQII32s")  # magic, lsn, len, crc, txn(hex-truncated)

OP_BEGIN, OP_PUT, OP_DEL, OP_COMMIT, OP_ABORT = 1, 2, 3, 4, 5


class WAL:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "ab+")

    def close(self):
        self.f.close()

    def append(self, lsn, op, txn, key=None, val=None):
        body = json.dumps({"op": op, "txn": txn, "k": key, "v": val},
                          ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        crc = zlib.crc32(body) & 0xFFFFFFFF
        self.f.write(HDR.pack(MAGIC, lsn, len(body), crc, txn.encode()[:32].ljust(32, b"\0")) + body)
        self.f.flush()
        os.fsync(self.f.fileno())
        return lsn

    @staticmethod
    def read(path):
        """Every intact frame, in order. A frame whose magic, length or CRC is
        wrong ends the log -- we stop, we do not skip and we do not guess.

        Stopping (rather than skipping) is the whole point: a torn write can
        leave a plausible-looking length in a half-written header, and skipping
        it would resurrect a transaction the client was told had failed.
        """
        frames, bad = [], 0
        if not os.path.exists(path):
            return frames, bad
        with open(path, "rb") as f:
            while True:
                head = f.read(HDR.size)
                if len(head) < HDR.size:
                    break
                magic, lsn, blen, crc, _txn = HDR.unpack(head)
                if magic != MAGIC or blen <= 0 or blen > 1 << 20:
                    bad += 1
                    break
                body = f.read(blen)
                if len(body) < blen or (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                    bad += 1
                    break
                rec = json.loads(body.decode("utf-8"))
                rec["lsn"] = lsn
                frames.append(rec)
        return frames, bad


class Engine:
    """One engine, one WAL, one in-memory version chain per key.

    Everything durable is derived by replaying the WAL; the in-memory map is a
    cache of that derivation, not a second source of truth. That asymmetry is
    why recovery is a replay and not a merge.
    """

    def __init__(self, wal_path):
        self.wal = WAL(wal_path)
        self.wal_path = wal_path
        self.versions = {}      # key -> list of {xmin, xmax, val, lsn}
        self.txns = {}          # txn -> {"state": "open"|"committed"|"aborted", "writes": [lsn]}
        self.committed = set()
        self.lsn = 0
        self.recovered = None

    # ---------------------------------------------------------------- recovery
    def recover(self):
        frames, bad = WAL.read(self.wal_path)
        self.versions, self.txns, self.committed = {}, {}, set()
        committed_after = set()
        for fr in frames:
            self.lsn = max(self.lsn, fr["lsn"] + 1)
            op, txn = fr["op"], fr["txn"]
            if op == OP_BEGIN:
                self.txns[txn] = {"state": "open", "writes": []}
            elif op == OP_PUT:
                self.txns.setdefault(txn, {"state": "open", "writes": []})["writes"].append(fr)
            elif op == OP_DEL:
                self.txns.setdefault(txn, {"state": "open", "writes": []})["writes"].append(fr)
            elif op == OP_COMMIT:
                self.txns.setdefault(txn, {"state": "open", "writes": []})["state"] = "committed"
                self.committed.add(txn)
        # redo only committed work; undo (skip) everything else. Undo here is a
        # no-op precisely because nothing uncommitted was ever applied -- the
        # version chain is built after the boundary is known, not during parsing.
        undone = 0
        for txn, t in self.txns.items():
            if t["state"] != "committed":
                undone += len(t["writes"])
                continue
            for fr in t["writes"]:
                self._apply(fr["k"], fr["v"] if fr["op"] == OP_PUT else None, txn, fr["lsn"])
        self.recovered = {"frames": len(frames), "bad_tail": bad,
                          "committed": len(self.committed), "undone_writes": undone,
                          "keys": len(self.versions)}
        return self.recovered

    def _apply(self, key, val, txn, lsn):
        chain = self.versions.setdefault(key, [])
        if val is None:
            if chain and chain[-1]["xmax"] is None:
                chain[-1]["xmax"] = txn
                chain[-1]["delsn"] = lsn
        else:
            if chain and chain[-1]["xmax"] is None:
                chain[-1]["xmax"] = txn
                chain[-1]["delsn"] = lsn
            chain.append({"xmin": txn, "xmax": None, "val": val, "lsn": lsn})

    def _next(self):
        self.lsn += 1
        return self.lsn

    # ---------------------------------------------------------------- txns
    def begin(self, txn):
        self.wal.append(self._next(), OP_BEGIN, txn)
        self.txns[txn] = {"state": "open", "writes": []}
        return txn

    def put(self, txn, key, val):
        lsn = self.wal.append(self._next(), OP_PUT, txn, key, val)
        self.txns.setdefault(txn, {"state": "open", "writes": []})["writes"].append(
            {"op": OP_PUT, "txn": txn, "k": key, "v": val, "lsn": lsn})
        return lsn

    def delete(self, txn, key):
        lsn = self.wal.append(self._next(), OP_DEL, txn, key, None)
        self.txns.setdefault(txn, {"state": "open", "writes": []})["writes"].append(
            {"op": OP_DEL, "txn": txn, "k": key, "v": None, "lsn": lsn})
        return lsn

    def commit(self, txn):
        """The commit point. Everything before the returned LSN is durable and
        will survive a crash; everything after it may vanish. This is the only
        promise the engine makes and the crash fuzzer tests exactly it."""
        lsn = self.wal.append(self._next(), OP_COMMIT, txn)
        t = self.txns.setdefault(txn, {"state": "open", "writes": []})
        t["state"] = "committed"
        self.committed.add(txn)
        for fr in t["writes"]:
            self._apply(fr["k"], fr["v"] if fr["op"] == OP_PUT else None, txn, fr["lsn"])
        return lsn

    def abort(self, txn):
        lsn = self.wal.append(self._next(), OP_ABORT, txn)
        self.txns.setdefault(txn, {"state": "open", "writes": []})["state"] = "aborted"
        return lsn

    # ---------------------------------------------------------------- MVCC reads
    def snapshot(self):
        return frozenset(self.committed)

    def get(self, key, snap=None):
        """Read the version visible to a snapshot.

        A version is visible when its creator committed inside the snapshot and
        no deleter committed inside it. Uncommitted creators are simply not in
        `committed`, so a writer in flight is invisible -- no lock, no blocking.
        """
        snap = self.snapshot() if snap is None else snap
        for ver in reversed(self.versions.get(key, [])):
            if ver["xmin"] not in snap:
                continue
            if ver["xmax"] is not None and ver["xmax"] in snap:
                continue
            return ver["val"]
        return None

    def close(self):
        self.wal.close()
