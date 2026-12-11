"""L5: a redo log. L3 gave atomicity (undo to the last commit point); this
gives durability -- a commit that returned is still there after a crash.

The two are different promises and the difference is not academic:

    undo only    crash between commit()'s fsync and the OS writing the data
                 pages loses a committed transaction. The engine comes back
                 consistent and *shorter*, with no way to tell.
    undo + redo  commit() fsyncs the LOG, not the data pages. Recovery replays
                 the log. A committed transaction that had not reached the data
                 file is reconstructed.

Format, one record per page image, because this engine's unit of coherence is
a page:

    12-byte file header:  b"GLOG" | u32 version
    record:  u32 len | u32 crc | u32 xid | u32 pid | body
             crc covers xid|pid|body, so a torn tail record fails its crc
             and recovery stops there -- a half-written record at the end is
             exactly what a crash mid-append leaves.

    commit marker: u32 len=0 | u32 crc | u32 xid
             a transaction is durable only once its marker is on a page that
             was fsynced. Records before the last marker for that xid are
             replayed; records after it are discarded.

Recovery rule, and it is one line: replay every transaction that has a commit
marker, in the order the markers appear, and discard everything else. Undo is
not needed for redo-logged pages -- a page image in the log is the whole page,
so replay is idempotent and order-preserving.

What this deliberately does NOT do: checkpointing. The log grows without bound
and is only truncated by an explicit compact(). Saying that plainly is cheaper
than pretending a bounded log exists. Checkpointing is the next layer and it is
listed as zero in the README.
"""
import os
import struct
import zlib

MAGIC = b"GLOG"
VERSION = 1
HDR = struct.Struct("<4sI")
REC = struct.Struct("<III")          # crc, xid, pid
COMMIT_LEN = 0


class RedoLog:
    def __init__(self, path, fsync=True):
        self.path = path
        self.fsync = fsync
        new = not os.path.exists(path) or os.path.getsize(path) < HDR.size
        self.f = open(path, "r+b" if not new else "w+b")
        if new:
            self.f.write(HDR.pack(MAGIC, VERSION))
            self.f.flush()
            os.fsync(self.f.fileno())
        else:
            self.f.seek(0)
            magic, ver = HDR.unpack(self.f.read(HDR.size))
            if magic != MAGIC:
                raise ValueError("%s is not a redo log (magic %r)"
                                 % (path, magic))
            if ver != VERSION:
                raise ValueError("redo log version %d, expected %d"
                                 % (ver, VERSION))
        self.appends = 0
        self.bytes = os.path.getsize(path)

    # ------------------------------------------------------------------ append
    def append(self, xid, pid, body):
        crc = zlib.crc32(body) ^ zlib.crc32(struct.pack("<II", xid, pid))
        head = REC.pack(crc & 0xFFFFFFFF, xid, pid)
        rec = struct.pack("<I", len(head) + len(body)) + head + body
        self.f.seek(0, os.SEEK_END)
        self.f.write(rec)
        self.appends += 1
        self.bytes += len(rec)

    def commit(self, xid):
        """The durability point. Everything before this marker replays; it is
        the caller's job not to return to the user until this returns."""
        crc = zlib.crc32(struct.pack("<I", xid))
        rec = (struct.pack("<I", COMMIT_LEN)
               + REC.pack(crc & 0xFFFFFFFF, xid, 0))
        self.f.seek(0, os.SEEK_END)
        self.f.write(rec)
        if self.fsync:
            self.f.flush()
            os.fsync(self.f.fileno())
        self.appends += 1
        self.bytes += len(rec)

    # ----------------------------------------------------------------- recover
    def scan(self):
        """Yield ("page", xid, pid, body) and ("commit", xid, None, None).

        A record whose length or crc does not check out ends the scan: that is
        a torn tail, and continuing past it would replay garbage. Reporting the
        point of the tear is how a test can tell "clean end" from "the file was
        cut", which are the same bytes to a naive reader.
        """
        self.f.seek(HDR.size)
        raw = self.f.read()
        off = 0
        torn = None
        while off + 4 <= len(raw):
            rlen, = struct.unpack_from("<I", raw, off)
            if rlen == COMMIT_LEN:
                if off + 4 + REC.size > len(raw):
                    torn = off
                    break
                crc, xid, _pid = struct.unpack_from("<III", raw, off + 4)
                if (zlib.crc32(struct.pack("<I", xid)) & 0xFFFFFFFF) != crc:
                    torn = off
                    break
                yield ("commit", xid, None, None)
                off += 4 + REC.size
                continue
            if off + 4 + rlen > len(raw):
                torn = off
                break
            crc, xid, pid = struct.unpack_from("<III", raw, off + 4)
            body = raw[off + 4 + REC.size: off + 4 + rlen]
            if (zlib.crc32(body) ^ zlib.crc32(struct.pack("<II", xid, pid))) \
                    & 0xFFFFFFFF != crc:
                torn = off
                break
            yield ("page", xid, pid, body)
            off += 4 + rlen
        if off < len(raw) and torn is None:
            torn = off
        self.torn_at = torn

    def replay(self, write_page):
        """Apply every committed transaction, in commit order.

        Two passes over the file: collect which xids have a commit marker,
        then apply the page records of exactly those. One pass would have to
        hold the records in memory until it knew whether they committed, and
        the log is the thing being trusted -- it can be big.
        """
        committed = set()
        for kind, xid, _pid, _body in self.scan():
            if kind == "commit":
                committed.add(xid)
        total = 0
        applied_xids = set()
        for kind, xid, pid, body in self.scan():
            if kind != "page" or xid not in committed:
                continue
            write_page(pid, body)
            applied_xids.add(xid)
            total += 1
        return total, sorted(applied_xids), getattr(self, "torn_at", None)

    def compact(self, keep_xid_from=None):
        """Truncate the log after a checkpoint. Not wired into the engine yet --
        a checkpoint is "data pages are durable up to here", and until that is
        implemented, truncating would delete records that are the only copy."""
        raise NotImplementedError(
            "compaction needs a checkpoint; there is no checkpoint yet")

    def close(self):
        try:
            self.f.flush()
            os.fsync(self.f.fileno())
        except (OSError, ValueError):
            pass
        self.f.close()
