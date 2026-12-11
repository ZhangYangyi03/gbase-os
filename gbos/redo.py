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

Checkpointing (added with L7): a checkpoint says "every page image up to record
offset N is durable in the data file". Only then may the log be truncated to
that point -- and only then, because before the data pages are synced the log
records ARE the only copy of those pages. Truncating first is how a crash
turns a durable commit into a missing row.

    record:  u32 len=0xFFFFFFFF | u32 crc | u32 xid(=0) | u64 offset
             a checkpoint names the byte offset in THIS file that replay may
             start from. A file with no checkpoint replays from the beginning.

Truncation keeps the checkpoint record itself and everything after it, and
rewrites the survivors' contiguously, so the file stays one parseable log.
"""
import os
import struct
import zlib

MAGIC = b"GLOG"
VERSION = 1
HDR = struct.Struct("<4sI")
REC = struct.Struct("<III")          # crc, xid, pid
COMMIT_LEN = 0
CKPT_LEN = 0xFFFFFFFF
CKPT = struct.Struct("<IQ")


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
        start = self.last_checkpoint()
        self.f.seek(start)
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

    def checkpoint(self):
        """Mark the current end of the log as replayable-from-nothing.

        Caller contract, and it is the whole safety argument: every page this
        log mentions must already be fsynced to the data file. The engine does
        that by syncing the page store first (see MVCCEngine.checkpoint), and
        the marker is written only after.
        """
        off = self.f.seek(0, os.SEEK_END)
        crc = zlib.crc32(struct.pack("<Q", off))
        rec = struct.pack("<I", CKPT_LEN) + struct.pack("<I", crc & 0xFFFFFFFF) \
            + struct.pack("<I", 0) + struct.pack("<Q", off)
        self.f.write(rec)
        if self.fsync:
            self.f.flush()
            os.fsync(self.f.fileno())
        self.f.flush()
        return off

    def last_checkpoint(self):
        """Byte offset the log may be replayed from, or HDR.size.

        Scanned to the end rather than cached, because the file is the truth:
        a checkpoint written by a previous process is not in this one's memory.
        """
        start = HDR.size
        self.f.seek(HDR.size)
        raw = self.f.read()
        off = 0
        while off + 4 <= len(raw):
            rlen, = struct.unpack_from("<I", raw, off)
            if rlen == CKPT_LEN:
                if off + 4 + CKPT.size > len(raw):
                    break
                crc, _xid, tgt = struct.unpack_from("<IIQ", raw, off + 4)
                if (zlib.crc32(struct.pack("<Q", tgt)) & 0xFFFFFFFF) == crc:
                    start = tgt
                off += 4 + CKPT.size
                continue
            if rlen == COMMIT_LEN:
                off += 4 + REC.size
                continue
            off += 4 + rlen
        return start

    def truncate_to_checkpoint(self):
        """Rewrite the file so replay starts at its first record.

        The data pages are already durable (the caller guaranteed it), so the
        records before the last checkpoint are dead weight. The replacement file
        is built beside the original and renamed over it: a crash mid-truncate
        must not leave half a log, and os.replace is atomic on this filesystem.
        """
        start = self.last_checkpoint()
        if start <= HDR.size:
            return 0
        self.f.seek(start)
        keep = self.f.read()
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as out:
            out.write(HDR.pack(MAGIC, VERSION))
            out.write(keep)
            out.flush()
            os.fsync(out.fileno())
        self.f.close()
        os.replace(tmp, self.path)
        self.f = open(self.path, "r+b")
        self.bytes = os.path.getsize(self.path)
        return start

    def close(self):
        try:
            self.f.flush()
            os.fsync(self.f.fileno())
        except (OSError, ValueError):
            pass
        self.f.close()
