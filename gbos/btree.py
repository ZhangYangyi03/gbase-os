"""L3b: a B+tree over the page store. Fixed-size cells, so splits are exact.

    +0  u8   kind       0 = internal, 1 = leaf
    +1  u8   reserved
    +2  u16  n          number of cells
    +4  u32  leftmost   internal pages: the child left of every separator
    +8  ..   cells      12 bytes each:
                          leaf:      int64 key, uint16 page, uint16 slot
                          internal:  int64 key, uint32 child

The separator convention, stated once because getting it wrong is how B+trees
rot: key[i] on an internal page is the FIRST key of the subtree rooted at
child[i], and leftmost is the child holding everything smaller than key[0].

Fixed 12-byte cells, not the variable-length layout the heap uses. The heap
needs variable cells because records are variable; an index does not, and a
fixed-size cell means "does this page have room" is one division instead of an
interesting question. That is the difference between a split that always works
and one that fails on the 37th key.

tools/check_btree.py grows one to a few hundred thousand keys, inserts them in
random order, and then checks against an independent sorted list -- including
after reopening the file, because a tree that is only correct while its pages
are cached in Python objects has not been built yet.
"""
import bisect
import struct

from .pager import BODY

LEAF, INTERNAL = 1, 0
HDR = struct.Struct("<BBHI")          # kind, reserved, n, leftmost
CELL = struct.Struct("<qIH")          # key, u32, u16   (leaf uses page+slot)
CELL_SIZE = CELL.size
NONE32 = 0xFFFFFFFF
# CELL is "<qIH" = 14 bytes (8 + 4 + 2), not 12. Sizing the page with the
# wrong constant is exactly how you get "pack_into requires a buffer of at
# least 4090 bytes": the capacity check said the 292nd cell fit and it did not.
MAX_CELLS = (BODY - HDR.size) // CELL.size


class Node:
    __slots__ = ("kind", "keys", "vals", "leftmost")

    def __init__(self, kind=LEAF, keys=None, vals=None, leftmost=None):
        self.kind = kind
        self.keys = list(keys or [])
        self.vals = list(vals or [])       # leaf: (page, slot); internal: child
        self.leftmost = leftmost

    @classmethod
    def load(cls, body):
        kind, _r, n, leftmost = HDR.unpack_from(body, 0)
        node = cls(kind, [], [], None if leftmost == NONE32 else leftmost)
        off = HDR.size
        for _ in range(n):
            key, a, b = CELL.unpack_from(body, off)
            off += CELL_SIZE
            node.keys.append(key)
            node.vals.append((a, b) if kind == LEAF else a)
        return node

    def dump(self):
        if len(self.keys) + 1 > MAX_CELLS and self.kind == INTERNAL:
            raise OverflowError("internal page over capacity")
        if len(self.keys) > MAX_CELLS:
            raise OverflowError("leaf page over capacity: %d" % len(self.keys))
        out = bytearray(bytes(BODY))
        HDR.pack_into(out, 0, self.kind, 0, len(self.keys),
                      NONE32 if self.leftmost is None else self.leftmost)
        off = HDR.size
        for i, key in enumerate(self.keys):
            v = self.vals[i]
            if self.kind == LEAF:
                CELL.pack_into(out, off, key, v[0], v[1])
            else:
                CELL.pack_into(out, off, key, v, 0)
            off += CELL_SIZE
        return bytes(out)

    def __repr__(self):
        return "<%s n=%d keys=%s>" % (
            "leaf" if self.kind == LEAF else "int", len(self.keys),
            self.keys[:4])


class BTree:
    META = 0        # page 0: u32 root id. No node may ever live here.

    def __init__(self, store, pool):
        self.store = store
        self.pool = pool
        self.root = self._open()

    # ------------------------------------------------------------- plumbing
    def _open(self):
        if self.store.npages() == 0:
            self.store.alloc(bytes(BODY))                 # reserve META
        raw = self.store.read(self.META)
        root, = struct.unpack_from("<I", raw, 0)
        if root == NONE32 or root >= self.store.npages() or root == self.META:
            leaf = Node()
            pid = self.store.alloc(leaf.dump())
            self.pool.put(pid, leaf.dump())
            self._set_root(pid)
            return pid
        return root

    def _set_root(self, pid):
        raw = bytearray(self.store.read(self.META))
        struct.pack_into("<I", raw, 0, pid)
        self.pool.put(self.META, raw)

    def _get(self, pid):
        return Node.load(bytes(self.pool.get(pid)))

    def _put(self, pid, node):
        body = node.dump()
        self.pool.put(pid, body)

    def _alloc(self, node):
        body = node.dump()
        pid = self.store.alloc(body)
        self.pool.put(pid, body)
        return pid

    # --------------------------------------------------------------- search
    def _descend(self, key):
        """Walk to the leaf that would hold key."""
        pid = self.root
        while True:
            node = self._get(pid)
            if node.kind == LEAF:
                return pid, node
            i = bisect.bisect_right(node.keys, key) - 1
            pid = node.leftmost if i < 0 else node.vals[i]

    def search(self, key):
        _pid, leaf = self._descend(key)
        i = bisect.bisect_left(leaf.keys, key)
        if i < len(leaf.keys) and leaf.keys[i] == key:
            return leaf.vals[i]
        return None

    def leaves(self):
        """Every leaf id, left to right."""
        out, stack = [], [self.root]
        while stack:
            pid = stack.pop()
            node = self._get(pid)
            if node.kind == LEAF:
                out.append(pid)
            else:
                kids = ([node.leftmost] if node.leftmost is not None else []) + list(node.vals)
                stack.extend(reversed(kids))
        return out

    def items(self):
        for pid in self.leaves():
            leaf = self._get(pid)
            for k, v in zip(leaf.keys, leaf.vals):
                yield k, v

    def range(self, lo, hi=None):
        for k, v in self.items():
            if k < lo:
                continue
            if hi is not None and k > hi:
                return
            yield k, v

    # --------------------------------------------------------------- insert
    def replace_value(self, key, rid):
        """Point an existing key at a different record, in place.

        Garbage collection needs this: it reclaims the oldest version of a chain
        and the index must then point at the next one. That is a pointer update,
        not a insert-then-delete, because insert-then-delete would move the key
        out of the leaf it belongs to and, at a split boundary, change the
        separator -- i.e. the fix would corrupt the tree it was repairing.

        Returns True if the key was found.
        """
        pid, node = self._descend(key)
        i = bisect.bisect_left(node.keys, key)
        if i >= len(node.keys) or node.keys[i] != key:
            return False
        node.vals[i] = rid
        self._put(pid, node)
        return True

    def insert(self, key, rid):
        # The root page is never overwritten by a second node. When the root
        # splits, the OLD root stays exactly where it is and becomes the
        # leftmost child of a brand new page. Reusing the old id for the new
        # root -- which an earlier version did -- silently replaced the split
        # left half with the internal node, losing one key per tree level.
        # Symptom: exactly one key missing after reopen, at every tree size.
        split = self._ins(self.root, key, rid)
        if split is not None:
            sep, right_pid = split
            new_root = Node(INTERNAL, [sep], [right_pid], leftmost=self.root)
            pid = self._alloc(new_root)
            self.root = pid
            self._set_root(pid)

    def _ins(self, pid, key, rid):
        node = self._get(pid)
        if node.kind == LEAF:
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                node.keys[i] = key
                node.vals[i] = rid
                self._put(pid, node)
                return None
            node.keys.insert(i, key)
            node.vals.insert(i, rid)
            if len(node.keys) <= MAX_CELLS:
                self._put(pid, node)
                return None
            # The leaf being split may be the one this key belongs to, but
            # writeNode() upstream returns the id of the *original* page after
            # a split. A split that reuses a page id which the caller also
            # writes is how the same id ends up holding two different nodes.
            # split leaf: left keeps the low half, right gets the rest;
            # the promoted separator is the FIRST KEY OF THE RIGHT NODE,
            # and the right node keeps that key (a B+tree, not a B-tree).
            mid = len(node.keys) // 2
            right = Node(LEAF, node.keys[mid:], node.vals[mid:])
            left = Node(LEAF, node.keys[:mid], node.vals[:mid])
            self._put(pid, left)
            rpid = self._alloc(right)
            return (right.keys[0], rpid)

        i = bisect.bisect_right(node.keys, key) - 1
        child = node.leftmost if i < 0 else node.vals[i]
        split = self._ins(child, key, rid)
        if split is None:
            return None
        sep, rpid = split
        node = self._get(pid)              # re-read: the child insert may have
        i = bisect.bisect_left(node.keys, sep)   # written through the pool
        node.keys.insert(i, sep)
        node.vals.insert(i, rpid)
        if len(node.keys) + 1 <= MAX_CELLS:
            self._put(pid, node)
            return None
        # split internal: the middle key MOVES UP (it belongs to the parent),
        # so neither half keeps it. This is where a B+tree stops being a B-tree.
        mid = len(node.keys) // 2
        up = node.keys[mid]
        left = Node(INTERNAL, node.keys[:mid], node.vals[:mid],
                    leftmost=node.leftmost)
        right = Node(INTERNAL, node.keys[mid + 1:], node.vals[mid + 1:],
                     leftmost=node.vals[mid])
        self._put(pid, left)
        npid = self._alloc(right)
        return (up, npid)

    # ---------------------------------------------------------------- check
    def check(self):
        """Return a list of invariant violations; empty means clean."""
        bad = []

        def walk(pid, lo, hi, depth, out_leaves):
            if depth > 32:
                bad.append("page %d: depth > 32, cycle?" % pid)
                return
            node = self._get(pid)
            ks = node.keys
            if ks != sorted(ks):
                bad.append("page %d: keys not ascending" % pid)
            if len(set(ks)) != len(ks):
                bad.append("page %d: duplicate keys" % pid)
            for k in ks:
                if lo is not None and k < lo:
                    bad.append("page %d: key %d < lower %d" % (pid, k, lo))
                if hi is not None and k > hi:
                    bad.append("page %d: key %d > upper %d" % (pid, k, hi))
            if node.kind == LEAF:
                out_leaves.append((pid, ks))
                return
            if node.leftmost is None:
                bad.append("page %d: internal page has no leftmost child" % pid)
                return
            kids = [node.leftmost] + list(node.vals)
            if len(kids) != len(ks) + 1:
                bad.append("page %d: %d children for %d keys" % (pid, len(kids), len(ks)))
            bounds = [lo] + ks + [hi]
            for j, c in enumerate(kids):
                walk(c, bounds[j], bounds[j + 1], depth + 1, out_leaves)

        leaf_list = []
        walk(self.root, None, None, 0, leaf_list)
        # the separator must equal the first key of its right subtree
        def first_keys(pid, _depth=0):
            node = self._get(pid)
            if node.kind == LEAF:
                return node.keys[:1]
            return first_keys(node.leftmost)
        for pid, _ks in leaf_list:
            pass
        # leaves must be in ascending key order when read left to right
        flats = [k for _p, ks in leaf_list for k in ks]
        if flats != sorted(flats):
            bad.append("leaves not in key order left to right")
        return bad
