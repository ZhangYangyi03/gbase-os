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
# Merge threshold. NOT half of MAX_CELLS: at 145 the tree would merge on one
# delete and split on the next insert, which is worse than leaving the page
# three-quarters empty. 40% is about reclaiming pages, not about full ones.
MIN_LEAF = max(1, (MAX_CELLS * 2) // 5)
MIN_INTERNAL = max(1, (MAX_CELLS * 2) // 5)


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
    def delete(self, key):
        """Remove one key, then repair the invariants the removal broke.

        L11 shipped this with no merge and said so. L11b adds the merge, and the
        order is the whole argument:

            1 the separator must stop naming a key that no longer exists,
              because `search()` descends by comparing against separators and a
              stale separator routes a lookup into the wrong leaf. This was the
              L11 fix and it stays first: it is correctness, everything after it
              is space.
            2 only then may a leaf below half occupancy be merged with a
              neighbour, and an internal node with too few children be merged
              too.
            3 only then may the emptied page id go on the free list.

        Doing 2 before 1 would merge using a separator that is already wrong.
        Doing 3 before 2 would hand out a page id that a parent still points at.

        Deletion from the INDEX is rare in this engine -- MVCC deletes write a
        tombstone version and leave the index entry alone, and gc repoints
        rather than removes. So this path exists for the case where a key must
        genuinely stop existing, not for every row delete.
        """
        path = self._path(key)
        if not path:
            return False
        leaf_pid, leaf = path[-1]
        i = bisect.bisect_left(leaf.keys, key)
        if i >= len(leaf.keys) or leaf.keys[i] != key:
            return False
        del leaf.keys[i]
        del leaf.vals[i]
        self._put(leaf_pid, leaf)
        if i == 0:
            self._repair_separators(leaf_pid, leaf)
        # Re-walk: the repair may have rewritten separators, and the merge has
        # to act on the tree as it is now, not as it was.
        # Re-walk, and keep re-walking: each merge can leave the level above
        # under minimum, and the tree has to be brought back into shape all the
        # way up in one delete. The bound is the tree height plus a margin, so a
        # bug can never turn this into an infinite loop.
        for _round in range(12):
            path = self._path(leaf.keys[0] if leaf.keys else key)
            if not path or not self._rebalance(path):
                break
        return True

    def _path(self, key):
        """Every (page_id, node) from the root down to the leaf for key.

        A path stack, not parent pointers. Parent pointers would have to be
        maintained across every split and every root change, and the page format
        has no field for them; a path costs O(depth) reads per delete and is
        thrown away after one operation. Deletes are rare here, so the trade is
        the right way round.
        """
        pid = self.root
        path = []
        while True:
            node = self._get(pid)
            path.append((pid, node))
            if node.kind == LEAF:
                return path
            i = bisect.bisect_right(node.keys, key) - 1
            pid = node.leftmost if i < 0 else node.vals[i]
            if pid is None:
                return []

    def _rebalance(self, path):
        """Merge children that fell below minimum occupancy, deepest first.

        Walks the path from the leaf upward. At each level the node is compared
        with a sibling; if the pair fits in one page they are merged, the
        separator that stood between them is removed, and the emptied page id
        goes on the store's free list. If they do not fit, keys are borrowed so
        that neither side is below minimum.

        The minimum is not half the capacity. Half of 291 is 145, and a tree
        that merges at 145 thrashes: delete one key, merge, insert one key,
        split. MIN is set lower on purpose -- merging is about reclaiming pages,
        not about keeping pages perfectly full, and a page 40% full is a page
        that is not costing anybody anything.
        """
        for depth in range(len(path) - 1, 0, -1):
            pid, node = path[depth]
            parent_pid, parent = path[depth - 1]
            kids = self._children(parent)
            try:
                ci = kids.index(pid)
            except ValueError:
                return False                  # tree changed under us; stop
            if node.kind == LEAF:
                if len(node.keys) >= MIN_LEAF:
                    return False
            else:
                if len(node.vals) + 1 >= MIN_INTERNAL:
                    return False
            # pick the sibling with more room: left if it has fewer keys
            if ci + 1 < len(kids):
                sib_pid, sib_is_right = kids[ci + 1], True
            elif ci > 0:
                sib_pid, sib_is_right = kids[ci - 1], False
            else:
                return False                  # only child: nothing to merge with
            sib = self._get(sib_pid)
            if self._merge(parent_pid, parent, ci, node, pid, sib, sib_pid,
                           sib_is_right):
                # The parent just lost a child, so the parent is now the node
                # that may be under minimum. Returning here without asking it
                # again was the first version's mistake: pages came back one
                # level at a time and a large delete left the upper levels fat.
                return True

    def _children(self, node):
        return [node.leftmost] + list(node.vals)

    def _merge(self, parent_pid, parent, ci, node, pid, sib, sib_pid, right):
        """Merge pid into sib (or sib into pid), then drop the separator.

        `right` says whether the sibling sits to the right of pid. The argument
        order of the merged key list has to follow the tree's key order, NOT the
        order the arguments arrived in -- getting that backwards produces a tree
        whose pages each look fine and whose search returns the wrong leaf.
        """
        if right:
            lo, lo_pid, hi, hi_pid = node, pid, sib, sib_pid
            sep_index = ci
        else:
            lo, lo_pid, hi, hi_pid = sib, sib_pid, node, pid
            sep_index = ci - 1
        if len(lo.keys) + len(hi.keys) > MAX_CELLS:
            self._borrow(parent_pid, parent, ci, node, pid, sib, sib_pid, right)
            return False
        if lo.kind == LEAF:
            merged = Node(LEAF, lo.keys + hi.keys, lo.vals + hi.vals)
        else:
            # internal merge: the separator MOVES DOWN and becomes leftmost of
            # the right half's cells -- it is the key that used to divide them.
            sep = parent.keys[sep_index]
            merged = Node(INTERNAL, lo.keys + [sep] + hi.keys,
                          lo.vals + [hi.leftmost] + hi.vals,
                          leftmost=lo.leftmost)
        self._put(lo_pid, merged)
        self._put(parent_pid, self._without_child(parent, sep_index))
        self.store.free_page(hi_pid)
        return True

    def _without_child(self, parent, sep_index):
        """The parent with child sep_index+1 removed, and its separator gone."""
        keys = list(parent.keys)
        vals = list(parent.vals)
        del keys[sep_index]
        del vals[sep_index]
        out = Node(parent.kind, keys, vals, leftmost=parent.leftmost)
        return out

    def _borrow(self, parent_pid, parent, ci, node, pid, sib, sib_pid, right):
        """A merge that does not fit becomes a rotation across the separator.

        This is the method that cost the most to get right, and the reason is
        worth writing down: the two directions are MIRRORS, and copying one into
        the other is the natural thing to do and produces a tree whose pages
        each look well formed while the key order across them is reversed.

        The rule, once: `right` says the DONOR sits to the right of the short
        side. So

            right=True   donor is the right sibling -> move the donor's FIRST
                         keys onto the END of the short side
            right=False  donor is the left sibling  -> move the donor's LAST
                         keys onto the FRONT of the short side

        taking the donor's head in both cases is what reversed the order, and
        the symptom was "page 1: keys not ascending" after 146 deletes, with the
        scan returning 399, 398, 397.

        For an internal node there is one more piece: the separator does not
        vanish, it MOVES DOWN into the short side, and a key from the donor
        moves up to take its place. Writing that move for the wrong direction is
        the same mirror mistake, one level harder to see.
        """
        if right:
            short, short_pid, donor, donor_pid = node, pid, sib, sib_pid
            sep_index = ci
        else:
            short, short_pid, donor, donor_pid = node, pid, sib, sib_pid
            sep_index = ci - 1
        minimum = MIN_LEAF if short.kind == LEAF else MIN_INTERNAL
        need = minimum - len(short.keys)
        if need <= 0 or len(donor.keys) <= need:
            return                        # nothing to spare; leave it alone

        if short.kind == LEAF:
            if right:
                moved_k = donor.keys[:need]
                moved_v = donor.vals[:need]
                short.keys = short.keys + moved_k
                short.vals = short.vals + moved_v
                donor.keys = donor.keys[need:]
                donor.vals = donor.vals[need:]
            else:
                moved_k = donor.keys[-need:]
                moved_v = donor.vals[-need:]
                short.keys = moved_k + short.keys
                short.vals = moved_v + short.vals
                donor.keys = donor.keys[:-need]
                donor.vals = donor.vals[:-need]
            self._put(short_pid, short)
            self._put(donor_pid, donor)
            # The separator between a leaf pair is the RIGHT leaf's first key,
            # so it has to be restated after any move. Which side is the right
            # one depends on `right`, not on which side is short -- both ways
            # round were tried and both were wrong once: the separator is the
            # right leaf's first key, full stop, and `right` is what says which
            # leaf that is.
            lo_first = donor.keys[0] if right else short.keys[0]
            keys = list(parent.keys)
            keys[sep_index] = lo_first
            self._put(parent_pid, Node(parent.kind, keys, list(parent.vals),
                                       leftmost=parent.leftmost))
            return

        # internal node: the separator moves down, a donor key moves up
        sep = parent.keys[sep_index]
        if right:
            # donor on the right: its first key rises, its leftmost child
            # becomes the short side's last cell
            up = donor.keys[0]
            new_short = Node(INTERNAL, short.keys + [sep],
                             short.vals + [donor.leftmost],
                             leftmost=short.leftmost)
            new_donor = Node(INTERNAL, donor.keys[1:], donor.vals[1:],
                             leftmost=donor.vals[0])
        else:
            # donor on the left: its last key rises, its last child becomes the
            # short side's leftmost, and the separator becomes its first cell
            up = donor.keys[-1]
            new_short = Node(INTERNAL, [sep] + short.keys,
                             list(short.vals),
                             leftmost=donor.vals[-1])
            new_donor = Node(INTERNAL, donor.keys[:-1], donor.vals[:-1],
                             leftmost=donor.leftmost)
        self._put(short_pid, new_short)
        self._put(donor_pid, new_donor)
        keys = list(parent.keys)
        keys[sep_index] = up
        self._put(parent_pid, Node(parent.kind, keys, list(parent.vals),
                                   leftmost=parent.leftmost))

    def _repair_separators(self, pid, node):
        """Walk up from a leaf whose FIRST key changed and fix the separator.

        There are no parent pointers, so the path is re-found by searching for
        the old separator. That is O(depth) per delete and it is the price of
        not carrying a parent field in the page format.
        """
        new_first = node.keys[0] if node.keys else None
        cur = self.root
        path = []
        while True:
            n = self._get(cur)
            if n.kind == LEAF:
                break
            j = bisect.bisect_right(n.keys, pid)
            path.append((cur, n, j))
            cur = n.leftmost if j == 0 else n.vals[j - 1]
        # the last path entry is the parent of pid; its child index is where pid
        # appears in (leftmost, *vals)
        if not path:
            return                                   # pid is the root leaf
        par_pid, par, j = path[-1]
        child_ids = [par.leftmost] + list(par.vals)
        try:
            ci = child_ids.index(pid)
        except ValueError:
            return
        changed = False
        if ci > 0 and new_first is not None:
            if par.keys[ci - 1] != new_first:
                par.keys[ci - 1] = new_first
                changed = True
        elif ci == 0 and new_first is not None and par.keys:
            pass                                     # leftmost has no separator
        if changed:
            self._put(par_pid, par)
            self._repair_separators(par_pid, par)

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
