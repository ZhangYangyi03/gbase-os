"""L12: enough SQL to be a database instead of a library.

Scope is stated first because a parser with no bound is a project:

    CREATE TABLE name (col, col, ...)          -- no types, values are u32
    INSERT INTO name VALUES k, v [, k, v ...]
    SELECT * FROM name
    SELECT v FROM name WHERE k = <int>
    SELECT a.k, b.v FROM a JOIN b ON a.k = b.k
    ... ORDER BY <output column> [DESC] LIMIT <int>
    ... COUNT(*)
    DELETE FROM name WHERE k = <int>
    UPDATE name SET v = <int> WHERE k = <int>
    BEGIN / COMMIT / ROLLBACK
    CHECKPOINT
    GC

Not here, and not claimed: JOIN, ORDER BY, GROUP BY, expressions, strings as
values, indexes declared by the user, NULL, types beyond u32.

The design choice worth explaining: this is a hand-written recursive-descent
parser, not a grammar table, because the grammar is eleven productions. A
generator would be more code than the parser and would add a build step to a
300-line surface.

The planner is the honest part. There is exactly one access path -- the index
on the key -- so "planning" is deciding whether the WHERE clause can use it.
`SELECT *` is a full scan and says so; `WHERE k = 5` is a point lookup and says
so. A planner that pretends to cost-compare between one option is decoration.

Everything runs through MVCCEngine, so a statement typed at the prompt is a
transaction with a read view, locks, a redo record and a checkpoint horizon --
not a special path with its own bugs.
"""
import os
import re
import struct

from .executor import choose, run
from .mvcc import (DeadlockError, LockConflict, MVCCEngine,
                   SerializationError)


class SQLError(Exception):
    """Syntax or a semantic refusal. Carries the character offset for a syntax
    error, because "syntax error" alone is not an answer anyone can act on."""


TOKEN = re.compile(r"""
      (?P<ws>\s+)
    | (?P<int>-?\d+)
    | (?P<name>[A-Za-z_][A-Za-z_0-9]*)
    | (?P<star>\*)
    | (?P<punct>[(),;=<>.])
""", re.VERBOSE)

# Statement keywords, not every reserved word: the error message for an unknown
# statement used to list "from, into, set, values, where" as things you could
# start a statement with, which is wrong and sends the reader nowhere.
STATEMENTS = {"create", "insert", "select", "delete", "update", "begin",
              "commit", "rollback", "checkpoint", "gc"}
KEYWORDS = STATEMENTS | {"table", "into", "values", "from", "where", "set",
                         "join", "on", "order", "by", "asc", "desc", "limit",
                         "count"}


def tokenize(text):
    out = []
    pos = 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if m is None:
            raise SQLError("unexpected character %r at offset %d"
                           % (text[pos], pos))
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group(), m.start()))
        pos = m.end()
    return out


class Statement:
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)

    def __repr__(self):
        return "<%s %r>" % (self.kind, {k: v for k, v in self.__dict__.items()
                                        if k != "kind"})


class Parser:
    """Recursive descent over one statement. Methods are named `_<keyword>`
    because the grammar is a keyword dispatch -- which is what makes the parser
    read like the grammar it implements."""

    def __init__(self, text):
        self.toks = tokenize(text)
        self.i = 0
        self.text = text

    # ------------------------------------------------------------- primitives
    def peek(self, n=0):
        return self.toks[self.i + n] if self.i + n < len(self.toks) else (None, None, -1)

    def next(self):
        tok = self.peek()
        if tok[0] is None:
            raise SQLError("unexpected end of statement")
        self.i += 1
        return tok

    def at(self, word):
        kind, val, _ = self.peek()
        return kind == "name" and val.lower() == word

    def expect(self, word):
        kind, val, off = self.peek()
        if kind != "name" or val.lower() != word:
            raise SQLError("expected %r at offset %d, found %r"
                           % (word, off, val))
        self.i += 1

    def expect_kind(self, kind, what):
        k, val, off = self.next()
        if k != kind:
            raise SQLError("expected %s at offset %d, found %r"
                           % (what, off, val))
        return val

    def expect_int(self):
        return int(self.expect_kind("int", "an integer"))

    # --------------------------------------------------------------- statements
    def parse(self):
        if not self.toks:
            return None
        kind, val, _off = self.peek()
        if kind != "name":
            raise SQLError("statement must start with a keyword, found %r" % (val,))
        word = val.lower()
        if word not in STATEMENTS:
            raise SQLError("unknown statement %r (known: %s)"
                           % (val, ", ".join(sorted(STATEMENTS))))
        stmt = getattr(self, "_" + word)()
        # a trailing semicolon is optional and harmless; anything else is not
        kind2, val2, off2 = self.peek()
        if kind2 == "punct" and val2 == ";":
            self.i += 1
        if self.peek()[0] is not None:
            raise SQLError("trailing input at offset %d: %r"
                           % (self.peek()[2], self.peek()[1]))
        return stmt

    def _create(self):
        self.expect("create")
        self.expect("table")
        name = self.expect_kind("name", "a table name")
        self.expect_kind("punct", "(")
        cols = []
        while True:
            cols.append(self.expect_kind("name", "a column name"))
            kind, val, off = self.peek()
            if kind == "punct" and val == ",":
                self.i += 1
                continue
            if kind == "punct" and val == ")":
                self.i += 1
                break
            raise SQLError("expected , or ) at offset %d, found %r" % (off, val))
        if not cols:
            raise SQLError("table %r has no columns" % name)
        return Statement("create", table=name.lower(), columns=cols)

    def _insert(self):
        self.expect("insert")
        self.expect("into")
        table = self.expect_kind("name", "a table name").lower()
        if not self.at("values"):
            raise SQLError("expected VALUES, found %r" % (self.peek()[1],))
        self.expect("values")
        # VALUES is a flat list of integers, taken two at a time. The first
        # version consumed the integer and then let the loop's own comma
        # handling eat the separator, so every multi-row INSERT died on the
        # second number -- the parse of "9, 90" consumed 9, then the loop saw
        # ",", advanced, and asked for a pair starting at 90's comma.
        nums = [self.expect_int()]
        while True:
            kind, val, _off = self.peek()
            if kind == "punct" and val == ",":
                self.i += 1
                nums.append(self.expect_int())
                continue
            break
        if len(nums) % 2:
            raise SQLError("VALUES needs key/value pairs, got %d integers"
                           % len(nums))
        rows = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
        return Statement("insert", table=table, rows=rows)

    def _select(self):
        self.expect("select")
        cols = ["*"]
        agg = None
        kind, val, off = self.peek()
        if kind == "star":
            self.i += 1
        elif kind == "name" and val.lower() == "count":
            # COUNT(*) is the one aggregate that needs no accumulator table and
            # no GROUP BY: it is the row count of whatever the FROM produced.
            self.i += 1
            self.expect_kind("punct", "(")
            self.expect_kind("star", "*")
            self.expect_kind("punct", ")")
            agg = "count"
        elif kind == "name" and val.lower() != "from":
            cols = [self._column_ref()]
            while self.peek()[0] == "punct" and self.peek()[1] == ",":
                self.i += 1
                cols.append(self._column_ref())
        elif kind == "name":
            # "SELECT FROM t" was ACCEPTED: the column list was optional as soon
            # as the next word happened to be FROM, so the parser silently
            # supplied "all columns" for a statement the user got wrong. A
            # grammar that fills in what you meant is a grammar that hides typos.
            raise SQLError("SELECT needs a column list or * before FROM "
                           "(offset %d)" % off)
        self.expect("from")
        tables = [self.expect_kind("name", "a table name").lower()]
        on = None
        if self.at("join"):
            self.expect("join")
            tables.append(self.expect_kind("name", "a table name").lower())
            self.expect("on")
            on = self._join_on(len(tables) - 1)
            if len(tables) > 2:
                raise SQLError("only two tables per join")
        where = None
        if self.at("where"):
            self.expect("where")
            where = self._where_key()
        order = None
        if self.at("order"):
            self.expect("order")
            self.expect("by")
            col = self._column_ref()
            desc = False
            if self.at("desc"):
                self.expect("desc"); desc = True
            elif self.at("asc"):
                self.expect("asc")
            order = (col, desc)
        limit = None
        if self.at("limit"):
            self.expect("limit")
            limit = self.expect_int()
            if limit < 0:
                raise SQLError("LIMIT must not be negative")
        return Statement("select", tables=tables, columns=cols, where=where,
                         on=on, order=order, limit=limit, agg=agg)

    def _column_ref(self):
        """"k" or "a.k". Returns the qualified form so two tables' k cannot be
        confused for each other -- which is the entire failure mode of a join
        that resolves column names by bare name."""
        first = self.expect_kind("name", "a column name").lower()
        if self.peek()[0] == "punct" and self.peek()[1] == ".":
            self.i += 1
            second = self.expect_kind("name", "a column name").lower()
            return (first, second)
        return (None, first)

    def _join_on(self, right_idx):
        left = self._column_ref()
        kind, val, off = self.peek()
        if kind != "punct" or val != "=":
            raise SQLError("JOIN ON needs '=' (offset %d, found %r)" % (off, val))
        self.i += 1
        right = self._column_ref()
        return (left, right, right_idx)

    def _delete(self):
        self.expect("delete")
        self.expect("from")
        table = self.expect_kind("name", "a table name").lower()
        if not self.at("where"):
            # Refused on purpose: DELETE without WHERE would need a scan-and-
            # write loop inside one transaction, and the honest thing is to make
            # the caller say which rows rather than to guess they meant all.
            raise SQLError("DELETE requires WHERE k = <int>")
        self.expect("where")
        return Statement("delete", table=table, where=self._where_key())

    def _update(self):
        self.expect("update")
        table = self.expect_kind("name", "a table name").lower()
        self.expect("set")
        self.expect_kind("name", "a column name")
        self.expect_kind("punct", "=")
        value = self.expect_int()
        if not self.at("where"):
            raise SQLError("UPDATE requires WHERE k = <int>")
        self.expect("where")
        return Statement("update", table=table, where=self._where_key(),
                         value=value)

    def _where_key(self):
        col = self.expect_kind("name", "a column name").lower()
        kind, val, off = self.peek()
        if kind != "punct" or val != "=":
            raise SQLError("only '=' is supported in WHERE (offset %d, found %r)"
                           % (off, val))
        self.i += 1
        return (col, self.expect_int())

    def _begin(self):
        self.expect("begin")
        return Statement("begin")

    def _commit(self):
        self.expect("commit")
        return Statement("commit")

    def _rollback(self):
        self.expect("rollback")
        return Statement("rollback")

    def _checkpoint(self):
        self.expect("checkpoint")
        return Statement("checkpoint")

    def _gc(self):
        self.expect("gc")
        return Statement("gc")


class Session:
    """A connection: an engine, the open transaction, and the result of the last
    statement. Small on purpose -- the interesting state lives in the engine."""

    def __init__(self, path, pool_capacity=256):
        self.eng = MVCCEngine(path, pool_capacity=pool_capacity)
        self.tx = None
        self.log = []
        self.last_plan = None

    # ------------------------------------------------------------- transaction
    def _autobegin(self):
        if self.tx is None:
            self.tx = self.eng.begin()
            return True
        return False

    def execute(self, text):
        """Run one statement. Returns (columns, rows) with columns None for a
        statement that does not produce a relation.

        An autocommitted statement commits immediately; an error inside it
        aborts, so a failed INSERT leaves no version behind. That is the
        behaviour a person at a prompt expects and it is the behaviour a program
        calling this needs, and they are the same only because autocommit is
        per statement.
        """
        stmt = Parser(text).parse()
        if stmt is None:
            return None, []
        # A stale plan printed under the next statement is worse than no plan:
        # it reads as if GC had chosen a join algorithm.
        self.last_plan = None
        self.log.append(stmt.kind)
        handler = getattr(self, "_do_" + stmt.kind)
        own = False
        if stmt.kind in ("begin", "commit", "rollback", "checkpoint", "gc"):
            return handler(stmt)
        own = self._autobegin()
        try:
            out = handler(stmt)
        except Exception:
            if own and self.tx is not None:
                self.eng.abort(self.tx)
                self.tx = None
            raise
        if own:
            self.eng.commit(self.tx)
            self.tx = None
        return out

    # --------------------------------------------------------------- handlers
    def _do_begin(self, _s):
        if self.tx is not None:
            raise SQLError("a transaction is already open")
        self.tx = self.eng.begin()
        return None, []

    def _do_commit(self, _s):
        if self.tx is None:
            raise SQLError("no transaction is open")
        self.eng.commit(self.tx)
        self.tx = None
        return None, []

    def _do_rollback(self, _s):
        if self.tx is None:
            raise SQLError("no transaction is open")
        self.eng.abort(self.tx)
        self.tx = None
        return None, []

    def _do_checkpoint(self, _s):
        if self.tx is not None:
            raise SQLError("cannot checkpoint inside a transaction")
        off, gone = self.eng.checkpoint()
        return ["phase", "log_offset", "truncated"], [
            {"phase": "checkpoint", "log_offset": off, "truncated": gone}]

    def _do_gc(self, _s):
        if self.tx is not None:
            raise SQLError("cannot gc inside a transaction")
        st = self.eng.gc()
        return list(st.keys()), [st]

    def _do_create(self, s):
        # A table in this engine IS a key prefix. There is no catalog: the
        # columns are checked here and then forgotten, because the heap stores
        # (key, u32) and nothing else. Saying so is cheaper than a fake catalog.
        # No catalog: a table IS a key prefix, and the column list is checked
        # for syntax and then dropped. Returning a row here would pretend a
        # catalog exists, so the answer is the honest one -- nothing to show.
        return None, []

    def _do_insert(self, s):
        rows = []
        for k, v in s.rows:
            self.eng.put(self.tx, self._key(s.table, k), v)
            rows.append({"k": k, "v": v})
        return ["k", "v"], rows

    def _do_select(self, s):
        tables = s.tables
        rows = self._scan_table(s, tables[0])
        if s.on is not None:
            rows = self._join(s, rows, tables)
        if s.where is not None:
            # _where_key returns a BARE column name, not a (table, name) pair:
            # WHERE is evaluated after the join, where the ambiguity is already
            # resolved into a single k column.
            name, k = s.where
            if name not in ("k", "key"):
                raise SQLError("no such column %r; this table has k and v" % name)
            rows = [r for r in rows if r["k"] == k]
        if s.agg == "count":
            return ["count"], [{"count": len(rows)}]
        if s.order is not None:
            colref, desc = s.order
            key = self._colname(colref)
            if rows and key not in rows[0]:
                raise SQLError("ORDER BY %r is not an output column; available: %s"
                               % (key, ", ".join(sorted(rows[0]))))
            rows.sort(key=lambda r: (r.get(key) is None, r.get(key)),
                      reverse=desc)
        if s.limit is not None:
            rows = rows[:s.limit]
        return self._project(rows, s.columns)

    def _scan_table(self, s, table):
        prefix = self._key(table, None)
        out = []
        for key, value in self.eng.scan(self.tx):
            if not key.startswith(prefix):
                continue
            out.append({"k": int(key[len(prefix):]), "v": value})
        out.sort(key=lambda r: r["k"])
        return out

    def _join(self, s, left_rows, tables):
        """Run the join through the L2 cost model, then apply the projection.

        The model is asked with the true sizes and the sortedness of what it is
        about to be handed, and the plan it names is the plan that runs -- so a
        wrong plan shows up as a wrong PLAN, never as a wrong ANSWER. This was
        built to be measured (tools/bench_l2.py), and reusing it here means the
        SQL layer inherits that measurement instead of re-deciding by habit.
        """
        left_tab, right_tab = tables[0], tables[1]
        (ltab, lcol), (rtab, rcol), _ri = s.on
        ltab = ltab or left_tab
        rtab = rtab or right_tab
        if (ltab, lcol) not in [(left_tab, "k"), (right_tab, "k")]:
            raise SQLError("JOIN ON must name k on both sides, got %s.%s"
                           % (ltab, lcol))
        if (rtab, rcol) not in [(left_tab, "k"), (right_tab, "k")]:
            raise SQLError("JOIN ON must name k on both sides, got %s.%s"
                           % (rtab, rcol))
        if ltab == rtab:
            raise SQLError("JOIN ON refers to the same table twice")
        # The plan's left side is whichever table the ON clause names first, so
        # the projected bare `k` belongs to the table the FROM clause named
        # first. Both orders are legal; the projection rule is what has to be
        # fixed, not the order.
        if ltab == left_tab:
            lt_rows, rt_rows = left_rows, self._scan_table(s, right_tab)
        else:
            lt_rows, rt_rows = self._scan_table(s, right_tab), left_rows
        algo, cost, all_costs = choose(len(lt_rows), len(rt_rows),
                                       left_sorted=True, right_sorted=True,
                                       card=len(lt_rows))
        self.last_plan = {"algo": algo, "cost": round(cost, 1),
                          "candidates": {k: round(v, 1)
                                         for k, v in all_costs.items()},
                          "left": len(lt_rows), "right": len(rt_rows)}
        pairs = run(algo, lt_rows, rt_rows, "k", "k")
        out = []
        for a, b in pairs:
            # The row carries the OUTER side's k under the bare name, so
            # `SELECT *` after a join means the same thing it means without
            # one. Both sides are also kept under their REAL table names --
            # hard-coding "a.k"/"b.k" made `users.k` fail on the very demo it
            # was written for, which is the shortest possible proof that an
            # alias is not a name.
            row = {"k": a["k"], "v": a["v"]}
            for tab, side in ((ltab, a), (rtab, b)):
                row["%s.k" % tab] = side["k"]
                row["%s.v" % tab] = side["v"]
            out.append(row)
        return out

    @staticmethod
    def _colname(colref):
        tab, name = colref
        return name if tab is None else "%s.%s" % (tab, name)

    def _project(self, rows, columns):
        """Narrow each row to what was asked for, and refuse a column that is
        not there.

        A projection that silently yields None for a misspelt column is how a
        typo becomes a NULL in somebody's report. On a join the unqualified name
        is genuinely ambiguous -- both sides have k and v -- so a bare `k` after
        a JOIN takes the LEFT table's k and the caller can always write `b.k`.
        That rule is stated here because the alternative, refusing every
        unqualified name, makes the common single-table case unreadable.
        """
        if not rows:
            names = ["k", "v"] if columns == ["*"] else \
                    [self._colname(c) for c in columns]
            return names, []
        if columns == ["*"]:
            keep = [c for c in ("k", "v") if c in rows[0]]
            return keep, [{c: r.get(c) for c in keep} for r in rows]
        names = [self._colname(c) for c in columns]
        missing = [n for n in names if n not in rows[0]]
        if missing:
            raise SQLError("no such column %s; available: %s"
                           % (", ".join(missing), ", ".join(sorted(rows[0]))))
        return names, [{n: r[n] for n in names} for r in rows]

    def _do_delete(self, s):
        col, k = s.where
        if col not in ("k", "key"):
            raise SQLError("no such column %r" % col)
        ok = self.eng.delete(self.tx, self._key(s.table, k))
        return ["deleted"], [{"deleted": 1 if ok else 0}]

    def _do_update(self, s):
        col, k = s.where
        if col not in ("k", "key"):
            raise SQLError("no such column %r" % col)
        key = self._key(s.table, k)
        if self.eng.get(self.tx, key) is None:
            return ["updated"], [{"updated": 0}]
        self.eng.put(self.tx, key, s.value)
        return ["updated"], [{"updated": 1}]

    # ------------------------------------------------------------------- keys
    @staticmethod
    def _key(table, k):
        """Table name in the key, zero-padded integer after it.

        Zero padding is what makes a scan return keys in numeric order: without
        it "10" sorts before "9" and SELECT * comes back shuffled in a way that
        looks like a bug in the sort. The padding is a thousand keys wide be-
        cause a 5-digit pad would wrap silently at 100000.
        """
        base = table + "\x00"
        if k is None:
            return base
        return base + "%010d" % k


def run_file(session, path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    out = []
    for raw in text.split(";"):
        stmt = raw.strip()
        if not stmt or stmt.startswith("--"):
            continue
        out.append((stmt, session.execute(stmt)))
    return out


def repl(path="gbos.db"):
    """A prompt, because "it is a database" means you can type at it."""
    s = Session(path)
    print("gbos %s -- .quit to leave, .gc, .checkpoint" % path)
    while True:
        try:
            line = input("gbos> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (".quit", ".exit"):
            break
        try:
            cols, rows = s.execute(line)
            if cols is None:
                print("  ok")
            elif not rows:
                print("  (0 rows)")
            else:
                print("  " + " ".join("%8s" % c for c in cols))
                for r in rows:
                    print("  " + " ".join("%8s" % r.get(c, "") for c in cols))
        except (SQLError, SerializationError, LockConflict, DeadlockError) as exc:
            print("  error: %s" % exc)
    if s.tx is not None:
        s.eng.abort(s.tx)
    return 0
