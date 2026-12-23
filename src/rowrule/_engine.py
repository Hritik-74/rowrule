"""Run a rule over whole columns.

Every branch runs only on the rows that take it, so `if o.months == 0` really protects
the division below it. The contract: give exactly what the original function gives, or
raise (`Bail` or anything else) so the caller runs the original function instead.
"""

from __future__ import annotations

import ast
import builtins
import collections
import datetime
import decimal
import math
import operator as op
import statistics
from collections.abc import Callable
from itertools import repeat
from typing import TYPE_CHECKING, Any

import numpy as np

from ._columns import (
    EXACT,
    INT_MAX,
    INT_MIN,
    Bail,
    Column,
    const_kind,
    exact_float,
    from_list,
    is_mutable,
    scatter,
    type_is_certain,
)
from ._records import Record, Records, View, holds_record

if TYPE_CHECKING:
    from ._source import Rule
    from ._table import Table

_BINARY = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
           ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow, ast.BitAnd: op.and_,
           ast.BitOr: op.or_, ast.BitXor: op.xor, ast.LShift: op.lshift, ast.RShift: op.rshift,
           ast.MatMult: op.matmul}
_COMPARE = {ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge,
            ast.Eq: op.eq, ast.NotEq: op.ne}
_GROUPED = {sum, min, max, any, all, len, statistics.mean, statistics.median, statistics.fmean,
            math.fsum, math.prod}
_PURE = {int, float, str, bool, len, abs, round, min, max, sum, tuple, frozenset,
         range, datetime.date, datetime.datetime, datetime.time, datetime.timedelta,
         decimal.Decimal}
# These never change a list or dict that they are given, or that they belong to.
_READERS = _PURE | _GROUPED | {sorted, list, dict, set, enumerate, zip, reversed, isinstance, type,
                               repr, ascii, format, hash}
_READING = {"get", "keys", "values", "items", "index", "count", "copy", "isdisjoint", "issubset",
            "issuperset", "union", "intersection", "difference", "symmetric_difference", "find",
            "startswith", "endswith", "split", "decode", "hex", "tolist", "item", "sum", "mean",
            "min", "max", "any", "all"}


class Const:
    """The same Python value on every row."""

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value

    def take(self, at: np.ndarray) -> Const:
        return self


class Rows:
    """A record variable: one row of `table` per position. -1 means the link found nothing."""

    __slots__ = ("table", "rows", "path", "span")

    def __init__(self, table: Table, rows: np.ndarray, path: tuple, span: slice | None = None):
        self.table, self.rows, self.path = table, rows, path
        self.span = span  # the same rows, if they are one unbroken piece of the table

    def take(self, at: np.ndarray) -> Rows:
        return Rows(self.table, self.rows[at], self.path)


class Many:
    """The other side of a link: any number of rows of `table` per position."""

    __slots__ = ("table", "link", "parents", "path")

    def __init__(self, table: Table, link: Any, parents: np.ndarray, path: tuple):
        self.table, self.link, self.parents, self.path = table, link, parents, path

    def take(self, at: np.ndarray) -> Many:
        return Many(self.table, self.link, self.parents[at], self.path)


LISTS = "a list or dict in a cell, used by a function or method that could change it"
PAIRS = 1_000_000  # rows of another table that are looked at together, see grouped()
BLOCK = 16_384  # rows
_COUNT = np.arange(2 * BLOCK)
_COUNT.setflags(write=False)


def _counting(n: int) -> np.ndarray:
    return _COUNT[:n] if n <= len(_COUNT) else np.arange(n)


class Variable:
    __slots__ = ("value", "known")

    def __init__(self, value: Any, known: np.ndarray | None = None):
        self.value, self.known = value, known


class Frame:
    """Local variables. A comprehension gets its own frame with one position per child row."""

    def __init__(self, n: int, parent: Frame | None = None, owner: np.ndarray | None = None):
        self.n, self.parent, self.owner = n, parent, owner
        self.everyone = _counting(n)  # recognised by identity, never by length
        self.names: dict[str, Variable] = {}

    def read(self, name: str, at: np.ndarray) -> Any:
        var = self.names.get(name)
        if var is None:
            if self.parent is None:
                raise Bail(f"{name!r} may be used before it is set")
            value = self.parent.read(name, self.owner[at])
            if isinstance(value, Const) and is_mutable(value.value) or (
                    isinstance(value, Column) and _holds_mutable(value)):
                # Its contents may change between one child row and the next.
                raise Bail("a comprehension that uses a list or iterator from outside it")
            return value
        if var.known is not None and not var.known[at].all():
            raise Bail(f"{name!r} may be used before it is set")
        return var.value if at is self.everyone else var.value.take(at)

    def write(self, name: str, at: np.ndarray, value: Any) -> None:
        if at is self.everyone:
            self.names[name] = Variable(value)
            return
        if not isinstance(value, (Column, Const)):
            raise Bail("a record variable set in only some branches")
        here = np.zeros(self.n, dtype=bool)
        here[at] = True
        pieces, known = [(at, plain(value))], here
        old = self.names.get(name)
        if old is not None:
            if not isinstance(old.value, (Column, Const)):
                raise Bail("a record variable replaced by a value")
            keep = ~here if old.known is None else old.known & ~here
            rest = np.flatnonzero(keep)
            pieces.append((rest, plain(old.value.take(rest))))
            known = here | keep
        self.names[name] = Variable(scatter(pieces, self.n), None if known.all() else known)


def plain(value: Any) -> Any:
    return value.value if isinstance(value, Const) else value


class Run:
    """One rule over one set of rows."""

    def __init__(self, rule: Rule, table: Table, note: Callable[[tuple, str, str], None]):
        self.rule, self.table, self.note = rule, table, note
        self.out: list[tuple[np.ndarray, Any]] = []

    one_by_one = False  # did any step need `each`?
    in_blocks = True
    refused = False  # did a helper want a list or dict from a cell? It may have caught the Bail

    def go(self, rows: np.ndarray) -> Column:
        """Run the rule in blocks of rows whose arrays fit in the processor's cache.

        If a step of the first block had to call Python for every row or every link, blocks gain
        nothing, and the rest is done at once.
        """
        done, pieces = 0, []
        whole = len(rows) == self.table._size  # `rows` has no row twice, and is in order
        while done < len(rows):
            end = done + BLOCK
            if not self.in_blocks or end + BLOCK // 2 > len(rows):
                end = len(rows)
            frame, self.out = Frame(end - done), []
            frame.names[self.rule.param] = Variable(
                Rows(self.table, rows[done:end], (), slice(done, end) if whole else None))
            rest = self.block(self.rule.tree.body, frame, frame.everyone)
            self.out.append((rest, None))  # falling off the end returns None
            pieces += [(range(done, end) if at is frame.everyone else at + done, value)
                       for at, value in self.out]
            done = end
        if self.refused:
            raise Bail(LISTS)
        self.out = pieces
        column = scatter(pieces, len(rows))
        if column.mixed and not type_is_certain(column) and not any(
                _surely(v, column.kind) for at, v in self.out if len(at)):
            raise Bail("a number whose type depends on the row")
        if column.kind == "O" and (column.uniform is None or issubclass(
                column.uniform, (list, tuple, dict, set, frozenset))) \
                and any(map(holds_record, column.data.tolist())):
            raise Bail("a rule returned a record")
        return column

    # -- statements. Each returns the positions that have not returned yet. ------------

    def block(self, body: list[ast.stmt], frame: Frame, at: np.ndarray) -> np.ndarray:
        for node in body:
            if not len(at):
                break
            at = self.statement(node, frame, at)
        return at

    def statement(self, node: ast.stmt, frame: Frame, at: np.ndarray) -> np.ndarray:
        if isinstance(node, ast.Return):
            value = Const(None) if node.value is None else self.eval(node.value, frame, at)
            if not isinstance(value, (Column, Const)):
                raise Bail("a rule returned a record")
            self.out.append((at, plain(value)))
            return at[:0]
        if isinstance(node, ast.If):
            left = []
            while True:  # `elif` is an `if` alone in the `else`: hundreds must not fill the stack
                test = self.truth(self.eval(node.test, frame, at), len(at))
                yes, no = np.flatnonzero(test), np.flatnonzero(~test)  # much faster than at[test]
                if at is not frame.everyone:
                    yes, no = at[yes], at[no]
                left.append(self.block(node.body, frame, yes))
                at = no
                if not len(at) or len(node.orelse) != 1 or not isinstance(node.orelse[0], ast.If):
                    left.append(self.block(node.orelse, frame, at))
                    break
                node = node.orelse[0]
            left = [rows for rows in left if len(rows)]
            if sum(map(len, left)) == frame.n:
                return frame.everyone
            if len(left) < 2:
                return left[0] if left else at[:0]
            here = np.zeros(frame.n, dtype=bool)
            for rows in left:
                here[rows] = True
            return np.flatnonzero(here)
        if isinstance(node, ast.Assign):
            value = self.eval(node.value, frame, at)
            for target in node.targets:
                frame.write(target.id, at, value)
            return at
        if isinstance(node, ast.AnnAssign):
            frame.write(node.target.id, at, self.eval(node.value, frame, at))
            return at
        if isinstance(node, ast.AugAssign):
            old = frame.read(node.target.id, at)
            if isinstance(old, Const) and is_mutable(old.value) or (
                    isinstance(old, Column) and _holds_mutable(old)):
                raise Bail("a list that is changed in place")
            value = self.binary(_BINARY[type(node.op)], old, self.eval(node.value, frame, at),
                                len(at))
            frame.write(node.target.id, at, value)
            return at
        if isinstance(node, (ast.Pass, ast.Expr)):
            return at
        raise Bail(f"line {node.lineno} is reached")  # `raise`

    # -- expressions. Results are Column, Const, Rows or Many, one entry per position. --

    def eval(self, node: ast.expr, frame: Frame, at: np.ndarray) -> Any:
        method = getattr(self, "on_" + type(node).__name__, None)
        if method is None:
            raise Bail(f"line {node.lineno} uses {type(node).__name__}")
        return method(node, frame, at)

    def on_Constant(self, node: ast.Constant, frame: Frame, at: np.ndarray) -> Any:
        return Const(node.value)

    def on_Name(self, node: ast.Name, frame: Frame, at: np.ndarray) -> Any:
        scope: Frame | None = frame
        while scope is not None:
            if node.id in scope.names:
                return frame.read(node.id, at)
            scope = scope.parent
        if node.id in self.rule.locals:
            raise Bail(f"{node.id!r} may be used before it is set")
        return Const(self.rule.resolve(node.id))

    def on_Attribute(self, node: ast.Attribute, frame: Frame, at: np.ndarray) -> Any:
        base = self.eval(node.value, frame, at)
        if isinstance(base, Rows):
            return self.field(base, node.attr)
        if isinstance(base, Const):
            value = getattr(base.value, node.attr)
            if not is_mutable(value) or getattr(base.value, node.attr) is value:
                return Const(value)  # otherwise a property that makes a new object each time
        return self.each(lambda v, name=node.attr: getattr(v, name), [base], len(at))

    def on_Subscript(self, node: ast.Subscript, frame: Frame, at: np.ndarray) -> Any:
        base = _literal(node.value) or self.eval(node.value, frame, at)
        if isinstance(node.slice, ast.Slice):
            parts = [Const(None) if p is None else self.eval(p, frame, at)
                     for p in (node.slice.lower, node.slice.upper, node.slice.step)]
            index = self.each(slice, parts, len(at))
        else:
            index = self.eval(node.slice, frame, at)
        if isinstance(base, Rows):
            if isinstance(index, Const) and isinstance(index.value, str):
                return self.field(base, index.value)
            raise Bail("a field name that changes from row to row")
        if isinstance(base, Column) and base.has_lists and any(
                hasattr(kind, "__missing__") and kind is not collections.Counter
                for kind in set(map(type, base.data.tolist()))):
            raise Bail(LISTS)  # reading a new key of a defaultdict adds it
        return self.each(op.getitem, [base, index], len(at))

    def on_Tuple(self, node: ast.Tuple, frame: Frame, at: np.ndarray) -> Any:
        parts = [self.eval(e, frame, at) for e in node.elts]
        if all(isinstance(p, Const) for p in parts):
            return Const(tuple(p.value for p in parts))
        return self.each(lambda *v: v, parts, len(at))

    def on_List(self, node: ast.List, frame: Frame, at: np.ndarray) -> Any:
        return self.display(node.elts, list, frame, at)

    def on_Set(self, node: ast.Set, frame: Frame, at: np.ndarray) -> Any:
        return self.display(node.elts, set, frame, at)

    def display(self, elts: list, make: type, frame: Frame, at: np.ndarray) -> Any:
        parts = [self.eval(e, frame, at) for e in elts]
        return self.each(lambda *v: make(v), parts, len(at))

    def on_Dict(self, node: ast.Dict, frame: Frame, at: np.ndarray) -> Any:
        if None in node.keys or not node.keys:
            raise Bail("an unusual dict")
        parts = [self.eval(e, frame, at) for pair in zip(node.keys, node.values) for e in pair]
        return self.each(lambda *v: dict(zip(v[::2], v[1::2])), parts, len(at))

    def on_JoinedStr(self, node: ast.JoinedStr, frame: Frame, at: np.ndarray) -> Any:
        parts = [self.eval(v, frame, at) for v in node.values]
        return self.each(lambda *v: "".join(v), parts, len(at)) if parts else Const("")

    def on_FormattedValue(self, node: ast.FormattedValue, frame: Frame, at: np.ndarray) -> Any:
        convert = {-1: lambda v: v, 115: str, 114: repr, 97: ascii}[node.conversion]
        spec = Const("") if node.format_spec is None else self.eval(node.format_spec, frame, at)
        return self.each(lambda v, s: format(convert(v), s),
                         [self.eval(node.value, frame, at), spec], len(at))

    def on_UnaryOp(self, node: ast.UnaryOp, frame: Frame, at: np.ndarray) -> Any:
        value = self.eval(node.operand, frame, at)
        if isinstance(node.op, ast.Not):
            return Column(~self.truth(value, len(at)))
        fn = {ast.USub: op.neg, ast.UAdd: op.pos, ast.Invert: op.invert}[type(node.op)]
        if isinstance(value, Const):
            return Const(fn(value.value))
        if (isinstance(value, Column) and value.kind in "bif" and value.missing is None
                and fn is not op.invert):
            data = value.data.astype(np.int64) if value.kind == "b" else value.data
            if value.kind != "f" and int(data.min()) == INT_MIN:
                raise Bail("a very large whole number")
            mixed = value.mixed and value.kind == "f"
            if mixed and np.any(data == 0):
                raise Bail("a zero that may be a whole number")
            return Column(-data if fn is op.neg else data, mixed=mixed)
        return self.each(fn, [value], len(at))

    def on_BinOp(self, node: ast.expr, frame: Frame, at: np.ndarray) -> Any:
        steps = []
        while isinstance(node, ast.BinOp):  # `a + b + c + ...` is nested to the left
            steps.append(node)
            node = node.left
        value = self.eval(node, frame, at)
        for step in reversed(steps):
            value = self.binary(_BINARY[type(step.op)], value, self.eval(step.right, frame, at),
                                len(at))
        return value

    def on_BoolOp(self, node: ast.BoolOp, frame: Frame, at: np.ndarray) -> Any:
        """`and` / `or` return one of their operands, and stop early on every row."""
        pieces, live = [], _counting(len(at))
        for i, part in enumerate(node.values):
            value = self.eval(part, frame, at if i == 0 else at[live])
            if i == len(node.values) - 1:
                pieces.append((live, value))
                break
            truth = self.truth(value, len(live))
            stop = truth if isinstance(node.op, ast.Or) else ~truth
            stopped = np.flatnonzero(stop)
            pieces.append((live[stopped], value.take(stopped)))
            live = live[np.flatnonzero(~stop)]
            if not len(live):
                break
        return self.merge(pieces, len(at))

    def on_IfExp(self, node: ast.IfExp, frame: Frame, at: np.ndarray) -> Any:
        yes = self.truth(self.eval(node.test, frame, at), len(at))
        pieces = []
        for chosen, branch in ((yes, node.body), (~yes, node.orelse)):
            where = np.flatnonzero(chosen)
            if len(where):
                pieces.append((where, self.eval(branch, frame, at[where])))
        return self.merge(pieces, len(at))

    def on_Compare(self, node: ast.Compare, frame: Frame, at: np.ndarray) -> Any:
        """`a < b < c` evaluates `c` only on rows where `a < b`."""
        left = self.eval(node.left, frame, at)
        pieces, live = [], _counting(len(at))
        for i, (sign, right_node) in enumerate(zip(node.ops, node.comparators)):
            right = (_literal(right_node) if isinstance(sign, (ast.In, ast.NotIn)) else None) \
                or self.eval(right_node, frame, at if i == 0 else at[live])
            value = self.compare(sign, left, right, len(live))
            if i == len(node.ops) - 1:
                pieces.append((live, value))
                break
            go_on = self.truth(value, len(live))
            pieces.append((live[~go_on], value.take(np.flatnonzero(~go_on))))
            left, live = right.take(np.flatnonzero(go_on)), live[go_on]
            if not len(live):
                break
        return self.merge(pieces, len(at))

    def on_Call(self, node: ast.Call, frame: Frame, at: np.ndarray) -> Any:
        first = node.args[0] if node.args else None
        if isinstance(first, (ast.GeneratorExp, ast.ListComp)):
            return self.grouped(node, first, frame, at)
        if isinstance(node.func, ast.Attribute):
            owner = (_literal(node.func.value) if node.func.attr == "get" else None) \
                or self.eval(node.func.value, frame, at)
            if not isinstance(owner, Const):
                if isinstance(owner, Rows):
                    raise Bail("a call on a record")
                args, names = self.arguments(node, frame, at)
                name = node.func.attr
                if (name not in _READING or names) if owner.has_lists else (
                        owner.kind == "O" and owner.uniform is not str and _has_lists(args)):
                    raise Bail(LISTS)
                if not names and all(isinstance(a, Const) for a in args):
                    return self.each(op.methodcaller(name, *(a.value for a in args)), [owner],
                                     len(at))
                return self.each(lambda v, *a: _call(getattr(v, name), a, names),
                                 [owner, *args], len(at))
            fn = getattr(owner.value, node.func.attr)
        else:
            target = self.eval(node.func, frame, at)
            if not isinstance(target, Const):
                raise Bail("a function that changes from row to row")
            fn = target.value
        args, names = self.arguments(node, frame, at)
        if _has_lists(args) and not all(map(_only_reads, [
                fn, *(a.value for a in args if isinstance(a, Const) and callable(a.value))])):
            raise Bail(LISTS)
        if not names:
            fast = _known(fn)
            if fast is not None:
                done = fast(self, args, len(at))
                if done is not None:
                    return done
        if all(isinstance(a, Const) for a in args) and _known_pure(fn):
            value = _call(fn, [a.value for a in args], names)
            if not is_mutable(value):
                return Const(value)
        return self.each(fn if not names else lambda *a: _call(fn, a, names), args, len(at))

    def arguments(self, node: ast.Call, frame: Frame, at: np.ndarray) -> tuple[list, list[str]]:
        args = [self.eval(a, frame, at) for a in node.args]
        args += [self.eval(k.value, frame, at) for k in node.keywords]
        return args, [k.arg for k in node.keywords]

    def grouped(self, node: ast.Call, comp: Any, frame: Frame, at: np.ndarray) -> Any:
        """`sum(x.total for x in c.orders if x.paid)`"""
        fn = self.eval(node.func, frame, at)
        if not isinstance(fn, Const) or not _in(fn.value, _GROUPED) \
                or (fn.value is len and isinstance(comp, ast.GeneratorExp)):
            raise Bail("a comprehension given to a function rowrule does not know")
        gen = comp.generators[0]
        if len(comp.generators) != 1 or gen.is_async or not isinstance(gen.target, ast.Name):
            raise Bail("a comprehension with more than one loop")
        source = self.eval(gen.iter, frame, at)
        if not isinstance(source, Many):
            raise Bail("a comprehension over something that is not a link")
        if node.args[1:] and fn.value is not sum:
            raise Bail("a comprehension with other arguments")
        extra = [self.eval(a, frame, at) for a in node.args[1:]]
        extra += [self.eval(k.value, frame, at) for k in node.keywords]
        if not all(isinstance(e, Const) for e in extra):
            raise Bail("a start or default value that changes from row to row")
        names = [k.arg for k in node.keywords]
        self.in_blocks = False
        fixed, out = [e.value for e in extra], []
        # For an order, `sum(x.total for x in o.customer.orders)` looks at all orders of its
        # customer. If 20,000 orders have the same customer that is 400 million, too many to
        # have in memory at the same time.
        ends = np.cumsum(source.link.counts(source.parents))
        cuts = np.searchsorted(ends, np.arange(PAIRS, ends[-1], PAIRS)) if len(ends) else []
        for part in np.split(np.arange(len(at)), np.unique(cuts)):
            rows, owner = source.link.flatten(source.parents[part])
            inner = Frame(len(rows), frame, at[part][owner])
            inner.names[gen.target.id] = Variable(Rows(source.table, rows, source.path))
            keep, values = inner.everyone, []
            for test in gen.ifs:
                if len(keep):
                    keep = keep[self.truth(self.eval(test, inner, keep), len(keep))]
            if len(keep):
                values = self.pylist(self.eval(comp.elt, inner, keep), len(keep))
            edges = np.searchsorted(owner[keep], np.arange(len(part) + 1)).tolist()
            out += [_call(fn.value, [values[a:b], *fixed], names)
                    for a, b in zip(edges, edges[1:])]
        return self.collected(out, len(at))

    # -- building blocks ---------------------------------------------------------------

    def field(self, base: Rows, name: str) -> Any:
        if len(base.rows) and int(base.rows.min()) < 0:
            raise Bail("a link that found no matching row")
        kind, link = base.table._field(name)
        group = base.table._group
        if kind == "one":
            return Rows(group.tables[link.target], link.index[base.rows],
                        (*base.path, (kind, link.source, link.name)))
        if kind == "many":
            return Many(group.tables[link.source], link, base.rows,
                        (*base.path, (kind, link.source, link.name)))
        self.note(base.path, base.table._name, name)
        column = base.table._column(name)
        if column.errors:
            raise Bail(f"{name!r} failed on some rows")
        value = column.take(base.rows if base.span is None else base.span)
        value.mixed = False  # a saved column has one type
        return value

    def truth(self, value: Any, n: int) -> np.ndarray:
        if isinstance(value, Const):
            return np.full(n, bool(value.value))
        if isinstance(value, Rows):
            return value.rows >= 0
        if isinstance(value, Many):
            return value.link.counts(value.parents) > 0
        if value.kind == "O":
            return np.fromiter(map(bool, value.tolist()), dtype=bool, count=n)
        out = value.data if value.kind == "b" else value.data != 0
        return out if value.missing is None else out & ~value.missing

    def merge(self, pieces: list[tuple[np.ndarray, Any]], n: int) -> Any:
        pieces = [p for p in pieces if len(p[0])]
        if len(pieces) == 1:
            return pieces[0][1]
        if not all(isinstance(v, (Column, Const)) for _, v in pieces):
            raise Bail("a choice between records")
        return scatter([(at, plain(v)) for at, v in pieces], n)

    def pylist(self, value: Any, n: int) -> list:
        """One ordinary Python value per position."""
        if isinstance(value, Const):
            return [value.value] * n
        if isinstance(value, Column):
            if value.mixed:
                raise Bail("a whole number on some rows and a float on others, such as 0 and "
                           "0.5. Write 0.0")
            return value.tolist()
        view = View(value.table, value.path, self.note, bulk=n * 8 >= len(value.table))
        view.refuse = self.refuse
        if isinstance(value, Rows):
            return [Record(view, r) if r >= 0 else None for r in value.rows.tolist()]
        return [Records(view, value.link.children(p)) for p in value.parents.tolist()]

    def refuse(self) -> None:
        self.refused = True
        raise Bail(LISTS)

    def each(self, fn: Callable, values: list, n: int) -> Column:
        """Call `fn` once per position, on ordinary Python values. Slowish but always exact."""
        self.one_by_one, self.in_blocks = True, False
        lists = [repeat(v.value, n) if isinstance(v, Const) else self.pylist(v, n)
                 for v in values]
        return self.collected(list(map(fn, *lists)) if lists else [fn() for _ in range(n)], n)

    def collected(self, out: list, n: int) -> Column:
        if len(out) != n:
            raise Bail("a helper raised StopIteration")  # list(map(...)) takes that as the end
        if any(t in (Record, Records) for t in set(map(type, out))):
            raise Bail("a helper returned a record")
        return from_list(out, strict=True)

    def binary(self, fn: Callable, a: Any, b: Any, n: int) -> Any:
        if isinstance(a, Const) and isinstance(b, Const):
            value = fn(a.value, b.value)
            return self.each(fn, [a, b], n) if is_mutable(value) else Const(value)
        x, y = _number(a), _number(b)
        if x is None or y is None:
            return self.each(fn, [a, b], n)
        if fn in (op.add, op.sub, op.mul, op.truediv, op.floordiv, op.mod):
            return _arithmetic(fn, x, y)
        if fn in (op.and_, op.or_, op.xor) and "f" not in x.kind + y.kind \
                and not (x.mixed or y.mixed):
            if x.kind == y.kind == "b":
                return Column(fn(x.data, y.data))
            return Column(fn(x.whole(), y.whole()))
        return self.each(fn, [a, b], n)

    def compare(self, sign: ast.cmpop, a: Any, b: Any, n: int) -> Any:
        if isinstance(sign, (ast.Is, ast.IsNot)):
            for one, other in ((a, b), (b, a)):
                if isinstance(other, Const) and other.value is None:
                    gone = _is_none(one, n)
                    return Column(gone if isinstance(sign, ast.Is) else ~gone)
            raise Bail("`is` with something other than None")
        if isinstance(sign, (ast.In, ast.NotIn)):
            if isinstance(b, (Rows, Many)) or isinstance(a, (Rows, Many)):
                raise Bail("`in` with records")
            fn = (lambda v, box: v in box) if isinstance(sign, ast.In) else (
                lambda v, box: v not in box)
            return self.each(fn, [a, b], n)
        fn = _COMPARE[type(sign)]
        if isinstance(a, Const) and isinstance(b, Const):
            return Const(fn(a.value, b.value))
        equality = fn in (op.eq, op.ne)
        x, y = _number(a, missing_ok=equality), _number(b, missing_ok=equality)
        if x is None or y is None:
            return self.each(fn, [a, b], n)
        if x.kind != y.kind and "f" in x.kind + y.kind:
            out = fn(x.exact(), y.exact())
        else:
            out = fn(x.data, y.data)
        if equality and (x.missing is not None or y.missing is not None):
            gone_x = np.zeros(n, bool) if x.missing is None else x.missing
            gone_y = np.zeros(n, bool) if y.missing is None else y.missing
            both = gone_x & gone_y
            out = np.where(gone_x | gone_y, both if fn is op.eq else ~both, out)
        return Column(np.asarray(out))


class Number:
    """A bool / int / float operand: an array, or one plain number."""

    __slots__ = ("data", "kind", "mixed", "missing")

    def __init__(self, data: Any, kind: str, mixed: bool, missing: np.ndarray | None):
        self.data, self.kind, self.mixed, self.missing = data, kind, mixed, missing

    def whole(self) -> Any:
        """As int64. Python's True is the number 1."""
        if self.kind != "b":
            return self.data
        return self.data.astype(np.int64) if isinstance(self.data, np.ndarray) else int(self.data)

    def exact(self) -> Any:
        """As float64, refusing whole numbers a float cannot hold."""
        data = self.whole()
        if isinstance(data, np.ndarray):
            return exact_float(Column(data))
        if isinstance(data, int) and not -EXACT <= data <= EXACT:
            raise Bail("a whole number too big for a float")
        return float(data)

    def range(self) -> tuple[int, int]:
        data = self.whole()
        if isinstance(data, np.ndarray):
            return int(data.min()), int(data.max())
        return data, data


def _number(value: Any, missing_ok: bool = False) -> Number | None:
    if isinstance(value, Const):
        kind = {bool: "b", int: "i", float: "f"}.get(type(value.value))
        if kind is None or value.value != value.value:
            return None
        if kind == "i" and not INT_MIN <= value.value <= INT_MAX:
            return None
        return Number(value.value, kind, False, None)
    if isinstance(value, Column) and value.kind != "O":
        if value.missing is not None and not missing_ok:
            return None  # each() passes None on, and Python complains as usual
        return Number(value.data, value.kind, value.mixed, value.missing)
    return None


def _strict() -> Any:
    return np.errstate(divide="raise", over="raise", invalid="raise", under="ignore")


def _arithmetic(fn: Callable, x: Number, y: Number) -> Column:
    if fn in (op.truediv, op.floordiv, op.mod) and np.any(np.equal(y.data, 0)):
        raise Bail("division by zero")
    if x.kind != "f" and y.kind != "f" and fn is not op.truediv:
        a, b = x.whole(), y.whole()
        (alo, ahi), (blo, bhi) = x.range(), y.range()
        if fn is op.add:
            low, high = alo + blo, ahi + bhi
        elif fn is op.sub:
            low, high = alo - bhi, ahi - blo
        elif fn is op.mul:
            corners = (alo * blo, alo * bhi, ahi * blo, ahi * bhi)
            low, high = min(corners), max(corners)
        else:
            low, high = (0, INT_MAX + 1) if alo == INT_MIN else (0, 0)
        if low < INT_MIN or high > INT_MAX:
            raise Bail("a very large whole number")
        return Column(fn(a, b))
    a, b = x.exact(), y.exact()
    if fn in (op.floordiv, op.mod) and not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise Bail("infinity in a remainder")
    with _strict():
        out = fn(a, b)
    mixed = (x.mixed or y.mixed) and fn is not op.truediv
    if mixed and np.abs(out).max() >= EXACT:  # 2**53 + 1 may have been rounded to 2**53
        raise Bail("a very large whole number")
    if mixed and np.any(np.signbit(out) & (out == 0)):
        raise Bail("a zero that may be a whole number")  # whole numbers have no -0.0
    return Column(out, mixed=mixed)


def _literal(node: ast.expr) -> Const | None:
    """`["a", "b"]` or `{"a": 1}` used only for a lookup, so all rows can share it."""
    if isinstance(node, (ast.List, ast.Set, ast.Dict)):
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError):
            return None
        inside = value.values() if isinstance(value, dict) else value
        return None if any(map(is_mutable, inside)) else Const(value)
    return None


def _has_lists(values: list) -> bool:
    return any(isinstance(v, Column) and v.has_lists for v in values)


def _only_reads(fn: Any) -> bool:
    return _in(fn, _READERS) or isinstance(getattr(fn, "__self__", None), (str, bytes))


def _holds_mutable(value: Column) -> bool:
    if value.kind != "O" or (value.uniform is not None and issubclass(value.uniform, str)):
        return False
    return any(map(is_mutable, value.data.tolist()))


def _surely(value: Any, kind: str) -> bool:
    """Did the rule return this kind of number on some row, beyond doubt?"""
    if isinstance(value, Column):
        return value.kind == kind and not value.mixed and not (
            value.missing is not None and value.missing.all())
    return value is not None and const_kind(value) == kind


def _is_none(value: Any, n: int) -> np.ndarray:
    if isinstance(value, Const):
        return np.full(n, value.value is None)
    if isinstance(value, Rows):
        return value.rows < 0
    if isinstance(value, Many):
        return np.zeros(n, dtype=bool)
    return np.zeros(n, dtype=bool) if value.missing is None else value.missing.copy()


def _call(fn: Callable, args: Any, names: list[str]) -> Any:
    if not names:
        return fn(*args)
    split = len(args) - len(names)
    return fn(*args[:split], **dict(zip(names, args[split:])))


# -- built-in functions with a fast version. Return None to fall back to each(). -------


def _fast_minmax(pick: Callable) -> Callable:
    def fast(run: Run, args: list, n: int) -> Any:
        if len(args) < 2 or all(isinstance(a, Const) for a in args):
            return None
        numbers = [_number(a) for a in args]
        if any(x is None for x in numbers):
            return None
        kinds = {x.kind for x in numbers}
        parts = [x.exact() if "f" in kinds else x.whole() if "i" in kinds else x.data
                 for x in numbers]
        out, winner = np.broadcast_to(parts[0], n), np.zeros(n, dtype=np.int64)
        for i, part in enumerate(parts[1:], 1):
            better = pick(part, out)
            out = np.where(better, part, out)
            winner = np.where(better, i, winner)
        used = [numbers[i] for i in np.unique(winner)]
        if any(x.mixed for x in used):
            return Column(out, mixed=True)
        kinds = {x.kind for x in used}
        if len(kinds) == 1:  # min(o.qty, 99.5) is still an int if no row reached 99.5
            return Column(out.astype({"b": bool, "i": np.int64, "f": np.float64}[kinds.pop()]))
        return Column(out, mixed=True)
    return fast


def _fast_abs(run: Run, args: list, n: int) -> Any:
    x = _number(args[0]) if len(args) == 1 and isinstance(args[0], Column) else None
    if x is None:
        return None
    data = x.whole()
    if x.kind != "f" and int(data.min()) == INT_MIN:
        return None
    return Column(np.abs(data), mixed=x.mixed and x.kind == "f")


def _whole_numbers(data: np.ndarray) -> Column | None:
    """Float results that are whole, as Python ints."""
    if not np.all(np.isfinite(data)) or np.abs(data).max() >= 2.0**63:
        return None
    return Column(data.astype(np.int64))


def _fast_round(run: Run, args: list, n: int) -> Any:
    x = _number(args[0]) if args and isinstance(args[0], Column) else None
    if x is None or len(args) > 2:
        return None
    digits = None
    if len(args) == 2:
        if not isinstance(args[1], Const):
            return None
        digits = args[1].value
        if digits is not None and (type(digits) is not int or not 0 <= digits <= 22):
            return None
    if x.kind != "f":
        return Column(x.whole())
    if digits is None:
        return _whole_numbers(np.rint(x.data))
    # Python rounds the exact decimal value of a float; NumPy's round() does not (2.675).
    # Scaling is off by at most one unit in the last place, so only values that land close
    # to a tie need a closer look.
    if not np.all(np.isfinite(x.data)) or float(np.abs(x.data).max()) * 10.0**digits > 2.0**50:
        return None
    scale = 10.0**digits
    scaled = x.data * scale
    size = np.abs(scaled)
    whole = np.rint(scaled)
    risky = np.flatnonzero(np.abs(size - np.floor(size) - 0.5) <= size * 2.0**-51 + 2.0**-1000)
    if len(risky):
        whole[risky] = _round_near_tie(x.data[risky], scale, scaled[risky])
    return Column(whole / scale, mixed=x.mixed)


def _halves(x: Any) -> tuple[Any, Any]:
    """Two floats of at most 26 bits each that add up to exactly `x` (Veltkamp)."""
    big = x * 134217729.0  # 2**27 + 1
    high = big - (big - x)
    return high, x - high


def _round_near_tie(x: np.ndarray, scale: float, scaled: np.ndarray) -> np.ndarray:
    """`x * scale` rounded to a whole number as if it had no rounding error, half to even.

    `scale` is a power of ten that a float holds exactly, and `scaled`, the float product, is
    within a few units in the last place of a tie. The error of a float product is itself a
    float (Dekker), so it can be calculated and used to see on which side of the tie `x` is.
    """
    (a, b), (c, d) = _halves(x), _halves(scale)
    lost = ((a * c - scaled) + a * d + b * c) + b * d
    low = np.floor(scaled)
    # A product just under a whole number is not near a tie, so the tie is low + 0.5.
    side = (scaled - (low + 0.5)) + lost
    up = np.where(side == 0, low % 2 != 0, side > 0)
    return np.copysign(low + up, x)


def _fast_to_int(convert: Callable) -> Callable:
    def fast(run: Run, args: list, n: int) -> Any:
        x = _number(args[0]) if len(args) == 1 and isinstance(args[0], Column) else None
        if x is None:
            return None
        return Column(x.whole()) if x.kind != "f" else _whole_numbers(convert(x.data))
    return fast


def _fast_float(run: Run, args: list, n: int) -> Any:
    x = _number(args[0]) if len(args) == 1 and isinstance(args[0], Column) else None
    return None if x is None else Column(x.whole().astype(np.float64))


def _fast_bool(run: Run, args: list, n: int) -> Any:
    if len(args) != 1 or isinstance(args[0], Const):
        return None
    return Column(run.truth(args[0], n))


def _fast_len(run: Run, args: list, n: int) -> Any:
    if len(args) == 1 and isinstance(args[0], Many):
        return Column(args[0].link.counts(args[0].parents))
    return None


def _fast_sqrt(run: Run, args: list, n: int) -> Any:
    x = _number(args[0]) if len(args) == 1 and isinstance(args[0], Column) else None
    if x is None:
        return None
    data = x.exact()
    return None if data.min() < 0 else Column(np.sqrt(data))


_FAST = {
    builtins.min: _fast_minmax(op.lt), builtins.max: _fast_minmax(op.gt),
    builtins.abs: _fast_abs, builtins.round: _fast_round, builtins.int: _fast_to_int(np.trunc),
    builtins.float: _fast_float, builtins.bool: _fast_bool, builtins.len: _fast_len,
    math.floor: _fast_to_int(np.floor), math.ceil: _fast_to_int(np.ceil),
    math.trunc: _fast_to_int(np.trunc), math.sqrt: _fast_sqrt,
}


def _in(fn: Any, known: Any) -> bool:
    try:
        return fn in known
    except TypeError:  # not hashable
        return False


def _known(fn: Any) -> Callable | None:
    return _FAST[fn] if _in(fn, _FAST) else None


def _known_pure(fn: Any) -> bool:
    return _in(fn, _PURE)
