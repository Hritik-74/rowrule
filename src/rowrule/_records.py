"""One record at a time: the object a rule receives, and the loop that runs the original
function on every row. This path defines the right answer; the column engine must match it.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from ._columns import Column, from_list, own_one, stored
from ._errors import CycleError, UnknownField

if TYPE_CHECKING:
    from ._source import Rule
    from ._table import Table

_HERE = os.path.dirname(__file__)
_PLAIN = {bool, int, float, str, type(None)}
Path = tuple  # steps taken through links to get from the rule's own row to another table


class Failure:
    """An exception raised by a rule, and where. A rule that reads the value fails with the
    same exception, exactly as if it had called the other rule itself."""

    __slots__ = ("error", "table", "rule", "row")

    def __init__(self, error: BaseException, table: str, rule: str, row: int):
        self.error, self.table, self.rule, self.row = error, table, rule, row


class View:
    """Reads fields of one table on behalf of records. Shared by all records of a run."""

    def __init__(self, table: Table, path: Path, note: Callable[[Path, str, str], None],
                 bulk: bool):
        self.table, self.path, self.note, self.bulk = table, path, note, bulk
        self.getters: dict[str, Callable[[int], Any]] = {}
        self.direct = self.getters  # what records may use without calling get()
        self.passed_on: list[Failure] = []  # the failure of another rule that was just raised
        # A rule may sort a list it finds in a cell, or take something out. So each call of a
        # rule gets copies of its own, and gets the same copy if it reads the cell twice.
        self.copies: dict[tuple[str, str, int], Any] = {}
        self.lists: dict[tuple[str, str], list] = {}  # whole columns, when `bulk`
        self.refuse: Callable[[], None] | None = None  # set by the engine, which has no such calls

    def get(self, name: str, row: int) -> Any:
        getter = self.getters.get(name)
        if getter is None:
            try:
                getter = self.make(name)
            except UnknownField as err:
                getter = _refuse(str(err))  # looking for similar names is slow: do it once
            self.getters[name] = getter
        return getter(row)

    def make(self, name: str) -> Callable[[int], Any]:
        kind, link = self.table._field(name)
        if kind == "one":
            view, index = self.step(kind, link), link.index
            return lambda row: Record(view, int(index[row])) if index[row] >= 0 else None
        if kind == "many":
            view = self.step(kind, link)
            return lambda row: Records(view, link.children(row))
        return self.field(name)

    def step(self, kind: str, link: Any) -> View:
        group = self.table._group
        target = group.tables[link.target if kind == "one" else link.source]
        view = type(self)(target, (*self.path, (kind, link.source, link.name)),
                          self.note, self.bulk)
        view.passed_on, view.copies, view.refuse = self.passed_on, self.copies, self.refuse
        view.lists = self.lists  # a rule that follows itself up a chain has a view for each step
        return view

    def field(self, name: str) -> Callable[[int], Any]:
        self.note(self.path, self.table._name, name)
        column = self.table._column(name)
        read = column.item
        if self.bulk:
            key = self.table._name, name
            if key not in self.lists:
                self.lists[key] = column.tolist()
            read = self.lists[key].__getitem__
        if column.has_lists:
            if self.refuse is not None:
                self.refuse()
            read = self.copying(name, read)
        if not column.errors:
            return read
        errors, passed_on = column.errors, self.passed_on

        def careful(row: int) -> Any:
            if row not in errors:
                return read(row)
            passed_on[:] = [errors[row]]
            raise errors[row].error.with_traceback(None)
        return careful

    def copying(self, name: str, read: Callable[[int], Any]) -> Callable[[int], Any]:
        copies, table = self.copies, self.table._name

        def copied(row: int) -> Any:
            key = table, name, row
            if key in copies:
                return copies[key]
            value = copies[key] = own_one(read(row))
            return value
        return copied


def _refuse(message: str) -> Callable[[int], Any]:
    def refuse(row: int) -> Any:
        raise UnknownField(message)
    return refuse


class Record:
    """One row. Fields are attributes: `o.total`, or `o["any name"]`."""

    __slots__ = ("__rr_view__", "__rr_row__")  # names that no column can have

    def __init__(self, view: View, row: int):
        object.__setattr__(self, "__rr_view__", view)
        object.__setattr__(self, "__rr_row__", row)

    def __getattr__(self, name: str) -> Any:
        getter = self.__rr_view__.direct.get(name)
        if getter is not None:
            return getter(self.__rr_row__)
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return self.__rr_view__.get(name, self.__rr_row__)

    def __getitem__(self, name: str) -> Any:
        if not isinstance(name, str):
            raise TypeError(f"use a field name, not {name!r}")
        return self.__rr_view__.get(name, self.__rr_row__)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a rule cannot change a record (tried to set {name!r}). "
                             "Return the new value from a rule instead")

    __iter__ = None

    def __contains__(self, name: Any) -> bool:
        raise TypeError("`in` does not work on a record: all rows have the same fields. "
                        "To see if a value is there, use `o.total is not None`")

    def __eq__(self, other: Any) -> bool:
        return (isinstance(other, Record) and self.__rr_row__ == other.__rr_row__
                and self.__rr_view__.table._name == other.__rr_view__.table._name)

    def __hash__(self) -> int:
        # A cache that outlives an edit would keep answering with old values.
        raise TypeError("a record cannot be a dict key, a set member or an argument of a cached "
                        "function. Use one of its fields, such as its id")

    def __repr__(self) -> str:
        view, row = self.__rr_view__, self.__rr_row__
        table = view.table
        values = [f"{k}={view.get(k, row)!r}" for k in list(table._inputs)[:12]]
        return f"<{table._name} row {row}: {', '.join(values)}>"


class Records:
    """The rows on the other side of a link, for example `customer.orders`."""

    __slots__ = ("_view", "_rows")

    def __init__(self, view: View, rows: np.ndarray):
        self._view, self._rows = view, rows.tolist()

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[Record]:
        view = self._view
        return (Record(view, row) for row in self._rows)

    def __getitem__(self, at: Any) -> Any:
        if isinstance(at, slice):
            return [Record(self._view, row) for row in self._rows[at]]
        return Record(self._view, self._rows[at])

    def __eq__(self, other: Any) -> Any:
        if not isinstance(other, (list, Records)):
            return NotImplemented
        return list(self) == list(other)

    __hash__ = None

    def __repr__(self) -> str:
        return f"<{len(self)} rows of {self._view.table._name}>"


def holds_record(value: Any) -> bool:
    """Without recursion: JSON can be nested more deeply than Python's stack allows."""
    todo, seen = [value], set()
    while todo:
        value = todo.pop()
        if type(value) in (Record, Records):
            return True
        if isinstance(value, dict):
            inner = value.values()
        elif isinstance(value, (list, tuple, set, frozenset)):
            inner = value
        else:
            continue
        if id(value) not in seen:
            seen.add(id(value))
            todo += [v for v in inner if type(v) not in _PLAIN]
    return False


def in_one_rule(error: BaseException) -> bool:
    """Was it the nesting inside one rule that filled the stack, and not a chain of rules?"""
    step = error.__traceback__
    while step is not None:
        code = step.tb_frame.f_code
        if code.co_name == "_column" and code.co_filename.startswith(_HERE):
            return False
        step = step.tb_next
    return True


def is_own_recursion(error: BaseException) -> bool:
    """Was it the user's own function, with the values of this row, that filled the stack? It
    called itself without end, or something like json.loads found a text with 100,000 brackets.
    Otherwise it was rowrule, or the code that called it, which says nothing about this row."""
    step, own = error.__traceback__, 0
    frame = None if step is None else step.tb_frame
    while step is not None:
        own += not step.tb_frame.f_code.co_filename.startswith(_HERE)
        step = step.tb_next
    if own > 50 or not in_one_rule(error):
        return own > 50
    depth = 0
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    return depth * 2 < sys.getrecursionlimit()  # there was room enough when the rule started


def run_records(rule: Rule, table: Table, rows: np.ndarray,
                note: Callable[[Path, str, str], None]) -> Column:
    """Call the original function once per row. Failing rows are collected, not hidden."""
    view = View(table, (), note, bulk=len(rows) * 8 >= len(table))
    fn, copies, out = rule.fn, view.copies, []
    errors: dict[int, Failure] = {}
    for row in rows.tolist():
        if copies:
            copies.clear()
        try:
            value = fn(Record(view, row))
            if type(value) not in _PLAIN and holds_record(value):
                raise TypeError("a rule must return a value, not a record. "
                                "Return one of its fields instead")
        except CycleError:
            raise
        except Exception as err:  # also a MemoryError, for example of "x" * o.count
            if isinstance(err, RecursionError) and not is_own_recursion(err):
                raise
            if view.passed_on and view.passed_on[0].error is err:
                errors[row] = view.passed_on[0]
            else:  # without its traceback, which would keep every local variable alive
                errors[row] = Failure(err.with_traceback(None), table._name, rule.name, row)
            value = None
        out.append(value)
    column = stored(from_list(out))
    column.errors = errors or None
    return column
