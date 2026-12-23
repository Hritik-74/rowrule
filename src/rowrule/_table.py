"""Tables: inputs, rules, links between tables, edits and what-if copies."""

from __future__ import annotations

import datetime
import difflib
import functools
import linecache
import os
import random
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any, TypeVar

import numpy as np

from ._columns import (
    EXACT,
    Bail,
    Column,
    all_missing,
    exact_float,
    for_user,
    from_list,
    from_values,
    is_missing,
    may_hold_containers,
    objects,
    own,
    stored,
    type_is_certain,
)
from ._engine import Run
from ._errors import CycleError, RuleError, SlowRuleWarning, UnknownField
from ._explain import Why, error_text, explain, fail_again, printable, value_text
from ._records import Failure, Record, View, in_one_rule, is_own_recursion, run_records
from ._source import TOO_DEEP, Rule, settled, unchanged

SMALL = 50  # up to this many rows, calling the function directly is quicker
_ALL = "all"  # marks a rule whose every row must be recalculated
_PANDAS_ROW = {"get", "keys", "items", "values", "to_dict", "iloc", "loc", "at", "iat", "index",
               "name", "isna", "notna", "isnull", "notnull", "apply", "copy"}
_PANDAS_TABLE = {"drop": "To take rows out, use table.remove(rows)",
                 "assign": "To add a column, use table.add(name=values)",
                 "insert": "To add a column, use table.add(name=values)"}
_PARTLY = "partly"  # some steps of a rule ran as ordinary Python, one value at a time
_HERE = os.path.dirname(os.path.abspath(__file__))


class Link:
    """`source.on` points at `target.key`. Row numbers are worked out once, on first use."""

    def __init__(self, plan: LinkPlan, group: Group):
        self.name, self.back = plan.name, plan.back
        self.source, self.target = plan.source, plan.target
        keys = _key_values(group.tables[plan.target], plan.key)
        where: dict[Any, int] = {}
        for row, value in enumerate(keys):
            if value is not None and where.setdefault(value, row) != row:
                raise ValueError(
                    f"cannot link to {plan.target!r}: {_columns_text(plan.key)}="
                    f"{value_text(value)} is on rows {where[value]} and {row}, "
                    "but a key must be unique")
        wanted = _key_values(group.tables[plan.source], plan.on)
        self.index = np.fromiter((-1 if v is None else where.get(v, -1) for v in wanted),
                                 dtype=np.int64, count=len(wanted))
        present = next((v for v in wanted if v is not None), None)
        if present is not None and where and not (self.index >= 0).any():
            group.warnings.append((
                f"no {plan.source}.{_columns_text(plan.on)} matches any "
                f"{plan.target}.{_columns_text(plan.key)} (for example {value_text(present)} "
                f"against {value_text(next(iter(where)))}). Are both the same type?", UserWarning))
        order = np.argsort(self.index, kind="stable")
        self.order = order[np.searchsorted(self.index[order], 0):]
        self.starts = np.searchsorted(self.index[self.order], np.arange(len(keys) + 1))

    def children(self, parent: int) -> np.ndarray:
        return self.order[self.starts[parent]:self.starts[parent + 1]]

    def counts(self, parents: np.ndarray) -> np.ndarray:
        return self.starts[parents + 1] - self.starts[parents]

    def flatten(self, parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All children of all parents, plus which parent (by position) owns each."""
        counts = self.counts(parents)
        owner = np.repeat(np.arange(len(parents)), counts)
        inside = np.arange(len(owner)) - np.repeat(np.cumsum(counts) - counts, counts)
        return self.order[self.starts[parents][owner] + inside], owner


def _key_values(table: Table, names: tuple[str, ...]) -> list:
    """One value per row, or a tuple if the key has several columns. None if any is missing."""
    columns = [table._inputs[name].tolist() for name in names]
    if len(columns) == 1:
        return columns[0]
    return [None if None in value else value for value in zip(*columns)]


def _columns_text(names: tuple[str, ...]) -> str:
    return names[0] if len(names) == 1 else f"({', '.join(names)})"


class LinkPlan:
    """What the user asked for. The Link itself is built when a rule first needs it."""

    def __init__(self, name: str, source: str, target: str, on: tuple[str, ...],
                 key: tuple[str, ...], back: str | None):
        self.name, self.source, self.target = name, source, target
        self.on, self.key, self.back = on, key, back
        self.link: Link | None = None

    def get(self, group: Group) -> Link:
        if self.link is None:
            self.link = Link(self, group)
        return self.link

    def fresh(self) -> LinkPlan:
        return LinkPlan(self.name, self.source, self.target, self.on, self.key, self.back)

    def uses(self, table: str, field: str) -> bool:
        return (self.source == table and field in self.on) or \
            (self.target == table and field in self.key)


class Group:
    """Tables that are linked to each other. A fork copies the whole group."""

    def __init__(self) -> None:
        self.tables: dict[str, Table] = {}
        self.links: dict[tuple[str, str], LinkPlan] = {}
        self.running: list[tuple[str, str]] = []
        # Rules in or above a circle, found during one read. Without it, each rule would try the
        # one below it twice: 2 ** 30 times for 30 rules.
        self.circles: dict[tuple[str, str], str] | None = None
        self.lock = threading.RLock()
        self.warnings: list[tuple[str, type[Warning]]] = []

    def emit_warnings(self) -> None:
        while self.warnings:
            _warn(*self.warnings.pop(0))

    def split(self) -> None:
        """Hand the tables over to new groups, one for each set of tables that touch each other.

        They all have the lock of this group. Whoever calls this holds it, so no other thread
        sees the tables while some have moved and some have not.
        """
        left, groups = dict(self.tables), []
        while left:
            part, todo = set(), [next(iter(left))]
            while todo:
                name = todo.pop()
                if name not in part:
                    part.add(name)
                    todo += [p.target for p in self.links.values() if p.source == name]
                    todo += [p.source for p in self.links.values() if p.target == name]
            group = Group()
            group.lock = self.lock
            group.tables = {name: left.pop(name) for name in part}
            group.links = {k: p for k, p in self.links.items() if p.source in part}
            groups.append(group)
        before = [(table, table._group, table._states) for table in self.tables.values()]
        try:
            for group in groups:
                for table in group.tables.values():
                    table._group, table._states = group, {}
        except BaseException:  # Ctrl-C: all tables move, or none
            for table, group, states in before:
                table._group, table._states = group, states
            raise


class State:
    """A calculated column and what it was made from: columns, and globals such as RATE."""

    __slots__ = ("column", "reads", "outside", "dirty")

    def __init__(self, column: Column, reads: frozenset, outside: list, dirty: Any = None):
        self.column, self.reads, self.outside = column, reads, outside
        self.dirty = dirty  # None, an array of rows that are out of date, or _ALL


class Report(str):
    """Text that prints nicely at the prompt."""

    def __repr__(self) -> str:
        return str(self)


class Check:
    """Result of `Table.check()`. True when every compared value was identical."""

    def __init__(self, compared: int, failed: int, differences: list[tuple[str, int, Any, Any]]):
        self.compared, self.failed, self.differences = compared, failed, differences

    def __bool__(self) -> bool:
        return not self.differences

    def __repr__(self) -> str:
        if self:
            text = f"OK: {self.compared - self.failed} values identical to plain Python"
            return text + (f"; {self.failed} more raise the same error in both (see errors())"
                           if self.failed else "")
        lines = [f"{len(self.differences)} of {self.compared} values differ from plain Python"]
        lines += [f"  row {row}, {rule}: rowrule {value_text(ours)}, "
                  f"Python {value_text(theirs)}"
                  for rule, row, ours, theirs in self.differences[:10]]
        return "\n".join(lines)


_LINKING = threading.RLock()  # one link() at a time, or two could wait for each other
_counter = iter(range(1, 10**9))


def table(data: Any, rules: Iterable[Callable[[Any], Any]] = (), *, name: str | None = None,
          engine: str = "auto") -> Table:
    """Create a table from a pandas DataFrame, a dict of columns, or a list of dicts.

    Args:
        data: the input columns. They are copied, so later changes to `data` have no effect.
        rules: plain functions. Each takes one record and returns one value, and becomes a
            calculated column named after the function.
        name: used in messages and in `Table.tables`.
        engine: "auto", or "python" to always run the original functions row by row.
    """
    if engine not in ("auto", "python", "columns"):
        raise ValueError(f"engine must be 'auto' or 'python', not {engine!r}")
    if callable(rules):
        rules = [rules]
    columns, index = _read(data)
    return Table(columns, [Rule(fn) for fn in rules], name or f"table{next(_counter)}", index,
                 engine)


def _read(data: Any) -> tuple[dict[str, Column], Any]:
    index = None
    if hasattr(data, "columns") and hasattr(data, "iloc"):
        if len(set(data.columns)) != len(data.columns):
            twice = _plain(data.columns[data.columns.duplicated()][0])
            raise ValueError(f"the DataFrame has two columns named {twice!r}. Rename one of them")
        pairs = [(name, data.iloc[:, i]) for i, name in enumerate(data.columns)]
        index = data.index.copy()
    elif isinstance(data, dict):
        pairs = list(data.items())
        series = [(k, v) for k, v in pairs if hasattr(v, "index") and hasattr(v, "array")]
        for key, values in series[1:]:
            first = series[0]
            if len(values) == len(first[1]) and not values.index.equals(first[1].index):
                raise ValueError(f"the Series for {first[0]!r} and {key!r} have different indexes, "
                                 "and rowrule works by position. Pass a DataFrame, or "
                                 "series.to_numpy() if the order is right")
    elif isinstance(data, (list, tuple)) and all(isinstance(row, dict) for row in data):
        if not data:
            raise ValueError("an empty list has no columns. Pass a dict such as {'total': []}")
        names = dict.fromkeys(key for row in data for key in row)
        pairs = [(key, [row.get(key) for row in data]) for key in names]
    else:
        hint = " Try data.to_pandas()." if hasattr(data, "to_pandas") else ""
        raise TypeError("data must be a pandas DataFrame, a dict of columns or a list of dicts, "
                        f"not {type(data).__name__}.{hint}")
    if not pairs:
        raise ValueError("a table needs at least one column")
    columns = {}
    for key, values in pairs:
        _check_name(key)
        columns[key] = from_values(values, name=key).freeze()
    sizes = {key: len(column) for key, column in columns.items()}
    if len(set(sizes.values())) > 1:
        raise ValueError(f"columns have different lengths: {sizes}")
    return columns, index


def _check_name(key: Any) -> None:
    if not isinstance(key, str):
        hint = "For a DataFrame: df.columns = [str(c) for c in df.columns]"
        if isinstance(key, tuple):
            hint = 'For a DataFrame: df.columns = ["_".join(map(str, c)) for c in df.columns]'
        raise TypeError(f"column names must be text, not {_plain(key)!r}. {hint}")
    if key.startswith("__") and key.endswith("__"):
        raise ValueError(f"Python uses names like {key!r} itself. Rename the column")


_Method = TypeVar("_Method", bound=Callable[..., Any])


def _alone(method: _Method) -> _Method:
    """One thread at a time: the whole method runs with the lock of the table's group, so what
    it looks at first is still true when it makes its change."""
    @functools.wraps(method)
    def run(self: Table, /, *args: Any, **named: Any) -> Any:
        while True:
            group = self._group
            with group.lock:
                if group is self._group:  # no link() or unlink() while this thread was waiting
                    return method(self, *args, **named)
    return run  # type: ignore[return-value]


class Table:
    """Input columns plus rules. Calculated columns are always up to date.

    `orders["payable"]` and `orders.payable` both give a read-only NumPy array.
    """

    def __init__(self, columns: dict[str, Column], rules: list[Rule], name: str, index: Any,
                 engine: str):
        self._inputs, self._name, self._index, self._engine = columns, name, index, engine
        self._size = len(next(iter(columns.values())))
        self._rules: dict[str, Rule] = {}
        for rule in rules:
            if rule.name in self._rules:
                raise ValueError(f"two rules are named {rule.name!r}")
            if rule.name in columns:
                raise ValueError(f"{rule.name!r} is both a column and a rule. Rename one of them")
            self._rules[rule.name] = rule
        self._states: dict[str, State] = {}
        self._notes: dict[str, str] = {}
        self._warned: set[str] = set()
        self._group = Group()
        self._group.tables[name] = self

    # -- looking at a table -------------------------------------------------------------

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        inputs, rules = printable(", ".join(self._inputs)), ", ".join(self._rules)
        return (f"<rowrule table {self._name!r}: {self._size} rows, inputs: {inputs}; "
                f"rules: {rules or 'none'}>")

    @property
    def name(self) -> str:
        """The name used in messages and in `tables`."""
        return self._name

    @property
    def fields(self) -> list[str]:
        """Input columns, then rules."""
        return [*self._inputs, *self._rules]

    @property
    def tables(self) -> dict[str, Table]:
        """This table and every table linked to it, by name."""
        return dict(self._group.tables)

    def __contains__(self, name: object) -> bool:
        return name in self._inputs or name in self._rules

    def __iter__(self) -> Any:
        raise TypeError("a rowrule table is not a list of rows. Use table['column'], "
                        "table.fields or table.to_pandas()")

    def __dir__(self) -> list[str]:
        return [*super().__dir__(), *(f for f in self.fields if f.isidentifier())]

    def __getitem__(self, name: str) -> np.ndarray:
        if not isinstance(name, str):
            raise TypeError(f"use a column name, for example table['total'], not {name!r}")
        return _to_numpy(self._ready(name))

    def __getattr__(self, name: str) -> np.ndarray:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self:
            pandas = sys.modules.get("pandas")
            if pandas is not None and hasattr(pandas.DataFrame, name):
                raise UnknownField(f"a rowrule table has no {name!r}. " + _PANDAS_TABLE.get(
                    name, "For a pandas DataFrame, use table.to_pandas()"))
        return self[name]

    def __setattr__(self, name: str, value: Any) -> None:
        if not name.startswith("_"):
            if name not in self:
                raise self._unknown(name, adding=True)
            raise AttributeError(f"use table[{name!r}] = ... to change a column")
        object.__setattr__(self, name, value)

    @_alone
    def to_pandas(self, errors: str = "raise") -> Any:
        """All columns, inputs and rules, as a new DataFrame with the original index.

        With errors="missing", rows where a rule failed are missing values instead of an error.
        """
        import pandas as pd

        if errors not in ("raise", "missing"):
            raise ValueError(f"errors must be 'raise' or 'missing', not {errors!r}")
        index = None if self._index is None else self._index.copy()
        columns = {name: self._ready(name, errors == "raise") for name in self.fields}
        return pd.DataFrame({name: _to_series(column, index, pd)
                             for name, column in columns.items()}, index=index)

    def errors(self, field: str) -> dict[int, BaseException]:
        """The rows where a rule failed, and the exception for each. Empty if all is well."""
        failures = self._ready(field, strict=False).errors or {}
        return {row: failures[row].error for row in sorted(failures)}

    @_alone
    def find(self, /, **equals: Any) -> int:
        """The position of the one row with these values: `orders.find(order_id=1042)`."""
        if not equals:
            raise TypeError("say what to find, for example find(order_id=1042)")
        hits: Any = range(self._size)
        for name, wanted in equals.items():
            column = self._ready(name)
            if (column.kind, type(wanted)) in (("i", int), ("f", float)) \
                    and column.missing is None and abs(wanted) < EXACT:
                rows = np.flatnonzero(column.data == wanted).tolist()
                same = set(rows)
                hits = rows if type(hits) is range else [row for row in hits if row in same]
                continue
            values = column.tolist()
            gone = is_missing(wanted)
            hits = [row for row in hits
                    if (values[row] is None if gone else _equal(values[row], wanted))]
        if len(hits) != 1:
            text = ", ".join(f"{k}={v!r}" for k, v in equals.items())
            raise LookupError(f"{len(hits)} rows of {self._name!r} have {text}; expected exactly 1")
        return hits[0]

    @_alone
    def position(self, label: Any) -> Any:
        """The position of the row with this pandas index label. For a list of labels, an array
        of positions: `orders.set(orders.position(["A-1", "A-7"]), "total", 0)`."""
        if isinstance(label, (list, np.ndarray)) or hasattr(label, "array"):
            return np.array([self._located(one) for one in label], dtype=np.int64)
        return self._located(label)

    def _located(self, label: Any) -> int:
        try:
            if self._index is None:
                found = range(self._size).index(label)
            else:
                found = self._index.get_loc(label)
        except (LookupError, TypeError, ValueError):
            found = slice(0, 0)
        if isinstance(found, (int, np.integer)):
            return int(found)
        count = len(np.arange(self._size)[found])  # a slice or a mask: not one single row
        raise LookupError(f"{count} rows of {self._name!r} have the index label {_plain(label)!r}; "
                          "expected exactly 1")

    # -- links ---------------------------------------------------------------------------

    def link(self, name: str, target: Table, *, on: str | Sequence[str],
             key: str | Sequence[str] | None = None, back: str | None = None) -> None:
        """Let rules follow a reference to another table.

        After `orders.link("customer", customers, on="customer_id", key="id", back="orders")`,
        rules on orders can read `o.customer.years`, and rules on customers can use
        `sum(x.total for x in c.orders)`. For a key made of several columns, pass lists.
        Linking again under the same name replaces the link.
        """
        if not isinstance(target, Table):
            raise TypeError("the second argument must be a rowrule table")
        here = (on,) if isinstance(on, str) else tuple(on)
        there = here if key is None else (key,) if isinstance(key, str) else tuple(key)
        if not here or len(here) != len(there):
            raise ValueError("on and key must name the same number of columns")
        for owner, columns in ((self, here), (target, there)):
            for column in columns:
                if column in owner._rules:
                    raise ValueError(f"{column!r} is a rule. A link needs an input column")
                if column not in owner._inputs:
                    raise owner._unknown(column)
        with _LINKING, self._group.lock, target._group.lock:
            mine, theirs = self._group, target._group
            both = set(mine.tables) & set(theirs.tables)
            if mine is not theirs and both:
                raise ValueError(
                    f"both sides have a table named {min(both)!r}. If one is an older version, "
                    f"rebuild {target._name!r} too, or unlink the old one first. If they are "
                    "different tables, give them different names: rr.table(..., name=...)")
            group = Group()
            group.tables = {**mine.tables, **theirs.tables}
            group.links = {**mine.links, **theirs.links}
            group.links.pop((self._name, name), None)
            for owner, new in ((self, name), (target, back)):
                if new is not None:
                    owner._check_free(new, group)
            if self is target and name == back:
                raise ValueError("name and back must be different")
            plan = LinkPlan(name, self._name, target._name, here, there, back)
            plan.get(group)  # a bad key raises here, before anything has changed
            group.links[self._name, name] = plan
            with group.lock:
                group.split()
        group.emit_warnings()

    def unlink(self, name: str) -> None:
        """Remove a link, using its name from either side."""
        with _LINKING, self._group.lock:
            links = self._group.links
            for key, plan in links.items():
                if key == (self._name, name) or (plan.target, plan.back) == (self._name, name):
                    group = Group()
                    group.tables = dict(self._group.tables)
                    group.links = {k: p for k, p in links.items() if k != key}
                    with group.lock:
                        group.split()
                    return
        raise self._unknown(name)

    def _check_free(self, name: Any, group: Group) -> None:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("__"):
            raise ValueError(f"a link needs a simple name, not {name!r}")
        self._check_unused(name, group)

    def _check_unused(self, name: str, group: Group) -> None:
        what = "a column" if name in self._inputs else "a rule" if name in self._rules else ""
        for plan in group.links.values():
            if (plan.source, plan.name) == (self._name, name):
                what = f"a link to table {plan.target!r}"
            elif (plan.target, plan.back) == (self._name, name):
                what = f"a link from table {plan.source!r}. To remove it, use unlink({name!r})"
        if what:
            raise ValueError(f"table {self._name!r} already has a field named {name!r}: {what}")

    def _field(self, name: str) -> tuple[str, Any]:
        """('column', None), ('one', Link) or ('many', Link)."""
        if name in self._inputs or name in self._rules:
            return "column", None
        group = self._group
        plan = group.links.get((self._name, name))
        if plan is not None:
            return "one", plan.get(group)
        for plan in group.links.values():
            if plan.target == self._name and plan.back == name:
                return "many", plan.get(group)
        raise self._unknown(name)

    def _unknown(self, name: Any, adding: bool = False) -> UnknownField:
        if not isinstance(name, str):
            raise TypeError(f"a field name must be text, not {name!r}")
        links = [p.name for p in self._group.links.values() if p.source == self._name]
        links += [p.back for p in self._group.links.values()
                  if p.target == self._name and p.back]
        known = [*self.fields, *links]
        close = difflib.get_close_matches(name, known, 1)
        has = f" It has: {printable(', '.join(known[:20]))}."
        hint = f" Did you mean {close[0]!r}?" if close else has
        if name in _PANDAS_ROW and not adding:
            hint = has + " A record is not a pandas row: read a field with o.total or " \
                         "o['total']; a missing value is None."
        elif not adding and not close and not links:
            hint += " A link to another table has to be made with link() first."
        if adding:
            example = f"{name}=..." if name.isidentifier() else f"{{{name!r}: ...}}"
            hint += f" To add a new column, use table.add({example})."
        return UnknownField(f"table {self._name!r} has no field {name!r}.{hint}")

    # -- calculating ---------------------------------------------------------------------

    @_alone
    def _ready(self, name: str, strict: bool = True) -> Column:
        """A column for the user: everything it depends on is up to date."""
        if name not in self:
            raise self._unknown(name)
        group = self._group
        self._notice_globals()
        outer = group.circles
        try:
            if outer is None:
                group.circles = {}
            for t, rule in self._deep_order(name):
                try:
                    t._column(rule)
                except CycleError:
                    pass  # the loop may be in a branch that no row takes
            column = self._column(name)
        finally:
            group.circles = outer
        self._group.emit_warnings()
        if strict and column.errors:
            raise self._rule_error(name, sorted(column.errors), column.errors)
        return column

    def _notice_globals(self) -> None:
        """If a global such as RATE has changed, results made with it are out of date."""
        for t in self._group.tables.values():
            for rule in t._rules.values():
                rule.refresh()
            for name, state in list(t._states.items()):
                if state.dirty is not _ALL and not unchanged(state.outside):
                    t._stale(name, None)
                    t._states[name] = State(state.column, state.reads, [], _ALL)

    def _deep_order(self, name: str) -> list[tuple[Table, str]]:
        """With very many rules, dependencies first: a long chain must not fill the stack."""
        tables = self._group.tables.values()
        if sum(len(t._rules) for t in tables) <= 40:
            return []
        order: list = []
        seen, todo = set(), [(self, name, False)]
        while todo:
            t, field, done = todo.pop()
            if done:
                order.append((t, field))
            elif (t._name, field) not in seen and field in t._rules:
                seen.add((t._name, field))
                state = t._states.get(field)
                if state is None or state.dirty is not None:
                    todo.append((t, field, True))
                    todo += [(other, read, False) for read in t._rules[field].reads
                             for other in tables if read in other._rules]
        return order

    def _column(self, name: str) -> Column:
        """An up-to-date column. Only rows that went stale are calculated again."""
        column = self._inputs.get(name)
        if column is not None:
            return column
        group = self._group
        with group.lock:
            state = self._states.get(name)
            if state is not None and state.dirty is None:
                return state.column
            here = (self._name, name)
            outer = group.circles
            circles = {} if outer is None else outer
            if here in circles:  # do not go all the way down to the circle again
                raise CycleError(circles[here])
            if here in group.running:
                loop = [*group.running[group.running.index(here):], here]
                raise CycleError(
                    "rules go round in a circle: " + " -> ".join(".".join(s) for s in loop)
                    + (f". Call it as a function instead: {name}(o) * 1.1, or {name}(o.boss) + 1"
                       if len(loop) == 2 else ""))
            running, depth, known = group.running, len(group.running), len(circles)
            try:
                group.circles = circles
                running.append(here)
                before, state = state, self._calculate(name, state)
                self._states[name] = state
                if before is not None and before.column.kind != state.column.kind:
                    try:
                        self._stale(name, None)
                    except BaseException:
                        self._forget()
                        raise
                if len(circles) != known:  # this rule has its own `except` for them
                    circles.clear()
            except CycleError as err:
                circles[here] = str(err)
                raise
            finally:
                # No function call here: Ctrl-C can come after a call, and what stayed in the
                # list would look like a circle for ever.
                group.circles = outer
                del running[depth:]
            return state.column

    def _calculate(self, name: str, old: State | None) -> State:
        rule = self._rules[name]
        if old is not None and old.dirty is not _ALL:
            # If a rule we read now has another type, 0 became 0.0 on every row, not just on
            # the edited ones. Then _column() marks this rule as out of date from top to bottom.
            try:
                for _, table_name, field in old.reads:
                    self._group.tables[table_name]._column(field)
                old = self._states[name]
            except CycleError:  # through something that this rule may not read any more
                old = None
        if old is not None and old.dirty is not _ALL and not len(old.dirty):
            outside = settled(old.outside, last_try=False)
            if outside is not None:
                return State(old.column, old.reads, outside)
        elif old is not None and old.dirty is not _ALL and len(old.dirty) * 2 <= self._size:
            part, reads = self._run(rule, old.dirty)
            outside = settled(old.outside, last_try=False)
            patched = None if outside is None else _patch(old.column, old.dirty, part)
            if outside is not None and patched is not None:
                return State(patched.freeze(), old.reads | reads, outside)
        for last_try in (False, True):
            before = rule.outside()
            column, reads = self._run(rule, np.arange(self._size))
            outside = settled(before, last_try)
            if outside is not None:  # else another thread changed a global in the middle
                break
        if not column.errors:
            self._warn_misspelled(rule)
        return State(column.freeze(), reads, outside or [])

    def _run(self, rule: Rule, rows: np.ndarray) -> tuple[Column, frozenset]:
        reads: set = set()

        def note(path: tuple, table_name: str, field: str) -> None:
            reads.add((path, table_name, field))

        reason = rule.slow
        if not len(rows):
            return Column(np.zeros(0)), frozenset()
        small = self._engine == "auto" and self._is_small(rule, rows)
        if reason is None and not small and self._engine != "python":
            try:
                run = Run(rule, self, note)
                column = _settled_type(run.go(rows))
            except CycleError:
                raise
            except Exception as err:  # with too little memory for all rows at once, too
                if not isinstance(err, RecursionError) or is_own_recursion(err):
                    reason = str(err) if isinstance(err, Bail) else f"{type(err).__name__}: {err}"
                elif in_one_rule(err):
                    reason = TOO_DEEP
                else:
                    raise
            else:
                self._notes[rule.name] = _PARTLY if run.one_by_one else ""
                return column, frozenset(reads)
        column = run_records(rule, self, rows, note)
        if not small:
            self._notes[rule.name] = reason or "engine='python'"
            if (reason and not column.errors and len(rows) >= 10_000
                    and rule.name not in self._warned):
                self._warned.add(rule.name)
                self._later(f"rule {rule.name!r} ran row by row on {len(rows)} rows ({reason}). "
                            "The answers are right, only slower to calculate", SlowRuleWarning)
        return column, frozenset(reads)

    def _is_small(self, rule: Rule, rows: np.ndarray) -> bool:
        """One customer may still have 50,000 orders."""
        if len(rows) > SMALL:
            return False
        group = self._group
        return all(plan.get(group).counts(rows).sum() <= SMALL * 20
                   for plan in group.links.values()
                   if plan.target == self._name and plan.back in rule.reads)

    def _warn_misspelled(self, rule: Rule) -> None:
        """`o.totl` in a branch that no row takes yet would otherwise wait for a bad day."""
        if (rule.name, "names") in self._warned:
            return
        self._warned.add((rule.name, "names"))
        for name in rule.own_fields:
            try:
                self._field(name)
            except UnknownField as err:
                self._later(f"rule {rule.name!r} reads {rule.param}.{name} in a branch that no "
                            f"row has taken yet, but {err}", UserWarning)

    def _later(self, message: str, category: type[Warning]) -> None:
        """Warn when the calculation is over. A warning can be an error, and one raised in the
        middle of a rule would be mistaken for a failure of that rule."""
        self._group.warnings.append((message, category))

    def _rule_error(self, name: str, rows: list[int], errors: dict[int, Failure]) -> RuleError:
        row = rows[0]
        failure = errors[row]
        many = f"{len(rows)} of {self._size} rows of {self._name!r}, first on " \
            if len(rows) > 1 else f"table {self._name!r}, "
        message = f"rule {name!r} failed on {many}{self._label(row)}"
        if (failure.table, failure.rule, failure.row) != (self._name, name, row):
            origin = self._group.tables[failure.table]
            below = origin._rule_error(failure.rule, [failure.row], {failure.row: failure})
            message += f", because {str(below)[0].lower()}{str(below)[1:]}"
            cause = below.cause
        else:
            values, cause = fail_again(self, row, name)
            if type(cause) is not type(failure.error):
                cause = failure.error
            message += f"\n  {error_text(cause)}"
            if isinstance(cause, AttributeError) and \
                    isinstance(cause.obj, (datetime.date, datetime.timedelta)):
                message += " (dates reach a rule as Python datetimes, not pandas Timestamps)"
            line = _failing_line(self._rules[name], cause)
            if line:
                message += f"\n  at {line}"
            if values:
                message += "\n  with " + ", ".join(values[-8:])
        error = RuleError(message, rule=name, table=self._name, rows=rows, cause=cause)
        error.__cause__ = cause
        return error

    def _index_label(self, row: int) -> Any:
        if self._index is None:
            return row
        return _plain(self._index[row])

    def _label(self, row: int) -> str:
        label = self._index_label(row)
        return f"row {row}" if type(label) is int and label == row \
            else f"row {row} (index {value_text(label)})"

    # -- changing ------------------------------------------------------------------------

    def __setitem__(self, name: str, value: Any) -> None:
        self.set(slice(None), name, value)

    @_alone
    def set(self, rows: Any, field: str, value: Any) -> None:
        """Change an input column on some rows: `orders.set(5, "total", 900)`.

        `rows` is a position, a slice, a list of positions or a True/False mask. For pandas
        index labels, use `orders.set(orders.position(labels), ...)`. Every rule
        that depends on the change is recalculated when it is next read, and only for the
        rows that need it.
        """
        if not isinstance(field, str):
            raise TypeError(f"field must be a column name, not {field!r}. "
                            "The order is set(rows, field, value)")
        if field in self._rules:
            raise TypeError(f"{field!r} is calculated by a rule. Change its inputs, or try a "
                            f"different rule with table.fork({field}=other_function)")
        if field not in self._inputs:
            raise self._unknown(field, adding=True)
        at = self._positions(rows)
        whole = isinstance(rows, slice) and rows == slice(None)
        one_row = np.ndim(rows) == 0 and not isinstance(rows, slice)
        listed = not one_row and _is_list(value)
        new = self._values(field, value, at, listed, whole)
        if not len(at):
            return
        old, changed = self._inputs[field], at
        if whole and listed:
            merged, changed = new, None  # a whole new column, of any type
        else:
            _check_type(field, old, new)
            merged = _patch(old, at, _adapted(new, old.kind))
            if merged is None or merged.kind != old.kind:
                # The column gets a new type, so every row looks different to a rule.
                values = old.tolist()
                for row, item in zip(at.tolist(), new.tolist()):
                    values[row] = item
                merged, changed = from_list(values), None
            merged.dtype = old.dtype
        try:
            self._replace_inputs({field: merged})
            self._stale(field, changed)
        except BaseException:  # even Ctrl-C must not leave old results looking up to date
            self._forget()
            raise

    def _values(self, field: str, value: Any, at: np.ndarray, listed: bool, whole: bool) -> Column:
        """What the user gave for these rows: a list of values, or one value for all of them."""
        if not listed:
            return from_values([value], name=field).take(np.zeros(len(at), dtype=np.int64))
        new = from_values(value, name=field)
        if len(new) != len(at):
            raise ValueError(f"{field!r}: {len(new)} values for {len(at)} rows")
        if hasattr(value, "index") and hasattr(value, "array"):
            self._check_same_index(f"the Series for {field!r}", value.index, None if whole else at)
        return new

    @_alone
    def add(self, /, *new: Any, **columns: Any) -> None:
        """Add rules and input columns: `orders.add(tax, region=["N", "S", "N"])`.

        A rule is a function, as in `rr.table()`. If the table already has a rule with that
        name, the new one takes its place. A column is a list, an array, a Series, or one value
        for every row. If its name is not a Python name, pass a dict: `{"unit price": [...]}`.

        After a new name, everything is calculated again when it is next read.
        """
        rules: dict[str, Rule] = {}
        given: list[tuple[Any, Any]] = []
        for item in new:
            if hasattr(item, "columns") and hasattr(item, "iloc"):
                self._check_same_index("the DataFrame", item.index)
                given += [(name, item.iloc[:, i]) for i, name in enumerate(item.columns)]
            elif isinstance(item, dict):
                given += item.items()
            else:
                for fn in item if isinstance(item, (list, tuple)) else [item]:
                    if not callable(fn):
                        what = repr(fn) if isinstance(fn, str) else type(fn).__name__
                        raise TypeError(f"add() takes rules (functions) and columns, not {what}. "
                                        "For a column, give its name: add(region=[...])")
                    rule = Rule(fn)
                    if rule.name in rules:
                        raise ValueError(f"two rules are named {rule.name!r}")
                    rules[rule.name] = rule
        given += columns.items()
        everyone = np.arange(self._size)
        inputs: dict[str, Column] = {}
        for name, value in given:
            _check_name(name)
            if name in self._inputs:
                raise ValueError(f"table {self._name!r} already has a column {name!r}. "
                                 f"To change it, use table[{name!r}] = ...")
            if name in inputs:
                raise ValueError(f"two columns are named {name!r}")
            if name in rules:
                raise ValueError(f"{name!r} is both a column and a rule. Rename one of them")
            self._check_unused(name, self._group)
            column = self._values(name, value, everyone, _is_list(value), True)
            column.mixed = False
            inputs[name] = column.freeze()
        unknown = [name for name in rules if name not in self._rules]
        for name in unknown:
            self._check_unused(name, self._group)
        before = self._inputs, dict(self._rules)
        try:
            if inputs or unknown:
                # Any rule may have looked for this name before and not found it, for example
                # with getattr(o, "region", None).
                self._forget()
                self._inputs = {**self._inputs, **inputs}
            for name, rule in rules.items():
                self._put(name, rule)
        except BaseException:  # Ctrl-C: all of it, or nothing
            self._inputs, self._rules = before
            self._forget()
            raise

    def _put(self, name: str, rule: Rule) -> None:
        """A new rule, or another one in the place of the old."""
        self._states.pop(name, None)
        self._notes.pop(name, None)
        self._warned -= {name, (name, "names")}
        self._rules[name] = rule
        self._stale(name, None)

    @_alone
    def remove(self, rows: Any) -> None:
        """Take rows out of the table: `orders.remove(5)` or `orders.remove(orders.total == 0)`.

        `rows` is a position, a slice, a list of positions or a True/False mask, as for `set`.
        The rows below move up, so positions change; pandas index labels stay with their rows.
        A link that pointed at a removed row now gives None.

        Everything is calculated again when it is next read, so remove many rows in one call
        rather than one by one.
        """
        at = self._positions(rows)
        if not len(at):
            return
        stays = np.ones(self._size, dtype=bool)
        stays[at] = False
        left = np.flatnonzero(stays)
        columns = {name: _kept(column, left) for name, column in self._inputs.items()}
        index = None if self._index is None else self._index[left]
        self._replace_inputs(columns, len(left), index)

    @_alone
    def append(self, rows: Any, index: Any = None) -> None:
        """Add rows at the end: one dict, a list of dicts, a dict of columns or a DataFrame.

        For a table with pandas index labels, `index` is the label of the new row, or a list of
        labels. Without it, new rows get the labels of the DataFrame, or numbers.

        Columns you leave out become missing values. Everything is calculated again when it is
        next read, so add many rows in one call rather than one by one.
        """
        if isinstance(rows, dict) and not all(map(_is_column, rows.values())):
            rows = [rows]  # also {"id": 7, "tags": ["new"]}: one row with a list in a cell
        if isinstance(rows, (list, tuple)) and not rows:
            return
        if isinstance(rows, (list, tuple)) and all(isinstance(row, dict) for row in rows):
            self._check_names(dict.fromkeys(name for row in rows for name in row))
        columns, labels = _read(rows)
        self._check_names(columns)
        size = len(next(iter(columns.values())))
        if not size:
            return
        merged = {}
        for name, old in self._inputs.items():
            new = columns.get(name) or all_missing(size)
            _check_type(name, old, new)
            merged[name] = _joined(old, _adapted(new, old.kind), new)
        if self._index is not None or index is not None:
            index = self._extended_index(size, labels, index)
        self._replace_inputs(merged, self._size + size, index)

    def _check_names(self, names: Iterable) -> None:
        for name in names:
            _check_name(name)
            if name in self._rules:
                raise TypeError(f"{name!r} is calculated by a rule and cannot be added")
            if name not in self._inputs:
                raise self._unknown(name, adding=True)

    def _extended_index(self, size: int, labels: Any, given: Any) -> Any:
        import pandas as pd

        old = self._labels()
        if given is not None:
            labels = pd.Index(given if isinstance(given, (list, np.ndarray))
                              or hasattr(given, "array") else [given])
            if len(labels) != size:
                raise ValueError(f"{len(labels)} index labels for {size} new rows")
        elif labels is None or _is_counting(old) or _is_counting(labels):
            start = self._size
            if old.dtype.kind in "iu" and not _is_counting(old) and self._size:
                start = max(start, int(old.max()) + 1)
            labels = pd.RangeIndex(start, start + size)
        new = old.append(labels)
        if old.is_unique and not new.is_unique:
            twice = _plain(new[new.duplicated()][0])
            raise ValueError(f"the index label {twice!r} would be there twice. Give the new rows "
                             "other labels with append(rows, index=[...])")
        return new

    def _replace_inputs(self, columns: dict[str, Column], size: int | None = None,
                        index: Any = None) -> None:
        """Swap in new input columns, and with `size` another number of rows. If that would
        break a link, or if Ctrl-C comes in the middle, nothing changes."""
        group = self._group
        before = self._inputs, self._size, self._index, group.links
        for column in columns.values():
            column.mixed = False
            column.freeze()
        links = {}
        try:
            self._inputs = {**self._inputs, **columns}
            if size is not None:
                self._size, self._index = size, index
            for key, plan in group.links.items():
                if size is not None and self._name in (plan.source, plan.target) \
                        or any(plan.uses(self._name, name) for name in columns):
                    links[key] = plan.fresh()
                    if plan.target == self._name:
                        links[key].get(group)  # raises if a key is no longer unique
                    else:
                        for name in set(plan.on) & set(columns):
                            hash(tuple(columns[name].tolist()))
            if links:
                group.links = {**group.links, **links}
            if links or size is not None:
                self._forget()
        except BaseException:
            self._inputs, self._size, self._index, group.links = before
            raise

    def _forget(self) -> None:
        for t in self._group.tables.values():
            t._states = {}

    def _check_same_index(self, what: str, index: Any, at: np.ndarray | None = None) -> None:
        """pandas matches labels, rowrule positions. Refuse where the two would differ."""
        mine = self._labels() if at is None else self._labels()[at]
        if mine.equals(index) or at is not None and _is_counting(index) \
                and not mine.sort_values().equals(index):  # a plain new Series for a few rows
            return
        raise ValueError(f"{what} has a different index than the table, and rowrule works by "
                         "position. If the order is right, pass series.to_numpy()")

    def _labels(self) -> Any:
        import pandas as pd

        return pd.RangeIndex(self._size) if self._index is None else self._index

    def _positions(self, rows: Any) -> np.ndarray:
        n = self._size
        if isinstance(rows, slice):
            return np.arange(n)[rows]
        if type(rows).__module__.partition(".")[0] == "pandas" and hasattr(rows, "dtype"):
            if rows.dtype.kind == "b":
                if hasattr(rows, "index") and len(rows) == n:
                    self._check_same_index("the True/False mask", rows.index)
                if rows.dtype != bool:  # the nullable kind: missing is not True
                    rows = rows.fillna(False)
                rows = rows.astype(bool)
            elif rows.dtype.kind in "iu" and hasattr(rows, "array") and len(rows) \
                    and self._index is not None and not _is_counting(self._index):
                raise ValueError(
                    "rows are positions (0, 1, 2 ...), and these look like index labels. Use "
                    "table.position(labels), or labels.to_numpy() if they really are positions")
        array = np.asarray(rows)
        if array.dtype.kind in "fO" and array.size and array.ndim < 2:
            # Whole numbers all the same: one is too big for NumPy, or they are from old pandas.
            listed = rows if isinstance(rows, (list, tuple)) else array.ravel().tolist()
            if all(type(row) is int for row in listed):
                far = max(listed, key=abs)
                if not -n <= far < n:
                    raise self._outside(far)
                array = np.array(listed, dtype=np.int64)
        if array.dtype == bool:
            if array.shape != (n,):
                raise IndexError(f"the mask has shape {array.shape}, the table has {n} rows")
            return np.flatnonzero(array)
        if array.size == 0:
            return np.zeros(0, dtype=np.int64)
        if array.dtype.kind not in "iu" or array.ndim > 1:
            raise TypeError(f"rows must be positions (whole numbers), not {rows!r}. "
                            "Use table.find(...) or table.position(label) to look up a row")
        low, high = int(array.min()), int(array.max())  # before int64, where 2**64 - 1 is -1
        if low < -n or high >= n:
            raise self._outside(high if high >= n else low)
        at = np.atleast_1d(array).astype(np.int64)
        at = np.where(at < 0, at + n, at)
        if len(np.unique(at)) != len(at):
            raise ValueError("the same row is listed twice")
        return at

    def _outside(self, row: int) -> IndexError:
        hint = "" if self._index is None or row not in self._index else \
            f". Rows are positions; for the index label {row}, use table.position({row})"
        return IndexError(f"row {row} is outside the table, which has {self._size} rows{hint}")

    def _stale(self, field: str, rows: np.ndarray | None) -> None:
        """Mark every calculated value that depends on these rows of a field.

        A rule that is marked from top to bottom is not followed any further: what reads it has
        been marked too. So mark the readers first, and never leave this half done.
        """
        try:
            self._mark_readers(field, rows)
        except BaseException:
            self._forget()
            raise

    def _mark_readers(self, field: str, rows: np.ndarray | None) -> None:
        group = self._group
        readers: dict[tuple[str, str], list] = {}
        for t in group.tables.values():
            for name, state in t._states.items():
                for path, table_name, read in state.reads:
                    readers.setdefault((table_name, read), []).append((t, name, path))
        todo: list = [(self._name, field, rows)]
        while todo:
            table_name, column, at = todo.pop()
            for t, name, path in readers.get((table_name, column), ()):
                state = t._states[name]
                if state.dirty is _ALL:
                    continue
                hit = _ALL if at is None else _follow_back(group, path, at) if len(at) else at
                if hit is _ALL or len(hit) * 2 > t._size:
                    dirty, fresh = _ALL, None
                else:
                    # Also with no rows at all: the value that was read may get another type,
                    # and then it does on every row. _calculate() looks at that first.
                    dirty = fresh = hit
                    if state.dirty is not None:
                        fresh = np.setdiff1d(hit, state.dirty, assume_unique=True)
                        if not len(fresh):
                            continue
                        dirty = np.union1d(state.dirty, fresh)
                t._states[name] = State(state.column, state.reads, state.outside, dirty)
                todo.append((t._name, name, fresh))

    @_alone
    def fork(self, /, **rules: Callable[[Any], Any]) -> Table:
        """A what-if copy. Nothing done to the copy changes the original, or the reverse.

        Linked tables are copied too: see `copy.tables`. Pass `rule_name=function` to try a
        different version of a rule. Unchanged data is shared, so a fork costs almost nothing.
        """
        for name in rules:
            if name not in self._rules:
                tables = self._group.tables.values()
                owner = next((t for t in tables if name in t._rules), None)
                if owner:
                    hint = f"Table {owner._name!r} has it: use fork() on that table"
                elif any(name == used for t in tables for r in t._rules.values()
                         for _, used, *_ in r.outside()):
                    hint = "It is a value that a rule uses. To vary it, make the rule with a " \
                           f"function: def make({name}): def rule(o): ...; return rule"
                else:
                    hint = f"Its rules are: {', '.join(self._rules) or 'none'}. For a new rule, " \
                           "make the copy first: copy = table.fork(); copy.add(function)"
                raise UnknownField(
                    f"table {self._name!r} has no rule {name!r} to replace. {hint}")
        old = self._group
        group = Group()
        group.links = dict(old.links)
        for name, t in old.tables.items():
            copy = object.__new__(Table)
            copy.__dict__.update(t.__dict__)
            copy._rules, copy._states = dict(t._rules), dict(t._states)
            copy._notes, copy._warned = dict(t._notes), set(t._warned)
            copy._group = group
            group.tables[name] = copy
        mine = group.tables[self._name]
        for name, fn in rules.items():
            rule = Rule(fn)
            rule.name = name
            mine._put(name, rule)
        return mine

    def __copy__(self) -> Table:
        return self.fork()

    def __deepcopy__(self, memo: dict) -> Table:
        return self.fork()

    def __reduce__(self) -> Any:
        raise TypeError("a rowrule table cannot be pickled. Save table.to_pandas() instead, and "
                        "build the table again from it")

    @_alone
    def recalculate(self) -> None:
        """Forget all results. Needed only if a rule depends on something rowrule cannot see
        change, such as an attribute of an object of yours."""
        self._forget()

    # -- trust ---------------------------------------------------------------------------

    @_alone
    def why(self, row: int, field: str) -> Why:
        """Explain one value: what was read, which branches were taken, and each step."""
        if isinstance(row, bool) or not isinstance(row, (int, np.integer)):
            raise TypeError(f"row must be a position (a whole number), not {row!r}. "
                            "Use table.find(...) or table.position(label) to look up a row")
        if field not in self:
            raise self._unknown(field)
        at = int(self._positions(int(row))[0])
        column = self._ready(field, strict=False)
        if column.errors and at in column.errors:
            raise self._rule_error(field, [at], column.errors)
        return explain(self, at, field)

    @_alone
    def check(self, rows: int = 1000, seed: int = 0) -> Check:
        """Compare calculated values with plain Python on a random sample of rows.

        The original functions are called directly, also for the rules they depend on, so
        nothing from the column engine is trusted. `if not orders.check(): ...`
        """
        return self._check(rows, seed)

    def _check(self, rows: int, seed: int) -> Check:
        n = self._size
        picked = range(n) if rows >= n else sorted(random.Random(seed).sample(range(n), rows))
        oracle = _Oracle(self, (), lambda *a: None, False)
        oracle.memo = {}
        failed, different = 0, []
        for name in self._rules:
            self._ready(name, strict=False)
        for name in self._dependencies_first():
            column = self._column(name)
            for row in picked:
                ours: Any = _failed(column.errors[row].error) if column.errors \
                    and row in column.errors \
                    else column.item(row)
                try:
                    theirs = oracle.get(name, row)
                except Exception as err:
                    theirs = _failed(err)
                    failed += 1
                if type(ours) is not type(theirs) or not _equal(ours, theirs):
                    different.append((name, row, ours, theirs))
        return Check(len(picked) * len(self._rules), failed, different)

    def _dependencies_first(self) -> list[str]:
        """This table's rules, each after the rules it reads, going by what was really read."""
        order: dict[str, None] = {}
        todo = [(name, False) for name in reversed(self._rules)]
        seen = set()
        while todo:
            name, done = todo.pop()
            if done:
                order[name] = None
            elif name not in seen:
                seen.add(name)
                todo.append((name, True))
                state = self._states.get(name)
                todo += [(field, False) for path, _, field in (state.reads if state else ())
                         if not path and field in self._rules]
        return list(order)

    @_alone
    def speed(self) -> Report:
        """How each rule runs: over whole columns, or row by row and why."""
        lines = []
        for name, rule in self._rules.items():
            note = self._notes.get(name, rule.slow)
            if note is None:
                note = self._tried(rule)
            if note == _PARTLY:
                how = "fast, except its text, dates, lookups and helpers, which run one by one"
            else:
                how = f"row by row ({note})" if note else "fast (whole columns)"
            lines.append(f"{name}: {how}")
        return Report("\n".join(lines) or "no rules")


    def _tried(self, rule: Rule) -> str:
        """How a rule would run if this table had more than a few rows."""
        run = Run(rule, self, lambda *a: None)
        with self._group.lock:
            try:
                if self._size and self._engine != "python":
                    run.go(np.arange(self._size))
            except CycleError:
                raise
            except RecursionError as err:
                if is_own_recursion(err):
                    return f"RecursionError: {err}"
                if not in_one_rule(err):
                    raise
                return TOO_DEEP
            except Exception as err:
                return str(err) if isinstance(err, Bail) else f"{type(err).__name__}: {err}"
        return _PARTLY if run.one_by_one else ""


class _Oracle(View):
    """Reads rule fields by calling the original function, never the calculated column."""

    memo: dict

    def step(self, kind: str, link: Any) -> View:
        view = super().step(kind, link)
        assert isinstance(view, _Oracle)
        view.memo = self.memo
        return view

    def field(self, name: str) -> Callable[[int], Any]:
        table = self.table
        if name in table._inputs:
            return super().field(name)
        fn, column = table._rules[name].fn, table._column(name)

        def calculated(row: int) -> Any:
            key = (table._name, name, row)
            if key not in self.memo:
                outer = dict(self.copies)  # the rule that reads this has its own lists
                self.copies.clear()
                try:
                    value = fn(Record(self, row))
                    if type(value) not in (float, int, bool, str):
                        value = from_list([value]).item(0)
                    if column.kind == "f" and type(value) in (int, bool) \
                            and -EXACT <= value <= EXACT \
                            or column.kind == "i" and type(value) is bool:
                        value = {"f": float, "i": int}[column.kind](value)
                    if type(value) is float:
                        value = None if value != value else value + 0.0
                    self.memo[key] = (value, None)
                except Exception as err:
                    self.memo[key] = (None, err)
                self.copies.clear()
                self.copies.update(outer)
            value, error = self.memo[key]
            if error is not None:
                raise error
            return value
        return self.copying(name, calculated) if column.has_lists else calculated


def _equal(a: Any, b: Any) -> bool:
    todo, seen = [(a, b)], set()
    while todo:
        a, b = todo.pop()
        try:
            if a == b:
                continue
        except Exception:  # NumPy arrays have no single answer, and a list can be nested deeply
            pass
        kind = type(a)
        if kind is not type(b) or (kind in (list, tuple, dict) and len(a) != len(b)):
            return False
        if kind in (list, tuple):
            pairs = zip(a, b)
        elif kind is dict and a.keys() == b.keys():
            pairs = ((value, b[key]) for key, value in a.items())
        else:
            try:
                if repr(a) == repr(b):  # for example Decimal("NaN")
                    continue
            except Exception:
                pass
            return False
        if (id(a), id(b)) not in seen:
            seen.add((id(a), id(b)))
            todo += pairs
    return True


def _failed(error: BaseException) -> str:
    return f"failed with {type(error).__name__}"


def _follow_back(group: Group, path: tuple, at: np.ndarray) -> np.ndarray:
    """From changed rows of a table to the rows of the rule that read them through `path`."""
    for kind, source, name in reversed(path):
        link = group.links[source, name].get(group)
        if kind == "one":  # the reader is the source: find the rows pointing at `at`
            at = np.sort(link.flatten(at)[0])
        else:  # the reader is the target: find the parents of `at`
            at = np.unique(link.index[at])
            at = at[at >= 0]
    return at


def _family(value: Any) -> str:
    kind = {bool: "True/False", int: "number", float: "number"}
    return kind.get(type(value)) or type(value).__name__


def _check_type(field: str, old: Column, new: Column) -> None:
    """Editing a few rows must not quietly turn a column of numbers into text."""
    if not len(old) or _is_empty(old) or (old.kind == "O" and old.uniform is None):
        return
    was = _family(next(old.item(i) for i in range(len(old)) if old.item(i) is not None))
    seen = np.arange(len(new)) if new.missing is None else np.flatnonzero(~new.missing)
    if new.kind != "O":
        seen = seen[:1]  # all of one kind
    for value in map(new.item, seen.tolist()):
        now = _family(value)
        if now != was and (was, now) != ("number", "True/False"):
            raise TypeError(f"column {field!r} holds {was} values, but {value!r} is a {now} value. "
                            f"To change the type, replace the whole column: "
                            f"table[{field!r}] = [...]")


def _is_list(value: Any) -> bool:
    """A value for each row, rather than one value."""
    return (isinstance(value, Iterable) or hasattr(value, "columns")) \
        and not isinstance(value, (str, bytes, dict)) and getattr(value, "ndim", 1) > 0


def _is_column(value: Any) -> bool:
    return (isinstance(value, (list, tuple, np.ndarray)) and getattr(value, "ndim", 1) > 0
            or any(hasattr(value, name) for name in ("array", "to_list", "to_pylist")))


def _kept(old: Column, rows: np.ndarray) -> Column:
    """Only these rows of an input column."""
    column = old.take(rows)
    if len(rows) and (_is_empty(column) or column.kind == "O" and column.uniform is None):
        column = stored(from_list(column.tolist()))  # what is left may be of one type now
    elif not len(rows) and _is_empty(old):
        column.missing = np.zeros(0, dtype=bool)  # still a column that has no type yet
    column.dtype = old.dtype
    if old.origin is not None:
        column.origin = old.origin[rows]
    return column


def _joined(old: Column, new: Column, raw: Column) -> Column:
    """`old` followed by `new`."""
    if not len(old) and old.dtype == object:
        return raw  # an empty list, unlike an empty float64 column, says nothing about the type
    if old.kind == new.kind and old.uniform is new.uniform and not _is_empty(old) \
            and (old.kind != "O" or old.uniform is not None):
        missing = None
        if old.missing is not None or new.missing is not None:
            missing = np.concatenate([np.zeros(len(c), dtype=bool) if c.missing is None
                                      else c.missing for c in (old, new)])
        column = Column(np.concatenate([old.data, new.data]), missing, uniform=old.uniform)
    else:
        column = stored(from_list(old.tolist() + raw.tolist()))
    column.dtype = old.dtype
    return column


def _plain(label: Any) -> Any:
    """7 rather than np.int64(7), for messages."""
    return label.item() if isinstance(label, np.generic) else label


def _is_counting(index: Any) -> bool:
    """0, 1, 2 ... : the index a DataFrame has if you never set one."""
    return bool(np.array_equal(np.asarray(index), np.arange(len(index))))


def _adapted(new: Column, kind: str) -> Column:
    """`new` as another kind of number, if that loses nothing: 900 for a column of floats."""
    data = new.data
    if kind == "f" and new.kind in "bi" and ((-EXACT <= data) & (data <= EXACT)).all():
        data = data.astype(np.float64)
    elif kind == "i" and (new.kind == "b" or new.kind == "f" and (
            (data == np.floor(data)) & (np.abs(data) <= EXACT)).all()):
        data = data.astype(np.int64)
    else:
        return new
    return Column(data, new.missing)


def _settled_type(column: Column) -> Column:
    """The type this column has if it is built from its values, which the engine may not know:
    after `o.v if o.v != "t" else None`, only numbers may be left in a column of objects."""
    if column.kind == "O" and column.uniform is None or _is_empty(column):
        errors = column.errors
        column = from_list(column.tolist())
        column.errors = errors
    return stored(column)


def _is_empty(column: Column) -> bool:
    return column.missing is not None and bool(column.missing.all())


def _patch(old: Column, rows: np.ndarray, new: Column) -> Column | None:
    """Put `new` into `old`. None if a full calculation might give the column another type."""
    if _is_empty(old):
        return None
    empty = new.missing is not None and new.missing.all()
    if empty and old.kind != "O":
        new = Column(np.zeros(len(rows), old.data.dtype), new.missing, errors=new.errors)
    if old.kind == "O" or new.kind == "O":
        if old.uniform is None or not (empty or old.uniform is new.uniform):
            return None
        data = old.data.copy()
        data[rows] = objects(new.tolist())
        mixed = False
    else:
        mixed = old.mixed or new.mixed or old.kind != new.kind
        if old.kind == new.kind:
            data = old.data.copy()
            data[rows] = new.data
        elif "f" in old.kind + new.kind:
            try:
                data = exact_float(old).copy()
                data[rows] = exact_float(new)
            except Bail:
                return None
        else:
            data = old.data.astype(np.int64)
            data[rows] = new.data
    missing = None
    if old.missing is not None or new.missing is not None:
        missing = np.zeros(len(old), dtype=bool) if old.missing is None else old.missing.copy()
        missing[rows] = False if new.missing is None else new.missing
        if not missing.any():
            missing = None
        elif missing.all():
            return None
    column = Column(data, missing, mixed=mixed, uniform=old.uniform)
    if mixed and not type_is_certain(column):
        return None
    gone = set(rows.tolist())
    errors = {r: e for r, e in (old.errors or {}).items() if r not in gone}
    errors.update(new.errors or {})
    column.errors = errors or None
    return column


def _to_numpy(column: Column) -> np.ndarray:
    if column.missing is None and not may_hold_containers(column):
        return column.data
    if column.kind in "if":
        try:
            data = exact_float(column) if column.kind == "i" else column.data.copy()
        except Bail:
            pass
        else:
            data[column.missing] = np.nan
            data.setflags(write=False)
            return data
    data = objects(for_user(column))
    data.setflags(write=False)
    return data


def _to_series(column: Column, index: Any, pd: Any) -> Any:
    if column.origin is not None:
        origin = column.origin.copy()
        if column.dtype == object and may_hold_containers(column):
            origin = objects(own(list(origin)))
        return pd.Series(origin, index=index, dtype=column.dtype)
    if column.dtype is not None:  # edited since: use the first dtype if it still fits
        try:
            series = pd.Series(for_user(column), index=index, dtype=column.dtype)
            if from_values(series).tolist() == column.tolist():
                return series
        except Exception:
            pass
    if column.missing is not None and column.kind == "i":
        return pd.Series(pd.arrays.IntegerArray(column.data.copy(), column.missing.copy()), index)
    if column.missing is not None and column.kind == "b":
        return pd.Series(pd.arrays.BooleanArray(column.data.copy(), column.missing.copy()), index)
    if column.kind == "O":
        # Let pandas recognise dates and text, but not guess at numbers: it could lose digits.
        return pd.Series(for_user(column), index=index,
                         dtype=object if column.uniform is None else None)
    return pd.Series(np.array(_to_numpy(column)), index=index)


def _failing_line(rule: Rule, error: BaseException) -> str:
    step, found = error.__traceback__, None
    while step is not None:
        if step.tb_frame.f_code is rule.fn.__code__:
            found = step
        step = step.tb_next
    if found is None:
        return ""
    code = found.tb_frame.f_code
    text = linecache.getline(code.co_filename, found.tb_lineno, rule.fn.__globals__).strip()
    return f"line {found.tb_lineno}: {text}" if text else f"line {found.tb_lineno}"


def _warn(message: str, category: type[Warning]) -> None:
    """Warn at the line of user code that called rowrule."""
    level, frame = 1, sys._getframe()
    while frame is not None and frame.f_code.co_filename.startswith(_HERE):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)
