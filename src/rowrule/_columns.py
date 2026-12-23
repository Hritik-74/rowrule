"""One column of values.

A column holds bool, int64, float64 or Python objects. A missing value is kept in a
separate mask, never as NaN, so a rule always sees `None` and can never compare
against NaN by accident.
"""

from __future__ import annotations

import collections
import copy
import datetime
import decimal
import enum
import types
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

INT_MIN, INT_MAX = -(2**63), 2**63 - 1
EXACT = 2**53  # every whole number up to here has an exact float

_NONE = type(None)
_NUMERIC = {bool, int, float}
_MISSING_NAMES = {"NAType", "NaTType"}


class Bail(Exception):
    """The column engine is not certain to match Python here: run row by row instead."""


class Column:
    """Values plus a mask of missing rows.

    `mixed`   numbers of different types were combined, so a row that Python would see
              as the int 1 is stored as 1.0. Arithmetic is still exact; anything that
              could notice the type has to bail.
    `uniform` for object columns: the one type every value has, if there is one.
    `errors`  row -> exception, for rows where the rule failed.
    `origin`  the caller's own pandas array, so nothing is lost in a round trip.
    `dtype`   its dtype, which is kept when the column is edited.
    """

    __slots__ = ("data", "missing", "mixed", "uniform", "errors", "origin", "dtype", "_lists")

    def __init__(self, data: np.ndarray, missing: np.ndarray | None = None, *,
                 mixed: bool = False, uniform: type | None = None,
                 errors: dict[int, BaseException] | None = None):
        self.data, self.missing = data, missing
        self.mixed, self.uniform, self.errors = mixed, uniform, errors
        self.origin = self.dtype = None
        self._lists: bool | None = None

    @property
    def kind(self) -> str:
        """'b', 'i', 'f' or 'O'."""
        return self.data.dtype.kind

    @property
    def has_lists(self) -> bool:
        """Is there a list, a dict or another container in a cell?"""
        if self._lists is None:
            self._lists = may_hold_containers(self) and any(
                map(_has_container, self.data.tolist()))
        return self._lists

    def __len__(self) -> int:
        return len(self.data)

    def take(self, at: np.ndarray | slice) -> Column:
        missing = None
        if self.missing is not None:
            missing = self.missing[at]
            if not missing.any():
                missing = None
        return Column(self.data[at], missing, mixed=self.mixed, uniform=self.uniform)

    def item(self, row: int) -> Any:
        if self.missing is not None and self.missing[row]:
            return None
        value = self.data[row]
        return value.item() if self.data.dtype != object else value

    def tolist(self) -> list:
        values = self.data.tolist()
        if self.missing is not None:
            for row in np.flatnonzero(self.missing).tolist():
                values[row] = None
        return values

    def freeze(self) -> Column:
        self.data.setflags(write=False)
        if self.missing is not None:
            self.missing.setflags(write=False)
        return self


def objects(values: Sequence) -> np.ndarray:
    """An object array that never tries to unpack lists or tuples inside `values`."""
    return np.fromiter(values, dtype=object, count=len(values))


_CONTAINERS = (list, dict, set, bytearray, collections.deque, np.ndarray)
_PLAIN = frozenset({bool, int, float, complex, str, bytes, _NONE, decimal.Decimal, datetime.date,
                    datetime.datetime, datetime.time, datetime.timedelta})


def _has_container(value: Any) -> bool:
    if isinstance(value, _CONTAINERS) or not isinstance(value, tuple):
        return isinstance(value, _CONTAINERS)
    todo, seen = [value], {id(value)}
    while todo:
        for item in todo.pop():
            if isinstance(item, _CONTAINERS):
                return True
            if isinstance(item, tuple) and id(item) not in seen:
                seen.add(id(item))
                todo.append(item)
    return False


def own(values: list) -> list:
    """The same values, but every list, dict or other container is a copy.

    Used for what comes in and for what goes out: if the caller could change a list inside the
    table, results that were calculated from it would be out of date and nobody would know.
    An object that is in many cells is copied once, and is in all of those cells again.
    """
    if not any(issubclass(t, (*_CONTAINERS, tuple)) for t in set(map(type, values))):
        return values
    memo: dict = {}
    return [_copied(v, memo) if _has_container(v) else v for v in values]


def own_one(value: Any) -> Any:
    """own([value])[0]. Quick for what is in most cells: a list or dict of numbers and texts."""
    kind = type(value)
    if kind is list and _PLAIN.issuperset(map(type, value)):
        return value[:]
    if kind is dict and _PLAIN.issuperset(map(type, value.values())):
        return value.copy()
    return own([value])[0]


def _copied(value: Any, memo: dict) -> Any:
    """copy.deepcopy(value, memo), but several times faster for lists and dicts, and without
    recursion: JSON from outside can be nested more deeply than Python's stack allows."""
    top: list = []
    todo: list = [([value], top)]
    while todo:
        old, new = todo.pop()
        is_dict = type(old) is dict
        if _PLAIN.issuperset(map(type, old.values() if is_dict else old)):
            new.update(old) if is_dict else new.extend(old)
            continue
        for key, item in old.items() if is_dict else enumerate(old):
            kind = type(item)
            if kind is list or kind is dict:
                found = memo.get(id(item))
                if found is None:
                    found = memo[id(item)] = kind()
                    todo.append((item, found))
                item = found
            elif kind not in _PLAIN:
                item = copy.deepcopy(item, memo)
            if is_dict:
                new[key] = item
            else:
                new.append(item)
    return top[0]


def for_user(column: Column) -> list:
    """The values of a column, to hand out."""
    return own(column.tolist()) if may_hold_containers(column) else column.tolist()


def may_hold_containers(column: Column) -> bool:
    return column.kind == "O" and (
        column.uniform is None or issubclass(column.uniform, (*_CONTAINERS, tuple)))


NUMPY_INSIDE = ("a NumPy function or value inside a rule. Python's own round(), max() or "
                "`a if test else b` are faster here")


def all_missing(n: int) -> Column:
    return Column(np.zeros(n), np.ones(n, dtype=bool))


def is_missing(value: Any) -> bool:
    return (value is None or (isinstance(value, float) and value != value)
            or type(value).__name__ in _MISSING_NAMES)


def from_list(values: list, *, strict: bool = False) -> Column:
    """Build a column from Python values.

    `strict` is for values in the middle of a rule. There, a NaN or a NumPy scalar
    behaves differently from what a column can represent, so the engine must bail.
    """
    types = set(map(type, values))
    if strict:
        if any(issubclass(t, (np.generic, np.ndarray)) for t in types):
            raise Bail(NUMPY_INSIDE)
    elif any(issubclass(t, (np.generic, np.ndarray)) for t in types):
        values = [_plain(v) if isinstance(v, np.generic)
                  or isinstance(v, np.ndarray) and not v.ndim else v for v in values]
        types = set(map(type, values))

    missing = None
    has_nan = float in types and any(v != v for v in values if type(v) is float)
    if has_nan and strict:
        raise Bail("a NaN inside a rule")
    if has_nan or _NONE in types or any(t.__name__ in _MISSING_NAMES for t in types):
        if strict and any(t.__name__ in _MISSING_NAMES for t in types):
            raise Bail("a pandas missing value inside a rule")
        missing = np.fromiter(map(is_missing, values), dtype=bool, count=len(values))
        types = {type(v) for v, gone in zip(values, missing.tolist()) if not gone}
        if not types:
            return all_missing(len(values))

    if types <= _NUMERIC and types:
        filled = values if missing is None else [
            0 if gone else v for v, gone in zip(values, missing.tolist())]
        column = _numeric(filled, types, missing)
        if column is not None:
            return column
    elif not types:
        column = Column(np.zeros(0), None)
        column.dtype = np.dtype(object)  # as pandas does for an empty list
        return column
    if missing is not None:
        values = [None if gone else v for v, gone in zip(values, missing.tolist())]
    uniform = next(iter(types)) if len(types) == 1 and not types & _NUMERIC else None
    return Column(objects(values), missing, uniform=uniform)


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):  # np.where(o.x > 1, 10, 20) gives array(10)
        value = value[()]
        if not isinstance(value, np.generic):
            return value
    if isinstance(value, (np.datetime64, np.timedelta64)):
        found = _dates(np.array([value]))
        return value if found is None else found[0]
    return value.item()


def _numeric(values: list, types: set, missing: np.ndarray | None) -> Column | None:
    mixed = len(types) > 1
    if float in types:
        if mixed and any(type(v) is int and not -EXACT <= v <= EXACT for v in values):
            return None
        return Column(np.array(values, dtype=np.float64), missing, mixed=mixed)
    if int in types:
        try:
            return Column(np.array(values, dtype=np.int64), missing, mixed=mixed)
        except OverflowError:
            return None
    return Column(np.array(values, dtype=bool), missing)


_TOO_DEEP = ("{!r} has a value that is nested too deeply to be copied. Lists and dicts can be "
             "nested as deeply as you like, but not when tuples or objects of other classes are "
             "around them")


def from_values(values: Any, *, name: str = "column") -> Column:
    """Build a column from whatever a user passes in. Always copies."""
    if hasattr(values, "columns"):
        raise TypeError(f"{name!r} must be one column, not a whole {type(values).__name__}")
    if type(values).__module__.partition(".")[0] == "pandas":
        import pandas as pd

        try:
            return _from_pandas(pd.Series(values))  # also an Index or a pandas array
        except (ValueError, OverflowError) as err:
            raise ValueError(f"{name!r}: {err}") from err
        except RecursionError:
            raise ValueError(_TOO_DEEP.format(name)) from None
    for convert in ("to_pylist", "to_list"):  # Arrow and Polars
        if hasattr(values, convert):
            values = getattr(values, convert)()
    dtype = getattr(values, "dtype", None)
    if dtype is None and not isinstance(values, (list, tuple)):
        if isinstance(values, (str, bytes, dict)) or not isinstance(values, Iterable):
            raise TypeError(f"{name!r} must be a list, a NumPy array or a pandas Series, "
                            f"not {type(values).__name__}")
        values = list(values)
    if dtype is not None:
        gone = np.ma.getmaskarray(values) if isinstance(values, np.ma.MaskedArray) else None
        array = np.asarray(values)
        if array.ndim != 1:
            raise ValueError(f"{name!r} must have one dimension, not {array.ndim}")
        if isinstance(array, np.ndarray) and array.dtype.kind in "biuf":
            return _from_numeric_array(array, gone)
        if array.dtype.kind in "mM":
            values = _dates(array)
            if values is None:
                raise TypeError(f"{name!r} has dates that a Python datetime cannot hold exactly")
        else:
            values = array.tolist()
        if gone is not None:
            values = [None if g else v for v, g in zip(values, gone.tolist())]
    found = set(map(type, values))
    if any(hasattr(t, "nanosecond") or hasattr(t, "nanoseconds") for t in found):
        values = list(map(_python_date, values))
    try:
        return stored(from_list(own(list(values))))
    except RecursionError:
        raise ValueError(_TOO_DEEP.format(name)) from None


def _python_date(value: Any) -> Any:
    """A pandas Timestamp or Timedelta as the Python type that rules see."""
    if is_missing(value) or getattr(value, "nanosecond", 0) or getattr(value, "nanoseconds", 0):
        return value
    for convert in ("to_pydatetime", "to_pytimedelta"):
        if hasattr(value, convert):
            return getattr(value, convert)()
    return value


def _from_numeric_array(array: np.ndarray, missing: np.ndarray | None = None) -> Column:
    kind = array.dtype.kind
    if missing is not None and not missing.any():
        missing = None
    if missing is not None and missing.all():
        return all_missing(len(array))
    if kind == "b":
        return Column(array.astype(bool), missing)
    if kind in "iu":
        if kind == "u" and len(array) and int(array.max()) > INT_MAX:
            values = array.tolist()
            if missing is not None:
                values = [None if gone else v for v, gone in zip(values, missing.tolist())]
            return from_list(values)
        return Column(array.astype(np.int64), missing)
    if array.dtype.itemsize > 8:
        raise TypeError(f"{array.dtype} is more precise than a Python float")
    data = array.astype(np.float64)
    gone = np.isnan(data)
    if missing is not None:
        gone |= missing
    if gone.all() and len(gone):
        return all_missing(len(gone))
    if gone.any():
        data[gone] = 0.0
        return Column(data + 0.0, gone)
    return Column(data + 0.0)


def _dates(array: np.ndarray) -> list | None:
    """Python datetimes or timedeltas, None where missing. None if that would lose anything."""
    if array.dtype.kind == "m" and np.datetime_data(array.dtype)[0] in ("Y", "M"):
        return None  # a number of months has no fixed length, though NumPy would guess one
    micro = array.astype(f"{array.dtype.kind}8[us]")
    if not ((micro.astype(array.dtype) == array) | np.isnat(array)).all():
        return None
    values = micro.tolist()
    return None if any(type(v) is int for v in values) else values  # a year such as 12000


def _from_pandas(series: Any) -> Column:
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        column = _from_numeric_array(series.to_numpy())
        if dtype not in (np.dtype(bool), np.dtype("int64"), np.dtype("float64")):
            column.origin, column.dtype = series.array.copy(), dtype
        return column
    # Nullable numbers, strings, categories, dates, Arrow: go through Python values.
    values = _dates(series.to_numpy()) if isinstance(dtype, np.dtype) and dtype.kind in "mM" \
        else None
    if values is None:
        values = series.tolist()
        if getattr(dtype, "kind", "O") in "mM":
            values = list(map(_python_date, values))
    origin = series.array.copy()
    if isinstance(dtype, np.dtype) and dtype.kind == "O":
        copied = own(values)
        if copied is not values:
            values, origin = copied, type(series)(objects(copied), dtype=object).array
    column = stored(from_list(values))
    column.origin, column.dtype = origin, dtype
    return column


def stored(column: Column) -> Column:
    """The form a column has once it is saved in a table: one type, and no negative zero.

    `mixed` is kept only as a note for later edits; a rule that reads the column sees
    ordinary values of the column's one type.
    """
    if column.kind == "f":
        column.data = column.data + 0.0
    elif column.kind == "O" and column.uniform is None:
        column.data = objects([v + 0.0 if type(v) is float else v for v in column.data.tolist()])
    return column


def scatter(pieces: list[tuple[np.ndarray | range, Any]], n: int) -> Column:
    """Merge (rows, value) pieces into one column of `n` rows.

    The rows are an array of positions, or a range. A piece's value is a Column of the same length or a plain Python value. Rows that no
    piece covers hold filler; the caller tracks them.
    """
    pieces = [(at, v) for at, v in pieces if len(at)]
    kinds: set[str] = set()
    mixed = False
    uniforms: set = set()
    for _, v in pieces:
        if isinstance(v, Column):
            if v.missing is not None and v.missing.all():
                continue
            kinds.add(v.kind)
            mixed |= v.mixed
            uniforms.add(v.uniform)
        elif v is not None:
            kinds.add(const_kind(v))
            uniforms.add(type(v))
    kind = _merged_kind(kinds)
    if kind in "if" and len(kinds) > 1:
        mixed = True
    if kind == "O":
        if mixed or (kinds - {"O"} and any(isinstance(v, Column) and v.mixed for _, v in pieces)):
            raise Bail("text and mixed numbers in one variable")
        data = np.empty(n, dtype=object)
    else:
        data = np.zeros(n, dtype={"b": bool, "i": np.int64, "f": np.float64}[kind])
    missing = None
    for at, v in pieces:
        size = len(at)
        if isinstance(at, range):
            at = slice(at.start, at.stop)
        if isinstance(v, Column):
            if kind == "O" and v.kind != "O":
                data[at] = objects(v.tolist())
            else:
                data[at] = exact_float(v) if kind == "f" and v.kind == "i" else v.data
            gone = v.missing
        elif v is None:
            gone = True
        else:
            if kind == "f" and type(v) is int and not -EXACT <= v <= EXACT:
                raise Bail("a whole number too big for a float column")
            if kind == "O":
                fill = np.empty(1, dtype=object)
                fill[0] = v
                data[at] = np.repeat(fill, size)
            else:
                data[at] = v
            gone = None
        if gone is not None:
            if missing is None:
                missing = np.zeros(n, dtype=bool)
            missing[at] = gone
    if missing is not None and not missing.any():
        missing = None
    uniform = next(iter(uniforms)) if kind == "O" and len(uniforms) == 1 else None
    return Column(data, missing, mixed=mixed, uniform=uniform)


def _merged_kind(kinds: set[str]) -> str:
    if not kinds:
        return "f"  # everything is missing
    if "O" in kinds:
        return "O"
    return "f" if "f" in kinds else "i" if "i" in kinds else "b"


def const_kind(value: Any) -> str:
    kind = {bool: "b", int: "i", float: "f"}.get(type(value), "O")
    if kind == "i" and not INT_MIN <= value <= INT_MAX:
        return "O"
    if kind == "f" and value != value:
        raise Bail("a NaN inside a rule")
    if isinstance(value, np.generic):
        raise Bail(NUMPY_INSIDE)
    return kind


def type_is_certain(column: Column) -> bool:
    """For a `mixed` column: does its largest number type really occur? 2.5 proves float and 7
    proves int, but 1.0 may stand for the int 1, and 1 for True."""
    for part in (slice(0, 1000), slice(None)):  # the first rows nearly always settle it
        seen = column.data[part]
        if column.missing is not None:
            seen = seen[~column.missing[part]]
        proof = seen != np.floor(seen) if column.kind == "f" else (seen != 0) & (seen != 1)
        if proof.any():
            return True
    return False


_IMMUTABLE = (int, float, complex, str, bytes, type(None), decimal.Decimal, datetime.date,
              datetime.time, datetime.timedelta, range, frozenset, enum.Enum, type,
              types.FunctionType, types.BuiltinFunctionType, types.ModuleType)


def is_mutable(value: Any) -> bool:
    """Could a rule change this object in place? Then rows must never share it."""
    if isinstance(value, tuple):
        return any(map(is_mutable, value))
    return not isinstance(value, _IMMUTABLE)


def exact_float(column: Column) -> np.ndarray:
    """int64 -> float64, only if no digit is lost."""
    data = column.data
    if len(data) and data.dtype.kind == "i" and (
            int(data.max()) > EXACT or int(data.min()) < -EXACT):
        raise Bail("a whole number too big for a float column")
    return data.astype(np.float64)
