"""Bugs that people found in a released version. Each is a wrong answer that nobody would see."""

import collections
import copy

import numpy as np
import pytest

import rowrule as rr

HUGE = [2**63, 2**64 - 1, 2**64 - 4, 2**64, 10**30, -(2**63), -(2**64), 4, -5]


def double(o):
    return o.x * 2


def count(o):
    return len(o.tags)


# -- a row number too big for int64 wrapped around to a real row ----------------------------


@pytest.mark.parametrize("row", HUGE)
@pytest.mark.parametrize("shape", [int, lambda r: [r], lambda r: (r,), lambda r: [0, r], "array"])
def test_a_huge_row_number_is_outside_the_table(row, shape):
    if shape == "array":
        kind = np.uint64 if row >= 0 else np.int64
        if not np.iinfo(kind).min <= row <= np.iinfo(kind).max:
            pytest.skip("NumPy has no such whole number")
        rows = np.array([row], dtype=kind)
    else:
        rows = shape(row)
    calls = [lambda t: t.remove(rows), lambda t: t.set(rows, "x", 99)]
    if shape is int:
        calls.append(lambda t: t.why(rows, "double"))
    for call in calls:
        t = rr.table({"x": [1, 2, 3, 4]}, [double])
        with pytest.raises(IndexError) as caught:
            call(t)
        assert f"row {row} is outside the table, which has 4 rows" in str(caught.value)
        assert t["x"].tolist() == [1, 2, 3, 4]


def test_a_huge_row_number_from_numpy_or_pandas():
    pd = pytest.importorskip("pandas")
    for rows in (np.uint64(2**64 - 1), pd.Series([2**64 - 1], dtype="uint64"),
                 pd.array([2**64 - 1], dtype="UInt64")):
        t = rr.table({"x": [1, 2, 3, 4]}, [double])
        with pytest.raises(IndexError, match="row 18446744073709551615 is outside"):
            t.remove(rows)
    for rows in (np.array([1, 3], dtype=np.uint64), pd.Series([1, 3], dtype="uint64"),
                 pd.array([1, 3], dtype="UInt64"), np.array([1, 3], dtype=object)):
        t = rr.table({"x": [1, 2, 3, 4]}, [double])
        t.remove(rows)  # an ordinary position still works
        assert t["x"].tolist() == [1, 3]
    for rows in (np.array([1.0, 3.0]), [1.0], np.array([1, None], dtype=object), ["1"]):
        with pytest.raises(TypeError, match="positions"):
            rr.table({"x": [1, 2, 3, 4]}).remove(rows)


# -- a list inside a cell could be changed from outside, and results went stale --------------

CELLS = {
    "list": lambda: [1, 2], "dict": lambda: {"a": [1]}, "set": lambda: {1}, "array": lambda:
    np.array([1, 2]), "bytearray": lambda: bytearray(b"ab"), "tuple": lambda: (1, [2]),
    "deque": lambda: collections.deque([1]), "ordered": lambda: collections.OrderedDict(a=1),
}


def spoil(cell):
    if isinstance(cell, tuple):
        cell = cell[1]
    if isinstance(cell, np.ndarray):
        cell[0] = 77
    elif isinstance(cell, dict):
        cell["new"] = 77
    elif isinstance(cell, set):
        cell.add(77)
    else:
        cell.append(77)


def text(o):
    return repr(o.tags)


def same_list(o):
    return o.tags


@pytest.mark.parametrize("kind", CELLS)
@pytest.mark.parametrize("n", [2, 60])
@pytest.mark.parametrize("way_in", ["dict", "rows", "frame", "series", "add", "replace", "set",
                                    "append rows", "append frame"])
def test_a_list_in_a_cell_belongs_to_the_table(kind, n, way_in):
    make = CELLS[kind]
    cells, want = [make() for _ in range(n)], [repr(make())] * n
    other = {"tags": [make() for _ in range(n)]}
    if way_in in ("frame", "series", "add", "replace", "append frame"):
        pd = pytest.importorskip("pandas")
        column = pd.Series(cells, dtype=object)
    rules = [text, same_list]
    if way_in == "dict":
        t = rr.table({"tags": cells}, rules)
    elif way_in == "rows":
        t = rr.table([{"tags": cell} for cell in cells], rules)
    elif way_in == "frame":
        t = rr.table(pd.DataFrame({"tags": column}), rules)
    elif way_in == "series":
        t = rr.table({"tags": column}, rules)
    elif way_in == "add":
        t = rr.table({"x": [0] * n})
        t.add(*rules, tags=column)
    else:
        t = rr.table(other, rules)
        if way_in == "replace":
            t["tags"] = column
        elif way_in == "set":
            t.set(list(range(n)), "tags", cells)
        else:
            t.append(pd.DataFrame({"tags": column}) if way_in == "append frame"
                     else [{"tags": cell} for cell in cells])
            want = want * 2
    assert t["text"].tolist() == want

    def check():
        assert [repr(cell) for cell in t["tags"]] == want
        assert t["text"].tolist() == want
        assert [repr(cell) for cell in t["same_list"]] == want
        assert t.check(1000)

    spoil(cells[0])
    check()
    for name in ("tags", "same_list"):
        spoil(t[name][0])
        check()
        spoil(t.why(0, name).value)
        check()
    if way_in in ("frame", "series", "add", "replace", "append frame"):
        out = t.to_pandas()
        spoil(out["tags"].iloc[0])
        spoil(out["same_list"].iloc[0])
        check()
    trial = t.fork()
    spoil(trial["tags"][0])
    check()


def test_other_cells_are_not_copied():
    thing = object()
    names = ["a", "b"] * 50
    t = rr.table({"thing": [thing] * 100, "name": names, "pair": [(1, 2)] * 100})
    assert t["thing"][0] is thing
    assert t["name"] is t["name"]  # the table's own array: text is never searched or copied
    assert t["pair"][3] == (1, 2)


def test_a_frame_with_lists_and_missing_cells_comes_back_the_same():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"tags": pd.Series([[1], None, float("nan"), {"a": 1}], dtype=object)},
                         index=list("wxyz"))
    before = copy.deepcopy(frame)
    t = rr.table(frame)
    pd.testing.assert_frame_equal(t.to_pandas(), before)
    t.remove(0)
    pd.testing.assert_frame_equal(t.to_pandas(), before.iloc[1:])


# -- big unsigned numbers lost their mask ----------------------------------------------------


@pytest.mark.parametrize("rows", [
    np.array([[0, 1], [2, 3]], dtype=object), np.array([[1, 2]], dtype=object),
    np.array([[1], [2]], dtype=object), np.array([[4]], dtype=object),
    np.array([[[0, 1]]], dtype=object), np.array([[-1, 0]], dtype=object),
    np.array([[2**70, 0]], dtype=object),
    np.array([[0, 1], [2, 3]]), [[0, 1], [2, 3]], "DataFrame"],
    ids=lambda rows: str(rows).replace("\n", ""))
def test_a_table_of_positions_is_refused(rows):
    """Found in 0.2.1: one of dtype object was read as one long list of rows."""
    if isinstance(rows, str):
        rows = pytest.importorskip("pandas").DataFrame([[0, 1], [2, 3]], dtype=object)
    t = rr.table({"x": [10, 20, 30, 40, 50, 60]})
    for change in (lambda: t.remove(rows), lambda: t.set(rows, "x", 0)):
        with pytest.raises(TypeError, match="positions"):
            change()
    assert t["x"].tolist() == [10, 20, 30, 40, 50, 60]


@pytest.mark.parametrize("rows, left", [
    (np.array([0, -1], dtype=object), [20, 30]), (np.array(1, dtype=object), [10, 30, 40]),
    (np.array([], dtype=object), [10, 20, 30, 40])], ids=["array", "one number", "empty"])
def test_one_list_of_positions_with_dtype_object(rows, left):
    t = rr.table({"x": [10, 20, 30, 40]})
    t.remove(rows)
    assert t["x"].tolist() == left


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "int8", "int64",
                                   "float32", "float64", "bool", "object", "U5", "M8[us]"])
@pytest.mark.parametrize("mask", [[0, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 0]])
@pytest.mark.parametrize("n", [1, 40])
def test_masked_values_are_missing(dtype, mask, n):
    kind = np.dtype(dtype)
    values = ["2026-01-01", "2026-01-02", "2026-01-03"] if kind.kind == "M" else \
        ["a", "b", "c"] if kind.kind == "U" else [True, False, True] if kind.kind == "b" else \
        [np.iinfo(kind).max, 7, np.iinfo(kind).max - 1] if kind.kind in "iu" else [1.5, 2.0, -3.0]
    array = np.ma.MaskedArray(np.array(values * n, dtype=kind), mask=mask * n)

    def gone(o):
        return o.x is None

    t = rr.table({"x": array}, [gone])
    assert t["gone"].tolist() == [bool(m) for m in mask * n]
    seen = t._inputs["x"].tolist()
    assert seen == [None if m else v for m, v in zip(mask * n, np.array(array.data).tolist())]
    t.append([{"x": None}])
    assert t["gone"].tolist()[-1]
