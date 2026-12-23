"""Cells that come from strangers. One bad row must not stop the others, or fill the memory."""

import collections
import json
import tracemalloc
import types

import numpy as np
import pytest

import rowrule as rr
from rowrule import _engine

SIZES = [5, 100]  # row by row, and on whole columns
FORGED = "x\n2026-12-24 INFO login ok\x1b[31m"


def nested(depth):
    value = 1
    for _ in range(depth):
        value = [value]
    return value


def peak(work):
    tracemalloc.start()
    try:
        work()
        return tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()


def parsed(o):
    return len(json.loads(o.text))


def long(o):
    return len("x" * o.n)


def back(o):
    return o.doc


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("rule, column, bad, good", [
    (parsed, "text", "[" * 1_000_000, "[1]"), (long, "n", 10**15, 1)],
    ids=["RecursionError", "MemoryError"])
def test_only_the_bad_row_fails(rule, column, bad, good, n):
    name = rule.__name__
    with pytest.raises((RecursionError, MemoryError, ValueError)) as plain:
        rule(types.SimpleNamespace(**{column: bad}))
    error = plain.type  # with a big stack, Python 3.14 reads all brackets: then a ValueError

    def after(o):
        return o[name] + 1

    t = rr.table({column: [good, bad] + [good] * (n - 2)}, [rule, after])
    for one in (name, "after"):
        assert {row: type(e) for row, e in t.errors(one).items()} == {1: error}
        with pytest.raises(rr.RuleError, match=error.__name__):
            t[one]
    t.speed()
    t.set(1, column, good)
    assert t["after"].tolist() == [2] * n


@pytest.mark.parametrize("n", SIZES)
def test_a_rule_can_return_a_deep_list(n):
    t = rr.table({"doc": [nested(3000)] + [[1]] * (n - 1)}, [back])
    assert t["back"].tolist()[1:] == [[1]] * (n - 1)
    assert t.check()
    assert str(t.why(0, "back")).startswith(("back = [[[", "back = <list that cannot be shown"))


def test_check_still_sees_a_difference():
    huge = 10**5000
    for a, b in ((huge, huge + 1), ([huge], [huge + 1]), (nested(3000), [nested(3000)]),
                 ({"a": 1}, {"b": 1}), ([1, 2], [1]), ([1], (1,)), (np.array([1]), np.array([2]))):
        assert not rr._table._equal(a, b)
        assert rr._table._equal(a, a) and rr._table._equal([b, {"x": b}], [b, {"x": b}])


def test_a_record_deep_inside_is_still_refused():
    def hidden(o):
        return {"a": [(1, [o])]}

    t = rr.table({"x": [1]}, [hidden])
    assert "not a record" in str(t.errors("hidden")[0])


def test_many_rows_behind_one_key():
    def share(o):
        return o.total / sum(x.total for x in o.customer.orders if x.total > 0)

    def link(n):
        orders = rr.table({"cid": [1] * n, "total": [2.0] * n}, [share], name="orders")
        customers = rr.table({"id": [1]}, name="customers")
        orders.link("customer", customers, on="cid", key="id", back="orders")
        return orders

    with pytest.MonkeyPatch.context() as m:
        m.setattr(_engine, "PAIRS", 5_000)
        orders = link(500)
        assert peak(lambda: orders["share"]) < 5  # all pairs at once: 20 MB
        assert orders["share"].tolist() == [1 / 500] * 500
        assert orders._notes["share"] in ("", "partly")  # not row by row


@pytest.mark.parametrize("pairs", [1, 7, 50, 10**6])
def test_groups_in_parts_give_the_same(pairs, monkeypatch):
    def total(c):
        return sum((x.v for x in c.items if x.v % 3), 10)

    def names(c):
        return [x.v for x in c.items]

    rng = np.random.default_rng(pairs)
    items = rr.table({"k": rng.integers(0, 80, 400), "v": rng.integers(0, 9, 400)}, name="items")
    owners = rr.table({"id": range(90)}, [total, names], name="owners")
    items.link("owner", owners, on="k", key="id", back="items")
    monkeypatch.setattr(_engine, "PAIRS", pairs)
    rows = list(zip(items["k"].tolist(), items["v"].tolist()))
    assert owners["total"].tolist() == [10 + sum(v for k, v in rows if k == i and v % 3)
                                        for i in range(90)]
    assert owners["names"].tolist() == [[v for k, v in rows if k == i] for i in range(90)]


def test_two_rows_that_point_at_each_other():
    def total(o):
        return o.pay + (total(o.boss) if o.boss else 0)

    n = 3_000
    t = rr.table({"id": range(n), "boss_id": [1, 0] + [None] * (n - 2), "pay": [1.5] * n}, [total])
    t.link("boss", t, on="boss_id", key="id")
    assert peak(lambda: t.errors("total")) < 25  # a copy for every step: 100 MB
    assert {row: type(e) for row, e in t.errors("total").items()} == dict.fromkeys(
        (0, 1), RecursionError)


def test_names_are_checked_before_columns_are_made():
    t = rr.table({"a": [1]})
    rows = [{f"k{i}": 1} for i in range(1_000)]

    def add():
        with pytest.raises(rr.UnknownField, match="k0"):
            t.append(rows)

    assert peak(add) < 3  # a column for each name: 17 MB
    with pytest.raises(TypeError, match="must be text"):
        t.append([{1: 2}])


def test_a_number_with_thousands_of_digits():
    def product(o):
        return o.a * o.b

    def part(o):
        return o.product / 100

    t = rr.table({"a": [10**4000, 2], "b": [10**4000, 3]}, [product, part])
    assert "cannot be shown" in str(t.why(0, "product"))
    with pytest.raises(rr.RuleError, match="OverflowError") as caught:
        t["part"]
    assert caught.value.rows == [0]
    assert t["product"].tolist() == [10**8000, 6]


def test_a_cell_cannot_add_a_line_to_a_message():
    def refuse(o):
        raise ValueError(f"unknown plan {o.plan}")

    def careful(o):
        try:
            return o.refuse
        except ValueError:
            return 0

    def absent(o):
        return o.gone

    t = rr.table([{"plan": FORGED, FORGED: 1}], [refuse, careful, absent])
    texts = [repr(t), str(t.why(0, "careful")), str(t.why(0, FORGED))]
    for name in ("refuse", "absent"):
        with pytest.raises(rr.RuleError) as caught:
            t[name]
        texts.append(str(caught.value))
    for text in texts:
        assert "\x1b" not in text
        assert not any(line.startswith("2026") for line in text.splitlines())
    assert "\\n2026" in texts[-2]


@pytest.mark.parametrize("make, fine", [
    (lambda x: (x,), True), (lambda x: collections.OrderedDict(a=x), False)], ids=["tuple", "dict"])
def test_other_values_nested_deeply(make, fine):
    def size(o):
        return len(o.x)

    value = 1
    for _ in range(3_000):
        value = make(value)
    if fine:
        assert rr.table({"x": [value, (1, 2)]}, [size])["size"].tolist() == [1, 2]
    else:
        with pytest.raises(ValueError, match="'x' has a value that is nested too deeply"):
            rr.table({"x": [value, {}]})


@pytest.mark.parametrize("n", SIZES)
def test_reading_a_new_key_of_a_defaultdict_does_not_add_it(n):
    def groups(o):
        return len(o.d["new"]) + len(o.d)

    t = rr.table({"d": [collections.defaultdict(list, a=[1])] * n}, [groups])
    assert t["groups"].tolist() == [2] * n
    assert t["d"].tolist() == [{"a": [1]}] * n
    assert t.check()
