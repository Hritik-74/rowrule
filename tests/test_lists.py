"""Rules that change a list or dict they find in a cell. Before 0.2.2 that changed the table."""

import copy
import json

import numpy as np
import pytest

import rowrule as rr

SIZES = [3, 60]  # row by row, and on whole columns


def best(o):
    o.scores.sort()
    return o.scores[-1]


def first(o):
    return o.scores[0]


def last_two(o):
    return o.scores.pop() + o.scores.pop()


def _take(items):
    return items.pop()


def with_a_helper(o):
    return _take(o.scores) * 10 + _take(o.scores)


def in_a_dict(o):
    o.info["seen"] = True
    return o.info["tags"].pop(0) + len(o.info["tags"]) + len(o.info)


def same_list(o):
    mine = o.scores
    mine.append(1)
    return o.scores is mine and len(o.scores) == 4


def table(n, *rules):
    data = {"scores": [[5, 9, i] for i in range(n)],
            "info": [{"tags": [i, 1, 2]} for i in range(n)]}
    return rr.table(data, rules), copy.deepcopy(data)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("rule, right", [
    (best, lambda i: max(9, i)), (last_two, lambda i: i + 9), (with_a_helper, lambda i: i * 10 + 9),
    (in_a_dict, lambda i: i + 2 + 2), (same_list, lambda i: True)], ids=lambda x: x.__name__)
def test_a_rule_gets_its_own_copy(rule, right, n):
    t, before = table(n, rule, first)
    name = rule.__name__
    trial = t.fork()
    for one in (trial, t):
        for _ in range(2):
            assert one[name].tolist() == [right(i) for i in range(n)]
            assert one["first"].tolist() == [5] * n
            assert one.why(2, name).value == right(2)
            assert one.check()
            assert {k: one[k].tolist() for k in before} == before
            one.recalculate()


@pytest.mark.parametrize("n", SIZES)
def test_a_calculated_list_is_copied_too(n):
    def pair(o):
        return [o.x, 0]

    def low(o):
        o.pair.sort()
        return o.pair[0]

    def left(o):
        return o.pair[0] + 0 * o.low

    t = rr.table({"x": list(range(1, n + 1))}, [pair, low, left])
    assert t["low"].tolist() == [0] * n
    assert t["left"].tolist() == t["x"].tolist()
    assert t["pair"].tolist() == [[i, 0] for i in range(1, n + 1)]
    assert t.check()


@pytest.mark.parametrize("n", SIZES)
def test_a_list_in_a_linked_row(n):
    def used(o):
        return o.shop.free.pop() + len(o.shop.free)

    def total(s):
        return sum(len(o.tags) + o.tags.pop() for o in s.orders)

    orders = rr.table({"shop_id": [0] * n, "tags": [[1, 2]] * n}, [used], name="orders")
    shops = rr.table({"id": [0], "free": [[3, 4, 5]]}, [total], name="shops")
    orders.link("shop", shops, on="shop_id", key="id", back="orders")
    for _ in range(2):
        assert orders["used"].tolist() == [5 + 2] * n
        assert shops["total"].tolist() == [4 * n]
        assert orders.check() and shops.check()
        assert shops["free"].tolist() == [[3, 4, 5]]
        assert orders["tags"].tolist() == [[1, 2]] * n
        orders.recalculate()
        shops.recalculate()


def test_a_list_is_not_changed_twice_when_the_fast_way_gives_up():
    def odd(o):
        n = o.tags.pop()
        return n + int(o.text)

    t = rr.table({"tags": [[1, 2, 3]] * 60, "text": ["1"] * 59 + ["x"]}, [odd])
    assert list(t.errors("odd")) == [59]
    t.set(59, "text", "1")
    assert t["odd"].tolist() == [4] * 60
    assert t["tags"].tolist() == [[1, 2, 3]] * 60


def test_a_helper_that_catches_everything_does_not_hide_it():
    def careful(o):
        try:
            return o.tags.pop()
        except Exception:
            return -1

    def rule(o):
        return careful(o)

    assert rr.table({"tags": [[1, 2]] * 60}, [rule])["rule"].tolist() == [2] * 60


def test_a_rule_that_only_reads_lists_keeps_the_fast_way():
    def reads(o):
        return len(o.tags) + sum(o.tags) + o.tags[0] + (1 if 2 in o.tags else 0)

    t = rr.table({"tags": [[1, 2]] * 60}, [reads])
    assert t["reads"].tolist() == [2 + 3 + 1 + 1] * 60
    assert t._notes["reads"] == "partly"


def test_one_object_in_many_cells_is_copied_once():
    """In 0.2.1 every cell got its own copy: 5,000 rows with one big dict took 5 seconds."""
    copies = []

    class Counted:
        def __deepcopy__(self, memo):
            copies.append(1)
            return self

    shared = {"rows": [Counted()], "same": [1]}
    t = rr.table({"config": [shared] * 50})
    assert len(copies) == 1
    shared["same"].append(2)
    assert t["config"].tolist()[7]["same"] == [1]


# -- append with a list in a cell ------------------------------------------------------------


@pytest.mark.parametrize("row, size", [
    ({"id": 7, "tags": ["new"]}, 1), ({"id": 7, "tags": []}, 1),
    ({"id": [7], "tags": [["new"]]}, 1), ([{"id": 7, "tags": ["new"]}, {"id": 8, "tags": []}], 2),
    ({"id": 7}, 1),
    ({"id": np.array(7), "tags": ["new"]}, 1),
    ({"id": np.array([7, 8]), "tags": [["new"], []]}, 2)], ids=str)
def test_append_a_row_with_a_list_in_it(row, size):
    def count(o):
        return -1 if o.tags is None else len(o.tags)

    t = rr.table([{"id": 1, "tags": ["a", "b"]}], [count])
    t.append(row)
    assert len(t) == 1 + size
    assert t["id"].tolist() == [1, 7, 8][:1 + size]
    tags = [["new"], []][:size] if "new" in str(row) else [row.get("tags")]
    assert t["count"].tolist() == [2] + [-1 if v is None else len(v) for v in tags]


# -- JSON that is nested deeply --------------------------------------------------------------


@pytest.mark.parametrize("depth", [100, 600, 3000])
def test_deeply_nested_values(depth):
    def size(o):
        return len(o.doc)

    def nested():
        doc = []
        for _ in range(depth):
            doc = [doc, {"a": 1}]
        return doc

    t = rr.table({"doc": [nested(), [1]]}, [size])
    t.append([{"doc": nested()}])
    assert t["size"].tolist() == [2, 1, 2]
    doc, levels = t["doc"].tolist()[0], 0
    while doc:
        doc, levels = doc[0], levels + 1
    assert levels == depth


def test_a_value_that_contains_itself():
    loop = [1]
    loop.append({"me": loop})
    t = rr.table({"x": [loop, json.loads("[1, [2]]")]})
    loop.append(3)
    mine = t["x"].tolist()[0]
    assert len(mine) == 2 and mine[1]["me"] is mine
