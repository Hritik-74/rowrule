"""Another thread changes the table, or a global of a rule, at the worst moment."""

import threading

import pytest

import rowrule as rr


def pay(o):
    return o.total * 10 + o.id


def make(index=None):
    data = {"total": [1, 2, 3, 4], "id": [1, 2, 3, 4]}
    if index is not None:
        data = pytest.importorskip("pandas").DataFrame(data, index=index)
    return rr.table(data, [pay])


class ActsFirst:
    """A lock. Another thread does all of its change just before this one gets it."""

    def __init__(self, table, act):
        self.lock, self.act = table._group.lock, act
        table._group.lock = self

    def __enter__(self):
        act, self.act = self.act, None
        if act:
            other = threading.Thread(target=act)
            other.start()
            other.join()
        return self.lock.__enter__()

    def __exit__(self, *error):
        return self.lock.__exit__(*error)


def is_right(t):
    totals, ids = t["total"].tolist(), t["id"].tolist()
    assert len(t) == len(totals) == len(ids)
    assert t["pay"].tolist() == [a * 10 + b for a, b in zip(totals, ids)]
    assert t.check()


@pytest.mark.parametrize("act", [lambda t: t.remove(0), lambda t: t.append({"total": 5, "id": 5})],
                         ids=["remove", "append"])
@pytest.mark.parametrize("change", [
    lambda t: t.set(slice(None), "total", [10, 20, 30, 40]),
    lambda t: t.__setitem__("total", [10, 20, 30, 40]),
    lambda t: t.add(more=[10, 20, 30, 40])], ids=["set", "whole column", "add"])
def test_a_column_that_no_longer_fits_is_refused(act, change):
    t = make()
    ActsFirst(t, lambda: act(t))
    with pytest.raises(ValueError, match="values for"):
        change(t)
    is_right(t)
    assert "more" not in t


@pytest.mark.parametrize("change", [
    lambda t: t.__setitem__("total", 7), lambda t: t.set([0, 1], "total", 7),
    lambda t: t.remove([-1]), lambda t: t.append({"total": 6, "id": 6}), lambda t: t.recalculate(),
    lambda t: t.fork()["pay"], lambda t: t.why(0, "pay"), lambda t: t.check(), lambda t: t["pay"],
    lambda t: t.errors("pay"), lambda t: t.speed()], ids=range(11))
def test_everything_else_works_on_the_new_rows(change):
    t = make()
    ActsFirst(t, lambda: t.remove(0))
    change(t)
    is_right(t)
    assert 1 not in t["id"].tolist()


def test_to_pandas_has_the_right_labels():
    t = make(list("abcd"))
    ActsFirst(t, lambda: (t.remove(0), t.append({"total": 5, "id": 5}, index="e")))
    frame = t.to_pandas()
    assert dict(zip(frame.index, frame["id"])) == {"b": 2, "c": 3, "d": 4, "e": 5}


def test_reading_while_another_thread_links():
    t = make()
    owners = rr.table({"id": [1, 2, 3, 4]}, name="owners")
    ActsFirst(t, lambda: t.link("owner", owners, on="id"))
    t["total"] = 5
    is_right(t)
    ActsFirst(t, lambda: t.unlink("owner"))
    t.remove(0)
    is_right(t)
    assert "owner" not in t


# -- a global changes in the middle ----------------------------------------------------------

RATE, RATES = 1.0, {"a": 1.0}
CALLS, SEEN = 0, {}
at_row_30 = []


def _look(x):
    if x == 30 and at_row_30:
        other = threading.Thread(target=change, args=(at_row_30.pop(),))
        other.start()
        other.join()
    return x


def change(value):
    global RATE
    RATE = RATES["a"] = value


def by_name(o):
    return 1 * RATE if _hidden["look"](o.i) >= 0 else 0


def by_key(o):
    return 1 * RATES["a"] if _hidden["look"](o.i) >= 0 else 0


class Hidden:
    """rowrule cannot see that this rule leads to a change of RATE: another thread makes it."""

    def __getitem__(self, name):
        return _look


_hidden = Hidden()


@pytest.fixture(autouse=True)
def as_before():
    global CALLS
    change(1.0)
    CALLS = 0
    SEEN.clear()
    at_row_30.clear()


@pytest.mark.parametrize("rule", [by_name, by_key])
@pytest.mark.parametrize("n", [40, 500])
def test_a_global_that_changes_during_a_calculation(rule, n):
    name = rule.__name__
    t = rr.table({"i": range(n)}, [rule])
    at_row_30.append(2.0)
    assert set(t[name].tolist()) == {2.0}  # not some rows with 1.0 and some with 2.0
    change(3.0)
    assert set(t[name].tolist()) == {3.0}
    t.set(30, "i", 30)
    at_row_30.append(5.0)  # while only one row is calculated again
    assert set(t[name].tolist()) == {5.0}
    at_row_30[:] = [7.0, 6.0]  # in both tries
    t.recalculate()
    t[name]
    assert set(t[name].tolist()) == {7.0}


def count(o):
    global CALLS
    CALLS += 1
    return o.i


def cached(o):
    if o.i not in SEEN:
        SEEN[o.i] = o.i * 2
    return SEEN[o.i]


@pytest.mark.parametrize("n", [40, 500])
def test_a_counter_or_a_cache_does_not_make_it_start_again(n):
    t = rr.table({"i": range(n)}, [count, cached])
    assert t["count"].tolist() == list(range(n))
    calls = CALLS
    assert calls <= 2 * n
    assert t["cached"].tolist() == [i * 2 for i in range(n)]
    t["count"], t["cached"]
    assert CALLS == calls


def test_many_threads():
    """Real threads, for a moment. Afterwards everything fits together."""
    t, problems, stop = make(), [], threading.Event()

    def often(work):
        while not stop.is_set():
            try:
                work()
            except (ValueError, IndexError):
                pass  # the row or the column no longer fits
            except Exception as err:
                problems.append(err)

    works = [lambda: t.append({"total": 5, "id": 5}), lambda: t.remove(0),
             lambda: t.set(0, "total", 9), lambda: t.__setitem__("total", [1] * len(t)),
             lambda: t["pay"]]
    threads = [threading.Thread(target=often, args=(work,)) for work in works]
    for thread in threads:
        thread.start()
    stop.wait(0.5)
    stop.set()
    for thread in threads:
        thread.join()
    assert not problems
    is_right(t)
