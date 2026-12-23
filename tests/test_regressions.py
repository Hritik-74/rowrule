"""Bugs that were found by trying to break rowrule. Each one stays here for good."""

import _thread
import contextlib
import copy
import datetime as dt
import difflib
import threading
import time
import warnings
from decimal import Decimal

import numpy as np
import pytest

import rowrule as rr
from rowrule import _explain, _table


def chain(n, tmp_path, monkeypatch, body="return o.{prev} + 1"):
    """A module with rules r0 ... rn, each reading the one before."""
    name = f"chain_{n}_{abs(hash(body))}"
    text = ["def r0(o):\n    return o.x"]
    text += [f"def r{i}(o):\n    " + body.format(prev=f"r{i - 1}") for i in range(1, n)]
    (tmp_path / f"{name}.py").write_text("\n".join(text))
    monkeypatch.syspath_prepend(tmp_path)
    module = __import__(name)
    return [getattr(module, f"r{i}") for i in range(n)]


def test_column_type_does_not_depend_on_the_number_of_rows():
    def number(o):
        return o.v if o.v != "t" else None

    def seen(o):
        return repr(o.number)

    values = [1, "t", 2.5] * 40
    for n in (3, 48, 51, 120):
        t = rr.table({"v": values[:n]}, [number, seen])
        assert t.number.dtype == float and t.seen[0] == "1.0"

    def small(o):
        return o.v if o.v < 100 else None

    for n in (10, 100):
        assert rr.table({"v": [7, 2**70] * n}, [small])._column("small").kind == "i"


def test_interrupted_edit_does_not_leave_old_results(monkeypatch):
    def twice(o):
        return o.x * 2

    t = rr.table({"x": [1, 2]}, [twice])
    assert t.twice.tolist() == [2, 4]
    monkeypatch.setattr(rr.Table, "_stale", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        t.set(0, "x", 100)
    monkeypatch.undo()
    assert t.twice.tolist() == [t.x[0] * 2, 4]


def test_ctrl_c_for_real(tmp_path, monkeypatch):
    t = rr.table({"x": [1] * 200}, chain(300, tmp_path, monkeypatch))
    assert t["r299"][0] == 300
    for wait in (0.0, 0.002, 0.01):
        timer = threading.Timer(wait, _thread.interrupt_main)
        with pytest.raises(KeyboardInterrupt):
            timer.start()
            end = time.monotonic() + 20
            while time.monotonic() < end:
                t.set(0, "x", int(time.monotonic() * 1000))
                t["r299"]
        assert t["r299"][0] == t["x"][0] + 299


def test_a_column_has_no_negative_zero():
    def shown(o):
        return str(o.z)

    def made(o):
        return o.z * -1

    def made_shown(o):
        return str(o.made)

    for z in ([-0.0, 1.0] * 40, np.array([-0.0, 1.0] * 40)):
        t = rr.table({"z": z}, [shown, made, made_shown])
        assert t.shown[0] == t.made_shown[0] == "0.0" and t.check()
        t.set(0, "z", -0.0)
        assert t.shown[0] == t.made_shown[0] == "0.0"


def test_a_new_rule_in_a_fork_reaches_results_already_calculated():
    def rate(o):
        return 0.5 if o.x > 1 else 0.25

    def pay(o):
        return o.x * o.rate

    def total(c):
        return sum(o.pay for o in c.orders)

    def other(o):
        return 2.0

    orders = rr.table({"x": [1.0, 2.0, 3.0], "who": [1, 1, 2]}, [rate, pay], name="orders")
    people = rr.table({"id": [1, 2]}, [total], name="people")
    orders.link("person", people, on="who", key="id", back="orders")
    assert orders.pay.tolist() == [0.25, 1.0, 1.5] and people.total.tolist() == [1.25, 1.5]
    trial = orders.fork(rate=other)
    assert trial.pay.tolist() == [2.0, 4.0, 6.0]
    assert trial.tables["people"].total.tolist() == [6.0, 6.0]
    assert orders.pay.tolist() == [0.25, 1.0, 1.5] and people.total.tolist() == [1.25, 1.5]


def test_append_without_links_updates_results():
    def double(o):
        return o.x * 2

    t = rr.table({"x": [1, 2]}, [double])
    assert t.double.tolist() == [2, 4]
    t.append({"x": 5})
    assert t.double.tolist() == [2, 4, 10]


def test_hidden_values_of_a_masked_array_stay_hidden():
    def seen(o):
        return "yes" if o.x else "no"

    for values in ([7, 1, 0], [7.5, 1.0, 0.0]):
        x = np.ma.array(values * 40, mask=[True, False, False] * 40)
        assert rr.table({"x": x}, [seen]).seen.tolist() == ["no", "yes", "no"] * 40


def test_rounding_a_number_too_big_to_scale():
    def rounded(o):
        return round(o.x, 10)

    x = [1e300, -1e300, 1.23456789012345] * 40
    assert rr.table({"x": x}, [rounded]).rounded.tolist() == [round(v, 10) for v in x]


def test_copies_are_independent():
    def twice(o):
        return o.a * 2

    t = rr.table({"a": [1, 2, 3]}, [twice])
    assert t.twice[0] == 2
    for other in (copy.copy(t), copy.deepcopy(t)):
        other.set(0, "a", 100)
        assert other.twice[0] == 200 and t.twice.tolist() == [2, 4, 6]


def test_any_iterable_can_be_a_column():
    for values in (range(3), (i for i in range(3)), {0: 1, 1: 1, 2: 1}.keys(), np.arange(3)):
        t = rr.table({"a": [7, 8, 9]})
        t["a"] = values
        assert t.a.tolist() == [0, 1, 2]
    t.set([0, 1], "a", (v for v in (5, 6)))
    assert t.a.tolist() == [5, 6, 2]


def test_one_cell_can_hold_a_list():
    t = rr.table({"tags": [["x"], ["y"]]})
    t.set(0, "tags", ["new"])
    t.set(1, "tags", ["p", "q"])
    assert t.tags.tolist() == [["new"], ["p", "q"]]


def test_callers_lists_do_not_leak_in():
    def count(o):
        return len(o.tags)

    source = [["x"], ["y"]]
    t = rr.table({"tags": source}, [count])
    source[0].append("leak")
    assert t["count"].tolist() == [1, 1] and t.tags[0] == ["x"]


def test_numpy_dates_and_masks():
    stamps = np.array(["2024-01-01", "NaT"], dtype="datetime64[ns]")
    assert rr.table({"d": list(stamps)})._column("d").tolist() == [dt.datetime(2024, 1, 1), None]
    masked = np.ma.array([1, -999, 3], mask=[0, 1, 0])
    assert rr.table({"a": masked})._column("a").tolist() == [1, None, 3]
    with pytest.raises(TypeError, match="cannot hold exactly"):
        rr.table({"d": np.array([3], dtype="timedelta64[M]")})


def test_an_empty_column_takes_the_type_of_its_first_value():
    def approved(o):
        return o.flag is True

    def shown(o):
        return repr(o.flag)

    for value in (True, 5, 2.0, "x"):
        t = rr.table({"flag": [None] * 3}, [approved, shown])
        t.shown, t.approved
        t.set(0, "flag", value)
        assert t.shown.tolist() == [repr(value), "None", "None"]
        assert t.approved.tolist() == [value is True, False, False]


def test_long_chains_with_a_broad_except(tmp_path, monkeypatch):
    body = "try:\n        return o.{prev} + 1\n    except Exception:\n        return 0"
    t = rr.table({"x": [1] * 60}, chain(200, tmp_path, monkeypatch, body))
    assert t["r199"][0] == 200


def test_columns_with_awkward_names():
    def total(o):
        return o._row + o._view + o.__x + o["m[1]"]

    names = ["_row", "_view", "__x", "m[1]"]
    for n in (3, 100):
        t = rr.table({name: [1] * n for name in names}, [total])
        assert set(t.total) == {4}
        assert "more like" not in str(t.why(0, "total"))
    with pytest.raises(ValueError, match="Rename"):
        rr.table({"__class__": [1]})
    t = rr.table({"self": [5, 6], "name": [1, 2]}, name="t")
    assert t.find(self=6) == 1 and t["name"].tolist() == [1, 2] and t.name == "t"


def test_warnings_as_errors_do_not_poison_results():
    def slow(o):
        for _ in range(1):
            pass
        return o.x

    def slower(o):
        for _ in range(1):
            pass
        return o.slow

    t = rr.table({"x": [1] * 12_000}, [slow, slower])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(3):
            try:
                t.slower
            except rr.SlowRuleWarning:
                pass
        assert t.slower.tolist() == [1] * 12_000 and not t.errors("slower")


def test_values_that_do_not_compare():
    def array(o):
        return np.arange(o.x)

    def nan(o):
        return Decimal("NaN") if o.x else (float("nan"), 1)

    t = rr.table({"x": [0, 1, 2]}, [array, nan])
    assert t.check()
    with pytest.raises(LookupError):
        t.find(array=5)


def test_a_misspelled_name_is_looked_up_once_not_per_row(monkeypatch):
    searches = []
    real = difflib.get_close_matches
    monkeypatch.setattr(difflib, "get_close_matches",
                        lambda *a: searches.append(a[0]) or real(*a))

    def typo(o):
        return o.amuont * 2

    def reader(o):
        return o.typo + 1

    t = rr.table({"amount": [1.0] * 5000}, [typo, reader])
    with pytest.raises(rr.RuleError, match="Did you mean 'amount'"):
        t.reader
    assert len(searches) < 10


def test_many_rules_edit_quickly(tmp_path, monkeypatch):
    t = rr.table({"x": [1] * 100}, chain(1500, tmp_path, monkeypatch))
    assert t["r1499"][0] == 1500
    looked = []
    real = _table._follow_back
    monkeypatch.setattr(_table, "_follow_back", lambda *a: looked.append(1) or real(*a))
    t.set(0, "x", 5)
    assert len(looked) == 1500  # once per rule, not once per pair of rules
    assert t["r1499"].tolist()[:2] == [1504, 1500]


def test_few_parents_with_many_children_use_columns():
    def total(c):
        return sum(o.v for o in c.items)

    items = rr.table({"v": [1.5] * 60_000, "who": [0, 1, 2] * 20_000})
    people = rr.table({"id": [0, 1, 2]}, [total])
    items.link("owner", people, on="who", key="id", back="items")
    people.total
    assert people._notes["total"] == ""


def test_shared_reasons_are_written_once(tmp_path, monkeypatch):
    rules = chain(40, tmp_path, monkeypatch, "a = o.{prev}\n    return a + o.{prev} * 0")
    why = rr.table({"x": [1]}, rules).why(0, "r39")
    assert len(str(why.to_dict())) < 20_000 and str(why).count("\n") < 300


def test_text_inside_a_rule_is_shown_exactly():
    def spaced(o):
        return "a  b"

    assert rr.table({"x": [1]}, [spaced]).why(0, "spaced").steps == ['return "a  b"']


def test_opposite_links_in_two_threads():
    for _ in range(30):
        a, b = rr.table({"k": [1]}, name="a"), rr.table({"k": [1]}, name="b")
        jobs = [threading.Thread(target=a.link, args=("b", b), kwargs={"on": "k"}),
                threading.Thread(target=b.link, args=("a", a), kwargs={"on": "k"})]
        [j.start() for j in jobs]
        [j.join(10) for j in jobs]
        assert not any(j.is_alive() for j in jobs)
        assert set(a.tables) == {"a", "b"} and len(a._group.links) == 2


class TestPandas:
    pd = pytest.importorskip("pandas")

    def test_pandas_arrays_keep_every_digit(self):
        pd = self.pd
        for values in (pd.array([2**53 + 1, None], dtype="Int64"),
                       pd.Index([2**53 + 1, None], dtype="Int64")):
            assert rr.table({"a": values})._column("a").tolist() == [2**53 + 1, None]
        days = pd.to_datetime(["2024-01-01", None])
        assert rr.table({"d": days})._column("d").tolist() == [dt.datetime(2024, 1, 1), None]
        t = rr.table({"a": [1, 2]})
        t["a"] = pd.Categorical(["x", "y"])
        assert t.a.tolist() == ["x", "y"]
        with pytest.raises(TypeError, match="one column"):
            t["a"] = pd.DataFrame({"a": [1, 2]})

    def test_index_is_not_shared(self):
        t = rr.table(self.pd.DataFrame({"a": [1, 2]}, index=[5, 6]))
        out = t.fork().to_pandas()
        out.index.name = out["a"].index.name = "leak"
        assert t.to_pandas().index.name is None

    def test_object_columns_and_edited_dtypes(self):
        pd = self.pd
        frame = pd.DataFrame({
            "o": pd.Series(["a", "b"], dtype=object), "n": pd.Series([1, 2], dtype=object),
            "f": np.array([0.5, 1.5], dtype="float32"),
            "c": pd.Categorical(["lo", "hi"], categories=["lo", "hi"], ordered=True),
            "d": pd.to_datetime(["2024-01-01"] * 2).astype("datetime64[ns]")})
        t = rr.table(frame)
        pd.testing.assert_frame_equal(t.to_pandas(), frame)
        t.set(0, "f", 2.5)
        t.set(0, "c", "hi")
        t.set(0, "d", pd.Timestamp("2025-01-01"))
        assert t.to_pandas().dtypes.tolist() == frame.dtypes.tolist()
        t.set(0, "f", 0.1)
        assert t.to_pandas()["f"][0] == 0.1

    def test_missing_index_labels(self):
        def bad(o):
            return 1 / o.a

        frame = self.pd.DataFrame({"a": [0]}, index=self.pd.array([None], dtype="Int64"))
        with pytest.raises(rr.RuleError, match="ZeroDivisionError"):
            rr.table(frame, [bad]).bad


def test_a_failure_behind_a_link_names_the_rule_that_failed():
    def share(c):
        return 1 / c.years

    def pay(o):
        return o.total * o.customer.share

    orders = rr.table({"total": [1.0] * 60, "who": [1, 2] * 30}, [pay], name="orders")
    people = rr.table({"id": [1, 2], "years": [1, 0]}, [share], name="people")
    orders.link("customer", people, on="who", key="id", back="orders")
    for engine in ("auto", "python"):
        orders._engine = engine
        orders.recalculate()
        with pytest.raises(rr.RuleError, match="because rule 'share' failed on table 'people', "
                                               "row 1") as caught:
            orders.pay
        assert caught.value.rows == list(range(1, 60, 2))


def test_a_misspelled_name_in_an_unused_branch_is_mentioned_once():
    def rule(o):
        return o.totl if o.total > 100 else 0

    t = rr.table({"total": [1.0, 2.0]}, [rule])
    with pytest.warns(UserWarning, match="Did you mean 'total'"):
        t.rule
    for _ in range(2):  # a second warning would be an error here
        t["total"] = [3.0, 4.0]
        assert t.rule.tolist() == [0, 0]


def test_whole_floats_at_the_edge_of_int64():
    def whole(o):
        return int(o.x)

    def rounded(o):
        return round(o.x)

    for x in ([2.0**63, 1.0], [-(2.0**63), 1.0], [2.0**63 - 1024, -1.0]):
        t = rr.table({"x": x * 40}, [whole, rounded])
        want = [int(v) for v in x * 40]
        assert t._column("whole").tolist() == want == t._column("rounded").tolist()


def test_large_whole_numbers_next_to_floats():
    def pick(o):
        return o.n if o.x > 1 else o.half

    def text(o):
        return str(o.n if o.x > 1 else o.half)

    data = {"x": [1, 2] * 40, "n": [2**53 + 1, 2**53 + 3] * 40, "half": [0.5, 1.5] * 40}
    t = rr.table(data, [pick, text])
    assert t._column("pick").tolist() == [0.5, 2**53 + 3] * 40
    assert t.text.tolist() == ["0.5", str(2**53 + 3)] * 40


def test_a_slice_of_text_does_not_need_the_slow_path():
    def part(o):
        return o.s[1:3] + o.s[:1] + o.s[::-1]

    t = rr.table({"s": ["abcd", "xyz"] * 40}, [part])
    assert t.part.tolist() == ["bcadcba", "yzxzyx"] * 40
    assert "part: fast" in str(t.speed())


def test_append_to_an_empty_table_takes_the_types_of_the_new_rows():
    def status(o):
        return "on" if o.active is True else f"off ({o.qty})"

    empty = [rr.table({"qty": [], "active": []}, [status])]
    with contextlib.suppress(ImportError):
        import pandas as pd
        empty.append(rr.table(pd.DataFrame(columns=["qty", "active"]), [status]))
        whole = rr.table(pd.DataFrame({"x": pd.Series([], dtype="float64")}))
        whole.append({"x": 5})
        assert whole.x.dtype == float
    for t in empty:
        t.append([{"qty": 5, "active": True}, {"qty": 6, "active": False}])
        assert t.status.tolist() == ["on", "off (6)"] and t.check()
        assert t._inputs["qty"].kind == "i" and t._inputs["active"].kind == "b"


def test_a_new_type_reaches_rows_that_the_edit_did_not():
    def rate(c):
        return 0.5 if c.years > 5 else 0

    def label(o):
        return f"{o.customer.rate if o.customer else '-'}%"

    def longer(o):
        return o.label + "!"

    for n in (1, 40):
        orders = rr.table({"cid": [1, 2] * n}, [label, longer], name="orders")
        people = rr.table({"id": [1, 2, 3], "years": [1, 1, 1]}, [rate], name="people")
        orders.link("customer", people, on="cid", key="id")
        assert orders.longer.tolist() == ["0%!", "0%!"] * n
        people.set(2, "years", 9)  # person 3 has no orders
        assert orders.longer.tolist() == ["0.0%!", "0.0%!"] * n and orders.check()
        people.set(2, "years", 1)
        assert orders.longer.tolist() == ["0%!", "0%!"] * n and orders.check()


def test_an_edit_may_turn_a_dependency_around():
    def a(o):
        return o.b if o.mode == 1 else o.x

    def b(o):
        return o.a if o.mode == 2 else o.x

    for n in (1, 30):
        t = rr.table({"mode": [1, 0, 0, 0] * n, "x": [5, 6, 7, 8] * n}, [a, b])
        assert t.a.tolist() == t.b.tolist() == [5, 6, 7, 8] * n
        t.set(range(0, 4 * n, 4), "mode", 2)
        assert t.a.tolist() == t.b.tolist() == [5, 6, 7, 8] * n
    t.set(1, "mode", 1)
    with pytest.raises(rr.CycleError):
        t.a


def test_two_to_the_power_53():
    def f(o):
        v = o.a if o.whole else o.b
        return v + 1 - o.a

    def plus(o):
        return (o.a if o.whole else o.b) + 1

    t = rr.table({"whole": [True, False] * 30, "a": [2**53, 0] * 30, "b": [0.5] * 60}, [f, plus])
    assert t.f[0] == 1 and t._column("plus").item(0) == 2**53 + 1 and t.check()
    t = rr.table({"x": [0.5, 1.5]})
    t.set(0, "x", 2**53 + 1)
    assert t._inputs["x"].item(0) == 2**53 + 1


def test_endless_recursion_fails_only_its_own_rows():
    def level(e):
        return 0 if e.boss is None else 1 + level(e.boss)

    for n in (1, 30):
        t = rr.table({"id": range(4 * n), "boss_id": [None, 0, 3, 2] + [0] * (4 * n - 4)}, [level],
                     name="staff")
        t.link("boss", t, on="boss_id", key="id")
        assert sorted(t.errors("level")) == [2, 3]
        assert isinstance(t.errors("level")[2], RecursionError)
        assert t._column("level").tolist() == [0, 1, None, None] + [1] * (4 * n - 4)
        assert t.check()
        t.set(3, "boss_id", 1)
        assert t.level.tolist()[:4] == [0, 1, 3, 2]


def test_no_negative_zero_next_to_text():
    def pay(o):
        return "n/a" if o.k == 0 else o.v * -1

    def shown(o):
        return str(o.pay)

    for n in (1, 40):
        t = rr.table({"k": [0, 1] * n, "v": [0.0, 0.0] * n}, [pay, shown])
        assert t.shown.tolist() == ["n/a", "0.0"] * n and t.check()


def test_find_with_several_values_looks_at_each_row_once():
    n = 30_000
    t = rr.table({"shop": [1] * n, "id": list(range(n))})
    done = threading.Event()
    job = threading.Thread(target=lambda: (t.find(shop=1, id=n - 1), done.set()), daemon=True)
    job.start()
    assert done.wait(20)  # it took minutes when every pair of rows was compared


def test_why_prepares_each_rule_once(monkeypatch):
    def pay(o):
        return o.x * 2

    def total(c):
        return sum(o.pay for o in c.orders)

    orders = rr.table({"x": [1] * 300, "who": [1] * 300}, [pay])
    people = rr.table({"id": [1]}, [total])
    orders.link("person", people, on="who", key="id", back="orders")
    prepared = []
    real = _explain._watched
    monkeypatch.setattr(_explain, "_watched", lambda *a: prepared.append(1) or real(*a))
    why = people.why(0, "total")
    assert len(why.reads) == 300 and why.reads[299].steps == ["return o.x * 2"]
    assert len(prepared) == 2


NOT_A_NUMBER = float("nan")


def test_nan_in_the_middle_of_a_rule():
    def is_nan(o):
        x = NOT_A_NUMBER if o.x > 1 else 1.0
        return x == x

    def stored(o):
        return NOT_A_NUMBER if o.x > 1 else 1.0

    def after(o):
        return o.stored is None

    t = rr.table({"x": [1, 2] * 40}, [is_nan, stored, after])
    assert t.is_nan.tolist() == [True, False] * 40
    assert t.after.tolist() == [False, True] * 40 and t.check()


def test_true_and_seven_after_the_last_seven_is_gone():
    def yes(o):
        return 7 if o.x > 5 else True

    def no(o):
        return 7 if o.x > 5 else False

    def shown(o):
        return f"{o.yes} {o.no}"

    for n in (3, 90):
        t = rr.table({"x": [9] + [1] * (n - 1)}, [yes, no, shown])
        assert t.shown.tolist() == ["7 7"] + ["1 0"] * (n - 1)
        t.set(0, "x", 1)
        assert t.shown.tolist() == ["True False"] * n and t.yes.dtype == bool and t.check()


def test_a_replaced_rule_gets_warnings_of_its_own():
    def rule(o):
        return o.totl if o.x > 100 else 0

    def other(o):
        return o.xx if o.x > 100 else 1

    t = rr.table({"x": [1]}, [rule])
    with pytest.warns(UserWarning, match="has no field 'totl'"):
        t.rule
    with pytest.warns(UserWarning, match="Did you mean 'x'"):
        assert t.fork(rule=other)["rule"][0] == 1
