"""Rows taken out, and columns and rules added after the table was made."""

import copy
import datetime as dt

import numpy as np
import pytest

import rowrule as rr

SIZES = [4, 400]  # up to 50 rows, rules are called directly; above that, the column engine runs


def net(o):
    return round(o.total * 0.9, 2) if o.total > 20 else o.total


def spent(c):
    return sum(o.net for o in c.orders)


def years(o):
    return None if o.customer is None else o.customer.years


def numbers(n):
    return {"total": [float(i % 7 * 10) for i in range(n)], "customer_id": [i % 3 for i in range(n)]}


def shop(n):
    orders = rr.table(numbers(n), [net, years], name="orders")
    customers = rr.table({"id": [0, 1, 2], "years": [5, 6, 7]}, [spent], name="customers")
    orders.link("customer", customers, on="customer_id", key="id", back="orders")
    return orders, customers


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("which", [
    lambda n: 1, lambda n: -1, lambda n: [0, 3], lambda n: slice(0, None, 2),
    lambda n: np.arange(n) % 3 == 1, lambda n: slice(None), lambda n: [n - 1, 0]])
def test_remove_equals_a_table_without_those_rows(n, which):
    orders, customers = shop(n)
    orders["years"], customers["spent"]  # calculated before, so they have to be renewed
    rows = which(n)
    left = np.delete(np.arange(n), rows)
    orders.remove(rows)
    data = {k: [v[i] for i in left] for k, v in numbers(n).items()}
    assert len(orders) == len(left)
    assert orders["total"].tolist() == data["total"]
    wanted = [round(t * 0.9, 2) if t > 20 else t for t in data["total"]]
    assert orders["net"].tolist() == wanted
    assert customers["spent"].tolist() == [
        sum(w for w, c in zip(wanted, data["customer_id"]) if c == who) for who in range(3)]
    assert orders.check() and customers.check()


@pytest.mark.parametrize("n", SIZES)
def test_a_link_to_a_removed_row_gives_none(n):
    orders, customers = shop(n)
    assert orders["years"][1] == 6
    customers.remove(customers.find(id=1))
    assert orders.to_pandas()["years"].isna().tolist() == [i % 3 == 1 for i in range(n)]
    assert orders["years"][2] == 7  # the row of customer 2 has moved up


def test_remove_nothing_and_wrong_rows():
    orders, _ = shop(4)
    orders.remove([])
    orders.remove(orders["total"] > 1e9)
    assert len(orders) == 4
    with pytest.raises(IndexError, match="row 4 is outside"):
        orders.remove(4)
    with pytest.raises(ValueError, match="listed twice"):
        orders.remove([1, 1])
    with pytest.raises(TypeError, match="positions"):
        orders.remove("total")
    with pytest.raises(IndexError, match="mask"):
        orders.remove([True, False])
    assert len(orders) == 4


def test_removing_the_only_text_leaves_a_column_of_numbers():
    def double(o):
        return o.x * 2

    t = rr.table({"x": [1, "n/a", 3]}, [double])
    t.remove(1)
    assert t["x"].dtype == np.int64
    assert t["double"].tolist() == [2, 6]


def test_an_emptied_table_can_be_filled_again():
    def shown(o):
        return f"{o.x}"

    known = rr.table({"x": [1, 2]}, [shown])
    known.remove(slice(None))
    assert len(known) == 0 and known["shown"].tolist() == []
    known.append({"x": 7})
    assert known["shown"].tolist() == ["7"]

    unknown = rr.table({"x": [None], "y": ["a"]}, [shown])  # only missing values: no type yet
    unknown.remove(0)
    unknown.append({"x": -3, "y": "b"})
    assert unknown["shown"].tolist() == ["-3"]  # not -3.0


@pytest.mark.parametrize("n", SIZES)
def test_a_fork_and_its_original_are_reshaped_apart(n):
    orders, customers = shop(n)
    before = orders["net"].tolist(), customers["spent"].tolist()
    trial = orders.fork()
    trial.remove(slice(0, 2))
    trial.add(double, extra=1)
    assert len(trial) == n - 2 and len(orders) == n
    assert (orders["net"].tolist(), customers["spent"].tolist()) == before
    assert "double" not in orders and "extra" not in orders
    assert trial.tables["customers"]["spent"].sum() == trial["net"].sum()
    assert copy.copy(orders)["net"].tolist() == before[0]


def double(o):
    return o.net * 2


@pytest.mark.parametrize("n", SIZES)
def test_add_rules_and_columns(n):
    def taxed(o):
        return round(o.net * o.rate, 2)

    def marked(o):
        return o["unit price"] + o.region

    orders, customers = shop(n)
    orders.add(double)
    orders.add(taxed, rate=0.18)
    orders.add({"unit price": ["p"] * n}, region=np.array(["N", "S"] * (n // 2)))
    orders.add([marked])
    assert orders.fields == ["total", "customer_id", "rate", "unit price", "region",
                             "net", "years", "double", "taxed", "marked"]
    assert orders["double"].tolist() == [v * 2 for v in orders["net"].tolist()]
    assert orders["taxed"].tolist() == [round(v * 0.18, 2) for v in orders["net"].tolist()]
    assert orders["marked"].tolist() == ["pN", "pS"] * (n // 2)

    def tax_paid(c):  # a rule on the other side can use what was added
        return sum(o.taxed for o in c.orders)

    customers.add(tax_paid)
    assert customers["tax_paid"].tolist() == [
        sum(orders["taxed"].tolist()[who::3]) for who in range(3)]
    orders.set(0, "rate", 0.5)
    assert orders["taxed"][0] == round(orders["net"][0] * 0.5, 2)
    assert orders.check() and customers.check()
    assert "double = " in str(orders.why(3, "double"))


@pytest.mark.parametrize("n", SIZES)
def test_adding_a_rule_again_replaces_it_everywhere(n):
    orders, customers = shop(n)
    customers["spent"], orders["years"]

    def net(o):
        return 1

    orders.add(net)
    assert orders["net"].tolist() == [1] * n
    assert customers["spent"].sum() == n
    assert orders.fields == ["total", "customer_id", "net", "years"]


@pytest.mark.parametrize("n", SIZES)
def test_a_rule_that_looked_for_the_name_before_it_was_there(n):
    def label(o):
        return getattr(o, "region", "unknown")

    def broken(o):
        return o.region + "!"

    t = rr.table({"x": list(range(n))}, [label, broken])
    assert set(t["label"].tolist()) == {"unknown"}
    assert len(t.errors("broken")) == n
    t.add(region="N")
    assert set(t["label"].tolist()) == {"N"}
    assert set(t["broken"].tolist()) == {"N!"}

    def zone(o):
        return getattr(o, "late", 0)

    t.add(zone)
    assert set(t["zone"].tolist()) == {0}

    def late(o):
        return 5

    t.add(late)
    assert set(t["zone"].tolist()) == {5}


def test_add_refuses_and_changes_nothing():
    orders, customers = shop(4)

    def total(o):
        return 1

    def customer(o):
        return 1

    def fresh(o):
        return 1

    def silent(o):
        o.total

    fields = orders.fields
    for call, kind, text in [
        (lambda: orders.add(total=5), ValueError, "already has a column 'total'. To change it"),
        (lambda: orders.add(net=5), ValueError, "named 'net': a rule"),
        (lambda: orders.add(total), ValueError, "named 'total': a column"),
        (lambda: orders.add(customer), ValueError, "named 'customer': a link"),
        (lambda: orders.add(customer=1), ValueError, "named 'customer': a link"),
        (lambda: customers.add(orders=1), ValueError, "named 'orders': a link"),
        (lambda: orders.add(fresh, fresh=1), ValueError, "both a column and a rule"),
        (lambda: orders.add(fresh, fresh), ValueError, "two rules are named 'fresh'"),
        (lambda: orders.add({"a": 1}, a=2), ValueError, "two columns are named 'a'"),
        (lambda: orders.add(fresh, a=1, b=[1, 2]), ValueError, "'b': 2 values for 4 rows"),
        (lambda: orders.add(silent, a=1), TypeError, "never returns a value"),
        (lambda: orders.add("total"), TypeError, "add() takes rules"),
        (lambda: orders.add([1, 2]), TypeError, "not int. For a column, give its name"),
        (lambda: orders.add(np.arange(4)), TypeError, "not ndarray. For a column"),
        (lambda: orders.add({2024: 1}), TypeError, "must be text, not 2024"),
        (lambda: orders.add(__class__=1), ValueError, "Python uses names like"),
    ]:
        with pytest.raises(kind) as caught:
            call()
        assert text in str(caught.value)
        assert orders.fields == fields
        assert customers.fields == ["id", "years", "spent"]
    assert orders.check()


def test_messages_say_how_to_add_and_remove():
    orders, _ = shop(4)
    for call, text in [
        (lambda: orders.set(0, "totl", 1), "Did you mean 'total'? To add a new column, use "
                                           "table.add(totl=...)"),
        (lambda: orders.set(0, "unit price", 1), "table.add({'unit price': ...})"),
        (lambda: setattr(orders, "region", 1), "table.add(region=...)"),
        (lambda: orders.append({"region": 1}), "table.add(region=...)"),
        (lambda: orders.fork(tax=double), "copy.add(function)"),
        (lambda: orders.drop, "table.remove(rows)"),
        (lambda: orders.assign, "table.add(name=values)"),
    ]:
        with pytest.raises(rr.UnknownField) as caught:
            call()
        assert text in str(caught.value)


def test_pandas_labels_and_dtypes_survive():
    pd = pytest.importorskip("pandas")
    when = pd.Series(pd.date_range("2026-01-30", periods=4, tz="Asia/Kolkata"))
    frame = pd.DataFrame({"n": np.array([1, 2, 3, 4], np.uint8), "when": when,
                          "kind": pd.Categorical(["a", "b", "a", None]),
                          "maybe": pd.array([1, None, 3, None], dtype="Int64")})
    frame.index = ["w", "x", "y", "z"]

    def month(o):
        return o.when.month

    t = rr.table(frame, [month])
    t.remove(t.position("x"))
    out = t.to_pandas()
    pd.testing.assert_frame_equal(out[list(frame)], frame.drop("x"))
    assert out["month"].tolist() == [1, 2, 2]
    t.set(0, "n", 7)  # also when the column is edited afterwards
    assert t.to_pandas()["n"].dtype == np.uint8 and t["n"].tolist() == [7, 3, 4]
    t.set(0, "n", 1)
    t.remove(t.position(["w", "y"]))  # only missing values are left in two columns
    pd.testing.assert_frame_equal(t.to_pandas()[list(frame)], frame.loc[["z"]])
    t.append({"n": 9, "when": dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc), "maybe": 5},
             index="q")
    assert t.to_pandas().index.tolist() == ["z", "q"] and t["month"].tolist() == [2, 5]

    plain = rr.table(pd.DataFrame({"x": [1, 2, 3]}))
    plain.remove(0)
    plain.append({"x": 4})
    assert plain.to_pandas().index.tolist() == [1, 2, 3]  # labels never change or repeat


def test_add_takes_a_frame_or_series_in_the_same_order_only():
    pd = pytest.importorskip("pandas")
    t = rr.table(pd.DataFrame({"x": [1, 2, 3]}, index=list("abc")))
    more = pd.DataFrame({"y": [4, 5, 6], "unit price": [7, 8, 9]}, index=list("abc"))
    t.add(more)
    t.add(z=more["y"])
    assert t.to_pandas()["unit price"].tolist() == [7, 8, 9] and t["z"].tolist() == [4, 5, 6]
    for wrong in (lambda: t.add(w=more["y"][::-1]),
                  lambda: t.add(more[::-1].rename(columns=str.upper))):
        with pytest.raises(ValueError, match="different index"):
            wrong()
    assert t.fields == ["x", "y", "unit price", "z"]


def test_removing_an_ambiguous_row_makes_its_error_go_away():
    def share(o):
        return 100 / o.part

    t = rr.table({"part": [4, 0, 5]}, [share])
    assert list(t.errors("share")) == [1]
    t.remove(list(t.errors("share")))
    assert t["share"].tolist() == [25.0, 20.0]
