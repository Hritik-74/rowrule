"""Tables: building, missing values, links, edits, forks and error messages."""

import copy
import gc
import pickle
import random
import threading

import numpy as np
import pytest

import rowrule as rr


def discount(o):
    if o.total > 5000 and o.customer is not None and o.customer.years > 2:
        return 0.15
    if o.total > 2000:
        return 0.05
    return 0


def payable(o):
    return round(o.total * (1 - o.discount), 2)


def spent(c):
    return sum(x.payable for x in c.orders)


def biggest(c):
    return max((x.total for x in c.orders if x.total < c.cap), default=0)


def tier(c):
    if len(c.orders) == 0:
        return "new"
    return "gold" if c.spent > 20000 else "normal"


def perk(o):
    return "gift" if o.customer is not None and o.customer.tier == "gold" else ""


def shop(n=300, people=40, seed=0, engine="auto"):
    r = random.Random(seed)
    who = [None, *range(people + 2)]
    orders = rr.table({
        "order_id": [1000 + i for i in range(n)],
        "total": [round(r.uniform(10, 9000), 2) for _ in range(n)],
        "customer_id": [r.choice(who) for _ in range(n)],
    }, [discount, payable, perk], name="orders", engine=engine)
    customers = rr.table({
        "id": list(range(people)), "years": [r.randrange(8) for _ in range(people)],
        "cap": [r.choice([500, 5000, 10**6]) for _ in range(people)],
    }, [spent, biggest, tier], name="customers", engine=engine)
    orders.link("customer", customers, on="customer_id", key="id", back="orders")
    return orders, customers


def everything(t):
    return {(name, f): x._column(f).tolist() for name, x in t.tables.items() for f in x.fields}


def test_links_both_ways():
    orders, customers = shop()
    assert everything(orders) == everything(shop(engine="python")[0])
    assert orders.check() and customers.check()
    assert "row by row" not in orders.speed() + customers.speed()
    ids, totals = orders._column("customer_id").tolist(), orders.payable
    assert customers.spent[3] == sum(p for p, c in zip(totals.tolist(), ids) if c == 3)


def test_random_edits_equal_a_fresh_calculation():
    """After any sequence of edits, partial recalculation must equal starting over."""
    for seed in range(12):
        r = random.Random(seed)
        orders, customers = shop(n=200, people=70, seed=seed)
        everything(orders)
        for _ in range(25):
            t, field, value = r.choice([
                (orders, "total", lambda: r.choice([round(r.uniform(0, 9000), 2), 6000, 0])),
                (orders, "total", lambda: round(r.uniform(0, 9000), 2)),
                (customers, "years", lambda: r.randrange(8)),
                (customers, "cap", lambda: r.choice([1, 5000])),
                (orders, "customer_id", lambda: r.choice([None, r.randrange(70)])),
            ])
            rows = r.sample(range(len(t)), r.choice([1, 1, 2, 30]))
            t.set(rows if len(rows) > 1 else rows[0], field,
                  [value() for _ in rows] if len(rows) > 1 else value())
            if r.random() < 0.6:
                r.choice([lambda: orders.perk, lambda: customers.spent, lambda: None])()
        now = everything(orders)
        orders.recalculate()
        assert now == everything(orders), seed
        assert orders.check() and customers.check()


def test_fork_is_isolated_both_ways():
    orders, customers = shop()
    before = everything(orders)
    trial = orders.fork()
    trial["total"] = trial["total"] * 2
    trial.tables["customers"].set(0, "years", 7)
    after = everything(trial)
    assert after != before and everything(orders) == before
    orders.set(0, "total", 1)
    assert everything(trial) == after
    assert trial.check() and orders.check()


def test_fork_with_another_rule():
    orders, _ = shop()

    def flat(o):
        return 0.5

    trial = orders.fork(discount=flat)
    assert set(trial.discount) == {0.5}
    assert trial.payable[0] == round(orders.total[0] * 0.5, 2)
    assert trial.tables["customers"].spent.sum() < orders.tables["customers"].spent.sum()
    assert trial.check() and "discount" in trial.speed()
    with pytest.raises(rr.UnknownField, match="no rule 'discont'"):
        orders.fork(discont=flat)


def test_self_link():
    def boss_pay(e):
        return e.boss.pay if e.boss is not None else None

    def team_cost(e):
        return sum(m.pay for m in e.team)

    t = rr.table({"id": [1, 2, 3], "boss_id": [None, 1, 1], "pay": [90, 50, 40]},
                 [boss_pay, team_cost], name="staff")
    t.link("boss", t, on="boss_id", key="id", back="team")
    assert t._column("boss_pay").tolist() == [None, 90, 90]
    assert t.team_cost.tolist() == [90, 0, 0]


def test_missing_values_are_none_and_never_compare():
    def risky(o):
        return "low" if o.income > 100 else "high"

    def safe(o):
        return "ask" if o.income is None else risky(o)

    t = rr.table({"income": [500.0, float("nan"), 50.0] * 40}, [risky, safe], name="loans")
    assert t.safe.tolist() == ["low", "ask", "high"] * 40
    with pytest.raises(rr.RuleError) as err:
        t.risky
    text = str(err.value)
    assert "40 of 120 rows of 'loans', first on row 1" in text
    assert "NoneType" in text and "income=None" in text and "return \"low\"" in text
    assert err.value.rows[:2] == [1, 4] and isinstance(err.value.cause, TypeError)


def test_a_failing_row_does_not_poison_rows_that_never_read_it():
    def ratio(o):
        return 1 / o.x

    def used(o):
        return 0 if o.x == 0 else o.ratio

    def always(o):
        return o.ratio + 1

    t = rr.table({"x": [0, 1, 2] * 40}, [ratio, used, always], name="t")
    assert t.used.tolist() == [0, 1, 0.5] * 40
    with pytest.raises(rr.RuleError, match="'always' failed.*because rule 'ratio' failed"):
        t.always
    t.set([i for i in range(120) if i % 3 == 0], "x", 4)
    assert t.always.tolist() == [1.25, 2, 1.5] * 40
    assert t.check()


def test_errors_are_useful():
    def typo(o):
        return o.totl

    t = rr.table({"total": [1], "x": [2]}, [typo], name="orders")
    with pytest.raises(rr.RuleError, match="no field 'totl'. Did you mean 'total'"):
        t.typo
    with pytest.raises(rr.UnknownField, match="Did you mean 'total'"):
        t["totals"]
    with pytest.raises(AttributeError, match="Did you mean 'total'"):
        t.totals
    with pytest.raises(AttributeError, match=r"use table\['total'\]"):
        t.total = 5
    with pytest.raises(TypeError, match="calculated by a rule"):
        t["typo"] = 5
    with pytest.raises(rr.UnknownField):
        t["new"] = 5
    with pytest.raises(ValueError, match="read-only"):
        t["total"][0] = 5
    with pytest.raises(TypeError):
        iter(t)
    error = pytest.raises(rr.RuleError, lambda: t.typo).value
    assert pickle.loads(pickle.dumps(error)).rows == [0]


def test_a_rule_cannot_change_or_return_a_record():
    def changes(o):
        o.x = 5
        return 1

    def returns(o):
        return o

    t = rr.table({"x": [1] * 60}, [changes, returns])
    with pytest.raises(rr.RuleError, match="cannot change a record"):
        t.changes
    with pytest.raises(rr.RuleError, match="must return a value"):
        t.returns


def test_circles_are_reported():
    def a(o):
        return o.b

    def b(o):
        return o.a

    for n in (1, 100):
        t = rr.table({"x": [1] * n}, [a, b], name="t")
        with pytest.raises(rr.CycleError, match="t.a -> t.b -> t.a"):
            t.a


def test_bad_input():
    with pytest.raises(ValueError, match="different lengths"):
        rr.table({"a": [1], "b": [1, 2]})
    with pytest.raises(TypeError, match="must be a pandas DataFrame"):
        rr.table(5)
    with pytest.raises(TypeError, match="must be a list"):
        rr.table({"a": "text"})
    with pytest.raises(ValueError, match="at least one column"):
        rr.table({})

    def a(o):
        return 1

    with pytest.raises(ValueError, match="both a column and a rule"):
        rr.table({"a": [1]}, [a])
    with pytest.raises(ValueError, match="two rules"):
        rr.table({"b": [1]}, [a, a])


def test_bad_links():
    left = rr.table({"k": [1, 2]}, name="left")
    twice = rr.table({"id": [1, 1]}, name="twice")
    with pytest.raises(ValueError, match="key must be unique"):
        left.link("other", twice, on="k", key="id")
    assert list(left.tables) == ["left"]
    words = rr.table({"id": ["1", "2"]}, name="words")
    with pytest.warns(UserWarning, match="same type") as caught:
        left.link("other", words, on="k", key="id")
    assert caught[0].filename == __file__
    with pytest.raises(ValueError, match="already has a field"):
        left.link("k", words, on="k", key="id")


def test_list_of_dicts_and_empty_tables():
    def double(o):
        return o.a * 2 if o.a is not None else None

    t = rr.table([{"a": 1}, {"b": 2}], [double])
    assert t._column("double").tolist() == [2, None]
    empty = rr.table({"a": []}, [double])
    assert len(empty) == 0 and len(empty.double) == 0 and empty.check()


def test_input_is_copied():
    values = np.arange(3.0)
    t = rr.table({"a": values})
    values[0] = 99
    assert t.a.tolist() == [0, 1, 2]


def test_set_forms():
    def twice(o):
        return o.a * 2

    t = rr.table({"a": [1, 2, 3, 4], "w": ["p", "q", "r", "s"]}, [twice])
    t.twice
    t.set(-1, "a", 10)
    t.set([0, 1], "a", [5, 6])
    t.set(np.array([False, False, True, False]), "a", 7)
    assert t.twice.tolist() == [10, 12, 14, 20]
    t.set(slice(0, 2), "a", 0.5)
    assert t.twice.tolist() == [1.0, 1.0, 14.0, 20.0]
    t.set(0, "a", None)
    assert np.isnan(t.a[0])
    t.set(1, "w", "changed")
    assert t.w.tolist() == ["p", "changed", "r", "s"]
    for rows, error in [(9, IndexError), ("x", TypeError), ([0, 0], ValueError),
                        ([True], IndexError), (1.5, TypeError)]:
        with pytest.raises(error):
            t.set(rows, "a", 1)
    with pytest.raises(ValueError, match="values for"):
        t.set([0, 1], "a", [1, 2, 3])


def test_find():
    orders, _ = shop()
    assert orders.find(order_id=1042) == 42
    with pytest.raises(LookupError, match="0 rows"):
        orders.find(order_id=5)
    with pytest.raises(LookupError, match="expected exactly 1"):
        orders.find(customer_id=3)


def test_one_edit_recalculates_only_what_depends_on_it():
    calls = []

    def with_fee(o):
        calls.append(("with_fee", o.id))
        return o.total + 1

    def spent(c):
        calls.append(("spent", c.id))
        return sum(o.with_fee for o in c.orders)

    def level(o):
        calls.append(("level", o.id))
        return o.customer.spent > 100

    orders = rr.table({"id": range(300), "total": [1.0] * 300,
                       "who": [i % 30 for i in range(300)]}, [with_fee, level], engine="python")
    people = rr.table({"id": range(30), "unused": [0] * 30}, [spent], engine="python")
    orders.link("customer", people, on="who", key="id", back="orders")
    assert len(orders.level) == 300 and len(calls) == 630
    calls.clear()
    orders.set(5, "total", 500.0)
    assert orders.level[35] and not orders.level[6]
    assert sorted(calls) == sorted([("with_fee", 5), ("spent", 5),
                                    *(("level", i) for i in range(5, 300, 30))])
    calls.clear()
    people.set(3, "unused", 1)
    assert orders.level[35] and not calls


def test_threads_see_consistent_results():
    orders, customers = shop(n=3000)
    want = everything(shop(n=3000)[0])
    got = []
    threads = [threading.Thread(target=lambda: got.append(everything(orders))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(g == want for g in got) and len(got) == 6


def test_numpy_warnings_in_a_helper_are_left_alone():
    """The engine's strict arithmetic must not leak into user code."""
    def careful(o):
        with np.errstate(all="ignore"):
            return float(np.float64(o.x) / np.float64(0)) > 5

    assert rr.table({"x": [1.0] * 60}, [careful]).careful.all()


def test_forks_do_not_pile_up_memory():
    orders, _ = shop(n=100)
    gc.collect()
    before = len(gc.get_objects())
    for _ in range(50):
        orders.fork().set(0, "total", 1)
    gc.collect()
    assert len(gc.get_objects()) - before < 500


RATE = 0.1
TABLE = {"a": 1}
CALLS = []


def with_rate(value):
    return value * RATE


def test_changed_globals_are_noticed():
    global RATE

    def fee(o):
        return with_rate(o.x) + TABLE["a"]

    def after(o):
        return o.fee + 1

    t = rr.table({"x": [10.0] * 60}, [fee, after])
    try:
        assert t.after[0] == 3
        RATE = 0.2
        assert t.fork().after[0] == 4 and t.after[0] == 4
        TABLE["a"] = 2
        t.set(0, "x", 0)
        assert t.after.tolist()[:2] == [3, 5] and t.why(1, "after").value == 5
    finally:
        RATE, TABLE["a"] = 0.1, 1


def test_a_helper_with_its_own_counter_does_not_recalculate_forever():
    def counted(o):
        CALLS.append(o.x)
        return len(CALLS) * 0

    t = rr.table({"x": [1] * 20}, [counted])
    t.counted, t.counted
    assert len(CALLS) == 20
    t.set(3, "x", 2)
    t.counted, t.counted
    assert len(CALLS) == 21


def test_append():
    orders, customers = shop(n=100, people=10)
    everything(orders)
    orders.append({"order_id": 5000, "total": 9999.0, "customer_id": 3})
    orders.append([{"order_id": 5001}, {"order_id": 5002, "total": 1, "customer_id": 99}])
    assert len(orders) == 103 and orders.total[100] == 9999 and orders.total[102] == 1
    assert list(orders.errors("payable")) == [101]
    orders.set(101, "total", 0)
    assert customers.check() and orders.check()
    customers.append({"id": 99, "years": 9, "cap": 5})
    assert orders.why(102, "discount").value == 0
    assert customers.spent[10] == 1.0
    with pytest.raises(ValueError, match="key must be unique"):
        customers.append({"id": 3})
    with pytest.raises(rr.UnknownField, match="Did you mean 'years'"):
        customers.append({"yeers": 3})
    with pytest.raises(TypeError, match="holds number values"):
        customers.append({"years": "3"})
    assert len(customers) == 11 and customers.check()


def test_failed_changes_leave_the_table_as_it_was():
    orders, customers = shop(n=100, people=10)
    before = everything(orders)
    for bad in [lambda: customers.set(0, "id", 3), lambda: orders.set(0, "total", "7"),
                lambda: orders.set([0, 1], "total", [1]), lambda: orders.set(0, "totl", 1),
                lambda: orders.set("total", 0, 5), lambda: orders.set(0, 0, 5),
                lambda: customers.set(0, "years", [1, 2])]:
        with pytest.raises((ValueError, TypeError, rr.UnknownField)):
            bad()
    assert everything(orders) == before


def test_errors_and_partial_export():
    def twice(o):
        return o.x * 2

    t = rr.table({"x": [1, None, 3]}, [twice])
    assert list(t.errors("twice")) == [1] and t.errors("x") == {}
    assert "2 values identical" in str(t.check()) and "1 more raise" in str(t.check())
    pytest.importorskip("pandas")
    with pytest.raises(rr.RuleError):
        t.to_pandas()
    assert t.to_pandas(errors="missing")["twice"].isna().tolist() == [False, True, False]


def test_errors_in_linked_rows_name_the_row():
    orders = rr.table({"v": [1, None], "who": [1, 1]}, name="orders")

    def total(c):
        return sum(o.v for o in c.sales)

    people = rr.table({"id": [1]}, [total], name="people")
    orders.link("customer", people, on="who", key="id", back="sales")
    with pytest.raises(rr.RuleError, match=r"sales\[1\]\.v=None"):
        people.total


def test_links_with_two_columns_relink_and_unlink():
    def stock(o):
        return o.place.left if o.place is not None else -1

    moves = rr.table({"sku": ["a", "a", "b", None], "wh": [1, 2, 1, 1]}, [stock], name="moves")
    places = rr.table({"s": ["a", "a", "b"], "w": [1, 2, 2], "left": [5, 6, 7]}, name="places")
    for _ in range(2):  # running a notebook cell again is fine
        moves.link("place", places, on=["sku", "wh"], key=["s", "w"], back="moves")
    assert moves.stock.tolist() == [5, 6, -1, -1]
    moves.set(2, "wh", 2)
    assert moves.stock.tolist() == [5, 6, 7, -1]
    with pytest.raises(ValueError, match="key must be unique"):
        places.set(0, "w", 2)
    assert moves.stock.tolist() == [5, 6, 7, -1]
    with pytest.raises(ValueError, match=r"unlink\('moves'\)"):
        rr.table({"sku": ["a"], "wh": [1]}, name="new").link(
            "place", places, on=["sku", "wh"], key=["s", "w"], back="moves")
    places.unlink("moves")
    assert list(moves.tables) == ["moves"] and list(places.tables) == ["places"]
    with pytest.raises(rr.UnknownField):
        moves.unlink("place")
    with pytest.raises(ValueError, match="same number"):
        moves.link("place", places, on=["sku", "wh"], key="s")


def test_a_misspelled_field_in_a_branch_not_taken():
    def fee(o):
        return o.totl if o.x > 5 else 0

    t = rr.table({"x": [1, 2], "total": [1, 2]}, [fee], name="t")
    with pytest.warns(UserWarning, match="reads o.totl in a branch.*Did you mean 'total'"):
        assert t.fee.tolist() == [0, 0]


def test_helpful_refusals():
    def fee(o):
        return o.x

    def raised(o):
        return o.fee * 2

    a = rr.table({"x": [1], "k": [1]}, [fee], name="a")
    b = rr.table({"k": [1]}, name="b")
    a.link("b", b, on="k")
    with pytest.raises(rr.UnknownField, match="Table 'a' has it"):
        b.fork(fee=raised)
    with pytest.raises(rr.CycleError, match="Call it as a function"):
        a.fork(fee=raised).fee
    with pytest.raises(rr.UnknownField, match="only be given to rr.table"):
        a["new"] = 1
    with pytest.raises(rr.UnknownField, match="only be given to rr.table"):
        a.new = 1
    with pytest.raises(TypeError, match="order is set"):
        a.set("x", 0, 5)
    with pytest.raises(TypeError, match="to_pandas"):
        list(a)
    with pytest.raises(TypeError, match="pickled"):
        pickle.dumps(a)
    assert copy.deepcopy(a).fee[0] == 1


def test_a_global_given_to_fork_is_explained():
    def pay(o):
        return min(o.x, LIMIT)

    with pytest.raises(rr.UnknownField, match="make the rule with a function: def make.LIMIT."):
        rr.table({"x": [1]}, [pay]).fork(LIMIT=5)


LIMIT = 10


def test_speed_does_not_depend_on_the_number_of_rows():
    def words(o):
        return o.s.upper()

    def loop(o):
        last = 0
        for i in range(3):
            last = i
        return last

    def number(o):
        return o.x + 1

    texts = []
    for n in (2, 200):
        t = rr.table({"s": ["a"] * n, "x": [1] * n}, [words, loop, number])
        t.to_pandas()
        texts.append(str(t.speed()))
    assert texts[0] == texts[1]
    assert "words: fast, except its text" in texts[0] and "number: fast (whole columns)" in texts[0]
