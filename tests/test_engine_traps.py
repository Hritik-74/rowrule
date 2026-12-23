"""Rules that once gave a wrong answer without any error. Every one must match plain Python
on whole columns, row by row, and after an edit."""

import functools
import itertools
import math

import numpy as np
import pytest

import rowrule as rr


class Plain:
    """An ordinary object with no rowrule code in it."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def outcome(fn, record):
    try:
        return repr(fn(record))
    except Exception as err:
        return type(err).__name__


def outcomes(t, name):
    column = t._column(name)
    failed = column.errors or {}
    return [type(failed[i].error).__name__ if i in failed else repr(v)
            for i, v in enumerate(column.tolist())]


def push(box, value):
    box.append(value)
    return sum(box)


def first_tag(o):
    return next(iter(o.tags))


def alias(o):
    base = ["x"]
    out = base
    out += [o.i]
    return len(base)


def alias_of_a_set(o):
    base = {0}
    out = base
    out |= {o.i + 1}
    return len(base)


def fresh_dict(o):
    d = dict()
    return d.setdefault("k", o.i)


def fresh_list(o):
    s = list((1, 2, 3) * 40)
    s.pop()
    return len(s)


def literal_with_a_list(o):
    return push({"a": [1]}.get(o.k, []), o.i)


BASE, EXTRA = [1], [2]


def added_lists(o):
    return push(BASE + EXTRA, o.i)


def summed_lists(o):
    return push(sum([BASE, EXTRA], []), o.i)


def order_inside_a_dict(o):
    it = iter(o.four)
    return {next(it): next(it), next(it): next(it)}


class Config:
    @property
    def fresh(self):
        return []


CONFIG = Config()


def property_with_a_new_list(o):
    return push(CONFIG.fresh, o.i)


def capped(o):
    return min(o.i, 99.5)


def at_least(o):
    return max(o.i, 0.5)


def flag_or_zero(o):
    return max(o.flag, 0)


def step_type(o):
    step = 1 if o.k == "a" else 2.5
    if o.k == "a":
        return step * o.i
    return None


def big_square(o):
    return o.big**2 and 0.5


def number_or_none(o):
    return o.mix if o.mix != "t" else None


def set_in_one_branch(o):
    if o.i > 2:
        y = 5
    return y


def set_in_one_branch_then_changed(o):
    if o.i > 2:
        y = 5
    if o.k == "b":
        y = 1
    y += 1
    return y


def zero_times_negative(o):
    s = 0 if o.k == "a" else 0.5  # the int 0 has no -0.0, the float does
    return f"{s * -3 / 7}"


def minus_zero(o):
    s = 0 if o.k == "a" else 0.5
    return f"{-s / 7}"


def plain_minus_zero(o):
    return f"{(o.i - 7) * -0.5} {0.0 * -1}"


def exact_compare(o):
    big = o.big * 2**13 + 1
    return (big > 2.0**53, big == 2.0**53, big / 2)


def none_equality(o):
    return ((o.gap == None) + 2 * (o.gap != 0) + 4 * (o.gap == o.i)  # noqa: E711
            + 8 * (o.gap == o.gap2) + 16 * bool(o.gap2))


def infinite_remainder(o):
    return (o.i + 1.0) % float("inf")


def overflowing(o):
    return (o.big * o.big * 2**20, o.big * -(2**40), 2**62 + o.big * 2**22)


def huge_rounding(o):
    return round(o.i * 1e17 + 0.123, 2), round(o.i / 3, 15), round(o.i * 1.005, 2)


def big_or_half(o):
    return o.big * 2**23 + 1 if o.i > 2 else 0.5


def half_or_big(o):
    x = 0.5
    if o.i > 2:
        x = o.big * 2**23 + 1
    return f"{x}"


def edge_of_int64(o):
    x = o.i * 2.0**60
    return int(-x * 8), int(x * 8), round(x * 8), round(x * 4)


RULES = [big_or_half, half_or_big, edge_of_int64, set_in_one_branch,
         set_in_one_branch_then_changed, zero_times_negative, minus_zero,
         plain_minus_zero, exact_compare, none_equality, infinite_remainder, overflowing,
         huge_rounding, first_tag, alias, alias_of_a_set, fresh_dict, fresh_list,
         literal_with_a_list,
         added_lists, summed_lists, order_inside_a_dict, property_with_a_new_list, capped,
         at_least, flag_or_zero, step_type, big_square, number_or_none]


def data(n):
    cycle = {"tags": [["a"], [], ["b"], ["c", "d"]], "i": [7, 3, 0, 5], "k": ["a", "b", "a", "a"],
             "four": [[1, 2, 3, 4]], "flag": [True], "big": [0, 2**40], "mix": [1, "t", 2],
             "gap": [None, 0, 3, 5, None], "gap2": [None, 0, 3]}
    return {k: list(itertools.islice(itertools.cycle(v), n)) for k, v in cycle.items()}


@pytest.mark.parametrize("n", [3, 50, 51, 64])
@pytest.mark.parametrize("engine", ["auto", "columns", "python"])
def test_traps(n, engine):
    values = data(n)
    t = rr.table(values, RULES, engine=engine)
    for fn in RULES:
        want = [outcome(fn, Plain(**{k: v[i] for k, v in values.items()})) for i in range(n)]
        if t._column(fn.__name__).kind == "f":  # one type per column
            want = [repr(float(w)) if w.isdigit() else w for w in want]
        assert outcomes(t, fn.__name__) == want, fn.__name__


def groups():
    """Three customers with 3, 0 and 60 orders."""
    who = [0] * 3 + [2] * 60
    orders = {"oid": list(range(63)), "v": [[i] if i != 1 else [] for i in range(63)],
              "who": who}
    return orders, {"id": [0, 1, 2]}


def note_it(box, value):
    box.append(value)
    return value >= 0


def stops_early(c):
    seen = []
    any(note_it(seen, x.oid) for x in c.orders)
    return len(seen)


def filter_depends_on_a_list(c):
    seen = []
    return sum(1 for x in c.orders if len(seen) < 2 and note_it(seen, x.oid) is not None)


def helper_stops(c):
    return sum(next(iter(x.v)) for x in c.orders)


def nothing(c):
    return c.orders == []


def something(c):
    return c.orders != []


@pytest.mark.parametrize("engine", ["auto", "columns", "python"])
def test_traps_behind_links(engine):
    rules = [stops_early, filter_depends_on_a_list, helper_stops, nothing, something]
    orders, people = groups()
    o, c = rr.table(orders, engine=engine), rr.table(people, rules, engine=engine)
    o.link("customer", c, on="who", key="id", back="orders")
    for fn in rules:
        want = [outcome(fn, Plain(orders=[Plain(oid=i, v=v) for i, v, w in zip(*orders.values())
                                          if w == who])) for who in people["id"]]
        assert outcomes(c, fn.__name__) == want, fn.__name__


def test_an_edit_that_changes_the_type_of_another_rule():
    kinds = {"a": 1, "b": 0.5, "c": "s", "d": True}

    def picked(o):
        return kinds[o.k]

    def label(o):
        return repr(o.picked)

    def twice(o):
        return o.label * 2

    for first, second in itertools.permutations("abcd", 2):
        t = rr.table({"k": [first] * 4}, [picked, label, twice])
        t.twice
        for row in (1, 2, 1, 0, 3):
            t.set(row, "k", second if row != 2 else first)
            now = [t.twice.tolist(), t.label.tolist()]
            t.recalculate()
            assert now == [t.twice.tolist(), t.label.tolist()]


def test_records_and_identity():
    def siblings(o):
        return sum(1 for x in o.customer.orders if x != o)

    def wrong(o):
        return sum(1 for x in o.customer.orders if x is not o)

    orders = rr.table({"who": [1, 1, 1, 2]}, [siblings])
    people = rr.table({"id": [1, 2]})
    orders.link("customer", people, on="who", key="id", back="orders")
    assert orders.siblings.tolist() == [2, 2, 2, 0]
    with pytest.raises(TypeError, match="== or !="):
        rr.table({"who": [1]}, [wrong])


def test_cached_helpers_cannot_mix_up_tables():
    @functools.cache
    def level(c):
        return c.years * 10

    def points(o):
        return level(o)

    with pytest.raises(rr.RuleError, match="Use one of its fields"):
        rr.table({"years": [5]}, [points]).points


def test_records_never_get_into_results():
    def key(x):
        return x.total

    def best(c):
        return max((x for x in c.orders), key=key)

    def first_two(c):
        return c.orders[:2]

    def nested(c):
        return {"a": (1, [c.orders])}

    for n in (2, 80):
        orders = rr.table({"total": [1.0] * n, "who": range(n)})
        people = rr.table({"id": range(n)}, [best, first_two, nested])
        orders.link("customer", people, on="who", key="id", back="orders")
        for name in ("best", "first_two", "nested"):
            with pytest.raises(rr.RuleError, match="must return a value"):
                people[name]


def test_a_rule_can_catch_the_error_of_another_rule():
    def ratio(o):
        return 1 / o.x

    def safe(o):
        try:
            return o.ratio
        except ZeroDivisionError:
            return -1.0

    def after(o):
        return o.ratio * 2

    def last(o):
        return o.after + 1

    for n in (2, 90):
        t = rr.table({"x": [0, 2] * n}, [ratio, safe, after, last], name="t")
        assert t.safe.tolist() == [-1.0, 0.5] * n and t.check()
        assert isinstance(t.errors("last")[0], ZeroDivisionError)
        with pytest.raises(rr.RuleError, match="'last' failed .*because rule 'ratio' failed") as e:
            t.last
        assert isinstance(e.value.__cause__, ZeroDivisionError)


def test_a_comprehension_with_another_argument():
    other = [1]

    def odd(c):
        return max((x.oid for x in c.orders), other)

    orders, people = groups()
    o, c = rr.table(orders, engine="columns"), rr.table(people, [odd], engine="columns")
    o.link("customer", c, on="who", key="id", back="orders")
    assert len(c.errors("odd")) == 3


def test_export_keeps_every_digit():
    pd = pytest.importorskip("pandas")
    t = rr.table({"a": [2**53 + 1, 0.5], "b": [2**63, None]})
    out = t.to_pandas()
    assert out["a"][0] == 2**53 + 1 and out["b"][0] == 2**63 and pd.isna(out["b"][1])


def test_numbers_exactly_like_python():
    """The fast versions of round, //, %, min and friends, on hard inputs."""
    rng = np.random.default_rng(5)
    floats = np.concatenate([rng.uniform(-1e6, 1e6, 1500), rng.integers(-10**6, 10**6, 1500) / 1000,
                             rng.integers(-400, 400, 500) / 8, [0.0, 5e-324, 1e308, 2.675, 1.005]])
    ints = rng.integers(-1000, 1000, len(floats))

    def rounded(o):
        return round(o.f, 2)

    def cents(o):
        return round(o.f * 1.18, 2) + round(o.f, 1) + round(o.f)

    def divided(o):
        return (o.f // 0.7, o.f % 0.7, o.i // 7, o.i % -7, o.i / 3)

    def whole(o):
        return int(o.f / 1e300) + math.floor(o.i / 7) + math.ceil(o.i / 9) + abs(o.i)

    rules = [rounded, cents, divided, whole]
    t = rr.table({"f": floats, "i": ints}, rules)
    records = [Plain(f=f, i=i) for f, i in zip(floats.tolist(), ints.tolist())]
    for fn in rules:
        assert t._column(fn.__name__).tolist() == [fn(r) for r in records], fn.__name__
