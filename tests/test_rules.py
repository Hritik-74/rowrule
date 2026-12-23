"""Tricky Python, one rule at a time: the column engine must give exactly what Python gives."""

import datetime as dt
import functools
import math
from decimal import Decimal
from types import SimpleNamespace

import pytest

import rowrule as rr

RATES = {"a": 0.1, "b": 0.2}
SLABS = [(0, 0.0), (10, 0.1)]
PAIRS = {("a", 1): "x", ("b", 2): "y"}


def slab(amount):
    for low, rate in reversed(SLABS):
        if amount >= low:
            return rate
    return 0.0


def bonus_of(o):
    return o.x * 2


# Each rule must run on whole columns AND match Python on every row.
def early_return(o):
    if o.x > 2:
        return "big"
    if o.x > 0:
        return "small"
    return "none"


def protected_division(o):
    if o.zero == 0:
        return 0
    return o.x / o.zero


def short_circuit(o):
    return o.zero != 0 and o.x / o.zero > 1


def or_returns_the_value(o):
    return o.maybe or 7


def and_returns_the_value(o):
    return o.x and o.y


def chained(o):
    return 0 < o.x <= o.y < 5


def chained_stops_early(o):
    return 0 < o.zero < 1 / (o.zero or 1)


def none_check(o):
    return -1 if o.maybe is None else o.maybe * 2


def equals_none(o):
    return (o.maybe == None, o.maybe != None, o.maybe == 3)[2]  # noqa: E711


def falls_off_the_end(o):
    if o.x > 1:
        return o.x


def returns_none(o):
    return None


def constant(o):
    return 42


def money_rounding(o):
    return round(o.price, 2)


def bank_rounding(o):
    return round(o.half)


def floor_and_mod(o):
    return (o.x - 3) // 2 * 10 + (o.x - 3) % 2


def float_mod(o):
    return (o.price - 3) % 0.7


def bools_are_numbers(o):
    return (o.x > 1) + (o.y > 1) + True


def bitwise(o):
    return (o.x > 1) & (o.y > 1) | (o.x == 0)


def power(o):
    return o.price**2 + o.x**3


def augmented(o):
    fee = 10
    if o.x > 1:
        fee += 5
        fee *= 2
    elif o.x == 1:
        fee -= 0.5
    return fee


def min_max_abs(o):
    return min(o.x, 2) + max(o.x, o.y, 1) + abs(o.x - 3)


def conversions(o):
    return int(o.price) + float(o.x) + math.floor(o.price) + math.ceil(o.price) + bool(o.x)


def text(o):
    return f"{o.name.upper()}-{o.x:03d}-{o.price:.2f}"


def text_tests(o):
    return o.name in ("a", "b") and o.name.startswith("a") or "z" in o.name


def lookup(o):
    return RATES.get(o.name, 0) * o.x


def lookup_tuple(o):
    return PAIRS.get((o.name, o.x), "?")


def literal_dict(o):
    return {"a": 1, "b": 2}.get(o.name, 3)


def helper(o):
    return o.price * slab(o.x)


def helper_gets_record(o):
    return bonus_of(o) + 1


def dates(o):
    return (o.day - dt.datetime(2024, 1, 1)).days + o.day.month


def decimals(o):
    return o.cash * 2 + Decimal("0.10")


def item_style(o):
    return o["x"] + o["with space"]


def annotated(o):
    """A docstring is fine."""
    total: int = o.x
    pass
    return total


def square_root(o):
    return math.sqrt(o.x)


FAST = [early_return, protected_division, short_circuit, or_returns_the_value,
        and_returns_the_value, chained, chained_stops_early, none_check, equals_none,
        falls_off_the_end, returns_none, constant, money_rounding, bank_rounding, floor_and_mod,
        float_mod, bools_are_numbers, bitwise, power, augmented, min_max_abs, conversions, text,
        text_tests, lookup, lookup_tuple, literal_dict, helper, helper_gets_record, dates,
        decimals, item_style, annotated, square_root]


# These need Python itself. The answers must be right and speed() must say why.
def with_loop(o):
    total = 0
    for step in range(o.x):
        total += step
    return total


def with_match(o):
    match o.name:
        case "a":
            return 1
        case _:
            return 2


def with_try(o):
    try:
        return 1 / o.zero
    except ZeroDivisionError:
        return -1


def with_lambda(o):
    return sorted([o.x, o.y], key=lambda v: -v)[0]


def with_comprehension(o):
    return sum(v for v in (o.x, o.y))


SLOW = {with_loop: "`for` loop", with_match: "`match`", with_try: "`try`",
        with_lambda: "`lambda`", with_comprehension: "not a link"}


def make_data(copies=30):
    base = {
        "x": [0, 1, 2, 3], "y": [2, 1, 4, 0], "zero": [0, 1, 0, 2],
        "maybe": [None, 0, 3, 5], "price": [2.675, 1.005, 0.125, -7.5],
        "half": [0.5, 1.5, 2.5, -0.5], "name": ["a", "b", "zed", ""],
        "with space": [1, 2, 3, 4], "cash": [Decimal("1.10"), Decimal(2), Decimal(3), Decimal(0)],
        "day": [dt.datetime(2024, 1, 1), dt.datetime(2024, 2, 29), dt.datetime(2025, 5, 5),
                dt.datetime(2023, 12, 31)],
    }
    return {k: v * copies for k, v in base.items()}


class Plain(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


def expected(fn, data):
    n = len(data["x"])
    return [fn(Plain(**{k: v[i] for k, v in data.items()})) for i in range(n)]


@pytest.mark.parametrize("fn", FAST, ids=lambda f: f.__name__)
def test_runs_on_columns_and_matches_python(fn):
    data = make_data()
    t = rr.table(data, [fn], name="t")
    got = t._column(fn.__name__).tolist()
    assert got == expected(fn, data)
    assert t.speed().startswith(f"{fn.__name__}: fast")
    assert t.check()


@pytest.mark.parametrize("fn", SLOW, ids=lambda f: f.__name__)
def test_other_python_still_gives_right_answers(fn):
    data = make_data()
    t = rr.table(data, [fn], name="t")
    assert t._column(fn.__name__).tolist() == expected(fn, data)
    assert SLOW[fn] in t.speed()


def test_a_big_slow_rule_warns_once():
    t = rr.table({"x": [1] * 10_000, "y": [1] * 10_000}, [with_loop])
    with pytest.warns(rr.SlowRuleWarning, match="`for` loop") as caught:
        t.with_loop
        t.set(slice(None), "x", 2)
        t.with_loop
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_whole_numbers_never_overflow_or_lose_digits():
    def product(o):
        return o.a * o.b

    def divided(o):
        return o.a / 3

    def bigger(o):
        return o.a > o.f

    a = [2**62, 3, 2**53 + 1] * 40
    data = {"a": a, "b": [4] * 120, "f": [float(2**53)] * 120}
    t = rr.table(data, [product, divided, bigger])
    assert t.product.tolist() == [v * 4 for v in a]
    assert t.divided.tolist() == [v / 3 for v in a]
    assert t.bigger.tolist() == [v > float(2**53) for v in a]


def test_one_number_type_per_column():
    def rate(o):
        return 0 if o.x > 1 else 0.5

    def shown(o):
        return str(o.rate)

    t = rr.table(make_data(), [rate, shown])
    assert t.rate.dtype == float
    assert set(t.shown) == {"0.5", "0.0"}
    assert t.check()


def test_number_type_is_not_lost_inside_a_rule():
    def label(o):
        v = 1 if o.x > 1 else 2.5
        return str(v)

    data = make_data()
    assert rr.table(data, [label]).label.tolist() == expected(label, data)


def test_closures_and_shadowed_builtins():
    limit = 2

    def capped(o):
        return min(o.x, limit)

    def round(value, digits=0):
        return -1

    def shadow(o):
        return round(o.price, 2)

    t = rr.table(make_data(), [capped, shadow])
    assert t.capped.tolist() == [0, 1, 2, 2] * 30
    assert set(t.shadow.tolist()) == {-1}
    assert t.check()


def test_a_decorated_rule_runs_the_decorated_code():
    def double(fn):
        @functools.wraps(fn)
        def inner(o):
            return fn(o) * 2
        return inner

    @double
    def fee(o):
        return o.x

    t = rr.table(make_data(), [fee])
    assert t.fee.tolist() == [0, 2, 4, 6] * 30
    assert "decorator" in t.speed()


def test_source_that_changed_after_import_is_not_trusted(tmp_path, monkeypatch):
    file = tmp_path / "changing_rules.py"
    file.write_text("def fee(o):\n    return o.x + 1\n")
    monkeypatch.syspath_prepend(tmp_path)
    import changing_rules
    file.write_text("def fee(o):\n    return o.x + 999\n")
    t = rr.table(make_data(), [changing_rules.fee])
    assert t.fee.tolist() == [1, 2, 3, 4] * 30
    assert "changed" in t.speed()


def test_rules_without_source_work():
    space = {}
    exec("def fee(o):\n    return o.x + 1", space)
    t = rr.table(make_data(), [space["fee"]])
    assert t.fee.tolist() == [1, 2, 3, 4] * 30
    assert "not available" in t.speed()
    assert t.why(0, "fee").value == 1


@pytest.mark.parametrize("bad, message", [
    (lambda o: 1, "def name"), (len, "made with `def`"), (functools.partial(slab, 1), "`def`"),
])
def test_not_a_rule(bad, message):
    with pytest.raises(TypeError, match=message):
        rr.table({"x": [1]}, [bad])


def test_wrong_signatures():
    def two(o, p):
        return 1

    def none():
        return 1

    def gen(o):
        yield 1

    async def later(o):
        return 1

    for fn in (two, none):
        with pytest.raises(TypeError, match="exactly one argument"):
            rr.table({"x": [1]}, [fn])
    for fn in (gen, later):
        with pytest.raises(TypeError, match="must use `return`"):
            rr.table({"x": [1]}, [fn])


def test_a_rule_without_return_is_refused():
    def forgot(o):
        o.x * 2

    def refuses(o):
        raise ValueError("no")

    with pytest.raises(TypeError, match="'forgot' never returns a value"):
        rr.table({"x": [1]}, [forgot])
    assert len(rr.table({"x": [1]}, [refuses]).errors("refuses")) == 1


def test_speed_is_honest_about_text():
    t = rr.table(make_data(), [text, money_rounding])
    t.to_pandas()
    assert "one by one" in t.speed().splitlines()[0]
    assert t.speed().splitlines()[1] == "money_rounding: fast (whole columns)"


def test_rules_stay_plain_functions():
    assert early_return(SimpleNamespace(x=5)) == "big"
