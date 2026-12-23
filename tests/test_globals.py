"""A result must follow every value from outside that its rule used."""

import collections
import datetime as dt
import decimal
import enum
import functools
import sys
import types

import numpy as np
import pytest

import rowrule as rr


class Mode(enum.Enum):
    A = 1


class Config:
    RATE = 1
    TABLE = {"a": 1}

    @staticmethod
    def static(x):
        return x * RATE

    @classmethod
    def of_class(cls, x):
        return x * cls.RATE

    def method(self, x):
        return x * self.rate


class Slots:
    __slots__ = ("rate",)


RATE = 1
STEP = decimal.Decimal("1.0")
WHEN = dt.datetime(2026, 1, 2, 23, tzinfo=dt.timezone.utc)
ZERO = 0.0
MIXED = {"rate": 1, "mode": Mode.A, "at": dt.time(1), "set": frozenset({1}), "deep": [[[[[[1]]]]]]}
COUNTS = collections.defaultdict(int, a=1)
LARGE = dict.fromkeys(range(1500), 1)
ARRAY = np.array([1, 2])
OBJECT = Config()
OBJECT.rate = 1
SPACE = types.SimpleNamespace(rate=1, inner=types.SimpleNamespace(rate=1))
SETTINGS = types.ModuleType("my_settings")
SETTINGS.RATE = 1


def times(x, k):
    return x * k * RATE


PARTIAL = functools.partial(times, k=2)
BOX = {"f": lambda x: x * RATE}


def from_decimal(o):
    return decimal.Decimal("2.26").quantize(STEP)


def from_day(o):
    return WHEN.day


def from_zero(o):
    return f"{ZERO * o.x}"


def from_mixed(o):
    return o.x * MIXED["rate"]


def from_deep(o):
    return o.x * MIXED["deep"][0][0][0][0][0][0]


def from_counts(o):
    return o.x * COUNTS["a"]


def from_large(o):
    return o.x * LARGE[1400]


def from_array(o):
    return int(o.x * ARRAY[0])


def from_class(o):
    return o.x * Config.RATE + Config.TABLE["a"]


def from_static(o):
    return Config.static(o.x)


def from_class_method(o):
    return Config.of_class(o.x)


def from_method(o):
    return OBJECT.method(o.x)


def from_space(o):
    return o.x * SPACE.rate + SPACE.inner.rate


def from_module(o):
    return o.x * SETTINGS.RATE


def from_partial(o):
    return PARTIAL(o.x)


def from_box(o):
    return BOX["f"](o.x)


def from_default(o, table=MIXED):
    return o.x * table["rate"]


def swap(name, value):
    return lambda patch: patch.setattr(sys.modules[__name__], name, value)


def put(box, key, value):
    def change(patch):
        old = box[key]
        box[key] = value
        UNDO.append(lambda: box.__setitem__(key, old))
    return change


UNDO = []


def attribute(owner, name, value):
    return lambda patch: patch.setattr(owner, name, value)


CHANGES = [
    (from_decimal, swap("STEP", decimal.Decimal("1.00"))),
    (from_day, swap("WHEN", WHEN.astimezone(dt.timezone(dt.timedelta(hours=5))))),
    (from_zero, swap("ZERO", -0.0)),
    (from_mixed, put(MIXED, "rate", 2)),
    (from_deep, put(MIXED["deep"][0][0][0][0][0], 0, 5)),
    (from_counts, put(COUNTS, "a", 2)),
    (from_large, put(LARGE, 1400, 2)),
    (from_array, put(ARRAY, 0, 9)),
    (from_class, attribute(Config, "RATE", 2)),
    (from_class, put(Config.TABLE, "a", 7)),
    (from_static, swap("RATE", 3)),
    (from_class_method, attribute(Config, "RATE", 2)),
    (from_method, attribute(OBJECT, "rate", 2)),
    (from_space, attribute(SPACE, "rate", 2)),
    (from_space, attribute(SPACE.inner, "rate", 2)),
    (from_module, attribute(SETTINGS, "RATE", 2)),
    (from_partial, swap("RATE", 3)),
    (from_box, swap("RATE", 3)),
    (from_default, put(MIXED, "rate", 4)),
]


@pytest.mark.parametrize("n", [2, 80])
@pytest.mark.parametrize("rule, change", CHANGES, ids=lambda v: getattr(v, "__name__", ""))
def test_a_change_is_noticed(rule, change, n, monkeypatch):
    plain = types.SimpleNamespace(x=3)
    t = rr.table({"x": [3] * n}, [rule])
    name = rule.__name__
    before = rule(plain)
    assert t[name].tolist() == [before] * n
    calculated = t._states[name]
    t[name]
    assert t._states[name] is calculated  # nothing changed, so nothing runs again
    change(monkeypatch)
    after = rule(plain)
    assert str(after) != str(before)
    assert [str(v) for v in t[name].tolist()] == [str(after)] * n
    monkeypatch.undo()
    while UNDO:
        UNDO.pop()()
    assert [str(v) for v in t[name].tolist()] == [str(before)] * n


def test_many_small_helpers():
    space = {"RATE": 1}
    lines = ["def last(x):", "    return x * RATE"]
    names = ["last"]
    for i in range(120):
        lines += [f"def h{i}(x):", f"    return {names[-1]}(x)"]
        names.append(f"h{i}")
    lines += ["def rule(o):", f"    return {names[-1]}(o.x)"]
    exec("\n".join(lines), space)
    t = rr.table({"x": [3, 4]}, [space["rule"]])
    assert t["rule"].tolist() == [3, 4]
    space["RATE"] = 2
    assert t["rule"].tolist() == [6, 8]


def test_the_text_of_a_record_follows_its_fields():
    def text(o):
        return f"{o}"

    t = rr.table({"x": [1, 2]}, [text], name="t")
    assert t.text[0] == "<t row 0: x=1>"
    t.set(0, "x", 5)
    assert t.text[0] == "<t row 0: x=5>"


def test_a_reloader_that_replaces_the_code(tmp_path, monkeypatch):
    """What `%autoreload 2` does in a notebook: the same function object gets new code."""
    file = tmp_path / "reloaded_rules.py"
    file.write_text("def fee(o):\n    return o.x * 2\n\ndef twice(o):\n    return o.fee * 2\n")
    monkeypatch.syspath_prepend(tmp_path)
    import reloaded_rules as m
    tables = [rr.table({"x": [3] * n}, [m.fee, m.twice]) for n in (2, 80)]
    trial = tables[1].fork()
    assert [t.twice[0] for t in tables] == [12, 12]
    file.write_text("# a longer file\n\ndef fee(o):\n    return o.x * 50 if o.x else 0\n")
    space = {}
    exec(compile(file.read_text(), str(file), "exec"), space)
    m.fee.__code__ = space["fee"].__code__
    for t in (*tables, trial):
        assert t.twice[0] == 300 and t.check()
        assert t.why(0, "fee").steps[-1] == "return o.x * 50 if o.x else 0"
