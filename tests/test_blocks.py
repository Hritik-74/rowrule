"""The column engine calculates a long table in blocks of rows. No result may depend on that."""

import random

import numpy as np
import pytest

import rowrule as rr
from rowrule import _engine
from rowrule._columns import Column


def tier(o):
    if o.total > 50 and o.years > 2:
        level = 2
    elif o.total > 80:
        level = 1.5
    else:
        level = 0
    if o.years == 1:
        return None
    return level + o.total


def name(o):
    return "big" if o.total > 90 else o.years


def only_at_the_end(o):  # a whole number everywhere but in the last row
    return 0.5 if o.last else 1


def helped(o):
    return double(o) + len(str(o.years))


def double(o):
    return o.total * 2


def fails_late(o):
    return 1 / (0 if o.last else o.years + 1)


RULES = [tier, name, only_at_the_end, helped, fails_late]


def table(n, engine="columns"):
    r = random.Random(n)
    return rr.table({"total": [r.randrange(100) for _ in range(n)],
                     "years": [r.randrange(6) for _ in range(n)],
                     "last": [i == n - 1 for i in range(n)]}, RULES, engine=engine)


def read(t, field):
    column = t._ready(field, strict=False)
    return column.kind, column.tolist(), {row: str(e.error) for row, e in (column.errors or {}).items()}


@pytest.mark.parametrize("n", [1, 7, 8, 9, 11, 12, 13, 16, 61])
def test_every_block_edge(monkeypatch, n):
    monkeypatch.setattr(_engine, "BLOCK", 8)
    blocks, plain = table(n), table(n, "python")
    for rule in RULES:
        assert read(blocks, rule.__name__) == read(plain, rule.__name__), rule.__name__


def test_real_block_size():
    n = _engine.BLOCK * 2 + 9_000
    blocks, plain = table(n), table(n, "python")
    for rule in RULES:
        assert read(blocks, rule.__name__) == read(plain, rule.__name__), rule.__name__
    assert "tier: fast (whole columns)" in blocks.speed()


def test_the_rest_is_one_block_when_python_does_the_work(monkeypatch):
    def label(o):
        return f"{o.x}!"

    def number(o):
        return o.x + 1

    monkeypatch.setattr(_engine, "BLOCK", 10)
    sizes = []
    real = _engine.Frame
    monkeypatch.setattr(_engine, "Frame", lambda n, *more: sizes.append(n) or real(n, *more))
    t = rr.table({"x": list(range(100))}, [label, number])
    t["label"]
    assert sizes == [10, 90]
    sizes.clear()
    t["number"]
    assert sizes == [10] * 10


@pytest.mark.parametrize("digits", range(23))
def test_round_next_to_a_tie(digits):
    """Half a cent, and the floats just above and below it, against Python's own round()."""
    random_ = np.random.default_rng(digits)
    scale = 10.0**digits
    size = random_.uniform(0, min(15.0, np.log10(2.0**50)), 1500)
    ties = (np.floor(10**size) + 0.5) / scale
    x = np.concatenate([ties, np.nextafter(ties, 9e99), np.nextafter(ties, -9e99), -ties,
                        (random_.integers(-50, 50, 500) + 0.5) / scale, ties * 1.18])
    x = x[np.abs(x) * scale <= 2.0**50]
    ours = _engine._fast_round(None, [Column(x), _engine.Const(digits)], len(x)).data
    want = np.array([round(v, digits) for v in x.tolist()])
    assert ours.tobytes() == want.tobytes()  # also the sign of zero
