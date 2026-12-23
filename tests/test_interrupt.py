"""Ctrl-C at any moment, and rules that go round in a circle. Both once made rowrule run for ever."""

import contextlib
import dis
import inspect
import sys

import pytest

import rowrule as rr

RATE = 1
N = 60


def r0(o):
    return o.x


def r1(o):
    return o.r0 + 1


def r2(o):
    return o.r1 * RATE


def spent(c):
    return sum(o.r2 for o in c.orders)


def share(o):
    return o.r2 / (1 + o.who.spent)


def last(o):
    return o.share + 1


def part(o):
    return o.x if o.x < 100 else o.x / 8


def shown(o):
    return str(o.part)


def plus(o):
    return o.z + o.r2


def _another():
    def r1(o):
        return o.r0 + 11
    return r1


OTHER_R1 = _another()


def shop():
    # All different, or a wrong link would give the right result.
    t = rr.table({"x": list(range(1, N + 1)), "k": [i % 6 for i in range(N)]},
                 [r0, r1, r2, share, last, part, shown], name="t")
    c = rr.table({"id": list(range(6))}, [spent], name="c")
    t.link("who", c, on="k", key="id", back="orders")
    assert t["last"][0] and t["shown"][0] == "1"
    return t, c


def linked(t):
    return ("t", "who") in t._group.links


def set_rate(value):
    global RATE
    RATE = value


CALLS = {
    "set": lambda t, c: t.set(0, "x", 7),
    "set type": lambda t, c: t.set(0, "x", 2.5),
    "set result type": lambda t, c: t.set(0, "x", 200),  # "1" becomes "1.0" on the other rows
    "set key": lambda t, c: t.set(0, "k", 3),
    "set other keys": lambda t, c: c.__setitem__("id", [5, 4, 3, 2, 1, 0]),
    "global": lambda t, c: set_rate(RATE + 1),
    "append": lambda t, c: t.append([{"x": 5, "k": 1}]),
    "remove": lambda t, c: t.remove([1, 2]),
    "add": lambda t, c: t.add(plus, z=[3] * N),
    "replace": lambda t, c: t.add(OTHER_R1),
    "link": lambda t, c: t.link("who", c, on="k", key="id", back="orders"),
    "unlink": lambda t, c: t.unlink("who"),
}
# The functions that change something that is still there after the interrupt.
CHANGES = {"_ready", "_column", "_calculate", "_notice_globals", "_stale", "_mark_readers",
           "_forget", "_replace_inputs", "__setattr__", "_put", "split", "set", "append",
           "remove", "add", "link", "unlink"}
MAY_COME_AFTER = ("CALL", "RESUME", "JUMP_BACKWARD", "JUMP_ABSOLUTE")


def codes():
    """The code of those functions."""
    found, todo = [], [f for m in (rr._table, rr._columns) for f in vars(m).values()]
    for item in todo:
        if isinstance(item, type) and item.__module__.startswith("rowrule"):
            todo += [v for v in vars(item).values() if v is not item]
        elif getattr(item, "__name__", "") in CHANGES and hasattr(item, "__code__"):
            found += [item.__code__, inspect.unwrap(item).__code__]
    return set(found)


def interrupt(work, at):
    """Do the work with a KeyboardInterrupt at the `at`-th place in those functions where Python
    looks for one: when a function starts, after a call and at the end of a loop."""
    seen, before = [], {}

    def step(frame, offset):
        last = before.get(frame)
        before[frame] = dis.opname[frame.f_code.co_code[offset]]
        if last is None or last.startswith(MAY_COME_AFTER):
            seen.append(f"{frame.f_code.co_name}:{frame.f_lineno}:{offset}")
            if len(seen) == at:
                raise KeyboardInterrupt

    try:
        if sys.version_info >= (3, 12):  # settrace() skips a function that runs for the first time
            watch(step, work)
        else:
            trace(step, work)
    except KeyboardInterrupt:
        pass
    return seen


def watch(step, work):
    tool, event = sys.monitoring, sys.monitoring.events.INSTRUCTION
    tool.use_tool_id(4, "rowrule tests")
    try:
        tool.register_callback(4, event, lambda code, offset: step(sys._getframe(1), offset))
        for code in codes():
            tool.set_local_events(4, code, event)
        work()
    finally:
        for code in codes():
            tool.set_local_events(4, code, 0)
        tool.register_callback(4, event, None)
        tool.free_tool_id(4)


def trace(step, work):
    def local(frame, event, arg):
        if event == "opcode":
            step(frame, frame.f_lasti)
        return local

    def start(frame, event, arg):
        if frame.f_code not in watched:
            return None
        frame.f_trace_opcodes, frame.f_trace_lines = True, False
        return local

    watched, old = codes(), sys.gettrace()
    sys.settrace(start)
    try:
        work()
    finally:
        sys.settrace(old)


def problem(t, c):
    """Is everything as in new tables with the same input?"""
    if t._group.running or getattr(t._group, "circles", None) is not None:
        return "a mark was left behind"
    if any(x._group is not g for g in (t._group, c._group) for x in g.tables.values()):
        return "half linked"
    if (t._group is c._group) != linked(t):
        return "half linked"
    if ("z" in t) != ("plus" in t):
        return "half added"
    if not linked(t):
        t.link("who", c, on="k", key="id", back="orders")
    new = rr.table({n: t[n].tolist() for n in t._inputs}, [r.fn for r in t._rules.values()],
                   name="t")
    other = rr.table({"id": c["id"].tolist()}, [spent], name="c")
    new.link("who", other, on="k", key="id", back="orders")
    wrong = [n for mine, right in ((t, new), (c, other)) for n in right.fields
             if repr(mine[n].tolist()) != repr(right[n].tolist())]
    return f"old results in {wrong}" if wrong else None


@pytest.mark.parametrize("call", CALLS)
def test_ctrl_c_at_any_moment_leaves_a_table_that_works(call, monkeypatch):
    monkeypatch.setitem(globals(), "RATE", 1)

    def work():
        CALLS[call](t, c)
        if linked(t):
            t["last"], t["shown"]

    t, c = shop()
    places = interrupt(work, None)
    assert any(place.startswith(call.split()[0]) for place in places) or call in (
        "global", "replace")  # the change itself was watched too
    times = {}
    for at, place in enumerate(places, 1):
        times.setdefault(place, []).append(at)
    bad = {}
    for at, place in sorted({(when[i], place) for place, when in times.items()
                             for i in (0, -1)}):
        t, c = shop()
        interrupt(work, at)
        if found := problem(t, c):
            bad[place] = found
    assert not bad


def chain(tmp_path, monkeypatch, n, first):
    lines = [first, *(f"def c{i}(o):\n    return o.c{i - 1} + 1" for i in range(1, n))]
    (tmp_path / f"circle_{n}.py").write_text("\n".join(lines))
    monkeypatch.syspath_prepend(tmp_path)
    module = __import__(f"circle_{n}")
    return [getattr(module, name) for name in ("a", "b", *(f"c{i}" for i in range(n)))]


@pytest.mark.parametrize("n", [5, 30, 300])
def test_a_circle_below_many_rules_is_found_at_once(n, tmp_path, monkeypatch):
    rules = chain(tmp_path, monkeypatch, n, "def a(o):\n    return o.b if o.x > 100 else 1\n"
                  "def b(o):\n    return o.a + 1\ndef c0(o):\n    return o.b")
    runs, real = [], rr.Table._run
    monkeypatch.setattr(rr.Table, "_run", lambda *a: runs.append(1) or real(*a))
    top = f"c{n - 1}"
    for engine in ("auto", "python"):
        t = rr.table({"x": [1] * N}, rules, engine=engine)
        for _ in range(2):
            assert t[top].tolist() == [n + 1] * N
            runs.clear()
            t.set(0, "x", 200)
            for _ in range(2):
                with pytest.raises(rr.CycleError, match="in a circle: .*[.][ab] -> .*[.][ab] -> "):
                    t[top]
            assert len(runs) < 5 * n + 20  # it was 4 ** n
            t.set(0, "x", 5)
        first = rr.table({"x": [200] * N}, rules, engine=engine)
        with pytest.raises(rr.CycleError):  # was a RecursionError with 100 rules
            first[top]


def test_a_rule_that_catches_the_circle_does_not_break_the_others():
    def f(o):
        try:
            return o.g
        except Exception:
            return 0

    def g(o):
        return o.f + 1

    def both(o):
        return o.f + o.g

    for n in (3, 60):
        t = rr.table({"x": [1] * n}, [f, g, both])
        assert t["both"].tolist() == [1] * n and t["g"].tolist() == [1] * n


def test_a_circle_is_forgotten_after_why():
    def f(o):
        try:
            return o.g
        except Exception:
            return 0

    def g(o):
        return o.h if o.x > 100 else o.x

    def h(o):
        return o.g + 1

    for n in (3, 60):
        t = rr.table({"x": [1] * n}, [f, g, h])
        t.set(0, "x", 200)
        assert t["f"].tolist() == [0] * n
        with contextlib.suppress(rr.CycleError):
            t.why(0, "f")
        t.set(0, "x", 5)
        assert t["g"].tolist() == [5] + [1] * (n - 1) and t["h"].tolist() == [6] + [2] * (n - 1)


def test_edits_after_a_circle_reach_every_rule():
    def a(o):
        return o.b if o.x > 100 else o.x

    def b(o):
        return o.a + 1

    def c(o):
        return o.b + 1

    for n in (3, 60):
        t = rr.table({"x": [1] * n}, [a, b, c])
        assert t["c"].tolist() == [3] * n
        t.set(0, "x", 200)
        with pytest.raises(rr.CycleError):
            t["b"]
        t.set(0, "x", 5)
        t.set(1, "x", 7)
        assert t["b"].tolist() == [6, 8] + [2] * (n - 2)
        assert t["c"].tolist() == [7, 9] + [3] * (n - 2)
        assert t.check()
