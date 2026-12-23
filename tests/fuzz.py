"""Write random rules, run them on random data, and compare every value three ways:
the column engine, the row-by-row engine, and the bare Python function on simple objects.

    python tests/fuzz.py --programs 20000 --seed 1
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import random
import sys
import types
import warnings

import numpy as np

import rowrule as rr
from rowrule import _engine

RATES = {"a": 0.1, "b": 2, "c": 3.5}
LIMIT = 100
SHIFT = 0.25


def helper(x):
    return x * 2 + 1 if x is not None else 0


NUMBERS = ["i", "j", "f", "g", "big", "flag", "tiny"]
WORDS = ["word", "code"]
DATA = {
    "i": lambda r: r.randint(-5, 5),
    "j": lambda r: r.choice([0, 1, 2, 7, -3, 100]),
    "f": lambda r: r.choice([0.0, -0.0, 0.5, 2.675, 1.005, -1.5, 2.5, 1e-9, 3.0, r.uniform(-9, 9)]),
    "g": lambda r: round(r.uniform(-1e4, 1e4), 2),
    "big": lambda r: r.choice([2**53, 2**53 + 1, -2**62, 2**63 - 1, 3, 10**12]),
    "flag": lambda r: r.random() < 0.5,
    "tiny": lambda r: r.choice([1e-300, 1e300, 1.0, 0.1, float("inf"), 5e-324]),
    "word": lambda r: r.choice(["a", "b", "c", "", "Abc", "10"]),
    "code": lambda r: r.choice(["x-1", "y-22", "z"]),
    "day": lambda r: dt.datetime(2024, 1, 1) + dt.timedelta(days=r.randint(0, 900)),
}


class Writer:
    """Generates one random rule."""

    def __init__(self, r: random.Random, tame: bool):
        self.r, self.vars = r, []
        self.tame = tame  # avoid values and operators that make most rules fail on some row

    def pick(self, *options):
        return self.r.choice(options)

    def number(self, d: int, rec: str = "o") -> str:
        r = self.r
        if d <= 0 or r.random() < 0.25:
            roll = r.random()
            if roll < 0.6:
                rare = ["flag"] if self.tame else NUMBERS[4:]
                return f"{rec}.{r.choice(NUMBERS[:4] * 4 + rare)}"
            if roll < 0.75 and self.vars and rec == "o":
                return r.choice(self.vars)
            if roll < 0.8:
                return self.pick("LIMIT", "SHIFT")
            if roll < 0.86 and rec == "o":
                return "(o.boss.i if o.boss is not None else 0)"
            return self.pick("0", "1", "2", "3", "10", "0.5", "1.5", "0.15", "100", "True", "-2",
                             "2.0")
        n = lambda: self.number(d - 1, rec)  # noqa: E731
        c = lambda: self.cond(d - 1, rec)  # noqa: E731
        w = lambda: self.word(d - 1, rec)  # noqa: E731
        roll = r.random()
        if self.tame and roll < 0.42:
            sign = self.pick("+", "-", "*", "/", "//", "%")
            right = f"(abs({n()}) + 1)" if sign in "//%" else n()
            return f"({n()} {sign} {right})"
        if self.tame and roll < 0.46:
            return f"({n()} ** 2)"
        if roll < 0.42:
            return f"({n()} {self.pick('+', '-', '*', '+', '-', '*', '/', '//', '%')} {n()})"
        if roll < 0.46:
            return f"({n()} ** {self.pick('2', '0.5', '-1', '3')})"
        if roll < 0.54:
            return f"{self.pick('min', 'max')}({n()}, {n()}{self.pick('', ', ' + n())})"
        if roll < 0.62:
            return f"round({n()}{self.pick('', ', 2', ', 2', ', 0', ', 1', ', -1')})"
        if roll < 0.68:
            return f"{self.pick('abs', 'int', 'float', 'math.floor', 'math.ceil')}({n()})"
        if roll < 0.76:
            return f"({n()} if {c()} else {n()})"
        if roll < 0.80:
            return f"({n()} {self.pick('or', 'and')} {n()})"
        if roll < 0.84:
            return f"(-{n()})"
        if roll < 0.87:
            return self.pick(f"RATES.get({w()}, 0)", f"RATES[{w()}]", f"len({w()})",
                             f"helper({n()})", f"math.sqrt(abs({n()}))", f"math.exp({n()} % 5)")
        if roll < 0.90:
            return self.pick(f"{rec}.day.month", f"{rec}.day.year", f"({rec}.day.weekday() + 1)")
        if roll < 0.97 and rec == "o":
            fn = self.pick("sum", "sum", "len", "max", "min")
            if fn == "len":
                return "len(o.team)"
            cond = self.pick("", f" if {self.cond(d - 1, 'x')}")
            tail = "" if fn == "sum" else ", default=0"
            return f"{fn}(({self.number(d - 1, 'x')} for x in o.team{cond}){tail})" if tail \
                else f"{fn}({self.number(d - 1, 'x')} for x in o.team{cond})"
        return f"int({c()})"

    def word(self, d: int, rec: str = "o") -> str:
        r = self.r
        if d <= 0 or r.random() < 0.5:
            return self.pick(f"{rec}.word", f"{rec}.code", "'a'", "'x-1'")
        w = lambda: self.word(d - 1, rec)  # noqa: E731
        return self.pick(f"{w()}.upper()", f"({w()} + {w()})", f"{w()}[:2]",
                         f"f'{{{rec}.i}}-{{{rec}.f:.2f}}'", f"str({self.number(d - 1, rec)})",
                         f"({w()} if {self.cond(d - 1, rec)} else {w()})", f"({w()} or 'none')",
                         f"{w()}.split('-')[0]")

    def cond(self, d: int, rec: str = "o") -> str:
        n = lambda: self.number(d - 1, rec)  # noqa: E731
        w = lambda: self.word(d - 1, rec)  # noqa: E731
        c = lambda: self.cond(d - 1, rec)  # noqa: E731
        roll = self.r.random()
        if d > 0 and roll < 0.25:
            return f"({c()} {self.pick('and', 'or')} {c()})"
        if d > 0 and roll < 0.32:
            return f"(not {c()})"
        if roll < 0.70:
            sign = lambda: self.pick("<", "<=", ">", ">=", "==", "!=")  # noqa: E731
            return f"{n()} {sign()} {n()}" + self.pick("", "", "", f" {sign()} {n()}")
        if roll < 0.80:
            return self.pick(f"{w()} == {w()}", f"{w()} in ('a', 'b', 'x-1')", f"'a' in {w()}",
                             f"{w()}.startswith('x')", f"{n()} in (1, 2, 2.5)",
                             f"{w()} not in ['a', 'c']")
        if roll < 0.92:
            field = self.r.choice(NUMBERS + WORDS if not self.tame else ["i", "f", "word"])
            return self.pick(f"{rec}.{field} is None", f"{rec}.{field} is not None",
                             f"{rec}.{field} == None", f"{rec}.{field}")
        if rec == "o":
            return self.pick("o.boss is None", "o.boss", "o.team",
                             f"any({self.cond(d - 1, 'x')} for x in o.team)",
                             f"all({self.cond(d - 1, 'x')} for x in o.team)",
                             "o.day > o.day.replace(month=6, day=1)")
        return f"{rec}.flag"

    def value(self) -> str:
        roll = self.r.random()
        if roll < 0.7:
            return self.number(3)
        return self.word(2) if roll < 0.82 else self.cond(2) if roll < 0.95 else "None"

    def block(self, indent: int, depth: int, must_return: bool) -> list[str]:
        pad, out = "    " * indent, []
        known = list(self.vars)
        for _ in range(self.r.randint(0, 2)):
            roll = self.r.random()
            if roll < 0.55 or not self.vars:
                name = self.pick("p", "q", "s")
                out.append(f"{pad}{name} = {self.number(2)}")
                self.vars.append(name)
            elif roll < 0.75:
                out.append(f"{pad}{self.r.choice(self.vars)} "
                           f"{self.pick('+=', '-=', '*=')} {self.number(1)}")
            elif depth > 0:
                out.append(f"{pad}if {self.cond(2)}:")
                out += self.block(indent + 1, depth - 1, self.r.random() < 0.4)
                if self.r.random() < 0.5:
                    out.append(f"{pad}else:")
                    out += self.block(indent + 1, depth - 1, self.r.random() < 0.3)
        if depth > 0 and self.r.random() < 0.7:
            out.append(f"{pad}if {self.cond(3)}:")
            out += self.block(indent + 1, depth - 1, True)
            if self.r.random() < 0.4:
                out.append(f"{pad}elif {self.cond(2)}:")
                out += self.block(indent + 1, depth - 1, self.r.random() < 0.7)
        if must_return or not out:
            out.append(f"{pad}return {self.value()}")
        # Sometimes leave names that are set in only one branch: Python raises, so must we.
        if self.r.random() < 0.9:
            self.vars = known
        return out


_files = iter(range(10**9))


def make(source: str, name: str):
    """Compile a rule in a module whose source rowrule can read."""
    import linecache

    filename = f"<fuzz {next(_files)}>"
    module = types.ModuleType("fuzzed")
    module.__dict__.update(math=math, RATES=RATES, LIMIT=LIMIT, SHIFT=SHIFT, helper=helper)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), module.__dict__)
    return module.__dict__[name], filename


class Bare:
    """An ordinary object, to run rules with no rowrule code involved."""


def bare_objects(data: dict, n: int) -> list:
    made = []
    for row in range(n):
        o = Bare()
        for name, values in data.items():
            value = values[row]
            if name in ("f", "g", "tiny") and value is not None:
                value = float(value) + 0.0
            setattr(o, name, value)
        o.team = []
        made.append(o)
    for o in made:
        o.boss = made[o.boss_id] if o.boss_id is not None else None
        if o.boss is not None:
            o.boss.team.append(o)
    return made


def random_data(r: random.Random, n: int, nulls: bool) -> dict:
    data = {}
    for name, draw in DATA.items():
        values = [draw(r) for _ in range(n)]
        if nulls and r.random() < 0.5:
            values = [None if r.random() < 0.15 else v for v in values]
        data[name] = values
    data["row_id"] = list(range(n))
    data["boss_id"] = [r.randrange(n) if r.random() < 0.7 else None for _ in range(n)]
    return data


def shape(value):
    """A value in the form a column keeps it, exact down to type and sign."""
    if isinstance(value, float) and value != value:
        return None
    return value


def same(ours, theirs, kind: str) -> bool:
    theirs = shape(theirs)
    if kind == "f" and type(theirs) in (int, bool) and abs(theirs) <= 2**53:
        theirs = float(theirs)
    if kind == "i" and type(theirs) is bool:
        theirs = int(theirs)
    if type(theirs) is float:
        theirs += 0.0  # a column never holds -0.0
    equal = ours == theirs or (ours != ours and theirs != theirs)  # nan+nanj
    return type(ours) is type(theirs) and equal and repr(ours) == repr(theirs)


def edits(r: random.Random, t, data: dict, fn, n: int) -> list[str]:
    """Change some inputs. Partial recalculation must equal a brand-new table."""
    data = {name: list(values) for name, values in data.items()}
    for _ in range(3):
        name = r.choice([*DATA, "boss_id"])
        rows = r.sample(range(n), r.choice([1, 2, 10]))
        values = [r.randrange(n) if name == "boss_id" else DATA[name](r) for _ in rows]
        if None in data[name] and r.random() < 0.3:
            values[0] = None
        t.set(rows, name, values)
        for row, value in zip(rows, values):
            data[name][row] = value
        if r.random() < 0.7:
            t._column("rule")
    fresh = rr.table({k: t._inputs[k].tolist() for k in data}, [fn], name="t", engine="columns")
    fresh.link("boss", fresh, on="boss_id", key="row_id", back="team")
    if [t._inputs[k].kind for k in data] != [fresh._inputs[k].kind for k in data]:
        return []  # the edit changed a column's type; tolist() cannot rebuild the same table
    a, b = t._column("rule"), fresh._column("rule")
    if repr(a.tolist()) == repr(b.tolist()) and set(a.errors or ()) == set(b.errors or ()):
        return [] if a.kind == b.kind else [f"after edits: kind {a.kind}, fresh {b.kind}"]
    return [f"after edits: row {i}: {x!r}, fresh {y!r}"
            for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())) if repr(x) != repr(y)] \
        or ["after edits: different rows failed"]


def one_round(seed: int, n: int = 60) -> tuple[bool, str]:
    """Returns (ran on the column engine, problem or '')."""
    _engine.BLOCK = (3, 10, 40, 16_384)[seed % 4]  # rows calculated at a time
    r = random.Random(seed)
    tame = r.random() < 0.7
    nulls = r.random() < (0.15 if tame else 0.5)
    source = "\n".join(["def rule(o):", *Writer(r, tame).block(1, 2, r.random() < 0.9)])
    if "return " not in source:
        source += "\n    return 1"
    fn, _ = make(source, "rule")
    data = random_data(r, n, nulls)
    results = {}
    for engine in ("columns", "python"):
        t = rr.table(data, [fn], name="t", engine=engine)
        t.link("boss", t, on="boss_id", key="row_id", back="team")
        results[engine] = (t, t._column("rule"))
    t, fast = results["columns"]
    slow = results["python"][1]
    ran_fast = t.speed().startswith("rule: fast")
    wrong = [] if fast.kind == slow.kind else [f"kinds {fast.kind} and {slow.kind}"]
    for row, o in enumerate(bare_objects(data, n)):
        try:
            truth, failed = fn(o), False
            if isinstance(truth, (Bare, list)):  # returning a record is refused on purpose
                failed = True
        except Exception as err:
            truth, failed = type(err), True
        for label, column in (("columns", fast), ("python", slow)):
            has_error = bool(column.errors) and row in column.errors
            ours = column.item(row)
            if has_error != failed:
                wrong.append(f"{label} row {row}: {ours!r}, error={has_error}; Python {truth!r}")
            elif not failed and not same(ours, truth, column.kind):
                wrong.append(f"{label} row {row}: {ours!r} ({column.kind}), Python {truth!r}")
    wrong += edits(r, t, data, fn, n)
    if wrong:
        shown = "\n".join(wrong[:4])
        return ran_fast, f"seed {seed}\n{source}\n{shown}\n({len(wrong)} wrong)"
    return ran_fast, ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore", SyntaxWarning)
    fast, bad = 0, []
    for i in range(args.programs):
        ran_fast, problem = one_round(args.seed * 10_000_000 + i)
        fast += ran_fast
        if problem:
            bad.append(problem)
            if len(bad) >= 5:
                break
    print(f"seed {args.seed}: {i + 1} programs, {fast} ran on whole columns, {len(bad)} wrong",
          f"| python {sys.version.split()[0]} numpy {np.__version__}")
    for problem in bad:
        print("-" * 60 + "\n" + problem)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
