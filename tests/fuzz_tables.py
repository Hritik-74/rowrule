"""Random linked tables, random rules between them, and random edits, forks, new and removed
rows, new columns and new rules.

After every few steps each value must equal (1) a brand-new table built from the same data
and (2) ordinary Python objects with no rowrule code involved.

    python tests/fuzz_tables.py --worlds 500 --seed 1
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import warnings

import fuzz
import numpy as np

import rowrule as rr
from rowrule import _engine

FIELDS = {
    "i": lambda r: r.choice([0, 1, 2, 7, -3, 40, 5, 9, r.randrange(1000)]),
    "f": lambda r: r.choice([0.0, 0.5, 2.0, -1.25, round(r.uniform(-50, 50), 2)]),
    "g": lambda r: r.random() < 0.5,
    "s": lambda r: r.choice(["a", "b", "", "long text"]),
}
# name of the link, table it starts from, its column, table it points at, name of the way back
LINKS = [("boss", "A", "boss_id", "A", "team"), ("b", "A", "b_id", "B", "items"),
         ("b2", "A", "b2_id", "B", "others"), ("c", "B", "c_id", "C", "bs"),
         ("first", "C", "a_id", "A", "cs")]


class World:
    """The same data and rules in two forms: rowrule tables, and plain lists."""

    def __init__(self, data, rules, tables, extra=None):
        self.data, self.rules, self.tables = data, rules, tables
        self.extra = extra or {name: [] for name in data}  # numeric columns added later


def build(data, rules, engine):
    tables = {}
    for name, columns in data.items():
        fns = [fn for owner, fn in rules.values() if owner == name]
        tables[name] = rr.table(columns, fns, name=name, engine=engine)
    for link, source, on, target, back in LINKS:
        tables[source].link(link, tables[target], on=on, key="id", back=back)
    return tables["A"].tables


def new_row(r, name, data, nulls):
    row = {k: None if r.random() < nulls else draw(r) for k, draw in FIELDS.items()}
    for _, source, on, target, _ in LINKS:
        if source == name:
            row[on] = r.choice([None, 10**6, *data.get(target, {"id": [1]})["id"]])
    for column, values in data[name].items():
        if column[0] == "n" and values:  # added later: a value of the type it already has
            row[column] = r.choice(values)
    return row


def number(r, name, extra, rules, d=2):
    """A random numeric expression for a rule on table `name`, using only earlier rules.

    `extra` has the columns that were added to each table later."""
    def rule_on(table):
        if extra.get(table) and r.random() < 0.3:
            return r.choice(extra[table])
        found = [k for k, (owner, _) in rules.items() if owner == table and k[0] == "r"]
        return r.choice(found) if found and r.random() < 0.6 else r.choice(["i", "f", "i", "g"])
    roll = r.random()
    if d <= 0 or roll < 0.25:
        return f"(o.{rule_on(name)} or 0)" if r.random() < 0.8 else f"o.{rule_on(name)}"
    if roll < 0.5:
        return (f"({number(r, name, extra, rules, d - 1)} {r.choice('+-*')} "
                f"{number(r, name, extra, rules, d - 1)})")
    out = [(link, target) for link, source, _, target, _ in LINKS if source == name]
    back = [(b, source) for _, source, _, target, b in LINKS if target == name]
    if roll < 0.72 and out:
        link, target = r.choice(out)
        return f"((o.{link}.{rule_on(target)} or 0) if o.{link} is not None else -1)"
    if roll < 0.95 and back:
        many, source = r.choice(back)
        cond = r.choice(["", " if x.g", " if x.s == 'a'", " if (x.i or 0) > 3"])
        value = f"(x.{rule_on(source)} or 0)"
        return r.choice([f"sum({value} for x in o.{many}{cond})", f"len(o.{many})",
                         f"max(({value} for x in o.{many}{cond}), default=0)"])
    return r.choice(["1", "2.5", "0", "min(o.i or 0, 3)", "round(o.f or 0, 1)"])


def make_rule(r, name, label, rules, typed=False, extra=None):
    def value():
        return number(r, name, extra or {}, rules, 0 if typed else 2)
    if label[0] == "r" and (typed or r.random() < 0.35):
        # The type of the whole column hangs on a few rows, so one edit may change every row.
        rest = r.choice(["0", "1", "True", "(o.i or 0)", value()])
        source = f"def {label}(o):\n    return 0.5 if (o.i or 0) > 100 else {rest}"
        return fuzz.make(source, label)[0]
    body = [f"    x1 = {value()}"]
    if r.random() < 0.6:
        cond = r.choice(["o.g", "o.i is None", "x1 > 2", "o.s == 'a'", "not o.f"])
        body += [f"    if {cond}:", f"        return {r.choice([value(), 'None', '0', 'x1'])}"]
    last = r.choice(["x1", value(), "x1 * 2", "1 / x1" if r.random() < 0.3 else "x1"])
    if label[0] == "t":  # text shows whether a number is 0, 0.0 or False
        linked = [f"o.{link}.{k} if o.{link} else 0" for link, source, _, target, _ in LINKS
                  for k, (owner, _) in rules.items()
                  if source == name and owner == target and k[0] == "r"]
        shown = r.choice(linked) if linked and (typed or r.random() < 0.7) else value()
        if typed:
            return fuzz.make(f"def {label}(o):\n    return f'{{{shown}}}'".replace("'a'", '"a"'),
                             label)[0]
        last = f"f'{{x1}} {{{shown}}}'".replace("'a'", '"a"')
    body.append(f"    return {last}")
    return fuzz.make(f"def {label}(o):\n" + "\n".join(body), label)[0]


class Thing:
    """A record of the plain Python model. Rules run on it directly, once per record.

    A calculated column has one type and no -0.0, as the README says. The type matters even
    for sum(), which in Python 3.12 rounds [0.1, 4] and [0.1, 4.0] in different ways.
    """

    def __init__(self, world, rules, name, row):
        self.__dict__.update(world=world, rules=rules, name=name, row=row, memo={})

    def __getattr__(self, field):
        if field.startswith("__"):
            raise AttributeError(field)
        if field not in self.memo:
            if field in self.rules and self.rules[field][0] == self.name:
                self.calculate(field)
            else:
                self.memo[field] = self.find(field), None
        value, error = self.memo[field]
        if error:
            raise error
        return value

    def calculate(self, field):
        things, out = self.world["things"][self.name], []
        for thing in things:
            try:
                out.append((self.rules[field][1](thing), None))
            except Exception as err:
                out.append((None, err))
        types = {type(value) for value, _ in out} - {type(None)}
        kind = None
        if types <= {bool, int, float} and len(types) > 1:
            kind = float if float in types else int
        for thing, (value, error) in zip(things, out):
            value = value if kind is None or value is None else kind(value)
            thing.memo[field] = value + 0.0 if type(value) is float else value, error  # no -0.0

    def find(self, field):
        data = self.world["data"]
        if field in data[self.name]:
            return data[self.name][field][self.row]
        for link, source, on, target, back in LINKS:
            if (source, link) == (self.name, field):
                key = data[source][on][self.row]
                ids = data[target]["id"]
                return self.world["things"][target][ids.index(key)] if key in ids else None
            if (target, back) == (self.name, field):
                key = data[target]["id"][self.row]
                return [t for t, k in zip(self.world["things"][source], data[source][on])
                        if k == key]
        raise AttributeError(field)


def read(table, field):
    column = table._ready(field, strict=False)
    failed = column.errors or {}
    return column.kind, [type(failed[i].error).__name__ if i in failed else v
                         for i, v in enumerate(column.tolist())]


def compare(world, r):
    """'' if everything agrees."""
    current = {n: {c: t._inputs[c].tolist() for c in t._inputs}
               for n, t in world.tables.items()}
    fresh = build(current, world.rules, "columns")
    plain = {"data": world.data}
    plain["things"] = {n: [Thing(plain, world.rules, n, i) for i in range(len(c["id"]))]
                       for n, c in world.data.items()}
    same_types = all(world.tables[n]._inputs[c].kind == fresh[n]._inputs[c].kind
                     for n in fresh for c in fresh[n]._inputs)
    for n, columns in world.data.items():
        if {c: world.tables[n]._inputs[c].tolist() for c in columns} != columns:
            return f"inputs of {n}"
    # In any order: reading one rule first must not be what brings another one up to date.
    for field, (owner, _) in r.sample(list(world.rules.items()), len(world.rules)):
        kind, ours = read(world.tables[owner], field)
        new_kind, new = read(fresh[owner], field)
        if same_types and (kind != new_kind or repr(ours) != repr(new)):
            return f"{owner}.{field}: {kind} {ours[:9]}, a fresh table {new_kind} {new[:9]}"
        for row, thing in enumerate(plain["things"][owner]):
            try:
                want = getattr(thing, field)
            except Exception as err:
                want = type(err).__name__
            if repr(ours[row]) != repr(want):
                return f"{owner}.{field} row {row}: {ours[row]!r}, plain Python {want!r}"
    return ""


def change_shape(r, w, name, step, nulls, typed, log):
    """Remove rows, or add a column or a rule."""
    t, columns, roll = w.tables[name], w.data[name], r.random()
    n = len(columns["id"])
    if roll < 0.45:
        gone = r.choice([[r.randrange(n)], [r.randrange(n)], r.sample(range(n), r.randint(1, n)),
                         list(range(n))[::3], list(range(n // 2, n))])
        log.append(f"remove {name} {gone[:9]}")
        t.remove(r.choice([gone, [i in gone for i in range(n)], [i - n for i in gone]])
                 if len(gone) > 1 else gone[0])
        for key in columns:
            columns[key] = [v for i, v in enumerate(columns[key]) if i not in gone]
    elif roll < 0.65:
        field, draw = f"n{step}", FIELDS[r.choice("if")]
        new = [None if r.random() < nulls else draw(r) for _ in range(n)]
        if r.random() < 0.2:
            t.add(**{field: new[0]})
            new = new[:1] * n
        else:
            t.add(**{field: new})
        log.append(f"add column {name}.{field} {new[:5]}")
        columns[field] = new
        w.extra[name].append(field)
    else:
        mine = [k for k, (owner, _) in w.rules.items() if owner == name]
        if mine and r.random() < 0.4:  # another function in the place of an old one
            label = r.choice(mine)
            before = dict(list(w.rules.items())[:list(w.rules).index(label)])
        else:
            label, before = f"{r.choice('rrrt')}{step}x", w.rules
        fn = make_rule(r, name, label, before, typed, w.extra)
        log.append(f"add rule {name}.{label}")
        t.add(fn)
        w.rules = {**w.rules, label: (name, fn)}


def one_round(seed: int) -> str:
    _engine.BLOCK = (3, 10, 40, 16_384)[seed // 2 % 4]  # rows calculated at a time
    r = random.Random(seed)
    typed = r.random() < 0.35  # small tables where one edit changes the type of a whole column
    nulls = 0 if typed else r.choice([0, 0, 0.15])
    data: dict = {}
    for name in "CBA":
        n = r.choice([2, 4, 8]) if typed else r.choice([1, 4, 20, 60, 120])
        data[name] = {"id": r.sample(range(1, 3 * n + 1), n)}
    for name in "ABC":
        rows = [new_row(r, name, data, nulls) for _ in data[name]["id"]]
        for key in rows[0]:
            data[name][key] = [row[key] for row in rows]
    rules: dict = {}
    for i in range(r.randint(2, 7)):
        name = r.choice("AABC")
        label = f"{r.choice('rrrt')}{i}"
        rules[label] = name, make_rule(r, name, label, rules, typed)
    worlds = [World(data, rules, build(data, rules, r.choice(["auto", "auto", "columns"])))]
    log = []
    for step in range(r.randint(5, 25)):
        w = r.choice(worlds)
        name = r.choice("AABC")
        t, columns = w.tables[name], w.data[name]
        n = len(columns["id"])
        action = r.random()
        if not n:
            action = 0.7  # nothing left to change: add rows
        if n and r.random() < 0.2:
            change_shape(r, w, name, step, nulls, typed, log)
        elif n and typed and action < 0.7:
            row, value = r.randrange(n), r.choice([0, 0, 500])
            log.append(f"set {name}.i {row} {value}")
            t.set(row, "i", value)
            columns["i"][row] = value
        elif action < 0.55:
            field = r.choice([c for c in columns if c != "id"])
            rows = r.choice([[r.randrange(n)], r.sample(range(n), r.randint(1, n)),
                             list(range(n))[::2]])
            values = [new_row(r, name, w.data, nulls)[field] for _ in rows]
            log.append(f"set {name}.{field} {rows[:5]} {values[:5]}")
            if len(rows) == 1:
                t.set(rows[0], field, values[0])
            else:
                t.set(rows, field, values)
            for row, value in zip(rows, values):
                columns[field][row] = value
        elif action < 0.62:
            field = r.choice(["i", "f", "s", "g"])
            columns[field] = [FIELDS[field](r) for _ in range(n)]
            log.append(f"replace {name}.{field}")
            t[field] = columns[field]
        elif action < 0.68:
            row, key = r.randrange(n), 5000 + step
            log.append(f"key {name} {row} {key}")
            t.set(row, "id", key)
            columns["id"][row] = key
        elif action < 0.74:
            rows = [{"id": 9000 + step * 10 + k, **new_row(r, name, w.data, nulls)}
                    for k in range(r.randint(1, 3))]
            log.append(f"append {name} {rows}")
            t.append(rows if len(rows) > 1 else rows[0])
            for row in rows:
                for key in columns:
                    columns[key].append(row.get(key))
        elif action < 0.84 and len(worlds) < 4:
            if r.random() < 0.6:  # a fork must also update what was calculated before it
                for k, (owner, _) in w.rules.items():
                    read(w.tables[owner], k)
            changed = dict(w.rules)
            swap = {}
            mine = [k for k, (owner, _) in w.rules.items() if owner == name]
            if mine and r.random() < 0.75:
                k = r.choice(mine)
                before = dict(list(w.rules.items())[:list(w.rules).index(k)])
                swap[k] = make_rule(r, name, k, before, extra=w.extra)
                changed[k] = name, swap[k]
            log.append(f"fork {name} {list(swap)}")
            worlds.append(World(copy.deepcopy(w.data), changed, t.fork(**swap).tables,
                                copy.deepcopy(w.extra)))
            if problem := compare(worlds[-1], r) or compare(w, r):
                return f"seed {seed}, step {step}: {problem}\n" + "\n".join(log)
        else:
            k = r.choice(list(w.rules))
            read(w.tables[w.rules[k][0]], k)
            log.append(f"read {k}")
        if r.random() < (0.7 if typed else 0.15):
            for w in worlds:
                if problem := compare(w, r):
                    return f"seed {seed}, step {step}: {problem}\n" + "\n".join(log)
    for w in worlds:
        if problem := compare(w, r):
            return f"seed {seed}, end: {problem}\n" + "\n".join(log)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    bad = []
    for i in range(args.worlds):
        if problem := one_round(args.seed * 10_000_000 + i):
            bad.append(problem)
            if len(bad) >= 3:
                break
    print(f"seed {args.seed}: {i + 1} worlds, {len(bad)} wrong | python "
          f"{sys.version.split()[0]} numpy {np.__version__}")
    for problem in bad:
        print("-" * 60 + "\n" + problem[:1500])
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
