"""Random rules that read and change lists and dicts in cells, against plain Python.

In plain Python here, every row is made anew for each call, so what a rule does to a list can
never reach another row, another rule or the table.

    python tests/fuzz_lists.py --programs 2000 --seed 1
"""

import argparse
import copy
import linecache
import random
import sys
import types
import warnings

import rowrule as rr

HELPERS = '''
def take(items):
    return items.pop()

def grow(items, v=1):
    items.append(v)
    return len(items)

def look(o):
    try:
        o.a.append(100)
        return o.a[-1] + o.n
    except TypeError:
        return -1

def touch(o):
    try:
        return len(o.a)
    except Exception:
        return -7

def clean(o):
    return o.n * 2

def spoil(pair):
    pair.append(1)
    return len(pair)
'''
STEPS = [
    "{v} = o.a.pop()", "o.a.sort()", "{v} = sorted(o.a)[0]", "{v} = len(o.a)", "{v} = sum(o.a)",
    "{v} = o.d['tags'].pop(0)", "o.d['k'] = o.n", "{v} = o.d['k']", "{v} = o.d.get('k', 0)",
    "{v} = take(o.a)", "{v} = grow(o.a, o.n)", "{v} = grow(o.d['tags'])", "{v} = look(o)",
    "{v} = touch(o)", "{v} = clean(o)", "{v} = o.c.w.pop()", "{v} = len(o.c.w)",
    "o.c.w.append(o.n)", "{v} = o.a[0]", "{v} = o.a[-1]", "t = o.a; t += [o.n]; {v} = len(o.a)",
    "{v} = list(o.a).pop()", "{v} = o.d['tags'].count(1)", "{v} = max(o.pairs, key=spoil)[0]",
    "{v} = max(o.pairs, key=len)[0]", "{v} = len(o.pairs[0])", "{v} = o.d.pop('k')",
    "{v} = o.d.setdefault('z', 4)", "{v} = 1 if o.n in o.a else 0", "{v} = o.a.index(o.a[0])",
    "{v} = len(o.a + [1])", "{v} = take(o.c.w) if o.n > 3 else 0",
    "{v} = sum(x.n for x in o.c.os)", "{v} = sum(len(x.a) for x in o.c.os)",
    "{v} = sum(grow(x.a) for x in o.c.os)", "for q in o.a: {v} = q", "o.a[0] = 9", "del o.a[0]",
    "{v} = int(o.s)", "{v} = len(o.m or [])", "{v} = grow(o.m)", "{v} = o.r[0]", "o.r.append(5)",
    "{v} = len(o.r)", "{v} = o.r.pop()"]


class Row:
    """A row as an ordinary object: links are followed once, and what was read stays the same."""

    def __init__(self, world, table, row, seen):
        self.__dict__.update(_world=world, _table=table, _row=row, _seen=seen)
        seen[table, row] = self
        self.__dict__.update(copy.deepcopy({k: v[row] for k, v in world.data[table].items()}))

    def other(self, table, row):
        return self._seen.get((table, row)) or Row(self._world, table, row, self._seen)

    def __getattr__(self, name):
        world, data = self._world, self._world.data
        if name == "c" and self._table == "o":
            value = self.other("c", data["c"]["id"].index(data["o"]["cid"][self._row]))
        elif name == "os" and self._table == "c":
            value = [self.other("o", i) for i, c in enumerate(data["o"]["cid"])
                     if c == data["c"]["id"][self._row]]
        elif name == "r" and self._table == "o":
            value = world.call("r", self._row)  # another rule: it gets rows of its own
        else:
            raise AttributeError(name)
        self.__dict__[name] = value
        return value


def make(rng, n):
    def few():
        return [rng.randint(0, 5) for _ in range(rng.randint(rng.random() < .9, 4))]

    return types.SimpleNamespace(data={
        "o": {"n": [rng.randint(0, 6) for _ in range(n)], "a": [few() for _ in range(n)],
              "d": [{"k": rng.randint(0, 5), "tags": few()} for _ in range(n)],
              "pairs": [[few(), few()] for _ in range(n)],
              "s": ["7" if rng.random() < .99 else "x" for _ in range(n)],
              "m": [rng.choice([few(), few(), None, 3]) for _ in range(n)],
              "cid": [rng.randint(0, 4) for _ in range(n)]},
        "c": {"id": list(range(5)), "w": [few() for _ in range(5)]}})


def program(rng, name):
    lines = [f"def {name}(o):", "    x = y = 0"]
    for _ in range(rng.randint(1, 5)):
        step = rng.choice(STEPS if name == "f" else [s for s in STEPS if "o.r" not in s])
        step = step.format(v=rng.choice("xy"))
        pad = "    "
        if rng.random() < .3 and not step.startswith("for"):
            lines.append(f"    if o.n > {rng.randint(0, 5)}:")
            pad = "        "
        lines += [pad + part for part in step.split("; ")]
    if name == "r":
        return [*lines, rng.choice(["    return [x, y]", "    return o.a",
                                    "    return o.d['tags']"])]
    return [*lines, rng.choice(["    return x + y", "    return x * 10 + y + o.n", "    return x",
                                "    return x - y if o.n > 2 else y"])]


def outcome(fn):
    try:
        return repr(fn())
    except Exception as err:
        return type(err).__name__


def run(seed):
    """One random table with two rules. Returns what was wrong, and how the rule ran."""
    rng = random.Random(seed)
    text = "\n".join([HELPERS, *program(rng, "r"), "", *program(rng, "f"), ""])
    name = f"<fuzz_lists {seed}>"
    linecache.cache[name] = (len(text), None, text.splitlines(True), name)
    space = {"__name__": "rules_of_the_user"}
    exec(compile(text, name, "exec"), space)
    n = rng.choice([4, 60, 60, 80])
    world = make(rng, n)
    world.call = lambda rule, row: space[rule](Row(world, "o", row, {}))
    before = copy.deepcopy(world.data)
    t = rr.table(world.data["o"], [space["r"], space["f"]], name="o",
                 engine=rng.choice(["auto", "columns"]))
    c = rr.table(world.data["c"], name="c")
    t.link("c", c, on="cid", key="id", back="os")
    wrong = []

    def compare(where):
        for rule in rng.sample(["r", "f"], 2):
            failed, column = t.errors(rule), t._column(rule)
            for row in range(n):
                mine = type(failed[row]).__name__ if row in failed else repr(column.item(row))
                right = outcome(lambda rule=rule, row=row: world.call(rule, row))
                if mine != right and not same_number(mine, right):
                    wrong.append(f"{where}, {rule}, row {row}: rowrule {mine}, Python {right}")
        for table, mine in (("o", t), ("c", c)):
            for column, values in before[table].items():
                if mine._inputs[column].tolist() != values:
                    wrong.append(f"{where}: the input {table}.{column} was changed")

    compare("first")
    for row in rng.sample(range(n), 2):
        outcome(lambda row=row: str(t.why(row, "f")))
    trial = t.fork()
    outcome(lambda: trial["f"])
    new = [rng.randint(0, 9), 1]
    world.data["o"]["a"][1] = before["o"]["a"][1] = new
    t.set([1], "a", [new])
    compare("after why, fork and set")
    if not t.check(rows=20):
        wrong.append(f"check(): {t.check(rows=20)!r}")
    return [f"seed {seed}: {w}\n{text[len(HELPERS):]}" for w in wrong[:1]], t._notes.get("f")


def same_number(a, b):
    """A column has one type, so True can be 1 and 2 can be 2.0."""
    try:
        return float(a) == float(b)
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    bad, fast = [], 0
    for i in range(args.programs):
        wrong, note = run(args.seed * 1_000_003 + i)
        bad += wrong
        fast += note in ("", "partly")
    print("\n\n".join(bad[:4]))
    print(f"seed {args.seed}: {args.programs} programs, {fast} ran on whole columns, "
          f"{len(bad)} wrong | python {sys.version.split()[0]}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
