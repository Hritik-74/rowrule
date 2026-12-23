"""Explain one value by running its rule once more on one record, with a watcher added.

Nothing is recorded during normal calculation, so explanations cost nothing until asked for.
"""

from __future__ import annotations

import ast
import copy
import datetime
import decimal
import re
from typing import TYPE_CHECKING, Any

from ._columns import own
from ._records import Record, Records, View
from ._source import TOO_DEEP

if TYPE_CHECKING:
    from ._source import Rule
    from ._table import Table

_SHOWN = 6  # reads through one `sum(... for ...)` that are printed before "and 994 more"
_DEEP = 300  # rules below each other that are printed: every level needs some of Python's stack
_STEPS = 60  # a rule with a loop could take millions of steps
_SIMPLE = (bool, int, float, str, decimal.Decimal, datetime.date, datetime.timedelta)
_SIGNS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
          ast.In: "in", ast.NotIn: "not in"}


_TOTALS = (min, max, sum, len)
_TOTAL_NAMES = {fn.__name__ for fn in _TOTALS}


class Why:
    """One value and the reasons for it. Print it, or use the attributes.

    Attributes:
        field: for example "payable", "customer.years" for a value from a linked table, or
            "orders[17].total" for row 17 of the table behind `orders`.
        value: the value.
        kind: "input" for your data, "rule" for a calculated value, "constant" for a global
            value such as RATE, or "link" for a row of another table (its value is the row
            number, or None if no row matched).
        table, row, label: where the value is. The label is the pandas index label, or the row
            number for a table without one.
        steps: what the rule did, in order: conditions, variables and the line that returned.
        reads: a Why for every value the rule looked at.
    """

    def __init__(self, field: str, value: Any, kind: str, table: str | None = None,
                 row: int | None = None, label: Any = None):
        self.field, self.kind = field, kind
        self.value = value if kind == "constant" else own([value])[0]
        self.table, self.row, self.label = table, row, label
        self._shown, self._note = _text(value), "  (constant)" if kind == "constant" else ""
        self.steps: list[str] = []
        self.reads: list[Why] = []
        self._alike = ""  # "orders.total" for every orders[...].total

    def to_dict(self) -> dict[str, Any]:
        """Plain data for logs. With dates inside, use json.dumps(..., default=str).

        A value that is used twice is explained once; after that it has "repeated": True.
        In a chain of more than 300 rules, the last one that is explained has "cut": True.
        """
        return self._dict(set())

    def _dict(self, seen: set[int], depth: int = 0) -> dict[str, Any]:
        out: dict[str, Any] = {"field": self.field, "value": self.value, "kind": self.kind}
        if self.kind != "constant":
            out.update(table=self.table, row=self.row, label=self.label)
        if id(self) in seen:
            out["repeated"] = True
        elif self.kind == "rule" and depth > _DEEP:
            out["cut"] = True
        elif self.kind == "rule":
            seen.add(id(self))
            out["steps"] = list(self.steps)
            out["reads"] = [r._dict(seen, depth + 1) for r in self.reads]
        return out

    def __str__(self) -> str:
        return "\n".join(self._lines(0, set()))

    __repr__ = __str__

    def _lines(self, depth: int, shown: set[int], short: bool = False) -> list[str]:
        pad = "    " * depth
        head = f"{pad}{printable(self.field)} = {self._shown}{self._note}"
        if self.kind != "rule" or short:
            return [head]
        if id(self) in shown:
            return [f"{head}  (explained above)"]
        if depth > _DEEP:
            return [f"{head}  (use why() on this one to see more)"]
        shown.add(id(self))
        out = [head, *(f"{pad}  | {step}" for step in self.steps)]
        alike: dict[str, int] = {}
        for read in self.reads:
            kind = read._alike
            if not kind:
                out += read._lines(depth + 1, shown)
                continue
            # Many rows behind one link: explain the first, list a few, count the rest.
            alike[kind] = alike.get(kind, 0) + 1
            if alike[kind] <= _SHOWN:
                out += read._lines(depth + 1, shown, short=alike[kind] > 1)
        for kind, count in alike.items():
            if count > _SHOWN:
                out.append(f"{pad}    ... and {count - _SHOWN} more like {printable(kind)}")
        return out


class _Watcher(View):
    """A view that writes down every field a rule reads, under the name the rule used."""

    log: list
    places: dict

    def step(self, kind: str, link: Any) -> View:
        view = super().step(kind, link)
        assert isinstance(view, _Watcher)
        view.log, view.places, view.direct = self.log, self.places, {}
        return view

    def get(self, name: str, row: int) -> Any:
        prefix = self.places.get((self.path, row), "")
        try:
            value = super().get(name, row)
        except Exception:
            self.log.append((prefix + name, self.table, row, name, "?"))
            raise
        if isinstance(value, Record):
            self.places[value.__rr_view__.path, value.__rr_row__] = f"{prefix}{name}."
        if isinstance(value, Records):
            for child in value._rows:
                self.places[value._view.path, child] = f"{prefix}{name}[{child}]."
        else:
            self.log.append((prefix + name, self.table, row, name, value))
        return value


def _watch(table: Table) -> _Watcher:
    watcher = _Watcher(table, (), lambda *a: None, False)
    watcher.log, watcher.places, watcher.direct = [], {}, {}
    return watcher


def fail_again(table: Table, row: int, field: str) -> tuple[list[str], BaseException | None]:
    """Run a failing rule once more: what it had looked at (the latest last), and the exception
    with a fresh traceback, which starts at the rule itself."""
    watcher, fn, error = _watch(table), table._rules[field].fn, None
    try:
        fn(Record(watcher, row))
    except Exception as err:
        step = err.__traceback__
        while step is not None and step.tb_frame.f_code is not fn.__code__:
            step = step.tb_next
        error = err.with_traceback(step)
    seen = {}
    for label, where, at, name, value in watcher.log:
        if not isinstance(value, Record):
            seen[label] = f"{printable(label)}={value_text(value)}"
            if value is None and _is_link(where, name):
                seen[label] += f" ({_absent(where, at, name)})"
    return list(seen.values()), error


def _is_link(table: Table, name: str) -> bool:
    return (table._name, name) in table._group.links


def _key(table: Table, row: int, name: str) -> tuple[Any, list, str]:
    plan = table._group.links[table._name, name]
    values = [table._column(on).item(row) for on in plan.on]
    shown = [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]
    return plan, values, ", ".join(f"{k}={_text(v)}" for k, v in zip(plan.key, shown))


def _absent(table: Table, row: int, name: str) -> str:
    """Why `o.customer` is None."""
    plan, values, wanted = _key(table, row, name)
    gone = [on for on, value in zip(plan.on, values) if value is None]
    return f"{gone[0]} is missing" if gone else f"no {plan.target} row has {wanted}"


def explain(table: Table, row: int, field: str) -> Why:
    """Walks the rules with its own stack, so a long chain of rules cannot overflow Python's."""
    done: dict[tuple, Why] = {}
    ready: dict[Rule, tuple] = {}  # preparing a rule takes longer than running it
    top = _start(table, row, field, field, done)
    todo = [(top, table, row, field)]
    while todo:
        why, where, at, name = todo.pop()
        if why.kind != "rule":
            continue
        for label, *place in _run_once(where, at, name, why, ready):
            known = (place[0]._name, *place[1:], label) in done
            read = _start(*place, label, done)
            why.reads.append(read)
            if not known:
                todo.append((read, *place))
    if _is_labelled(table, row):
        top._note = f"  (row {row}, index label {_text(table._index_label(row))})"
    return top


def _start(table: Table, row: int, field: str, label: str, done: dict) -> Why:
    key = (table._name, row, field, label)
    if key in done:
        return done[key]
    if _is_link(table, field):
        why = _start_link(table, row, field, label)
    else:
        column = table._column(field)
        why = Why(label, column.item(row), "input" if field in table._inputs else "rule",
                  table._name, row, table._index_label(row))
        if column.errors and row in column.errors:
            error = column.errors[row].error
            why._shown = f"failed with {error_text(error)}"
        elif label[:-len(field)].endswith("].") and _is_labelled(table, row):
            why._note = f"  (index label {_text(why.label)})"
    if "[" in label[:-len(field)]:
        why._alike = re.sub(r"\[\d+\]", "", label[:-len(field)]) + field
    done[key] = why
    return why


def _is_labelled(table: Table, row: int) -> bool:
    label = table._index_label(row)
    return type(label) is not int or label != row


def _start_link(table: Table, row: int, field: str, label: str) -> Why:
    """Which row of the other table `o.customer` is, or why there is none."""
    plan, _, wanted = _key(table, row, field)
    at = int(plan.get(table._group).index[row])
    if at < 0:
        why = Why(label, None, "link", plan.target)
        why._note = f"  ({_absent(table, row, field)})"
        return why
    target = table._group.tables[plan.target]
    why = Why(label, at, "link", plan.target, at, target._index_label(at))
    why._shown, why._note = _place(target, at), f"  ({wanted})"
    return why


def _place(table: Table, row: int) -> str:
    label = f", index label {_text(table._index_label(row))}" if _is_labelled(table, row) else ""
    return f"{table._name} row {row}{label}"


def _run_once(table: Table, row: int, field: str, why: Why, ready: dict) -> list[tuple]:
    """Run the rule, fill in `why.steps`, and return what it read, without repeats."""
    watcher, rule = _watch(table), table._rules[field]
    if rule not in ready:
        steps: list[str] = []
        constants: dict[str, Any] = {}
        fn, unknown = rule.fn, rule.slow
        if rule.tree is not None:
            try:
                fn, unknown = _watched(rule, steps, constants), None
            except RecursionError:
                unknown = TOO_DEEP
        ready[rule] = fn, steps, constants, unknown
    fn, steps, constants, unknown = ready[rule]
    steps.clear()
    constants.clear()
    try:
        fn(Record(watcher, row))
    except Exception:
        if row not in (table._column(field).errors or ()):
            raise
        # Otherwise the rule that read this value caught the error, and the value says "failed".
    why.steps += steps
    if unknown:
        why.steps.append(f"(steps are not shown: {unknown})")
    if len(why.steps) > _STEPS:
        why.steps[_STEPS:] = [f"... and {len(why.steps) - _STEPS} more steps"]
    why.reads += [Why(name, value, "constant") for name, value in constants.items()]
    return list({label: (label, where, at, name) for label, where, at, name, _ in watcher.log
                 if name in where.fields or _is_link(where, name)}.values())


def _text(value: Any) -> str:
    """A value for people: 2026-11-07 01:41:00 rather than datetime.datetime(2026, 11, ...)."""
    if isinstance(value, (datetime.date, datetime.time, datetime.timedelta)):
        return str(value)
    if isinstance(value, Record):
        return _place(value.__rr_view__.table, value.__rr_row__)
    if isinstance(value, Records):
        return f"{len(value)} rows of {value._view.table._name}"
    return value_text(value)


def value_text(value: Any) -> str:
    """repr(value). Python refuses that for a number of 5,000 digits, and for a list that is
    nested very deeply, and a message about the value must not fail because of it."""
    try:
        return repr(value)
    except Exception as err:
        return f"<{type(value).__name__} that cannot be shown: {type(err).__name__}>"


def error_text(error: BaseException) -> str:
    """In one line. The text can hold a cell with line breaks, and then what comes after them
    would look like another line of the explanation."""
    try:
        text = str(error)
    except Exception:
        text = "(it has no text)"
    return f"{type(error).__name__}: {printable(text)}"


def printable(text: str) -> str:
    """The text with line breaks and other control characters written as \\n, \\x1b and so on."""
    return text if text.isprintable() else "".join(
        c if c.isprintable() else repr(c)[1:-1] for c in text)


def _short(value: Any) -> str:
    text = _text(value)
    return text if len(text) <= 60 else f"{text[:57]}..."


def _copied(tree: ast.FunctionDef) -> ast.FunctionDef:
    """copy.deepcopy(tree), which needs too much of Python's stack for a rule with 200 `elif`s."""
    top = copy.copy(tree)
    todo: list[ast.AST] = [top]
    while todo:
        node = todo.pop()
        for name, value in list(ast.iter_fields(node)):
            if isinstance(value, ast.AST):
                value = copy.copy(value)
                todo.append(value)
            elif isinstance(value, list):
                value = [copy.copy(v) if isinstance(v, ast.AST) else v for v in value]
                todo += [v for v in value if isinstance(v, ast.AST)]
            setattr(node, name, value)
    return top


def _watched(rule: Rule, steps: list[str], constants: dict[str, Any]) -> Any:
    """The same function, reporting conditions, variables, constants and what it returns."""
    texts: list[str] = []
    # A condition can hold another one: `a > (1 if b > 2 else 3)`. Each has its own list.
    facts: list[list[str]] = []  # the comparisons inside each condition being tested
    operands: list[list[str]] = []
    totals: list[str] = []  # what min, max, sum and len gave inside the current line

    def with_totals(text: str) -> str:
        found = f"  ({', '.join(totals)})" if totals else ""
        totals.clear()
        return text + found

    def begin(kind: str) -> int:
        """Runs before the condition or comparison. An exception may have left lists behind,
        so the matching end goes back to this depth."""
        lists = facts if kind == "if" else operands
        lists.append([])
        return len(lists) - 1

    def test(depth: int, at: int, value: Any) -> Any:
        found = f"  ({', '.join(facts[depth])})" if facts[depth] else ""
        del facts[depth:]
        steps.append(f"{texts[at]}  -> {'yes' if value else 'no'}{found}")
        return value

    def part(at: int, value: Any) -> Any:
        """One part of a condition such as `a and not b`: each needs its own yes or no."""
        facts[-1].append(f"{texts[at]}: {'yes' if value else 'no'}")
        return value

    def compared(depth: int, signs: str, alone: bool, value: Any) -> Any:
        """A comparison: show the numbers, not the names."""
        seen, each = operands[depth], signs.split()
        del operands[depth:]
        if len(seen) == len(each) + 1:  # a < b < c stops early if a < b is false
            text = "".join(f"{v} {s.replace('_', ' ')} " for v, s in zip(seen, each)) + seen[-1]
            if each == ["!="] and not value:  # "'paid' != 'paid': no" takes a second look
                facts[-1].append(f"{seen[0]} and {seen[1]} are equal" if alone
                                 else f"{text}: no, they are equal")
            else:
                facts[-1].append(text if alone else f"{text}: {'yes' if value else 'no'}")
        return value

    def operand(value: Any) -> Any:
        operands[-1].append(_short(value))
        return value

    def constant(name: str, value: Any) -> Any:
        if isinstance(value, _SIMPLE):
            constants[name] = value
        return value

    def assigned(at: int, value: Any) -> None:
        steps.append(with_totals(f"{texts[at]}  -> {_short(value)}"))

    def result(at: int, value: Any) -> Any:
        steps.append(with_totals(texts[at]))
        return value

    def called(at: int, fn: Any, *args: Any, **named: Any) -> Any:
        """min, max, sum or len: show the amount before a cap, and by how much it was cut."""
        value = fn(*args, **named)
        if len(args) > 1 and not named and (fn is min or fn is max):
            totals.append(f"{fn.__name__}({', '.join(map(_short, args))}) = {_short(value)}")
        elif any(fn is known for known in _TOTALS):
            totals.append(f"{texts[at]} = {_short(value)}")
        return value

    def item(name: str, box: Any, key: Any) -> Any:
        """RATES["A"]"""
        value = box[key]
        if isinstance(box, (dict, list, tuple)) and isinstance(value, _SIMPLE):
            constants[f"{name}[{_text(key)}]"] = value
        return value

    def get(name: str, box: Any, key: Any, *other: Any) -> Any:
        """RATES.get("A", 0)"""
        value = box.get(key, *other)
        if isinstance(box, dict) and isinstance(value, _SIMPLE):
            shown = f"{name}[{_text(key)}]" if key in box else f"{name}.get({_text(key)})"
            constants[shown] = value
        return value

    tools = {"_rowrule_test": test, "_rowrule_part": part, "_rowrule_operand": operand,
             "_rowrule_begin": begin, "_rowrule_compared": compared,
             "_rowrule_clear": totals.clear,
             "_rowrule_constant": constant, "_rowrule_assigned": assigned,
             "_rowrule_return": result, "_rowrule_called": called, "_rowrule_item": item,
             "_rowrule_get": get}

    def call(name: str, value: ast.expr, *first: Any) -> ast.expr:
        args = [*(ast.Constant(f) for f in first), value]
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), args, []), value)

    def replaced(name: str, node: ast.AST, *args: ast.expr) -> ast.Call:
        return ast.copy_location(ast.Call(ast.Name(name, ast.Load()), list(args), []), node)

    def begun(kind: str) -> ast.expr:
        return ast.Call(ast.Name("_rowrule_begin", ast.Load()), [ast.Constant(kind)], [])

    def text_at(text: str) -> int:
        texts.append(text)
        return len(texts) - 1

    class Rewrite(ast.NodeTransformer):
        quiet = 0  # inside a comprehension, steps would repeat once per item
        testing = 0  # a condition shows its own numbers
        whole: Any = None  # `return sum(...)`: the value itself says what the sum is

        def condition(self, node: Any) -> Any:
            if self.quiet:
                return self.generic_visit(node)
            at = text_at(f"if {rule.text(node.test)}")
            alone = not isinstance(node.test, (ast.BoolOp, ast.UnaryOp))
            self.testing += 1
            node.test = self.parts(node.test, alone)
            self.testing -= 1
            for name in ("body", "orelse"):
                old = getattr(node, name)
                setattr(node, name, self.statements(old) if isinstance(old, list)
                        else self.visit(old))
            node.test = replaced("_rowrule_test", node.test, begun("if"), ast.Constant(at),
                                 node.test)
            return node

        visit_If = visit_IfExp = condition

        def statements(self, body: list) -> list:
            out: list = []
            for node in body:
                new = self.visit(node)
                out += new if isinstance(new, list) else [new]
            return out

        def parts(self, node: ast.expr, alone: bool) -> ast.expr:
            """Split `a > 1 and not b` so that each part reports its own outcome."""
            if isinstance(node, ast.BoolOp):
                node.values = [self.parts(v, alone) for v in node.values]
                return node
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                node.operand = self.parts(node.operand, alone)
                return node
            if isinstance(node, ast.Compare) and all(type(o) in _SIGNS for o in node.ops):
                signs = " ".join(_SIGNS[type(o)].replace(" ", "_") for o in node.ops)
                node.left = call("_rowrule_operand", self.visit(node.left))
                node.comparators = [call("_rowrule_operand", self.visit(c))
                                    for c in node.comparators]
                return replaced("_rowrule_compared", node, begun("compare"), ast.Constant(signs),
                                ast.Constant(alone), node)
            if alone:
                return self.visit(node)
            at = text_at(rule.text(node))
            return call("_rowrule_part", self.visit(node), at)

        def visit_Return(self, node: ast.Return) -> ast.AST:
            at, self.whole = text_at(rule.text(node)), node.value
            value = ast.copy_location(ast.Constant(None), node) if node.value is None \
                else self.visit(node.value)
            node.value = call("_rowrule_return", value, at)
            return node

        def assignment(self, node: Any) -> Any:
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            text, self.whole = rule.text(node), node.value
            self.generic_visit(node)
            if not isinstance(target, ast.Name) or node.value is None:
                return node
            after = call("_rowrule_assigned", ast.copy_location(
                ast.Name(target.id, ast.Load()), node), text_at(text))
            return [node, ast.copy_location(ast.Expr(after), node)]

        visit_Assign = visit_AugAssign = visit_AnnAssign = assignment

        def visit_For(self, node: ast.For) -> ast.AST:
            text = f"for {rule.text(node.target)} in {rule.text(node.iter)}"
            self.generic_visit(node)
            if isinstance(node.target, ast.Name):
                now = call("_rowrule_assigned", ast.copy_location(
                    ast.Name(node.target.id, ast.Load()), node), text_at(text))
                node.body.insert(0, ast.copy_location(ast.Expr(now), node))
            return node

        def visit_While(self, node: ast.While) -> ast.AST:
            self.testing += 1
            node.test = self.visit(node.test)
            self.testing -= 1
            node.body, node.orelse = self.statements(node.body), self.statements(node.orelse)
            return node

        def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
            self.generic_visit(node)  # what a failed line had added up is not for the next line
            node.body.insert(0, ast.copy_location(ast.Expr(replaced("_rowrule_clear", node)), node))
            return node

        def is_global(self, node: ast.expr) -> bool:
            return isinstance(node, ast.Name) and node.id not in rule.locals and not self.quiet

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            known = self.is_global(node.value) and isinstance(node.ctx, ast.Load) \
                and not any(isinstance(n, ast.Slice) for n in ast.walk(node.slice))
            name = node.value.id if known else ""
            self.generic_visit(node)
            return replaced("_rowrule_item", node, ast.Constant(name), node.value, node.slice) \
                if known else node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            fn, whole = node.func, node is self.whole
            plain = not node.keywords and not any(isinstance(a, ast.Starred) for a in node.args)
            if isinstance(fn, ast.Attribute) and fn.attr == "get" and self.is_global(fn.value) \
                    and plain and len(node.args) in (1, 2):
                name = fn.value.id
                self.generic_visit(node)
                return replaced("_rowrule_get", node, ast.Constant(name), fn.value, *node.args)
            if self.testing or not self.is_global(fn) or fn.id not in _TOTAL_NAMES \
                    or whole and len(node.args) == 1:
                return self.generic_visit(node)
            text = rule.text(node)
            at = text_at(text if len(text) <= 40 else f"{fn.id}(...)")
            self.generic_visit(node)
            new = replaced("_rowrule_called", node, ast.Constant(at), node.func, *node.args)
            new.keywords = node.keywords
            return new

        def visit_Name(self, node: ast.Name) -> ast.AST:
            if isinstance(node.ctx, ast.Load) and node.id not in rule.locals and not self.quiet:
                return call("_rowrule_constant", node, node.id)
            return node

        def comprehension(self, node: Any) -> Any:
            self.quiet += 1
            self.generic_visit(node)
            self.quiet -= 1
            return node

        visit_GeneratorExp = visit_ListComp = visit_SetComp = visit_DictComp = comprehension

        def untouched(self, node: Any) -> Any:
            return node  # helpers defined inside the rule keep their own returns

        visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = untouched
        visit_Match = visit_Global = visit_Nonlocal = visit_arg = untouched

    assert rule.tree is not None
    tree = _copied(rule.tree)
    tree.body = Rewrite().statements(tree.body)
    return rule.rebuild(tree, tools)
