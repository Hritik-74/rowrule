"""Read a rule's source code, and prove it is the code Python really runs.

The column engine works from source. Source can lie: a file may have been edited after
import, or a decorator may have replaced the function. So the source is compiled again
and the bytecode is compared. If anything differs, the rule simply runs row by row.
"""

from __future__ import annotations
import __future__

import ast
import collections
import datetime
import decimal
import dis
import fractions
import functools
import inspect
import linecache
import os
import sys
import sysconfig
import types
from collections.abc import Callable
from typing import Any

import numpy as np

_SIMPLE = (bool, int, float, complex, str, bytes, decimal.Decimal, fractions.Fraction,
           datetime.date, datetime.time, datetime.timedelta, type(None))
_FUTURE = 0
for _name in __future__.all_feature_names:
    _FUTURE |= getattr(__future__, _name).compiler_flag

_STATEMENTS = (ast.Return, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.Expr,
               ast.Pass, ast.Raise)
_WORDS = {
    ast.For: "a `for` loop", ast.While: "a `while` loop", ast.Try: "`try`", ast.With: "`with`",
    ast.FunctionDef: "a nested function", ast.ClassDef: "a nested class",
    ast.Match: "`match`", ast.Assert: "`assert`", ast.Import: "`import`",
    ast.ImportFrom: "`import`", ast.Global: "`global`", ast.Nonlocal: "`nonlocal`",
    ast.Delete: "`del`", ast.Lambda: "a `lambda`", ast.DictComp: "a dict comprehension",
    ast.SetComp: "a set comprehension", ast.NamedExpr: "`:=`", ast.Starred: "`*` unpacking",
}


class Rule:
    """A user's function plus what we learned from its source."""

    def __init__(self, fn: Callable[[Any], Any]):
        _validate(fn)
        self.fn, self.code = fn, fn.__code__
        self.name: str = fn.__name__
        self.param = fn.__code__.co_varnames[0]
        self.locals = set(fn.__code__.co_varnames) | set(fn.__code__.co_cellvars)
        self.tree: ast.FunctionDef | None = None
        self.slow: str | None = None  # why the column engine cannot be used
        try:
            self.tree, self.lines = _verified_tree(fn)
        except _NoSource as err:
            self.slow = str(err)
        except RecursionError:
            self.slow = TOO_DEEP
        else:
            self.slow = _unsupported(self.tree)
            self._refuse_identity()
            if not any(isinstance(n, ast.Raise) or (isinstance(n, ast.Return) and n.value)
                       for n in ast.walk(self.tree)):
                raise TypeError(f"rule {self.name!r} never returns a value. "
                                "Is a `return` missing?")

    def _refuse_identity(self) -> None:
        """`x is not o`: a record is made anew each time it is read, so `is` means nothing."""
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                if any(isinstance(sign, (ast.Is, ast.IsNot)) for sign in node.ops) \
                        and any(isinstance(s, ast.Name) and s.id == self.param for s in sides) \
                        and not any(isinstance(s, ast.Constant) for s in sides):
                    raise TypeError(f"rule {self.name!r}, line {node.lineno}: compare records with "
                                    "== or !=, not with `is`")

    @functools.cached_property
    def reads(self) -> tuple[str, ...]:
        """Every name this rule could read from a record, its own or a linked one."""
        return _attribute_names(self.fn.__code__)

    @functools.cached_property
    def own_fields(self) -> list[str]:
        """The names in `o.name`, where `o` is certainly the rule's own record."""
        if self.tree is None or any(isinstance(n, ast.Name) and n.id == self.param
                                    and not isinstance(n.ctx, ast.Load)
                                    for n in ast.walk(self.tree)):
            return []
        return list(dict.fromkeys(
            n.attr for n in ast.walk(self.tree)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == self.param and not n.attr.startswith("__")))

    def resolve(self, name: str) -> Any:
        """A global, enclosing-scope or built-in name, exactly as Python would find it."""
        fn = self.fn
        if name in fn.__code__.co_freevars:
            return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents
        if name in fn.__globals__:
            return fn.__globals__[name]
        builtins = fn.__globals__.get("__builtins__", {})
        builtins = builtins if isinstance(builtins, dict) else vars(builtins)
        if name in builtins:
            return builtins[name]
        raise NameError(f"name {name!r} is not defined")

    def outside(self) -> list[tuple]:
        """Every value from outside that the rule and its helpers use, as it is now."""
        return _Outside(self.fn).found

    def refresh(self) -> None:
        """Read the source again if a reloader gave the function new code."""
        if self.fn.__code__ is not self.code:
            new = Rule(self.fn)
            new.name = self.name
            self.__dict__ = new.__dict__  # in one step: a fork in another thread has this rule too

    def text(self, node: ast.AST) -> str:
        """Source of a node on one line, as the user wrote it if it was on one line there."""
        plain = ast.unparse(node)
        if node.lineno == node.end_lineno:
            line = self.lines[node.lineno - 1].encode()
            try:
                written = line[node.col_offset:node.end_col_offset].decode()
                if ast.unparse(ast.parse(written)) == plain:
                    return written
            except (SyntaxError, ValueError):
                pass
        return plain

    def rebuild(self, tree: ast.FunctionDef, extra: dict[str, Any]) -> Callable:
        """The same function with a changed body. `extra` names are visible only to it."""
        code = _compile(tree, self.fn, list(extra))
        names = dict(zip(self.fn.__code__.co_freevars, self.fn.__closure__ or ()))
        names.update({k: types.CellType(v) for k, v in extra.items()})
        cells = tuple(names[k] for k in code.co_freevars)
        return types.FunctionType(code, self.fn.__globals__, self.name,
                                  self.fn.__defaults__, cells)


TOO_DEEP = "its code is nested too deeply"
_GONE = object()


class _Cell:
    """A closure variable that can be read like a dict of globals."""

    def __init__(self, cell: types.CellType):
        self.cell = cell

    def get(self, name: str, default: Any) -> Any:
        try:
            return self.cell.cell_contents
        except ValueError:
            return default


@functools.lru_cache(maxsize=4096)
def _global_names(code: types.CodeType) -> tuple[str, ...]:
    names = {i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL"}
    for inner in code.co_consts:
        if isinstance(inner, types.CodeType):
            names.update(_global_names(inner))
    return tuple(sorted(names))


# What a dict, list, set, deque or array has to change itself, and other ways to change things.
_CHANGERS = {"append", "appendleft", "extend", "extendleft", "insert", "remove", "pop", "popleft",
             "popitem", "clear", "sort", "reverse", "rotate", "update", "setdefault", "add",
             "discard", "difference_update", "intersection_update", "symmetric_difference_update",
             "subtract", "fill", "put", "itemset", "resize", "partition", "heappush", "heappop",
             "heapify", "insort", "insort_left", "insort_right", "shuffle"}
_ANYTHING = {"setattr", "delattr", "globals", "vars", "__dict__", "exec", "eval"}


@functools.lru_cache(maxsize=4096)
def _writes(code: types.CodeType) -> tuple[frozenset[str], bool]:
    """The names outside itself that this code can set, and if it can change what is in a dict
    or list."""
    names, inside = set(), False
    for i in dis.get_instructions(code):
        if i.opname in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE"):
            inside = True
        elif i.opname.startswith(("STORE_", "DELETE_")) and "FAST" not in i.opname:
            names.add(i.argval)
        elif isinstance(i.argval, str) and i.opname.startswith("LOAD_"):
            inside |= i.argval in _CHANGERS
            if i.argval in _ANYTHING:
                names.add("*")
    for inner in code.co_consts:
        if isinstance(inner, types.CodeType):
            more, too = _writes(inner)
            names |= more
            inside |= too
    return frozenset(names), inside


def _attribute_names(code: types.CodeType) -> tuple[str, ...]:
    names = dict.fromkeys(code.co_names)
    for inner in code.co_consts:
        if isinstance(inner, types.CodeType):
            names.update(dict.fromkeys(_attribute_names(inner)))
    return tuple(names)


class _Attributes:
    """Attributes such as `settings.RATE` or `Config.RATE`, read without running any code."""

    def __init__(self, owner: Any):
        self.owner = owner

    def get(self, name: str, default: Any) -> Any:
        own = getattr(self.owner, "__dict__", None)
        if type(own) is dict and name in own:
            return own[name]
        return inspect.getattr_static(self.owner, name, default)


class _Parts:
    """The code and default arguments of a function. A reloader may replace them."""

    def __init__(self, fn: types.FunctionType):
        self.fn = fn

    def get(self, name: str, default: Any) -> Any:
        return getattr(self.fn, name, default)


class _Itself:
    """An object that a helper holds on to, such as an argument of functools.partial."""

    def __init__(self, value: Any):
        self.value = value

    def get(self, name: str, default: Any) -> Any:
        return self.value


class _Outside:
    """Follows a rule to the globals, attributes and helpers it can reach. `found` has
    (where to look, name, what was there, could the rule itself change it) for each."""

    def __init__(self, fn: types.FunctionType):
        self.home = fn.__module__
        found: list[tuple] = []
        self.found = found
        self.writes: set[str] = set()
        self.inside = False
        self.names: dict[str, None] = {}  # every attribute name used anywhere
        self.owners: list[_Attributes] = []
        self.seen: set[int] = set()
        self.todo: list[Any] = [fn]
        while self.todo and len(self.seen) < 5000:
            self.follow(self.todo.pop())
        self.found = [(space, name, then, self.by_itself(name, then))
                      for space, name, then in found]

    def by_itself(self, name: str, then: Any) -> bool:
        """For example a counter, or a dict that is used as a cache."""
        return name in self.writes or "*" in self.writes or self.inside and _is_box(then)

    def note(self, space: Any, name: str) -> None:
        value = space.get(name, _GONE)
        self.found.append((space, name, _snapshot(value)))
        self.todo.append(value)

    def follow(self, value: Any) -> None:
        if value is _GONE or isinstance(value, _SIMPLE) or id(value) in self.seen:
            return
        self.seen.add(id(value))
        if isinstance(value, types.FunctionType):
            if not _is_library(value.__module__, value.__code__.co_filename, self.home):
                self.function(value)
        elif isinstance(value, functools.partial):
            self.todo.append(value.func)
            for part in (*value.args, *value.keywords.values()):
                self.note(_Itself(part), "argument")
        elif isinstance(value, (staticmethod, classmethod)):
            self.todo.append(value.__func__)
        elif isinstance(value, types.MethodType):
            self.todo += [value.__func__, value.__self__]
        elif isinstance(value, _BOXES):
            if len(value) <= _MOST:
                self.todo += _items(value)
        elif isinstance(value, (types.ModuleType, type)):
            module = value.__module__ if isinstance(value, type) else value.__name__
            if not _is_library(module, None, self.home):
                self.attributes(value)
        elif hasattr(value, "__dict__") and not isinstance(value, types.BuiltinFunctionType):
            self.attributes(value)

    def function(self, fn: types.FunctionType) -> None:
        parts = _Parts(fn)
        self.found += [(parts, name, _snapshot(getattr(fn, name)))
                       for name in ("__code__", "__defaults__", "__kwdefaults__")]
        self.todo += [*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()]
        names, inside = _writes(fn.__code__)
        self.writes |= names
        self.inside |= inside
        for name in _global_names(fn.__code__):
            self.note(fn.__globals__, name)
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            self.note(_Cell(cell), name)
        new = [n for n in _attribute_names(fn.__code__) if n not in self.names]
        self.names.update(dict.fromkeys(new))
        for owner in self.owners:
            self.look(owner, new)

    def attributes(self, value: Any) -> None:
        owner = _Attributes(value)
        self.owners.append(owner)
        self.look(owner, list(self.names))

    def look(self, owner: _Attributes, names: list[str]) -> None:
        for name in names:
            if owner.get(name, _GONE) is not _GONE:
                self.note(owner, name)


_LIBRARIES = tuple({os.path.normcase(path) for key in ("stdlib", "platstdlib", "purelib", "platlib")
                    if (path := sysconfig.get_path(key))})


def _is_library(module: str | None, file: str | None, home: str | None) -> bool:
    """Python itself or an installed package, whose globals are not the user's settings.
    An installed package that has rules of its own still watches its own globals."""
    top = (module or "").partition(".")[0]
    if top and top == (home or "").partition(".")[0]:
        return False
    if top == __name__.partition(".")[0] or top in sys.stdlib_module_names and top != "__main__":
        return True
    file = file or getattr(sys.modules.get(module or ""), "__file__", None) or ""
    return file.startswith("<frozen") or os.path.normcase(file).startswith(_LIBRARIES)


_BOXES = (dict, list, tuple, set, frozenset, collections.deque)
_MOST = 2000  # values in one global dict or list that are compared one by one


class _Box:
    """What was inside a container."""

    __slots__ = ("kind", "items")

    def __init__(self, kind: type, items: list):
        self.kind, self.items = kind, items


def _is_box(value: Any) -> bool:
    return isinstance(value, (_Box, np.ndarray, *_BOXES))


def _items(value: Any) -> list:
    if isinstance(value, dict):
        return [*value.keys(), *value.values()]
    if isinstance(value, np.ndarray):
        return [value.dtype.str, str(value.shape), value.tobytes()]
    return list(value)


def _snapshot(value: Any, left: list[int] | None = None, depth: int = 0) -> Any:
    """The value itself, or for a container a copy of what is in it, to notice a change inside.
    Other objects inside are compared by identity."""
    left = left or [_MOST]
    if isinstance(value, np.ndarray):
        size = value.size if value.dtype != object else _MOST + 1
    elif isinstance(value, _BOXES):
        size = len(value)
    else:
        return value
    if size > left[0] or depth > 20:
        return value
    left[0] -= size
    items = _items(value)
    if not isinstance(value, np.ndarray):
        items = [_snapshot(v, left, depth + 1) for v in items]
    return _Box(type(value), items)


def _matches(now: Any, then: Any) -> bool:
    if type(then) is _Box:
        if type(now) is not then.kind:
            return False
        items = _items(now)
        return len(items) == len(then.items) and all(map(_matches, items, then.items))
    # Decimal("1.0") == Decimal("1.00") and 0.0 == -0.0, but a rule can tell them apart.
    return now is then or (type(now) is type(then) and isinstance(now, _SIMPLE)
                           and repr(now) == repr(then))


def unchanged(outside: list[tuple]) -> bool:
    """False if a value from outside that a rule used is now another value."""
    return all(_matches(space.get(name, _GONE), then) for space, name, then, _ in outside)


def settled(outside: list[tuple], last_try: bool = True) -> list[tuple] | None:
    """After a calculation. Leave out what the rule itself changed, such as a cache or a counter.

    None if another thread changed something meanwhile: some rows may have the old value and
    some the new one, so calculate again. After the last try the old value is kept, and then
    the next read sees that it has changed.
    """
    out = []
    for entry in outside:
        if unchanged([entry]):
            out.append(entry)
        elif not entry[3]:
            if not last_try:
                return None
            out.append(entry)
    return out


def _validate(fn: Any) -> None:
    if not isinstance(fn, types.FunctionType):
        what = f"the text {fn!r}" if isinstance(fn, str) else type(fn).__name__
        raise TypeError(f"a rule must be a function made with `def`, not {what}. To use anything "
                        "else, wrap it: `def fee(o): return my_object.method(o)`")
    if not fn.__name__.isidentifier():
        raise TypeError("a rule needs a name: use `def name(o): ...` instead of a lambda")
    if inspect.iscoroutinefunction(fn) or inspect.isgeneratorfunction(fn) \
            or inspect.isasyncgenfunction(fn):
        raise TypeError(f"rule {fn.__name__!r} must use `return`, not `yield` or `async`")
    code = fn.__code__
    required = code.co_argcount - len(fn.__defaults__ or ())
    keyword_only = [k for k in code.co_varnames[code.co_argcount:][:code.co_kwonlyargcount]
                    if k not in (fn.__kwdefaults__ or {})]
    if code.co_argcount < 1 or required > 1 or keyword_only:
        raise TypeError(f"rule {fn.__name__!r} must take exactly one argument: the record")


class _NoSource(Exception):
    pass


NO_SOURCE = "its source code is not available; define rules in a file or a notebook"


def _verified_tree(fn: types.FunctionType) -> tuple[ast.FunctionDef, list[str]]:
    if hasattr(fn, "__wrapped__"):
        raise _NoSource("a decorator changed the function")
    code = fn.__code__
    if code.co_argcount != 1 or code.co_kwonlyargcount or code.co_flags & 0x0C:
        raise _NoSource("the function has extra parameters")
    linecache.checkcache(code.co_filename)
    lines = linecache.getlines(code.co_filename, fn.__globals__)
    if not lines and code.co_filename.startswith("<"):
        try:  # Python 3.13 and later remember what was typed at the prompt
            lines = inspect.findsource(fn)[0]
        except (OSError, TypeError):
            pass
    if not lines:
        raise _NoSource(NO_SOURCE)
    functions, imports = _parse("".join(lines), code.co_filename)
    for node in functions:
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        if node.name == code.co_name and first == code.co_firstlineno:
            try:
                if _same_code(_compile(node, fn, [], imports), code):
                    return node, lines
            except (SyntaxError, ValueError):
                pass
    raise _NoSource("its source file changed after it was imported")


_parsed: dict[str, tuple[int, list[ast.FunctionDef], list[ast.stmt]]] = {}


def _parse(source: str, filename: str) -> tuple[list[ast.FunctionDef], list[ast.stmt]]:
    """All functions in a file, and its module-level imports."""
    stamp = hash(source)
    if len(_parsed) > 200:  # every notebook cell is a file of its own
        _parsed.clear()
    if filename not in _parsed or _parsed[filename][0] != stamp:
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            raise _NoSource(NO_SOURCE) from None
        functions = [n for n in ast.walk(tree) if type(n) is ast.FunctionDef]
        _parsed[filename] = (stamp, functions, list(_imports(tree)))
    return _parsed[filename][1:]


def _imports(node: ast.AST) -> Any:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.Import, ast.ImportFrom)):
            if getattr(child, "module", None) != "__future__":
                yield child
        elif not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                    ast.expr)):
            yield from _imports(child)


def _compile(node: ast.FunctionDef, fn: types.FunctionType, extra: list[str],
             imports: list[ast.stmt] | None = None) -> types.CodeType:
    """Compile one function on its own. Nothing is run, not even the imports: Python makes
    slightly different bytecode for `math.floor(x)` when the file imports `math`."""
    outer = ast.parse(f"def _outer({', '.join([*fn.__code__.co_freevars, *extra])}): pass")
    inner = ast.FunctionDef(**{f: getattr(node, f, None) for f in node._fields})
    inner.decorator_list, inner.returns = [], None
    ast.copy_location(inner, node)
    outer.body[0].body = [inner]
    outer.body[:0] = imports or []
    ast.fix_missing_locations(outer)
    module = compile(outer, fn.__code__.co_filename, "exec",
                     flags=fn.__code__.co_flags & _FUTURE, dont_inherit=True)
    found = _code_named(_code_named(module, "_outer"), node.name)
    if found is None:
        raise ValueError(node.name)
    return found


def _code_named(code: types.CodeType, name: str) -> types.CodeType | None:
    return next((c for c in code.co_consts
                 if isinstance(c, types.CodeType) and c.co_name == name), None)


def _same_code(a: types.CodeType, b: types.CodeType) -> bool:
    fields = ("co_code", "co_names", "co_varnames", "co_freevars", "co_cellvars", "co_argcount")
    return (all(getattr(a, f) == getattr(b, f) for f in fields)
            and len(a.co_consts) == len(b.co_consts)
            and all(map(_same_const, _constants(a), _constants(b))))


def _constants(code: types.CodeType) -> list[Any]:
    """Python 3.10 stores the full path of an inner function next to its code. Only the name
    matters here, because rowrule compiles the rule in another place."""
    out: list[Any] = []
    for value in code.co_consts:
        before = out[-1] if out else None
        if (sys.version_info < (3, 11) and isinstance(before, types.CodeType)
                and isinstance(value, str) and value.endswith(f".<locals>.{before.co_name}")):
            value = before.co_name
        out.append(value)
    return out


def _same_const(a: Any, b: Any) -> bool:
    if isinstance(a, types.CodeType) and isinstance(b, types.CodeType):
        return _same_code(a, b)
    if type(a) is not type(b):
        return False
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(_same_const, a, b))
    if isinstance(a, frozenset):
        return a == b and sorted(map(repr, a)) == sorted(map(repr, b))
    return a == b and repr(a) == repr(b)


def _unsupported(tree: ast.FunctionDef) -> str | None:
    """The first thing in the rule that only the row-by-row engine can run."""
    allowed = set()
    for node in _walk(tree.body):
        what = None
        if isinstance(node, ast.stmt) and not isinstance(node, _STATEMENTS):
            what = _WORDS.get(type(node), f"`{type(node).__name__.lower()}`")
        elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            what = "a line that is run only for its side effect"
        elif isinstance(node, ast.Assign) and not all(isinstance(t, ast.Name)
                                                      for t in node.targets):
            what = "an assignment to something other than a simple name"
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and (
                not isinstance(node.target, ast.Name) or node.value is None):
            what = "an assignment to something other than a simple name"
        elif isinstance(node, ast.Call):
            if len(node.args) and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
                allowed.add(node.args[0])
            if any(k.arg is None for k in node.keywords):
                what = "`**` unpacking"
        elif isinstance(node, (ast.GeneratorExp, ast.ListComp)) and node not in allowed:
            what = "a comprehension outside sum(), len(), min(), max(), any() or all()"
        elif isinstance(node, (ast.Lambda, ast.DictComp, ast.SetComp, ast.NamedExpr,
                               ast.Starred, ast.Await, ast.Yield, ast.YieldFrom)):
            what = _WORDS.get(type(node), f"`{type(node).__name__.lower()}`")
        if what:
            return f"line {node.lineno} uses {what}"
    return None


def _walk(nodes: list) -> Any:
    """Parents before children, in source order."""
    todo = nodes[::-1]
    while todo:
        node = todo.pop()
        yield node
        todo += [*ast.iter_child_nodes(node)][::-1]
