"""Long and deeply nested rules. Before 0.2.2 these were a RecursionError."""

import pytest

import rowrule as rr


def load(tmp_path, text):
    """The rules in a module of the user."""
    path = tmp_path / "rules.py"
    path.write_text(text)
    space = {"__name__": "rules_of_the_user"}
    exec(compile(text, str(path), "exec"), space)
    return space


def long_sum(n):
    return "def r(o):\n    return " + " + ".join(["o.a"] * n) + "\n"


def many_branches(n):
    return ("def r(o):\n    if o.a == 0:\n        return 0\n"
            + "".join(f"    elif o.a == {i}:\n        return {i * 2}\n" for i in range(1, n))
            + "    return -1\n")


@pytest.mark.parametrize("rows", [3, 60])
@pytest.mark.parametrize("n", [100, 600, 1200])
def test_a_long_sum(n, rows, tmp_path):
    t = rr.table({"a": range(rows)}, [load(tmp_path, long_sum(n))["r"]])
    assert t["r"].tolist() == [i * n for i in range(rows)]
    assert t.why(2, "r").value == 2 * n
    assert ("return" if n == 100 else "steps are not shown") in str(t.why(2, "r"))
    assert t.check()


@pytest.mark.parametrize("rows", [3, 60])
@pytest.mark.parametrize("n", [100, 600, 1200])
def test_many_branches(n, rows, tmp_path):
    t = rr.table({"a": range(rows)}, [load(tmp_path, many_branches(n))["r"]])
    assert t["r"].tolist() == [i * 2 for i in range(rows)]
    assert t.why(2, "r").value == 4
    assert "a = 2" in str(t.why(2, "r"))
    assert t.check()


def test_nesting_to_the_right(tmp_path):
    """Too deep for the fast way at some size. Then it is slower, and still right."""
    for n in (50, 85):
        text = "def r(o):\n    return " + "(o.a + " * n + "o.a" + ")" * n + "\n"
        t = rr.table({"a": range(60)}, [load(tmp_path, text)["r"]])
        assert t["r"].tolist() == [i * (n + 1) for i in range(60)]
        assert t.why(2, "r").value == 2 * (n + 1)


def test_why_for_a_long_chain_of_rules(tmp_path):
    n = 900
    text = "def r0(o):\n    return o.a\n" + "".join(
        f"def r{i}(o):\n    return o.r{i - 1} + 1\n" for i in range(1, n))
    space = load(tmp_path, text)
    t = rr.table({"a": range(3)}, [space[f"r{i}"] for i in range(n)])
    assert t[f"r{n - 1}"].tolist() == [n - 1, n, n + 1]
    why = t.why(1, "r400")
    assert why.value == 401
    assert "use why() on this one to see more" in str(why)
    step, levels = why.to_dict(), 0
    while "cut" not in step:
        step, levels = step["reads"][0], levels + 1
    assert 200 < levels < 400
    assert "a = 1" in str(t.why(1, "r200"))


def test_a_rule_that_never_ends_is_still_an_error():
    def forever(o):
        return forever(o)

    t = rr.table({"a": range(60)}, [forever])
    assert isinstance(t.errors("forever")[0], RecursionError)
