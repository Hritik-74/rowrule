"""Every example must run, and the README must be true."""

import re
import runpy
from pathlib import Path

import pytest

import rowrule as rr

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_readme_code_runs_top_to_bottom(capsys, tmp_path):
    file = tmp_path / "readme_code.py"
    file.write_text("\n".join(re.findall(r"```python\n(.*?)```", README, re.S)), encoding="utf-8")
    space = runpy.run_path(str(file))
    printed = capsys.readouterr().out
    shown = re.search(r"```text\n(.*?)```", README, re.S).group(1)
    assert shown in printed
    assert space["customers"]["spent"].tolist() == [162.0, 250.0]
    assert space["cities"]["city_total"].tolist() == [20, 40]
    assert space["sheet"].to_pandas()["total"].to_dict() == {
        "SO-1": 0, "SO-2": 25, "SO-3": 0, "SO-4": 40}
    assert repr(space["parts"].errors("share")) == "{1: ZeroDivisionError('division by zero')}"
    assert repr(space["orders"].check()) == "OK: 8 values identical to plain Python"
    assert space["orders"].check()
    assert "row by row" not in space["orders"].speed() + space["customers"].speed()


def test_readme_first_result():
    space = {}
    exec(re.search(r"```python\n(.*?)```", README, re.S).group(1), space)
    assert repr(space["orders"]["payable"]) == "array([5651.65,  850.  , 2280.  ])"
    assert repr(space["orders"].check()) == "OK: 6 values identical to plain Python"


@pytest.mark.parametrize("name", ["pricing", "loans", "payroll"])
def test_examples_run(name, capsys):
    if name == "payroll":
        pytest.importorskip("pandas")
    runpy.run_path(str(ROOT / "examples" / f"{name}.py"), run_name="__main__")
    assert capsys.readouterr().out


def test_public_names_are_documented():
    for name in rr.__all__:
        assert getattr(rr, name).__doc__, name
    for name, member in vars(rr.Table).items():
        if not name.startswith("_"):
            assert member.__doc__, name
