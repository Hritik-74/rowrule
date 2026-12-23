"""A short run of the random-program test. For a long one: python tests/fuzz.py --help"""

import os
import warnings

import fuzz
import fuzz_lists
import fuzz_tables
import pytest

from rowrule import _engine


@pytest.fixture(autouse=True)
def same_block_size_afterwards(monkeypatch):
    monkeypatch.setattr(_engine, "BLOCK", _engine.BLOCK)


@pytest.mark.parametrize("part", range(4))
def test_random_programs(part):
    count = int(os.environ.get("ROWRULE_FUZZ", "60"))
    ran_fast = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for i in range(count):
            fast, problem = fuzz.one_round(900_000_000 + part * 1_000_000 + i)
            ran_fast += fast
            assert not problem, problem
    assert ran_fast > count / 3


@pytest.mark.parametrize("part", range(4))
def test_random_rules_that_change_lists(part):
    count = int(os.environ.get("ROWRULE_FUZZ", "60"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(count):
            wrong, _ = fuzz_lists.run(700_000_000 + part * 1_000_000 + i)
            assert not wrong, wrong[0]


@pytest.mark.parametrize("part", range(4))
def test_random_tables(part):
    count = int(os.environ.get("ROWRULE_FUZZ", "60")) // 10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(count):
            problem = fuzz_tables.one_round(800_000_000 + part * 1_000_000 + i)
            assert not problem, problem
