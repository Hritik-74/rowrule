"""NumPy's warnings must not decide a test.

pytest turns warnings into errors here. For NumPy's that would hide bugs: an error inside the
fast engine makes rowrule fall back to the plain function, which is always right. So during a
test they stay warnings, as they are for users, and none may reach the user.
"""

import warnings

import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    with warnings.catch_warnings(record=True) as seen:
        warnings.filterwarnings("always", category=RuntimeWarning)
        result = yield
    leaked = [str(w.message) for w in seen if issubclass(w.category, RuntimeWarning)]
    assert not leaked, f"NumPy warnings reached the user: {leaked[:3]}"
    return result
