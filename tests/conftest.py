"""Shared test marks for the two voro++ back ends.

  pyvoro       the test compares against pyvoro (the reference), so it always needs it
  pyvoro_only  the feature under test has no streamed route yet: remove the mark when it has one

Tests carrying either are skipped when pyvoro is not installed.
"""
import importlib.util

import pytest

_MARKS = {
    "pyvoro": "compares against pyvoro, which is not installed",
    "pyvoro_only": "this feature has no streamed route yet (needs pyvoro)",
}


def pytest_configure(config):
    for name, reason in _MARKS.items():
        config.addinivalue_line("markers", f"{name}: skipped without pyvoro ({reason})")


def pytest_collection_modifyitems(config, items):
    if importlib.util.find_spec("pyvoro") is not None:
        return
    for item in items:
        for name, reason in _MARKS.items():
            if item.get_closest_marker(name):
                item.add_marker(pytest.mark.skip(reason=reason))
