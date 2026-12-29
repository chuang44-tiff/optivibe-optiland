"""Shared fixtures for the optivibe-optiland tests.

``set_test_backend`` is copied from Optiland's ``tests/conftest.py`` (credit:
Optiland, optiland/optiland).
"""

from __future__ import annotations

import contextlib
import itertools
import sys
from gc import collect, disable  # here: a test may replace what is in ``gc``
from pathlib import Path

import pytest

import optiland.backend as be

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / "viewer"))
from isolate import isolate_settings  # noqa: E402
from part import pytest_addoption  # noqa: E402, F401
from part import pytest_configure as configure_part  # noqa: E402

_collects_between_tests = False
_teardowns = itertools.count(1)

# Before any test can import ``optiland_gui``: no test process may bind the
# user's real Optiland settings. Without the GUI extra there is nothing to do.
with contextlib.suppress(ImportError):
    isolate_settings()
    # Collect between the tests only, for all windows, on the main thread (see
    # optivibe_optiland.main_thread_gc).
    disable()
    _collects_between_tests = True


def pytest_configure(config):
    """Name the marks of these tests and check ``--part``."""
    config.addinivalue_line(
        "markers",
        "focus: needs the keyboard focus, which macOS gives to one process at a "
        "time; ci/mac_ci.py runs these tests alone",
    )
    configure_part(config)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """Collect after each test, on the main thread, with automatic collection off."""
    if not _collects_between_tests:
        return (yield)
    disable()  # before the fixtures' own teardown: a test may have switched it on
    try:
        return (yield)
    finally:
        disable()
        if next(_teardowns) % 20 == 0:
            collect()
        else:
            collect(0)


@pytest.fixture(params=be.list_available_backends(), ids=lambda b: f"backend={b}")
def set_test_backend(request):
    """Fixture to set the backend for each test and ensure proper device configuration."""
    backend_name = request.param
    be.set_backend(backend_name)

    if backend_name == "torch":
        be.set_device("cpu")  # Use CPU for tests
        be.grad_mode.enable()  # Enable gradient tracking
        be.set_precision("float64")  # Set precision to float64 for tests

    yield

    # Reset the backend to numpy after the test
    be.set_backend("numpy")


@pytest.fixture
def numpy_entry():
    """Start the test on NumPy and give back the backend it entered with."""
    entry = be.get_backend()
    be.set_backend("numpy")
    try:
        yield
    finally:
        be.set_backend(entry)
