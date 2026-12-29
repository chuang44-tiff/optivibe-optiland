"""``--part I/N``: run one of N parts of the suite, split by test file.

``tests/conftest.py`` imports the two hooks. The parts are disjoint and together
the whole suite; a part in which no test passed is red.
"""

from __future__ import annotations

import re

import pytest


def pytest_addoption(parser):
    """Add ``--part``."""
    parser.addoption(
        "--part", metavar="I/N", help="run part I of N parts of the test files"
    )


def pytest_configure(config):
    """Check ``--part`` and, when it is given, choose the tests of that part."""
    given = config.getoption("part")
    if given is None:
        return
    if re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", given):
        part, count = map(int, given.split("/"))
        if part <= count:
            config.pluginmanager.register(Part(config, part, count), "part")
            return
    raise pytest.UsageError(f"--part takes I/N with 1 <= I <= N, not {given!r}")


class Part:
    """The hooks of one part of one run."""

    def __init__(self, config, part: int, count: int) -> None:
        """Keep the tests of part ``part`` of ``count``."""
        self.config = config
        self.part = part
        self.count = count
        self.passed = 0

    @pytest.hookimpl(wrapper=True)
    def pytest_collection_modifyitems(self, items):
        """Keep the files of this part, out of what ``-m`` and ``-k`` left."""
        result = yield
        files = [item.nodeid.partition("::")[0] for item in items]
        mine = set(sorted(set(files))[self.part - 1 :: self.count])
        kept = [item for item, file in zip(items, files, strict=True) if file in mine]
        dropped = [
            item for item, file in zip(items, files, strict=True) if file not in mine
        ]
        items[:] = kept
        if dropped:
            self.config.hook.pytest_deselected(items=dropped)
        return result

    def pytest_runtest_logreport(self, report):
        """Count the tests that passed; with xdist the controller gets them all."""
        if report.when == "call" and report.passed:
            self.passed += 1

    def pytest_sessionfinish(self, session, exitstatus):
        """Turn a green run in which nothing passed red."""
        listing = self.config.getoption("collectonly")
        worker = hasattr(self.config, "workerinput")
        if exitstatus == 0 and not self.passed and not listing and not worker:
            session.exitstatus = 1
