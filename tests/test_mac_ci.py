"""The Mac CI never calls a bad run good."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mac_ci", ROOT / "ci" / "mac_ci.py")
mac_ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mac_ci)

KNOWN = ["tests/a.py::test_a[finite object]"]
LISTED = "FAILED tests/a.py::test_a[finite object] - assert 1 == 2\n"


@pytest.mark.parametrize(
    ("output", "code"),
    [
        ("...\n3 passed in 1.02s\n", 0),
        ("3 passed, 1 skipped, 2 warnings in 61.02s (0:01:01)\n", 0),
        (LISTED + "1 failed, 2 passed in 1.02s\n", 1),
        # a test's captured log is not the summary
        (
            "ERROR    root:a.py:3 boom\n=== short test summary info ===\n"
            + LISTED
            + "1 failed, 2 passed in 1.02s\n",
            1,
        ),
        # the process of a known failure died, and the run went on
        (
            "[gw0] node down: Not properly terminated\n"
            "worker 'gw0' crashed while running 'tests/a.py::test_a[finite object]'\n"
            + LISTED
            + "1 failed, 2 passed in 1.02s\n",
            1,
        ),
    ],
)
def test_a_good_run(output, code):
    assert mac_ci.judge(output, code, KNOWN) == []


@pytest.mark.parametrize(
    ("output", "code"),
    [
        ("FAILED tests/a.py::test_b - no\n1 failed, 2 passed in 1.02s\n", 1),
        ("FAILED tests/a.py::test_a[finite] - no\n1 failed, 2 passed in 1.02s\n", 1),
        ("ERROR tests/a.py::test_b - no\n2 passed, 1 error in 1.02s\n", 1),
        # colored, or a word this script does not know: counted, but not named
        ("\x1b[31mFAILED\x1b[0m tests/a.py::test_b\n1 failed, 2 passed in 1.02s\n", 1),
        ("SUBFAILED tests/a.py::test_b\n1 failed, 2 passed in 1.02s\n", 1),
        (LISTED + "2 failed, 2 passed in 1.02s\n", 1),
        ("2 passed in 1.02s\n", 1),
        ("2 passed in 1.02s\n", 2),
        ("2 passed in 1.02s\n", -9),
        ("no tests ran in 0.02s\n", 5),
        ("4 skipped in 0.02s\n", 0),
        (LISTED + "1 failed in 1.02s\n", 1),
        ("", 0),
        ("[gw0] node down: Not properly terminated\n2 passed in 1.02s\n", 0),
    ],
)
def test_a_bad_run(output, code):
    assert mac_ci.judge(output, code, KNOWN) != []


def test_every_known_failure_names_a_test_that_is_there():
    names = mac_ci.known_failures()
    assert names
    for name in names:
        path, _, test = name.partition("::")
        assert f"def {test.partition('[')[0]}(" in (ROOT / path).read_text("utf-8")


@pytest.fixture
def commands(monkeypatch):
    """``main`` on a made-up Mac: what it would run is only noted."""
    ran = []

    def never(*arguments, **options):
        raise AssertionError(f"ran {arguments}")

    def note(name, command, known, **env):
        ran.append(command)
        return True

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(mac_ci, "git", lambda *arguments: "")
    monkeypatch.setattr(mac_ci, "run", note)
    monkeypatch.setattr(mac_ci, "local", never)
    monkeypatch.setattr(mac_ci, "windows", never)
    return ran


def test_a_part_of_the_rest(commands, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["mac_ci.py", "--rest", "--part", "2/3"])
    with pytest.raises(SystemExit) as end:
        mac_ci.main()
    assert end.value.code == 0
    (command,) = commands
    assert command[command.index("--part") + 1] == "2/3"
    assert "--ignore=tests/viewer" in command


@pytest.mark.parametrize(
    "arguments",
    [
        "--windows --rest",
        "--everything --rest",
        "--windows --everything",
        "--part 1/3",
        "--windows --part 1/3",
        "--everything --part 1/3",
        "--rest --post",
        "--windows --post",
        "--everything --post",
    ],
)
def test_a_refused_combination(commands, monkeypatch, capsys, arguments):
    monkeypatch.setattr(sys, "argv", ["mac_ci.py", *arguments.split()])
    with pytest.raises(SystemExit) as end:
        mac_ci.main()
    assert end.value.code == 2
    assert commands == []
