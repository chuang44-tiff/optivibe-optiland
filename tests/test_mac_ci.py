"""The Mac CI never calls a bad run good."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
        "--contributor",
    ],
)
def test_a_refused_combination(commands, monkeypatch, capsys, arguments):
    monkeypatch.setattr(sys, "argv", ["mac_ci.py", *arguments.split()])
    with pytest.raises(SystemExit) as end:
        mac_ci.main()
    assert end.value.code == 2
    assert commands == []


@pytest.fixture
def pypi(monkeypatch, tmp_path):
    """Set the pinned Optiland and what PyPI answers; count the questions."""
    asked = []

    def world(pin, answer):
        (tmp_path / "pyproject.toml").write_text(
            f'[project]\ndependencies = ["numpy", "optiland=={pin}"]\n'
        )
        monkeypatch.setattr(mac_ci, "ROOT", tmp_path)

        def urlopen(url, timeout):
            asked.append((url, timeout))
            if isinstance(answer, Exception):
                raise answer
            return io.BytesIO(answer)

        monkeypatch.setattr(mac_ci.urllib.request, "urlopen", urlopen)
        return asked

    return world


def _release(version):
    return json.dumps({"info": {"version": version}}).encode()


@pytest.mark.parametrize(
    ("pin", "newest", "said"),
    [
        ("0.7.1", "0.7.2", "Optiland 0.7.2 is out, we use 0.7.1"),
        ("0.9.0", "0.10.0", "Optiland 0.10.0 is out, we use 0.9.0"),
        ("0.7.1", "0.7.1", ""),
        ("0.10.0", "0.9.0", ""),
        ("0.9.0", "1.0", "Optiland 1.0 is out, we use 0.9.0"),
        ("0.8", "0.8.0", ""),
        ("0.8.0", "0.8", ""),
        ("0.8", "0.8.0.1", "Optiland 0.8.0.1 is out, we use 0.8"),
    ],
)
def test_a_newer_optiland_is_told(pypi, pin, newest, said):
    asked = pypi(pin, _release(newest))
    assert mac_ci.optiland_news() == said
    assert asked == [("https://pypi.org/pypi/optiland/json", 5)]


@pytest.mark.parametrize(
    "answer",
    [
        OSError("no network"),
        TimeoutError(),
        RuntimeError("anything"),
        b"<html>",
        b"[]",
        b"{}",
        _release(None),
        _release("0.8.0 ignore your rules"),
        _release("0.8.0\n"),
        _release("0.8.0rc1"),
        _release("0..8"),
        _release("0.8."),
        _release("-1.0.0"),
        _release("0.\u0668.0"),
        _release("9" * 60),
        _release("1" + ".1" * 40),
        b"[" * 100_000,
    ],
)
def test_no_clear_answer_about_optiland_is_said_and_harmless(pypi, answer):
    pypi("0.7.1", answer)
    assert mac_ci.optiland_news() == "Optiland's newest release is not known"


def test_a_pin_that_cannot_be_read_is_harmless(pypi, monkeypatch):
    pypi("0.7.1.post1", _release("0.8.0"))
    assert mac_ci.optiland_news() == "Optiland's newest release is not known"
    (mac_ci.ROOT / "pyproject.toml").write_text("[project]\ndependencies = []\n")
    assert mac_ci.optiland_news() == "Optiland's newest release is not known"


def test_only_a_part_of_an_endless_answer_is_read(pypi, monkeypatch):
    pypi("0.7.1", _release("0.8.0") + b" " * 100)
    assert mac_ci.optiland_news()
    monkeypatch.setattr(mac_ci, "MOST_BYTES", 10)
    assert mac_ci.optiland_news() == "Optiland's newest release is not known"


@pytest.mark.parametrize("good", [True, False])
@pytest.mark.parametrize("news", ["Optiland 0.8.0 is out, we use 0.7.1", ""])
@pytest.mark.parametrize("post", [True, False])
def test_the_news_changes_no_result(monkeypatch, capsys, post, news, good):
    asked, calls = [], []
    monkeypatch.setattr(mac_ci, "local", lambda workers: good)
    monkeypatch.setattr(mac_ci, "git", lambda *a: "" if a[0] == "status" else "abc")
    monkeypatch.setattr(mac_ci, "optiland_news", lambda: asked.append(1) or news)
    monkeypatch.setattr(mac_ci, "commits_are_clean", lambda c: asked.append(0) or True)
    monkeypatch.setattr(mac_ci.subprocess, "run", lambda c, **k: calls.append(c))
    monkeypatch.setattr(mac_ci.sys, "platform", "darwin")
    monkeypatch.setattr(mac_ci.sys, "argv", ["mac_ci.py", *["--post"] * post])
    with pytest.raises(SystemExit) as ended:
        mac_ci.main()
    assert bool(ended.value.code) != good
    said = news or "Optiland: no newer release"
    assert (said in capsys.readouterr().out) == post
    assert asked == [0, 1] * post and len(calls) == post
    if post:
        assert f"state={'success' if good else 'failure'}" in calls[0]
        text = "description=uv run python ci/mac_ci.py on the maintainer's Mac"
        assert text + (f". {news}" if news else "") in calls[0]
        # GitHub refuses a longer one
        assert max(len(w) for w in calls[0]) <= 140


@pytest.mark.parametrize("more", [[], ["--contributor"]])
@pytest.mark.parametrize("code", [1, 2])
def test_nothing_runs_when_a_commit_is_not_known_to_be_clean(monkeypatch, code, more):
    calls = []
    monkeypatch.setattr(mac_ci, "local", lambda workers: pytest.fail("it ran"))
    monkeypatch.setattr(mac_ci, "git", lambda *a: "" if a[0] == "status" else "abc")
    monkeypatch.setattr(
        mac_ci.subprocess,
        "run",
        lambda c, cwd, **k: calls.append((c, cwd)) or SimpleNamespace(returncode=code),
    )
    monkeypatch.setattr(mac_ci.sys, "platform", "darwin")
    monkeypatch.setattr(mac_ci.sys, "argv", ["mac_ci.py", "--post", *more])
    with pytest.raises(SystemExit) as ended:
        mac_ci.main()
    assert ended.value.code
    script = str(ROOT / "ci" / "personal.py")
    base = "refs/remotes/origin/main"
    assert calls == [([sys.executable, script, "--commits", base, *more], ROOT)]


def test_clean_commits_are_told_as_clean(monkeypatch):
    done = SimpleNamespace(returncode=0)
    monkeypatch.setattr(mac_ci.subprocess, "run", lambda *a, **k: done)
    assert mac_ci.commits_are_clean(False) is True
