"""``--part I/N`` splits the suite by file, and a part that passes nothing is red."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
#: Two tests in each of five files; ``pick`` stands in the second and fourth.
FILES = {
    f"test_{name}.py": (
        f"def test_one_{name}():\n    pass\n\n\n"
        f"def test_{'pick' if name in 'bd' else 'two'}_{name}():\n    pass\n"
    )
    for name in "abcde"
}
SKIPPED = "import pytest\n\n\n@pytest.mark.skip\ndef test_left():\n    pass\n"


def make_tree(root: Path, files: dict) -> Path:
    """A tree of tests that loads the hooks as ``tests/conftest.py`` does."""
    conftest = (
        f"import sys\n\nsys.path.append({str(TESTS)!r})\n"
        "from part import pytest_addoption, pytest_configure  # noqa\n"
    )
    for name, text in {"pytest.ini": "[pytest]\n", "conftest.py": conftest}.items():
        (root / name).write_text(text, encoding="utf-8")
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


def pytest_in(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    # A shell, or a window test before this one, may have left these: the options
    # would change the child's run, and color would cut its last line into pieces.
    dropped = {"PYTEST_ADDOPTS", "FORCE_COLOR", "PY_COLORS"}
    env = {k: v for k, v in os.environ.items() if k not in dropped}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *arguments],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def collected(root: Path, *arguments: str) -> tuple[int, list[str]]:
    done = pytest_in(root, "--collect-only", *arguments)
    return done.returncode, [t for t in done.stdout.splitlines() if "::" in t]


@pytest.mark.parametrize("count", [1, 3, 4, 7])
@pytest.mark.parametrize("narrowed", [[], ["-k", "one or pick"]], ids=["all", "-k"])
def test_the_parts_are_disjoint_and_together_everything(tmp_path, count, narrowed):
    root = make_tree(tmp_path, FILES)
    _, everything = collected(root, *narrowed)
    assert len(everything) == (7 if narrowed else 10)
    seen: list[str] = []
    homes: dict[str, set] = {}
    for part in range(1, count + 1):
        code, ids = collected(root, *narrowed, "--part", f"{part}/{count}")
        assert code == (0 if ids else 5), (part, code)
        assert ids == [t for t in everything if t in ids]  # in the old order
        seen += ids
        for test in ids:
            homes.setdefault(test.partition("::")[0], set()).add(part)
    assert sorted(seen) == sorted(everything)
    assert all(len(parts) == 1 for parts in homes.values())  # a file stays whole


def test_the_files_are_split_after_k_has_chosen(tmp_path):
    root = make_tree(tmp_path, FILES)
    # before -k the two files left would both fall into part 2 of 2
    for part, name in ((1, "b"), (2, "d")):
        _, ids = collected(root, "-k", "pick", "--part", f"{part}/2")
        assert ids == [f"test_{name}.py::test_pick_{name}"]


def test_the_deselected_are_counted(tmp_path, monkeypatch):
    # The console of Optiland's window sets FORCE_COLOR for the whole process.
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("PY_COLORS", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--color=yes")
    # NO_COLOR from the shell would hide a FORCE_COLOR left in.
    monkeypatch.delenv("NO_COLOR", raising=False)
    done = pytest_in(make_tree(tmp_path, FILES), "--part", "1/5")
    assert done.returncode == 0, done.stdout
    assert "2 passed, 8 deselected" in done.stdout


@pytest.mark.parametrize("part", ["0/3", "4/3", "x", "1/0", "+1/3", " 1/3", ""])
@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_a_wrong_part_is_a_usage_error(tmp_path, part, workers):
    done = pytest_in(make_tree(tmp_path, FILES), *workers, f"--part={part}")
    assert done.returncode == 4, done.stdout + done.stderr
    assert "--part takes I/N" in done.stderr


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_a_part_that_only_skips_is_red(tmp_path, workers):
    root = make_tree(tmp_path, {"test_a.py": SKIPPED, "test_b.py": FILES["test_b.py"]})
    done = pytest_in(root, *workers, "--part", "1/2")
    assert "1 skipped" in done.stdout
    assert done.returncode == 1, done.stdout
    other = pytest_in(root, *workers, "--part", "2/2")
    assert other.returncode == 0, other.stdout
    # without the option nothing changes, and listing is not running
    assert pytest_in(root, *workers, "test_a.py").returncode == 0
    assert collected(root, "--part", "1/2")[0] == 0


def test_an_empty_part_ends_non_zero(tmp_path):
    done = pytest_in(make_tree(tmp_path, FILES), "-n", "2", "--part", "6/7")
    assert done.returncode != 0, done.stdout
