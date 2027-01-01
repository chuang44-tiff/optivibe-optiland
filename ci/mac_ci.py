"""The Mac CI. It has to pass on a Mac before a pull request is merged.

``uv run python ci/mac_ci.py`` is the local run. Everything but ``tests/viewer`` runs
on macOS itself; the window tests run in Docker at a screen scale of 1 and of
2, because on macOS they need a real screen. No window appears.

``uv run python ci/mac_ci.py --windows`` runs the window tests on macOS itself, with
real windows: for GitHub's runner, or a Mac nobody is using. ``--everything``
runs all other tests there too, and needs no Docker. ``--rest`` runs only those
other tests, and with ``--part I/N`` one part of them (``tests/part.py``).

``--post`` also writes the result of a local run on the commit at GitHub, as
the status ``mac-ci/local``; the tree has to be clean, and no commit that is not
on ``origin/main`` may hold personal data (``ci/personal.py``). It says too when
Optiland has a newer release than the pinned one; that changes no result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWN = ROOT / "ci" / "mac-known-failures.txt"
WINDOWS = "tests/viewer"
# of PyPI's answer about Optiland, which is far smaller
MOST_BYTES = 20_000_000
PYTEST = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"]
QUIET = ["-q", "-rfE", "-W", "ignore", "--color=no"]


def known_failures() -> list[str]:
    """The ids of the tests that are known to fail on macOS."""
    lines = KNOWN.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


def judge(output: str, code: int, known: list[str]) -> list[str]:
    """What is wrong with a pytest run; an empty list means that it is good.

    A run is good only when it ended by itself, ran tests, and every failure it
    counted was recognised in its summary as a known one.
    """
    ends = re.findall(
        r"^.*\b\d+ (?:passed|failed|errors?)\b.* in [\d.]+s.*$", output, re.M
    )
    if code not in (0, 1) or not ends or not re.search(r"\b\d+ passed\b", ends[-1]):
        return [f"the run did not finish, or nothing passed (exit code {code})"]
    # after the headline only: a test's captured log has ERROR lines too
    summary = output.rpartition(" short test summary info ")[2]
    named = [t for t in summary.splitlines() if t.startswith(("FAILED ", "ERROR "))]
    counted = sum(int(n) for n in re.findall(r"(\d+) (?:failed|errors?)\b", ends[-1]))
    wrong = []
    for line in named:
        rest = line.partition(" ")[2]
        if not any(rest == name or rest.startswith(f"{name} - ") for name in known):
            wrong.append(line)
    if counted != len(named) or (code == 1) != (counted > 0):
        wrong.append(f"{counted} failures counted, {len(named)} named, code {code}")
    down = set(re.findall(r"^\[(gw\d+)\] node down:", output, re.M))
    down -= set(re.findall(r"worker '(gw\d+)' crashed while running", output))
    if down:
        wrong.append(f"workers ended outside a test: {', '.join(sorted(down))}")
    return wrong


def run(name: str, command: list[str], known: list[str], **env: str) -> bool:
    """Run one part to its end, print its result and say whether it is good."""
    # what a shell may still hold and would change what is tested, or its output
    left_out = ("PYTEST_ADDOPTS", "BEFORE", "SCALE", "FORCE_COLOR", "PY_COLORS")
    kept = {k: v for k, v in os.environ.items() if k not in left_out}
    done = subprocess.run(
        command,
        cwd=ROOT,
        env={**kept, "COLUMNS": "500", **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    wrong = judge(done.stdout, done.returncode, known)
    if wrong:
        print(done.stdout)
    last = next((t for t in reversed(done.stdout.splitlines()) if " in " in t), "")
    print(f"{'FAIL' if wrong else 'PASS'}  {name}: {last}", *wrong, sep="\n  ")
    sys.stdout.flush()
    return not wrong


def git(*arguments: str) -> str:
    """The output of a git command."""
    done = subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def commits_are_clean(contributor: bool) -> bool:
    """Whether no new commit holds personal data; prints what is found."""
    script = str(ROOT / "ci" / "personal.py")
    command = [sys.executable, script, "--commits", "refs/remotes/origin/main"]
    command += ["--contributor"] * contributor
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0


def optiland_news() -> str:
    """Whether Optiland has a newer release than the pinned one; "" when not.

    It is a remark: whatever goes wrong here must not end the check.
    """
    try:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        wanted = project["project"]["dependencies"]
        pin = next(w for w in wanted if w.startswith("optiland==")).partition("==")[2]
        url = "https://pypi.org/pypi/optiland/json"
        with urllib.request.urlopen(url, timeout=5) as answer:
            newest = json.loads(answer.read(MOST_BYTES))["info"]["version"]
        # a short number and nothing else: the text goes into a status and a session
        if not re.fullmatch(r"[0-9]{1,5}(\.[0-9]{1,5}){0,4}", newest):
            raise ValueError("no plain version")
        # 0.8 is 0.8.0
        new, old = (
            [int(n) for n in re.sub(r"(\.0+)+$", "", v).split(".")]
            for v in (newest, pin)
        )
    except Exception:  # noqa: BLE001
        return "Optiland's newest release is not known"
    return f"Optiland {newest} is out, we use {pin}" if new > old else ""


def rest(workers: int, part: str | None = None) -> bool:
    """All tests but those of the windows, on macOS itself."""
    # offscreen: a test that opens a window after all cannot show it
    env = {"QT_QPA_PLATFORM": "offscreen", "MPLBACKEND": "Agg"}
    env |= {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    command = [*PYTEST, *QUIET, "-n", str(workers), "tests", f"--ignore={WINDOWS}"]
    name = "macOS, all but the windows"
    if part is not None:
        command += ["--part", part]
        name += f", part {part}"
    return run(name, command, known_failures(), **env)


def local(workers: int) -> bool:
    """The run on the maintainer's Mac: no window appears."""
    docker = [str(ROOT / "ci" / "docker" / "run.sh"), *QUIET, "-n", "4", WINDOWS]
    ruff = [sys.executable, "-m", "ruff"]

    def docker_parts() -> bool:
        # one after the other: together they need more memory than Docker has
        parts = [run(f"windows, scale {s}", docker, [], SCALE=s) for s in "12"]
        return all(parts)

    for check in (["check", "."], ["format", "--check", "."]):
        if subprocess.run([*ruff, *check], cwd=ROOT, check=False).returncode:
            return False
    with ThreadPoolExecutor() as pool:
        docker_good = pool.submit(docker_parts)
        good = rest(workers)
        return docker_good.result() and good


def windows(workers: int) -> bool:
    """The window tests with real windows."""
    # macOS gives the keyboard focus to one process at a time
    parts = (("focus", "0"), ("not focus", str(workers)))
    good = [
        run(
            f"macOS, windows, {mark}",
            [*PYTEST, *QUIET, "-m", mark, "-n", count, WINDOWS],
            known_failures(),
        )
        for mark, count in parts
    ]
    return all(good)


def main() -> None:
    """Run the parts asked for; the exit status is 1 when one is not good."""
    parser = argparse.ArgumentParser(description="The Mac CI.")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--windows", action="store_true")
    what.add_argument("--everything", action="store_true")
    what.add_argument("--rest", action="store_true")
    parser.add_argument("--part", metavar="I/N", help="one part of --rest")
    parser.add_argument("--post", action="store_true")
    parser.add_argument(
        "--contributor", action="store_true", help="the commits' author may be anyone"
    )
    parser.add_argument("--workers", type=int, default=8)
    given = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("this CI runs on a Mac")
    if given.part is not None and not given.rest:
        parser.error("--part goes with --rest")
    hosted = given.windows or given.everything or given.rest
    if hosted and given.post:
        parser.error("--post is for the local run")
    if given.post and git("status", "--porcelain"):
        parser.error("--post needs a clean tree")
    if given.contributor and not given.post:
        parser.error("--contributor goes with --post")
    if given.post and not commits_are_clean(given.contributor):
        raise SystemExit("the commits are not known to be clean: nothing is run")
    commit = git("rev-parse", "HEAD")
    if given.rest:
        good = rest(given.workers, given.part)
    else:
        good = windows(given.workers) if hosted else local(given.workers)
    if given.everything:
        good = rest(given.workers) and good
    if given.post:
        if git("rev-parse", "HEAD") != commit or git("status", "--porcelain"):
            raise SystemExit("the tree changed during the run: nothing is posted")
        news = optiland_news()
        print(news or "Optiland: no newer release")
        fields = [
            f"state={'success' if good else 'failure'}",
            "context=mac-ci/local",
            "description=uv run python ci/mac_ci.py on the maintainer's Mac"
            + (f". {news}" if news else ""),
        ]
        flags = [part for field in fields for part in ("-f", field)]
        url = f"repos/{{owner}}/{{repo}}/statuses/{commit}"
        subprocess.run(["gh", "api", url, *flags, "--silent"], cwd=ROOT, check=True)
    print(f"Mac CI {'PASS' if good else 'FAIL'} on {commit}")
    raise SystemExit(not good)


if __name__ == "__main__":
    main()
