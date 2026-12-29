"""The workflows at GitHub: what starts them, what they run and what reports them."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
FILES = ["linux.yml", "windows.yml", "macos.yml"]
# a private repository pays for its minutes: there a run is started by hand
RUNS = (
    "!github.event.repository.private || github.event_name == 'workflow_dispatch'"
)
SYNC = "uv sync --frozen --extra gui --group dev --python 3.12"
STYLE = [
    {"run": "uv sync --frozen --group dev --python 3.12"},
    {"run": "uv run --no-sync ruff check . && uv run --no-sync ruff format --check ."},
]
PYTEST = "uv run --no-sync pytest -q -n auto -W ignore ${{ matrix.part }}"
SUITE = [
    "tests/viewer --part 1/1",
    "tests --ignore=tests/viewer --part 1/4",
    "tests --ignore=tests/viewer --part 2/4",
    "tests --ignore=tests/viewer --part 3/4",
    "tests --ignore=tests/viewer --part 4/4",
]
# file: the job with the parts, the parts, the command that runs one of them
MATRIX = {
    "linux.yml": ("tests", SUITE, PYTEST),
    "windows.yml": ("tests", SUITE, PYTEST),
    "macos.yml": (
        "macos",
        ["--windows", "--rest --part 1/3", "--rest --part 2/3", "--rest --part 3/3"],
        "uv run --no-sync python ci/mac_ci.py ${{ matrix.part }} --workers 3",
    ),
}
IDS = {
    "linux.yml": ["style", "tests"],
    "windows.yml": ["tests"],
    "macos.yml": ["macos"],
}
NAMES = {
    "linux.yml": "Linux green",
    "windows.yml": "Windows green",
    "macos.yml": "macOS green",
}


def workflow(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", FILES)
def test_what_starts_it(name):
    # YAML 1.1 reads the key "on" as true
    assert workflow(name)[True] == {
        "pull_request": {"branches": ["main"]},
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    }
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    for gone in ("job-total", "fromJSON", "full-ci"):
        assert gone not in text


@pytest.mark.parametrize("name", FILES)
def test_every_part_runs_once(name):
    job, parts, command = MATRIX[name]
    made = workflow(name)["jobs"][job]
    assert made["strategy"] == {"fail-fast": False, "matrix": {"part": parts}}
    # whole steps: an "if" on one would leave it out
    assert made["steps"][-2:] == [{"run": SYNC}, {"run": command}]
    for value in workflow(name)["jobs"].values():
        assert "continue-on-error" not in value
        for step in value["steps"]:
            assert "continue-on-error" not in step


def test_the_style_job_checks_both():
    assert workflow("linux.yml")["jobs"]["style"]["steps"][-2:] == STYLE


def test_there_is_no_other_workflow():
    # another one would start by itself in a private copy
    found = [*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]
    assert sorted(path.name for path in found) == sorted(FILES)


@pytest.mark.parametrize("name", FILES)
def test_no_job_is_paid_by_itself(name):
    jobs = workflow(name)["jobs"]
    assert list(jobs) == [*IDS[name], "green"]
    for job in IDS[name]:
        assert jobs[job]["if"] == "${{ " + RUNS + " }}"
        # the protection of the branch holds the job by its id
        assert "name" not in jobs[job]


@pytest.mark.parametrize("name", FILES)
def test_one_job_tells_whether_all_passed(name):
    jobs = workflow(name)["jobs"]
    assert list(jobs)[-1] == "green"
    green = jobs["green"]
    others = [job for job in jobs if job != "green"]
    results = " ".join(["success"] * len(others))
    assert green == {
        "name": NAMES[name],
        # skipped, it would count as a passed check: it also runs after a failure
        "if": "${{ always() && (" + RUNS + ") }}",
        "needs": others,
        "runs-on": "ubuntu-24.04",
        "timeout-minutes": 5,
        "steps": [
            {"run": "test \"${{ join(needs.*.result, ' ') }}\" = \"" + results + '"'}
        ],
    }
