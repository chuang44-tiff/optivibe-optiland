"""The workflows at GitHub run every part of the suite the right number of times."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
QUARTERS = {f"{part}/4": 1 for part in range(1, 5)}


def lines(name: str) -> str:
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )


@pytest.mark.parametrize(
    ("name", "parts"),
    [
        ("linux.yml", {"1/1": 1, **QUARTERS}),
        # once in the whole suite, once in the start-up check of a private copy
        ("windows.yml", {"1/1": 2, **QUARTERS}),
        ("macos.yml", {f"{part}/3": 1 for part in range(1, 4)}),
    ],
)
def test_every_part_is_named(name, parts):
    text = lines(name)
    assert Counter(re.findall(r"--part (\d+/\d+)", text)) == parts
    assert "${{ matrix.part }}" in text


def test_both_choices_of_the_mac_run_the_windows():
    assert len(re.findall(r'"--windows"', lines("macos.yml"))) == 2
