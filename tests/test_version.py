"""The version stands in several files; all of them say the same."""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import optivibe_optiland

ROOT = Path(__file__).resolve().parents[1]


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_every_file_names_the_same_version():
    version = tomllib.loads(_text("pyproject.toml"))["project"]["version"]
    locked = [
        package["version"]
        for package in tomllib.loads(_text("uv.lock"))["package"]
        if package["name"] == "optivibe-optiland"
    ]
    newest = re.search(r"^## \[([^\]]+)\]", _text("CHANGELOG.md"), re.MULTILINE)
    assert locked == [version]
    assert optivibe_optiland.__version__ == version
    assert json.loads(_text(".claude-plugin/plugin.json"))["version"] == version
    assert newest is not None and newest[1] == version
