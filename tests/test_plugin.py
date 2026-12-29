"""The repository as a Claude plugin and its own marketplace."""

from __future__ import annotations

import json
import re
import shlex
import tomllib
from pathlib import Path

from optivibe_optiland import launch

ROOT = Path(__file__).parent.parent
NAME = "optivibe-optiland"
PROJECT_DIR = "${CLAUDE_PLUGIN_ROOT}"
LAUNCHER = f"{PROJECT_DIR}/src/optivibe_optiland/launch.py"


def _read(name: str) -> dict:
    return json.loads((ROOT / ".claude-plugin" / name).read_text(encoding="utf-8"))


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _server() -> dict:
    return _read("plugin.json")["mcpServers"][NAME]


def _readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _install() -> str:
    """The guide the README links, which holds every way to install and use this."""
    return (ROOT / "INSTALL.md").read_text(encoding="utf-8")


def test_the_manifest_says_who_and_what():
    plugin = _read("plugin.json")
    project = _pyproject()["project"]
    assert plugin["name"] == NAME == project["name"]
    assert plugin["description"] == project["description"]
    assert plugin["author"] == {"name": "chuang44-tiff"}
    assert plugin["license"] == project["license"] == "MIT"
    assert plugin["version"] == project["version"]  # an update is a new number


def test_no_program_takes_it_for_optilands_own_server():
    stored = ROOT / "src/optivibe_optiland/first_answers.json"
    first = json.loads(stored.read_text(encoding="utf-8"))["initialize"]
    assert first["serverInfo"]["name"] == NAME
    assert "unofficial" in first["instructions"][:300]
    assert "UNOFFICIAL" in _read("plugin.json")["description"]
    assert "UNOFFICIAL" in _readme().split("\n## ")[0]


def test_the_marketplace_lists_this_repository():
    market = _read("marketplace.json")
    assert market["name"] == NAME
    assert market["owner"] == {"name": "chuang44-tiff"}
    assert market["description"]
    (entry,) = market["plugins"]
    assert (entry["name"], entry["source"]) == (NAME, "./")
    assert entry["description"]


def test_the_readme_and_the_guide_install_these_names():
    guide = _install()
    plugin = _read("plugin.json")["name"]
    market = _read("marketplace.json")["name"]
    first = f"claude plugin install {plugin} --marketplace chuang44-tiff/{market}"
    assert first in _readme().splitlines()
    for command in (
        f"claude plugin install {plugin} --marketplace chuang44-tiff/{market}",
        f"claude plugin install {plugin}@{market}",
        f"claude plugin uninstall {plugin}@{market}",
        f"claude plugin marketplace remove {market}",
    ):
        assert command in guide


def test_the_readme_links_the_guide_and_shows_the_window():
    """Every link of the two to a file, and to a heading of the guide, leads there."""
    texts = {"README.md": _readme(), "INSTALL.md": _install()}
    assert "](INSTALL.md)" in texts["README.md"]
    assert re.search(r"^!\[[^\]]+\]\(images/window\.png\)$", texts["README.md"], re.M)
    for name, text in texts.items():
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("https://"):
                continue
            file, _, heading = link.partition("#")
            assert (ROOT / (file or name)).is_file(), link
            if heading:
                titles = re.findall(r"^#+ (.+)$", texts[file or name], re.M)
                anchors = [t.lower().replace(" ", "-") for t in titles]
                assert heading in anchors, link


def test_the_server_is_the_launcher_of_this_project_in_the_open_folder():
    server = _server()
    assert server["command"] == "uv"
    assert server["args"] == [
        "run",
        "--no-project",
        "--python",
        ">=3.11",
        "python",
        "-I",
        LAUNCHER,
        "--root",
        "${CLAUDE_PROJECT_DIR}",
    ]
    assert (ROOT / LAUNCHER.removeprefix(f"{PROJECT_DIR}/")).is_file()


def test_the_plugin_has_no_hook():
    """The launcher prepares the environment behind its answers; no hook has to."""
    assert "hooks" not in _read("plugin.json")


def _guide_line(start: str) -> list[str]:
    """The words of the one shell line of the guide that begins with ``start``."""
    (line,) = [line for line in _install().splitlines() if line.startswith(start)]
    return shlex.split(line)


def test_the_guide_prepares_the_folder_for_the_design_extra():
    wanted = (
        "uv sync --project <folder> --frozen --no-dev --inexact --extra gui "
        "--extra design --compile-bytecode"
    )
    assert _guide_line("uv sync ") == wanted.split()
    assert '`uv run --project "<folder>" --no-sync protolens download`' in _install()
    assert 'uv sync --project "<folder>" ' in _install()


def test_the_guide_names_the_plugins_own_folder():
    """Mutation: the marketplace's folder above it, or ``~`` inside the quotes."""
    plugin, market = _read("plugin.json")["name"], _read("marketplace.json")["name"]
    folder = f"/.claude/plugins/cache/{market}/{plugin}/<version>`"
    assert f"- Windows: `C:/Users/<name>{folder}" in _install()
    assert f"- Mac: `/Users/<name>{folder}" in _install()
    assert f"`~{folder}" in _install()
    assert "`claude plugin list --json`" in _install()
    assert "`installPath`" in _install()


def test_the_window_by_hand_runs_as_the_server_does(monkeypatch):
    monkeypatch.delenv("UV", raising=False)
    ours = {
        str(launch.PROJECT): "<folder>",
        "optivibe_optiland": "optivibe_optiland.viewer",
    }
    wanted = [ours.get(a, a) for a in launch.child_command("<lens folder>")]
    assert _guide_line("uv run ") == wanted
    assert "gui" in _pyproject()["project"]["optional-dependencies"]


def test_the_skill_is_where_plugins_look():
    assert (ROOT / "skills" / "optiland-design" / "SKILL.md").is_file()


def test_no_path_of_a_machine():
    for name in ("plugin.json", "marketplace.json"):
        text = (ROOT / ".claude-plugin" / name).read_text(encoding="utf-8")
        assert "\\" not in text, name
        assert not re.search(r"\b[A-Za-z]:/|/(Users|home)/|~/", text), name


def _guide_entries() -> list[tuple[list[str], dict]]:
    """The command line and the settings of every client entry of the guide."""
    guide = _install()
    entries = []
    for kind, body in re.findall(r"^```(toml|json)\n(.*?)^```$", guide, re.M | re.S):
        data = tomllib.loads(body) if kind == "toml" else json.loads(body)
        if "mcp_servers" in data:  # Codex
            entry = data["mcp_servers"][NAME]
        elif "mcpServers" in data:  # Antigravity
            entry = data["mcpServers"][NAME]
        else:  # OpenCode
            entry = data["mcp"]["servers"][NAME]
        command = entry["command"]
        if isinstance(command, str):
            command = [command, *entry["args"]]
        entries.append((command, entry))
    return entries


def test_every_entry_of_the_guide_runs_the_command_of_the_plugin():
    server = _server()
    wanted = [server["command"], *server["args"]]
    for ours, theirs in (
        (PROJECT_DIR, "<folder>"),
        ("${CLAUDE_PROJECT_DIR}", "<lens folder>"),
    ):
        wanted = [a.replace(ours, theirs) for a in wanted]
    codex, opencode, antigravity = _guide_entries()
    for command, _ in (codex, opencode, antigravity):
        assert command == wanted
    assert codex[1]["startup_timeout_sec"] == 60
    assert codex[1]["tool_timeout_sec"] == 900
    assert opencode[1]["type"] == "local"
    assert "protocol" not in opencode[1]
    assert opencode[1]["timeout"] == {"startup": 60000}
    assert antigravity[1]["timeoutSeconds"] == 900


def test_neither_text_asks_for_a_longer_limit_of_claude():
    """The launcher answers at once, so nobody has to raise Claude's time limit."""
    assert "MCP_TIMEOUT" not in _readme() + _install()


def test_optiland_comes_from_the_package_index():
    pyproject = _pyproject()
    assert "optiland==0.7.1" in pyproject["project"]["dependencies"]
    assert pyproject["project"]["optional-dependencies"]["gui"] == [
        "optiland[gui]==0.7.1"
    ]
    assert "optiland" not in pyproject.get("tool", {}).get("uv", {}).get("sources", {})
