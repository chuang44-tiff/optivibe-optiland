"""``first_answers.json`` is what the real server says, and the launcher serves it."""

from __future__ import annotations

import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import make_first_answers as make  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ANEW = (
    "first_answers.json is not what the server says: make it anew with "
    "`uv run python tests/mcp/make_first_answers.py`"
)
# Optional extras of the package, as far as an import can tell.
EXTRAS = ("protolens", "torch", "PySide6", "optiland_gui")
WITHOUT_EXTRAS = textwrap.dedent(
    f"""
    import runpy
    import sys

    class Missing:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {EXTRAS!r}:
                raise ModuleNotFoundError(name)

    sys.meta_path.insert(0, Missing())
    runpy.run_module("optivibe_optiland", run_name="__main__")
    """
)


@pytest.fixture(scope="module")
def stored_text():
    return make.STORED.read_text(encoding="utf-8")


def test_the_file_is_what_the_server_says(tmp_path, stored_text):
    server = make.command(tmp_path)
    answers = make.stored(server)

    assert stored_text == make.text(answers), ANEW

    stored = json.loads(stored_text)
    assert answers["initialize"]["protocolVersion"] == stored["latest"]
    with ThreadPoolExecutor(2) as pool:  # a server takes long to start
        told = pool.map(lambda v: make.ask(server, v), stored["versions"])
    for version, said in zip(stored["versions"], told, strict=True):
        assert said["initialize"] == {
            **stored["initialize"],
            "protocolVersion": version,
        }, ANEW
        for method in make.LISTS:
            assert said[method] == stored[method], (version, method, ANEW)


def test_no_extra_changes_an_answer(tmp_path, stored_text):
    """The optional packages are installed or not; the answers are the same."""
    server = [sys.executable, "-P", "-c", WITHOUT_EXTRAS, "--root", str(tmp_path)]
    said = make.ask(server, make.UNKNOWN)

    stored = json.loads(stored_text)
    for method, result in said.items():
        assert result == stored[method], method


def test_the_file_holds_no_path_of_a_machine(stored_text):
    for folder in (Path.home(), ROOT, Path(tempfile.gettempdir())):
        for form in (str(folder), folder.as_posix(), json.dumps(str(folder))[1:-1]):
            assert form.lower() not in stored_text.lower()
    assert not re.search(r"\b[A-Za-z]:(\\\\|/)\w|/(Users|home)/", stored_text)


def test_every_stored_description_is_cleaned(stored_text):
    tools = json.loads(stored_text)["tools/list"]["tools"]
    assert tools
    for tool in tools:
        text = tool["description"]
        assert text == inspect.cleandoc(text), (tool["name"], ANEW)


def test_a_description_loses_the_indentation_of_its_docstring():
    """Python below 3.13 keeps the indentation in ``__doc__``."""

    def tool() -> None:
        pass

    tool.__doc__ = "Summary.\n\n        More.\n        "

    assert srv._as_tool(tool).__doc__ == "Summary.\n\nMore."


def test_the_launcher_in_front_of_the_real_server(tmp_path):
    (tmp_path / "run").write_text(
        "import subprocess, sys\n"
        "rest = sys.argv[sys.argv.index('python') + 1 :]\n"
        "sys.exit(subprocess.call([sys.executable, *rest]))\n",
        encoding="utf-8",
    )
    launch = ROOT / "src" / "optivibe_optiland" / "launch.py"
    process = subprocess.Popen(
        [sys.executable, "-I", str(launch), "--root", str(tmp_path)],
        cwd=tmp_path,
        env={**os.environ, "UV": sys.executable},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    limit = threading.Timer(120, process.kill)
    limit.start()

    def send(**message):
        process.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        process.stdin.flush()

    def result(ident, method, **params):
        send(id=ident, method=method, params=params)
        answer = json.loads(process.stdout.readline())
        assert answer["id"] == ident, answer
        return answer["result"]

    try:
        client = {"name": "test", "version": "1"}
        result(
            0,
            "initialize",
            protocolVersion="2025-06-18",
            capabilities={},
            clientInfo=client,
        )
        send(method="notifications/initialized")
        loaded = result(
            1, "tools/call", name="load_lens", arguments={"sample": "CookeTriplet"}
        )
        assert not loaded.get("isError")
        status = result(2, "tools/call", name="status", arguments={})
        assert not status.get("isError")
        handle = loaded["structuredContent"]["handle"]
        assert handle in json.dumps(status["structuredContent"])
        process.stdin.close()
        assert process.wait(30) == 0
    finally:
        limit.cancel()
        process.kill()
        process.wait()
        process.stdout.close()
