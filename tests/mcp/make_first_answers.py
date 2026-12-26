"""Make ``first_answers.json``, what ``launch.py`` answers before the server can.

    uv run python tests/mcp/make_first_answers.py

A real server is asked over stdio with raw JSON lines, and its answers are
stored as they are.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

SRC = Path(__file__).resolve().parents[2] / "src"
STORED = SRC / "optivibe_optiland" / "first_answers.json"
LISTS = ("tools/list", "prompts/list", "resources/list", "resources/templates/list")
# No revision of the protocol: it gets the server's latest.
UNKNOWN = "1999-01-01"


def command(root: str | Path) -> list[str]:
    """The server of this environment on ``root``."""
    return [sys.executable, "-P", "-m", "optivibe_optiland", "--root", str(root)]


def ask(server: list[str], version: str) -> dict:
    """Ask one server for its answers.

    Args:
        server: The command that runs it on stdio.
        version: The protocol version the client asks for.

    Returns:
        The results of ``initialize`` and of the four lists, by method.
    """
    process = subprocess.Popen(
        server,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    limit = threading.Timer(120, process.kill)
    limit.start()

    def send(**message):
        process.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        process.stdin.flush()

    def result(method: str, **params):
        send(id=method, method=method, params=params)
        answer = json.loads(process.stdout.readline())
        assert answer["id"] == method, answer
        return answer["result"]

    try:
        client = {"name": "make_first_answers", "version": "1"}
        answers = {
            "initialize": result(
                "initialize",
                protocolVersion=version,
                capabilities={},
                clientInfo=client,
            )
        }
        send(method="notifications/initialized")
        for method in LISTS:
            answers[method] = result(method)
        process.stdin.close()
        process.wait()
    finally:
        limit.cancel()
        process.kill()
        process.wait()
        process.stdout.close()
    return answers


def stored(server: list[str]) -> dict:
    """What the file holds, asked from ``server``.

    The versions are those the SDK has a handshake for; the test of the file
    asks the server for each of them.
    """
    said = ask(server, UNKNOWN)
    return {
        "versions": list(HANDSHAKE_PROTOCOL_VERSIONS),
        "latest": said["initialize"]["protocolVersion"],
        **said,
    }


def text(answers: dict) -> str:
    """The file's text: one line for each key, and one for each tool."""

    def line(value) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    parts = []
    for key, value in answers.items():
        if key == "tools/list":
            tools = ",\n".join(map(line, value["tools"]))
            rest = {name: x for name, x in value.items() if name != "tools"}
            head = "".join(f"{line(k)}: {line(x)}, " for k, x in rest.items())
            parts.append(f'{line(key)}: {{{head}"tools": [\n{tools}\n]}}')
        else:
            parts.append(f"{line(key)}: {line(value)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        STORED.write_text(text(stored(command(root))), encoding="utf-8", newline="\n")
    print(f"wrote {STORED.name}, {STORED.stat().st_size} bytes")
