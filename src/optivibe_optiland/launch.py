"""Answer an MCP client at once, and start the design server behind it.

``python -I launch.py --root DIR`` runs this file on its own: the server's
environment may not exist yet, so only the standard library is used here. The
server is started with ``uv run``, which builds the environment if needed.
Until it is ready, the handshake and the lists are answered from
``first_answers.json`` and everything else waits; from then on the lines pass
both ways as they are, one JSON message per line.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
_STORED = Path(__file__).with_name("first_answers.json")
_LISTS = ("tools/list", "prompts/list", "resources/list", "resources/templates/list")
_NOT_READY = (
    "[not_ready] The lens server could not be prepared: {} Fix: ask the person to "
    "check the internet connection and the free disk space, then call again; the "
    "next call tries once more."
)
# How long the server gets to end and send its last lines, once the client went.
_LAST_LINES = 5.0
# How long to wait for a thread that writes to or reads a pipe nobody may serve.
_PATIENCE = 5.0
# What uv draws in front of the causes of an error.
_FRAME = "│├╰─▶× \t"


def child_command(root: str) -> list[str]:
    """The command that runs the server of this project on ``root``."""
    uv = os.environ.get("UV") or "uv"
    run = [uv, "run", "--project", str(PROJECT), "--frozen", "--no-dev"]
    run += ["--extra", "gui", "--compile-bytecode"]
    return [*run, "python", "-P", "-m", "optivibe_optiland", "--root", root]


def _parse(line: bytes) -> dict | None:
    """The message on a line, or None when it holds no JSON object."""
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return message if isinstance(message, dict) else None


def _same(one: object, other: object) -> bool:
    """Whether two request ids are one: 1 is neither "1" nor True."""
    return type(one) is type(other) and one == other


def _is_request(message: dict | None) -> bool:
    return message is not None and "id" in message and "method" in message


def _ending(code: int) -> tuple[int, str]:
    """The exit code to end with after a server's, and what to say about it."""
    if code < 0:  # ended by a signal, as a shell reports it
        return 128 - code, f"it was ended by signal {-code}."
    # Windows has codes of 32 bits without a sign; os._exit takes them with one.
    signed = code - (1 << 32) if code > 0x7FFFFFFF else code
    return signed, f"it ended with code {code}."


def _note(line: bytes) -> None:
    """Pass a line on to stderr, if anyone still reads it."""
    with contextlib.suppress(OSError, ValueError):
        sys.stderr.buffer.write(line)
        sys.stderr.buffer.flush()


def _write(process: subprocess.Popen, inbox: queue.Queue) -> None:
    """Feed one server's stdin from its queue; None closes it."""
    with contextlib.suppress(OSError):  # the server is gone
        for line in iter(inbox.get, None):
            process.stdin.write(line)
            process.stdin.flush()
    with contextlib.suppress(OSError):
        process.stdin.close()


def _copy(process: subprocess.Popen, words: collections.deque) -> None:
    """Copy one server's stderr, and keep its last lines that say something.

    uv puts its advice after the cause, so nothing is kept from the advice on.
    """
    advice = False
    for line in process.stderr:
        _note(line)
        text = line.decode(errors="replace").lstrip(_FRAME).rstrip()
        advice = advice or text.startswith(("help:", "hint:"))
        if text and not advice:
            words.append(text)


class _Launcher:
    """One client, and the server started for it."""

    def __init__(self, root: str, known: dict) -> None:
        self.root = root
        self.known = known
        self.lock = threading.Lock()  # for everything below
        # One thread writes stdout, so that a client that does not read holds
        # up nothing else.
        self.outbox: queue.Queue = queue.Queue()
        self.writer = threading.Thread(target=self.send, daemon=True)
        self.writer.start()
        self.state = "starting"
        self.closing = False
        self.kept: list[tuple[bytes, dict | None]] = []
        self.initialize: tuple[bytes, object] | None = None  # line and id
        self.initialized: bytes | None = None
        self.process: subprocess.Popen | None = None
        self.inbox: queue.Queue = queue.Queue()
        self.reader: threading.Thread | None = None

    def say(self, line: bytes) -> None:
        self.outbox.put(line)

    def send(self) -> None:
        """Write the lines for the client in the order they were said."""
        for line in iter(self.outbox.get, None):
            with contextlib.suppress(OSError):
                sys.stdout.buffer.write(line)
                sys.stdout.buffer.flush()

    def reply(self, ident: object, **body: object) -> None:
        message = {"jsonrpc": "2.0", "id": ident, **body}
        self.say(json.dumps(message).encode() + b"\n")

    def start(self) -> None:
        """Start a server and its three threads. The caller holds the lock."""
        self.state = "starting"
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        pipe = subprocess.PIPE
        try:
            process = subprocess.Popen(
                child_command(self.root), env=env, stdin=pipe, stdout=pipe, stderr=pipe
            )
        except OSError as exc:
            missing = isinstance(exc, FileNotFoundError)
            self.fail("uv was not found." if missing else str(exc))
            return
        self.process, self.inbox = process, queue.Queue()
        if self.initialize:
            self.inbox.put(self.initialize[0])
        words: collections.deque = collections.deque(maxlen=3)
        copier = threading.Thread(target=_copy, args=(process, words), daemon=True)
        self.reader = threading.Thread(
            target=self.read, args=(process, self.inbox, copier, words), daemon=True
        )
        writer = threading.Thread(
            target=_write, args=(process, self.inbox), daemon=True
        )
        for thread in (writer, copier, self.reader):
            thread.start()

    def read(
        self,
        process: subprocess.Popen,
        inbox: queue.Queue,
        copier: threading.Thread,
        words: collections.deque,
    ) -> None:
        """Take one server's stdout, from its start to its end."""
        ready = refused = False
        for line in process.stdout:
            if ready:
                self.say(line)
                continue
            answer = _parse(line)
            with self.lock:
                answers = (
                    not refused
                    and answer is not None
                    and "method" not in answer
                    and "id" in answer
                    and self.initialize is not None
                    and _same(answer["id"], self.initialize[1])
                )
                if answers and "result" in answer:
                    if self.initialized:
                        inbox.put(self.initialized)
                    for kept, _ in self.kept:
                        inbox.put(kept)
                    self.kept.clear()
                    self.state = "ready"
                    ready = True
                    continue
                elif answers:  # an error: this server is given up
                    refused = True
                    inbox.put(None)
            _note(line)
        inbox.put(None)
        status, ending = _ending(process.wait())
        copier.join(_PATIENCE)
        with self.lock:
            if self.closing:
                return
            if not ready:
                said = " | ".join(words.copy())[-500:]
                self.fail(said or ending)
                return
        self.exit(status)

    def fail(self, cause: str) -> None:
        """Answer every request that waits. The caller holds the lock."""
        text = _NOT_READY.format(cause)
        for _, message in self.kept:
            if not _is_request(message):
                continue
            if message["method"] == "tools/call":
                content = [{"type": "text", "text": text}]
                self.reply(message["id"], result={"content": content, "isError": True})
            else:
                self.reply(message["id"], error={"code": -32603, "message": text})
        self.kept.clear()
        self.state = "failed"

    def take(self, line: bytes) -> None:
        """Deal with one line of the client."""
        with self.lock:
            if self.state == "ready":
                self.inbox.put(line)
                return
            message = _parse(line)
            method = message.get("method") if message else None
            asks = message is not None and "id" in message
            if method == "initialize" and asks:
                self.greet(line, message)
            elif method == "ping" and asks:
                self.reply(message["id"], result={})
            elif method == "notifications/initialized" and not asks:
                if self.initialize and not self.initialized:
                    self.initialized = line
            elif self.initialize is None and asks and method is not None:
                error = {"code": -32601, "message": "Method not found"}
                self.reply(message["id"], error=error)
            elif method in _LISTS and asks:
                self.reply(message["id"], result=self.known[method])
            elif method != "notifications/cancelled" or not self.drop(message):
                self.kept.append((line, message))
                if self.state == "failed" and _is_request(message):
                    self.start()

    def greet(self, line: bytes, message: dict) -> None:
        """Answer ``initialize`` as the server would. The caller holds the lock."""
        if message["id"] is None:
            error = {"code": -32600, "message": "Invalid Request"}
            self.reply(None, error=error)
            return
        params = message.get("params")
        if not (
            isinstance(params, dict)
            and isinstance(params.get("protocolVersion"), str)
            and isinstance(params.get("capabilities"), dict)
            and isinstance(params.get("clientInfo"), dict)
        ):
            error = {"code": -32602, "message": "Invalid request parameters"}
            self.reply(message["id"], error=error)
            return
        version = params["protocolVersion"]
        if version not in self.known["versions"]:
            version = self.known["latest"]
        result = {**self.known["initialize"], "protocolVersion": version}
        self.reply(message["id"], result=result)
        if self.initialize is None:
            self.initialize = (line, message["id"])
            if self.state == "starting":
                self.inbox.put(line)

    def drop(self, cancel: dict) -> bool:
        """Drop the waiting request a cancellation names, if there is one."""
        params = cancel.get("params")
        if "id" in cancel or not isinstance(params, dict) or "requestId" not in params:
            return False
        for index, (_, message) in enumerate(self.kept):
            if _is_request(message) and _same(message["id"], params["requestId"]):
                del self.kept[index]
                return True
        return False

    def close(self) -> None:
        """The client is gone: close the server's stdin, then end."""
        with self.lock:
            self.closing = True
            self.inbox.put(None)
            ready = self.state == "ready"
        if ready:
            deadline = time.monotonic() + _LAST_LINES
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(_LAST_LINES)
                self.reader.join(max(0.0, deadline - time.monotonic()))
        self.exit(0)

    def exit(self, code: int) -> None:
        """End the process now: a thread may sit in a read."""
        self.outbox.put(None)
        self.writer.join(_PATIENCE)  # a client that reads gets every line
        os._exit(code)


def main() -> None:
    """Serve one client until it closes the input."""
    parser = argparse.ArgumentParser(description="Start the design MCP server.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    if not root.is_dir():
        parser.error(f"--root is not a directory: {root}")
    launcher = _Launcher(str(root), json.loads(_STORED.read_text(encoding="utf-8")))
    with launcher.lock:
        launcher.start()
    with contextlib.suppress(OSError):
        for line in sys.stdin.buffer:
            launcher.take(line)
    launcher.close()


if __name__ == "__main__":
    main()
