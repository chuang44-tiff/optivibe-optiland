"""The fake watch viewer the watch link's tests dial the server with.

A viewer is a socket server on loopback plus the port file it writes under the server's
root. This is the same two things, with no Qt and no lens in it: it accepts the one
agent link, decodes the event lines it is sent, and can send the one command the
protocol knows back. Both ``test_watch.py`` and ``test_watch_events.py`` drive it; it is
kept out of ``tests/utils.py`` because that file is a verbatim copy of an Optiland
helper module and must stay one.

Nothing here is a test: it holds no assertions and pytest collects nothing
from it.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import tempfile
import threading
import time
from pathlib import Path

PORT_FILE_NAME = ".optivibe-watch.json"
TOKEN = "0123456789abcdef0123456789abcdef"
# How long a viewer waits for the agent to notice its port file. The link is
# opened by a tool call, not by this file's existence, so a viewer that wants
# to speak first has to wait for it — within bounds, never forever.
LINK_TIMEOUT = 10.0


def dead_port() -> int:
    """Return a loopback port nothing is listening on.

    Binds one, notes the number and closes the socket, so a connect to it is
    refused: the port file of a viewer that has gone away.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class FakeViewer:
    """A stand-in for the GUI viewer: one accepted agent link, lines both ways.

    Args:
        root: The directory to write the port file into, the server's root.
        token: The token to publish; the 32-hex default is what the link is
            expected to send back in its ``hello``.
        proto: The protocol version to publish.
        port: The port to publish; ``None`` takes the port this viewer bound.
        accept: Whether to accept the agent's connection at all. Left False,
            the listening socket stands and no link is ever made.
        read: Whether to read what arrives. Left False, the viewer stops
            reading on purpose, which is how a stalled GUI is reproduced.
        write_file: Whether to write the port file at all.
        recv_buffer: When given, the ``SO_RCVBUF`` asked for on the listening
            socket before it listens, in bytes, so the accepted link inherits
            it. A small one stands in for a GUI that has stopped reading long
            before the link's own send buffer is full.
        on_event: Called with each decoded event, on the reader thread, as it
            arrives. It answers a ``step`` with a ``stop`` in the STOP tests.
    """

    def __init__(
        self,
        root,
        *,
        token: str = TOKEN,
        proto: int = 1,
        port: int | None = None,
        accept: bool = True,
        read: bool = True,
        write_file: bool = True,
        recv_buffer: int | None = None,
        on_event=None,
    ) -> None:
        """Bind, publish the port file, and start taking the agent's link."""
        self.root = Path(root)
        self.path = self.root / PORT_FILE_NAME
        self.token = token
        self.proto = proto
        self.read = read
        self.on_event = on_event
        self.events: list[dict] = []
        self.lines: list[bytes] = []
        self.stamps: list[float] = []
        self.error: BaseException | None = None
        self._cond = threading.Condition()
        self._closed = False
        self._conn: socket.socket | None = None
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if recv_buffer is not None:
            # Asked for before bind and listen, so the accepted link inherits
            # the small buffer rather than the default one.
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, recv_buffer)
        self._server.bind(("127.0.0.1", 0))
        self._server.listen(1)
        self.port = port if port is not None else self._server.getsockname()[1]
        if write_file:
            self.write_port_file()
        if accept:
            self._accepter = threading.Thread(target=self._accept, daemon=True)
            self._accepter.start()
        else:
            self._accepter = None

    # -- the port file --------------------------------------------------------

    def write_port_file(self, **overrides) -> None:
        """Write the port file, with ``overrides`` replacing the three fields.

        A field set to ``None`` is left out entirely, so a test can publish an
        incomplete file without hand-assembling the JSON. It is put in place
        the way the real viewer does it -- a temp file beside
        it, then one ``os.replace`` -- because the link remembers the file it
        read by ``(mtime_ns, size, ino)``: writing in place can leave a
        rewritten file looking exactly like the one the link already gave up on.
        """
        fields = {"port": self.port, "token": self.token, "proto": self.proto}
        fields.update(overrides)
        for key in [key for key, value in fields.items() if value is None]:
            del fields[key]
        temp: str | None = None
        try:
            fd, temp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(fields))
            os.replace(temp, self.path)
            temp = None
        finally:
            if temp is not None:
                with contextlib.suppress(OSError):
                    os.unlink(temp)

    def drop_port_file(self) -> None:
        """Remove the port file, as quitting the viewer does."""
        self.path.unlink(missing_ok=True)

    # -- the link -------------------------------------------------------------

    def send(self, command) -> None:
        """Send one command line to the agent, as the STOP button does."""
        self.send_raw((json.dumps(command) + "\n").encode("utf-8"))

    def send_raw(self, payload: bytes) -> None:
        """Send ``payload`` down the link exactly as it stands.

        The link is the agent's to open — it appears when one of its tool
        calls finds the port file — so this waits for it rather than assuming
        the call has already happened.
        """
        self._linked().sendall(payload)

    def _linked(self, timeout: float = LINK_TIMEOUT) -> socket.socket:
        """The agent's link, waited for within bounds.

        Args:
            timeout: How long to wait for the agent to dial, in seconds.

        Returns:
            The accepted socket, once the agent has connected.

        Raises:
            TimeoutError: When the agent never linked at all.
        """
        deadline = time.monotonic() + timeout
        while self._conn is None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{self.path.name} never drew an agent link")
            time.sleep(min(0.02, left))
        return self._conn

    def start_reading(self) -> None:
        """Begin reading the link, as a GUI that wakes up from a stall does."""
        conn = self._conn
        assert conn is not None, "the agent has not linked yet"
        self.read = True
        threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def wait_for_link(self, timeout: float = 5.0) -> None:
        """Wait until the agent has connected and said hello."""
        self.wait_for(lambda events: bool(events), timeout=timeout)

    def wait_for(self, predicate, timeout: float = 5.0) -> list[dict]:
        """Wait until ``predicate(events)`` holds, and hand back the events.

        Raises:
            TimeoutError: When it never holds, naming what the viewer did get.
        """
        deadline = time.monotonic() + timeout
        with self._cond:
            while not predicate(self.events):
                if self.error is not None:  # pragma: no cover - a test bug
                    raise self.error
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"the viewer got {self.lines!r}")
                self._cond.wait(left)
            return list(self.events)

    def wait_for_count(self, count: int, timeout: float = 5.0) -> list[dict]:
        """Wait for at least ``count`` event lines."""
        return self.wait_for(lambda events: len(events) >= count, timeout=timeout)

    def reset(self) -> None:
        """Forget everything received so far, and start timing again."""
        with self._cond:
            self.events.clear()
            self.lines.clear()
            self.stamps.clear()
            self.error = None

    def close(self) -> None:
        """Close every socket and stop every thread this viewer owns."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        for sock in (self._conn, self._server):
            if sock is None:
                continue
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    # -- internals ------------------------------------------------------------

    def _accept(self) -> None:
        try:
            conn, _ = self._server.accept()
        except OSError:
            return
        self._conn = conn
        if not self.read:
            return
        threading.Thread(target=self._read, args=(conn,), daemon=True).start()

    def _read(self, conn: socket.socket) -> None:
        buffer = bytearray()
        try:
            while True:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    head, _, buffer = buffer.partition(b"\n")
                    self._record(head + b"\n")  # the wire's newline is kept
        except OSError as exc:
            with self._cond:
                if not self._closed:
                    self.error = exc
                self._cond.notify_all()

    def _record(self, line: bytes) -> None:
        event = json.loads(line.decode("utf-8"))
        with self._cond:
            self.lines.append(line)
            self.events.append(event)
            self.stamps.append(time.monotonic())
            self._cond.notify_all()
        if self.on_event is not None:
            self.on_event(self, event)
