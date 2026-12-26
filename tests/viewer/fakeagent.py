"""The fake agent the viewer tests dial in as: a plain socket client, no Qt.

The mirror image of ``tests/mcp/watchfake.py``: there the watch link's tests
pose as the viewer to a real session; here the viewer's tests pose as the
agent to the real viewer. This client connects to the viewer's published port,
greets itself with exactly the line ``optivibe_optiland.watch`` puts on the
wire, sends event lines, collects the lines the viewer sends back (stop lines
and replies to requests), and always ends its socket with
``shutdown(SHUT_RDWR)`` before ``close`` — on Linux a bare close from another
thread is not reliably seen by the peer.

Nothing here is a test: it holds no assertions and pytest collects nothing
from it.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
from pathlib import Path

from optivibe_optiland import watch

TOKEN = "0123456789abcdef0123456789abcdef"


def dead_port() -> int:
    """Return a loopback port nothing is listening on.

    Binds one, notes the number and closes the socket, so a connect to it
    is refused: the port a stale port file used to name.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def write_json(path: Path, payload: object) -> None:
    """Write ``payload`` as JSON at ``path``, plain and in place.

    A test's own hand-written port file: this is not the viewer's atomic
    publish, just bytes on disk for the viewer to judge.
    """
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


class FakeAgent:
    """One agent link to the viewer: greetings out, event lines out, lines in.

    Args:
        port: The port the viewer published.
        token: The token to greet with; the default is the 32-hex one tests
            also write into hand-made port files.
    """

    def __init__(self, port: int, token: str = TOKEN) -> None:
        """Connect to the viewer and start reading its replies."""
        self.port = port
        self.token = token
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
        # create_connection leaves the *connect* timeout on the socket; the
        # reader below needs a blocking recv, not one that times out and
        # retires the thread after ten idle seconds.
        self.sock.settimeout(None)
        self.received: list[bytes] = []
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    @property
    def is_closed(self) -> bool:
        """Whether the viewer has closed this link (or its close failed)."""
        return self._closed.is_set()

    def hello(self, *, token: str | None = None, proto: int = watch.PROTOCOL) -> None:
        """Send the ``hello`` line :mod:`optivibe_optiland.watch` sends.

        Args:
            token: The token to name; ``None`` takes this agent's own.
            proto: The protocol version to name; the default is
                :data:`optivibe_optiland.watch.PROTOCOL`, the same constant
                the viewer checks the hello against.
        """
        self.send({"event": "hello", "token": token or self.token, "proto": proto})

    def send(self, event: object) -> None:
        """Send one event as a newline-delimited JSON line."""
        self.send_raw((json.dumps(event) + "\n").encode("utf-8"))

    def send_raw(self, payload: bytes) -> None:
        """Send ``payload`` down the link exactly as it stands.

        A link the viewer has already dropped makes this a no-op, not an
        error: the oversized-line test is the one that outlives its socket
        mid-send.
        """
        with contextlib.suppress(OSError):
            self.sock.sendall(payload)

    def received_lines(self) -> list[bytes]:
        """Every whole line the viewer has sent, oldest first, newline kept."""
        with self._lock:
            return list(self.received)

    def close(self) -> None:
        """End the link the way a dead process does: shutdown, then close."""
        self._closed.set()
        with contextlib.suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)
        with contextlib.suppress(OSError):
            self.sock.close()

    def _read(self) -> None:
        """Collect the viewer's lines until the link ends."""
        buffer = bytearray()
        try:
            while True:
                chunk = self.sock.recv(65536)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    head, _, buffer = buffer.partition(b"\n")
                    with self._lock:
                        self.received.append(bytes(head) + b"\n")
        except OSError:
            pass
        finally:
            self._closed.set()
