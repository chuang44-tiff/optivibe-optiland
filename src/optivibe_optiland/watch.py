"""The watch link: what the agent is doing, streamed to the local viewer.

``WatchLink`` is the server half of the GUI bridge. The viewer
writes a small port file under the server's root; this module watches that
file, connects to the viewer over loopback only, sends one newline-delimited
JSON event per line and reads the viewer's commands back: ``stop``, and the
``reply`` to a ``request`` this link made. It
is transport and nothing else: it knows no lens, no optimizer and no ``mcp``,
and nothing that happens here may raise into a tool call. A viewer that is
slow, gone or talking nonsense costs a dropped link, never a failed design.

Threads are the link's own: one daemon reader and one daemon writer, started
when a link opens and joined (bounded) when it closes, and, between ``follow``
and ``unfollow``, one daemon thread that looks for a window while none is
linked. It is told to end and never waited for. The session's lock is never
taken here, and the reader never touches the session: the cancel token of the
active run lives under this module's single small lock.

What a late window has missed is kept: the last ``lens`` event and, while a run
is on, its ``start``, ``setup`` and ``check``. They go out with the ``hello``.
The dial lock lets one attempt to connect run at a time. The order of the locks
is session, dial, link; no dial happens under the link's lock.

The viewer is the person's own window: it listens on loopback and wrote the
token. It may hand over a lens only when asked, and the session stores what it
hands over only under a new handle. A lens dict can name a material file, as a
``.json`` lens under the root can.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import select
import socket
import stat
import threading
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optivibe_optiland._compat import json_safe

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.optimization.observers.cancel import CancelToken

__all__ = ["WatchLink"]

# The name the viewer gives its port file, always directly under the root.
PORT_FILE_NAME = ".optivibe-watch.json"
# The only protocol version this link speaks.
PROTOCOL = 1
# The bounds the port file and the inbound lines have to respect:
# neither is trusted, and both are the viewer's, not the server's.
# A line may carry a whole lens (a ``reply``); the viewer keeps to this cap.
MAX_PORT_FILE_BYTES = 4096
MAX_LINE_BYTES = 1 << 20
_READ_BYTES = 64 * 1024
CONNECT_TIMEOUT = 0.5
SEND_TIMEOUT = 1.0
# How many published lines the link remembers asking to queue, oldest first
# dropped. A bounded ring; the step-spacing test reads the publish stamps.
PUBLISH_LOG_LIMIT = 1024
# Outbound: one overwritable latest-``step`` slot plus a FIFO of other events.
# A FIFO that fills up is a viewer that stopped reading: the link goes.
QUEUE_LIMIT = 256
# The step throttle and the stop_ack throttle, in seconds.
STEP_INTERVAL = 0.25
STOP_ACK_INTERVAL = 0.2
# How long ``close`` waits for each of the link's two threads.
JOIN_BOUND = 1.0
# How often the reader wakes to notice that the link was closed under it.
POLL_WAIT = 0.2
# How often a waiting request looks at whether its call was cancelled.
CANCEL_WAIT = 0.1
# How often the following thread looks for a window, and how long it leaves a
# port file alone while no run is armed, so that a session that runs is first.
LOOK_INTERVAL = 1.0
LOOK_PATIENCE = 3.0

_HOST = "127.0.0.1"
_TOKEN_RE = re.compile(r"[0-9a-f]{32}")


def _read_port_file(
    path: Path, identity: tuple[int, int, int], *, strict: bool = False
) -> tuple[int, str] | None:
    """Return ``(port, token)`` from a valid port file, or ``None``.

    The file is the viewer's and is not trusted: anything malformed, unknown
    or out of range is ignored, and the caller keeps its own record of the
    file it gave up on, so a stale file costs one attempt, not one per call. A
    read the system refuses says nothing about the file; see ``strict``.

    It is read by descriptor and never by name: ``O_NOFOLLOW``
    where the platform has it, ``O_NONBLOCK`` where it has that too so a FIFO
    swapped in at the path cannot park the tool thread in :func:`os.open`
    (the ``fstat`` below then rejects the pipe), the opened file re-checked
    with ``os.fstat`` against the very tests the caller puts on the
    ``lstat``, a hard cap on the bytes taken from it, and the ``fstat``
    compared with the ``lstat`` identity the caller acted on — a file swapped
    in between the two is not the file this link agreed to dial.

    Args:
        path: The port file.
        identity: The ``(mtime_ns, size, ino)`` the caller,
            :meth:`WatchLink.poll` or the following thread, took from its
            ``lstat`` before deciding to open this file.
        strict: Whether a refused read is raised instead of answered with
            ``None``, so the caller can tell it from a file that is no good.

    Returns:
        The port to dial and the token to greet it with, or ``None`` when the
        file is not a port file this link can use.

    Raises:
        OSError: Only with ``strict``, when the system refuses to open, stat or
            read the file.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError:
        if strict:
            raise
        return None
    try:
        info = os.fstat(fd)
        if not WatchLink._usable(info):
            return None
        if (info.st_mtime_ns, info.st_size, info.st_ino) != identity:
            return None
        raw = os.read(fd, MAX_PORT_FILE_BYTES + 1)
    except OSError:
        if strict:
            raise
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    if len(raw) > MAX_PORT_FILE_BYTES:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    proto = payload.get("proto")
    # ``type(x) is int``, because a bool is an int and ``True`` is not a
    # protocol version.
    if type(proto) is not int or proto != PROTOCOL:
        return None
    port = payload.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        return None
    token = payload.get("token")
    if not isinstance(token, str) or _TOKEN_RE.fullmatch(token) is None:
        return None
    return port, token


class WatchLink:
    """A loopback link to the watch viewer, with a reader and a writer thread.

    Between :meth:`follow` and :meth:`unfollow` a third thread looks for a
    viewer while none is linked. What a late viewer has missed is kept, see
    :meth:`keep`. The locks are taken in the order session, dial, link.

    Args:
        root: The directory that holds the viewer's port file; the link reads
            nothing else and writes nothing at all.
        on_link: Called with no arguments, on the thread that opens the link,
            once it is open and its ``hello`` line and the kept events are
            queued. It runs before the link's two threads exist, so nothing the
            viewer can ask for — a ``stop`` and its acknowledgement — can be
            numbered ahead of what it is greeted with. An exception from it
            drops the link; it never escapes.
        clock: The seconds source for the two throttles, for the publish log
            and for the patience of :meth:`follow`'s thread; a test can hand
            out readings of its own.
        send_buffer: When given, the ``SO_SNDBUF`` the link asks its socket
            for, in bytes. A test hook: a small one makes a viewer that has
            stopped reading cost the writer its send timeout within a line or
            two, instead of after megabytes of loopback backlog. ``None``, the
            default, leaves the platform's own buffer alone.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        on_link: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        send_buffer: int | None = None,
    ) -> None:
        """Remember the root and start with no link and no thread."""
        self._path = Path(root) / PORT_FILE_NAME
        self._on_link = on_link
        self._clock = clock
        self._send_buffer = send_buffer
        # The one small lock of the link: it guards the socket, the queue, the
        # sequence number, the throttle stamps, the active token, what is kept
        # and what was tried. Nothing here ever takes the session's lock.
        self._cond = threading.Condition(threading.RLock())
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._writer: threading.Thread | None = None
        self._lines: deque[tuple[int, bytes]] = deque()
        self._step: tuple[int, bytes] | None = None
        self._seq = 0
        self._hello_sent = False
        self._identity: tuple[int, int, int] | None = None
        self._attempted: tuple[int, int, int] | None = None
        # held over one attempt to connect; taken before the link's lock
        self._dial = threading.Lock()
        self._kept_lens: dict[str, Any] | None = None
        self._kept_run: dict[str, dict[str, Any]] | None = None
        # the following thread: its stop signal, when it first saw this version
        # of the port file, and the version it may try once more
        self._signal: threading.Event | None = None
        self._seen: tuple[tuple[int, int, int], float] | None = None
        self._grant: tuple[int, int, int] | None = None
        self._token: CancelToken | None = None
        self._last_step: float | None = None
        self._last_ack: float | None = None
        self._close_reason: str | None = None
        # The one request in flight: its number, the socket it went out on and
        # the reply, once the reader has seen it. The number never restarts.
        self._request_id = 0
        self._waiting: tuple[int, socket.socket] | None = None
        self._reply: dict[str, Any] | None = None
        # ``(seq, kind, clock)`` of every line this link asked to queue and of
        # every opening of the step throttle, in the order they happened: the
        # number the line was given (the counter as it stood, for a throttle
        # entry) and the moment it was asked. A bounded ring, read by the
        # step-spacing test, which measures the wire's own order at publish
        # time -- where no receive-side scheduling can stretch it.
        self.publish_log: deque[tuple[int, str, float]] = deque(
            maxlen=PUBLISH_LOG_LIMIT
        )

    @property
    def path(self) -> Path:
        """The port file this link watches, under the root."""
        return self._path

    @property
    def connected(self) -> bool:
        """Whether a link is open and its ``hello`` line has been queued."""
        with self._cond:
            return self._sock is not None and self._hello_sent

    @property
    def close_reason(self) -> str | None:
        """Why the link last gave up on a viewer, or ``None``.

        ``"send_timeout"`` when a send ran out :data:`SEND_TIMEOUT` — the
        viewer has stopped reading — ``"send_failed"`` when the wire itself
        broke, and ``"queue_full"`` when the outbound FIFO filled. The other
        ways a link ends (the port file gone, a bad inbound line, an explicit
        :meth:`close`) leave it as it was. A test reads it after the fact,
        once the queue it would have inferred the reason from has been cleared
        along with the link.
        """
        with self._cond:
            return self._close_reason

    def poll(self, greet: bool = True) -> None:
        """Look at the port file once and connect when it is new or changed.

        Called at the start of every tool call, so a session with no viewer
        pays one ``lstat`` and starts no thread. A file that is a link, a
        directory, empty, too big, owned by someone else on POSIX, or holds
        fields this link cannot use is ignored; each version of a file is
        attempted at most once, so a stale file cannot make every tool call
        pay the connect timeout again. A read the system refuses is no attempt:
        the next call reads the file again. A link already open to this exact file
        is left alone, and a file that has gone away drops the link and the
        memory of it, so the next viewer to write one is found. Nothing this
        method reads, dials or starts may reach the tool that called it: any
        failure of its own is a closed link. It waits for an attempt of the
        following thread at a version not tried yet, and then does not dial
        that version again.

        Args:
            greet: Whether a link that this call opens is sent the kept events.
        """
        try:
            self._poll_once(greet)
        except Exception:  # noqa: BLE001 - a viewer is never a tool's problem
            with contextlib.suppress(Exception):
                self.close()

    def _poll_once(self, greet: bool = True) -> None:
        """The one look at the port file, which :meth:`poll` keeps off a tool.

        A failure of the port file, the dial or the two threads ends in
        :meth:`_open`, which raises nothing; whatever else raises here,
        :meth:`poll` turns into a closed link.
        """
        try:
            info = os.lstat(self._path)
        except (OSError, ValueError):
            # ``ValueError`` is for a root the operating system refuses
            # outright, such as one holding a null byte: even that may not
            # reach a tool, which has nothing to do with the viewer.
            with self._cond:
                # The file is gone, so whatever stands here later is a file
                # this link has never tried.
                self._forget_locked()
            self.close()
            return
        if not self._usable(info):
            self.close()
            return
        identity = (info.st_mtime_ns, info.st_size, info.st_ino)
        if self._settled(identity):
            return
        with self._dial:
            if self._settled(identity):
                return  # the following thread did it while this call waited
            self.close()
            self._open(identity, greet)

    def _settled(self, identity: tuple[int, int, int]) -> bool:
        """Whether this version of the port file leaves :meth:`poll` nothing."""
        with self._cond:
            if self._sock is not None:
                return self._identity == identity
            return self._attempted == identity

    def _forget_locked(self) -> None:
        """Forget all about a port file that is gone; the caller holds the lock."""
        self._attempted = self._grant = self._seen = None

    def retry(self) -> None:
        """Forget the attempt made on the port file, so the next poll dials.

        It waits for an attempt that is under way, which would else write
        "tried" over this.
        """
        with self._dial, self._cond:
            self._attempted = self._grant = None

    def follow(self) -> None:
        """Start the thread that looks for a window while none is linked.

        A second call while it is in force does nothing, and a thread the
        operating system refuses is no error.
        """
        with self._cond:
            if self._signal is not None:
                return
            signal = threading.Event()
            thread = threading.Thread(target=self._follow, args=(signal,), daemon=True)
            try:
                thread.start()
            except RuntimeError:
                return
            self._signal = signal

    def unfollow(self) -> None:
        """Tell the following thread to end, without waiting for it."""
        with self._cond:
            if self._signal is not None:
                self._signal.set()
                self._signal = None

    def _follow(self, signal: threading.Event) -> None:
        """Look once per :data:`LOOK_INTERVAL` until ``signal`` is set."""
        while not signal.wait(LOOK_INTERVAL):
            with contextlib.suppress(Exception):  # one look lost, not the thread
                self._look(signal)

    def _look(self, signal: threading.Event) -> None:
        """Connect to a window when there is something to show it.

        With a run armed a version of the port file is tried at once, without
        one after :data:`LOOK_PATIENCE`. It is tried once, plus once more for
        each run armed after it was tried. A read the system refuses is no try:
        the next look reads the file again. Nothing is closed here.

        Args:
            signal: The stop signal of the thread that looks. Once set, the grant
                is left as it is and nothing is dialled.
        """
        with self._cond:
            nothing = self._kept_lens is None and self._token is None
            if self._sock is not None or nothing:
                return
        try:
            info = os.lstat(self._path)
        except (OSError, ValueError):
            with self._cond:
                self._forget_locked()
            return
        if not self._usable(info):
            return
        identity = (info.st_mtime_ns, info.st_size, info.st_ino)
        now = self._clock()
        with self._cond:
            if self._seen is None or self._seen[0] != identity:
                self._seen = (identity, now)
            if self._token is None and now - self._seen[1] < LOOK_PATIENCE:
                return
        with self._dial:
            with self._cond:
                if signal.is_set() or self._sock is not None:
                    return
                if self._attempted == identity and self._grant != identity:
                    return
                self._grant = None
            self._open(identity, signal=signal)

    def publish(self, event: dict[str, Any]) -> None:
        """Queue one event for the viewer, without blocking and without raising.

        The ``seq`` number is taken, the line serialised and the line queued in
        one turn of the link's lock (see :meth:`_publish_locked`, which the
        reader thread uses the same way to acknowledge a STOP), in the calling
        (tool) thread; the writer thread only ever sends finished bytes.
        Numbering, serialising and queueing under one lock
        is what keeps the wire in publish order even when
        the reader thread acknowledges a STOP at the same moment, and it means
        a line can never land in a link that has closed and reopened since it
        was numbered. A ``step`` event replaces the single pending step slot,
        so a viewer that cannot keep up sees the newest design rather than a
        backlog of old ones; every other event joins the FIFO, and a FIFO that
        reaches :data:`QUEUE_LIMIT` means the viewer has stopped reading and
        the link is closed instead of the tool being made to wait. Nothing is
        queued at all while no link is open; what a late window needs is kept
        all the same, see :meth:`keep`.

        Args:
            event: The event dict, which must be JSON-safe; ``seq`` is added
                here, so the caller's own dict is left untouched.
        """
        full = False
        try:
            with self._cond:
                self._keep_locked(event)
                if self._sock is None:
                    return
                full = self._publish_locked(event)
                if full:
                    self._close_reason = "queue_full"
        except (TypeError, ValueError, OverflowError, RecursionError):
            return
        if full:
            self.close()

    def keep(self, event: dict[str, Any]) -> None:
        """Keep an event for a window that comes later, without sending it.

        Args:
            event: The event dict; a copy of it is kept.
        """
        with (
            contextlib.suppress(TypeError, ValueError, OverflowError, RecursionError),
            self._cond,
        ):
            self._keep_locked(event)

    def _keep_locked(self, event: dict[str, Any]) -> None:
        """Keep a copy of what a late window would miss; the caller holds the lock.

        The copy is made before the old one is replaced, so an event that
        cannot be sent leaves the one before it.

        Args:
            event: Any event; only a ``lens``, a run's ``start``, ``setup`` and
                ``check`` are kept, and a run's ``end`` forgets the run.
        """
        kind, state = event.get("event"), event.get("state")
        if kind == "lens":
            self._kept_lens = json_safe(event)
        elif kind == "run" and state == "start":
            self._kept_run = {"start": json_safe(event)}
        elif kind == "run" and state == "end":
            self._kept_run = None
        elif self._kept_run is not None:
            if kind == "setup":
                self._kept_run["setup"] = json_safe(event)
            elif kind == "run" and state == "check":
                self._kept_run["check"] = json_safe(event)

    def _publish_locked(self, event: dict[str, Any]) -> bool:
        """Number, serialise and queue one event; the caller holds the lock.

        The sequence number is taken only once the line is a fact: an event
        whose payload cannot be serialised leaves the counter where it was,
        so a broken line never burns a number no viewer ever saw.
        The publish stamp goes into :attr:`publish_log` at the same moment,
        which is what makes it the moment the event was ordered onto the wire.

        Args:
            event: The event dict, which must be JSON-safe; ``seq`` is added
                to a copy of it, so the caller's own dict is left untouched.

        Returns:
            True when the FIFO was already full and the caller must close the
            link: a viewer that slow has gone, and the tool is not made to
            wait for it.
        """
        payload = dict(event)
        seq = self._seq + 1
        payload["seq"] = seq
        text = json.dumps(json_safe(payload), allow_nan=False) + "\n"
        self._seq = seq
        kind = str(payload.get("event"))
        self.publish_log.append((seq, kind, self._clock()))
        return self._queue_locked(text.encode("utf-8"), seq=seq, step=kind == "step")

    def request(
        self,
        event: dict[str, Any],
        timeout: float,
        cancel: CancelToken | None = None,
    ) -> tuple[str, int, dict[str, Any] | None]:
        """Ask the viewer for something and wait for its reply.

        The wait holds only the link's own condition, which it releases while
        it sleeps, so STOP works as before. One request is in flight at a time:
        the session calls this with its own lock held.

        Args:
            event: The fields of the ``request`` event; ``event`` and ``id``
                are added here.
            timeout: How long to wait for the reply, in seconds.
            cancel: When given, the wait also ends once it is cancelled.

        Returns:
            ``(status, id, reply)``: ``status`` is ``"reply"`` (with the parsed
            line in ``reply``), ``"lost"`` (no open link, or the link ended or
            its queue filled while waiting), ``"cancelled"`` or ``"timeout"``.
        """
        with self._cond:
            sock = self._sock
            if sock is None:
                return "lost", 0, None
            self._request_id += 1
            number = self._request_id
            self._waiting, self._reply = (number, sock), None
            try:
                full = self._publish_locked({**event, "event": "request", "id": number})
            except BaseException:
                self._waiting = None
                raise
            if full:  # never sent: nothing may answer it
                self._waiting = None
                self._close_reason = "queue_full"
        if full:
            self.close(sock)
            return "lost", number, None
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._reply is None and self._sock is sock:
                left = deadline - time.monotonic()
                if left <= 0 or (cancel is not None and cancel.cancelled):
                    break
                self._cond.wait(left if cancel is None else min(left, CANCEL_WAIT))
            reply, lost = self._reply, self._sock is not sock
            self._waiting = self._reply = None
        if reply is not None:
            return "reply", number, reply
        if cancel is not None and cancel.cancelled:
            return "cancelled", number, None
        return ("lost" if lost else "timeout"), number, None

    def arm(self, token: CancelToken) -> None:
        """Make ``token`` the run a ``stop`` from the viewer should cancel."""
        with self._cond:
            self._token = token
            if self._sock is None:
                self._grant = self._attempted  # the thread may try it once more

    def disarm(self) -> None:
        """Say the armed run is over, so a later ``stop`` has nothing to do."""
        with self._cond:
            self._token = None

    def cancel_run(self) -> None:
        """Cancel the armed run, if one is armed, and leave the link open.

        The server's exit path calls this first: a run still going when the
        process ends is told to end, so it does not spend the rest of its
        budget streaming to a viewer that has already gone.
        """
        with self._cond:
            token = self._token
        if token is not None:
            token.cancel()

    def is_active(self) -> bool:
        """Whether a run is armed right now, i.e. whether STOP means something."""
        with self._cond:
            return self._token is not None

    def step_due(self) -> bool:
        """Whether a ``step`` event may go out now: at most one per 0.25 s.

        The throttle clock lives on the link rather than on a run or one of
        its attempts, so the spacing holds across the attempts of a ramp.
        Opening the gate is itself noted in
        :attr:`publish_log`, under the throttle's own clock read: that reading
        is the moment the link decided a step was due to be sent, which is what
        the spacing of the steps has to be measured against.
        """
        now = self._clock()
        with self._cond:
            if self._last_step is not None and now - self._last_step < STEP_INTERVAL:
                return False
            self._last_step = now
            self.publish_log.append((self._seq, "step_due", now))
            return True

    def close(self, expect: socket.socket | None = None) -> None:
        """Drop the link: shut the socket down and stop both threads.

        Safe from any thread, including the link's own reader or writer (the
        end-of-file path), which cannot be joined by itself; every join is
        bounded by :data:`JOIN_BOUND` and asked only of a thread that was
        actually started, so one the operating system refused before it ran is
        never joined. It is idempotent and it never raises: a
        socket the peer already reset is closed as quietly as one still open.
        The armed token, the memory of the port file, the kept events and the
        last :attr:`close_reason` survive, so a run that is still finishing can
        disarm itself and a dropped viewer is not re-dialled on every tool
        call.

        Args:
            expect: When given, the link is only dropped if that socket is
                still its own. A reader or writer of a link that has already
                been replaced ends its own loop; it must not pull the link out
                from under the viewer that took the old one's place.
        """
        me = threading.current_thread()
        with self._cond:
            if expect is not None and self._sock is not expect:
                return
            sock = self._sock
            reader, writer = self._reader, self._writer
            self._sock = None
            self._reader = None
            self._writer = None
            self._identity = None
            self._hello_sent = False
            self._lines.clear()
            self._step = None
            self._cond.notify_all()
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        for thread in (reader, writer):
            if thread is not None and thread is not me and thread.ident is not None:
                thread.join(JOIN_BOUND)

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _usable(info: os.stat_result) -> bool:
        """Whether the file a stat result describes is worth reading.

        Args:
            info: What ``os.lstat`` in :meth:`poll` or :meth:`_look`, or the
                ``os.fstat`` after the port file has been opened, said about it.
                The two are asked the same questions, so a file cannot be a
                plain file to one and something else to the other.

        Returns:
            True only for a regular file (never a symbolic link) no larger
            than :data:`MAX_PORT_FILE_BYTES`, and on POSIX only when the file
            belongs to the user running this server.
        """
        if not stat.S_ISREG(info.st_mode):
            return False
        if info.st_size <= 0 or info.st_size > MAX_PORT_FILE_BYTES:
            return False
        if os.name == "posix":
            return info.st_uid == os.getuid()
        return True

    def _open(
        self,
        identity: tuple[int, int, int],
        greet: bool = True,
        signal: threading.Event | None = None,
    ) -> None:
        """Dial the viewer named by the port file and start its two threads.

        The greeting goes out before either thread exists: the
        ``hello`` line and the kept events are already numbered and queued by
        the time the reader can hear a ``stop``, so the acknowledgement of the
        first thing a viewer asks for can never be numbered ahead of the lens
        it is shown. A thread the operating system refuses is never recorded as
        one of the link's, so :meth:`close` has nothing to join that was not
        started. A version counts as tried when the attempt ends, unless the
        system refused the read of its file: then nothing is noted, and the one
        more try that a run had granted is there again. Nothing is raised, and
        only the socket made here is ever closed.

        Args:
            identity: The ``(mtime_ns, size, ino)`` of the file being opened,
                as the caller's ``lstat`` gave it. The caller holds the dial
                lock.
            greet: Whether to send the kept events.
            signal: The stop signal of the following thread, on its attempts
                only. Once set, the socket does not become the link's and
                nothing about what was tried changes.
        """
        sock = None
        installed = unread = refused = False
        try:
            try:
                fields = _read_port_file(self._path, identity, strict=True)
            except OSError:
                refused = True
                return
            if fields is None:
                unread = True
                return
            port, token = fields
            # Loopback only, whatever the file might have named.
            sock = socket.create_connection((_HOST, port), timeout=CONNECT_TIMEOUT)
            # ``create_connection`` leaves the *connect* timeout on the
            # socket. The send timeout is a different bound, and it is the one
            # this link means, so say which of the two this socket carries.
            sock.settimeout(None)
            sock.settimeout(SEND_TIMEOUT)
            if self._send_buffer is not None:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self._send_buffer)
            with self._cond:
                if signal is not None and signal.is_set():
                    return
                self._sock = sock
                installed = True
                self._identity = self._attempted = identity
                self._grant = None
                self._seq = 0
                self._lines.clear()
                self._step = None
                self._hello_sent = False
                self._close_reason = None
                self._queue_locked(_hello_line(token), seq=0)
                self._hello_sent = True
                if greet:
                    run = self._kept_run or {}
                    parts = (run.get(k) for k in ("start", "setup", "check"))
                    for event in (self._kept_lens, *parts):
                        if event is not None:
                            self._publish_locked(event)
            if self._on_link is not None:
                self._on_link()
            # one turn of the lock: a close comes before both or finds both
            with self._cond:
                if self._sock is not sock:
                    return  # the greeting gave the link up; there is nothing to run
                reader = threading.Thread(
                    target=self._read_loop, args=(sock,), daemon=True
                )
                reader.start()
                self._reader = reader
                writer = threading.Thread(
                    target=self._write_loop, args=(sock,), daemon=True
                )
                writer.start()
                self._writer = writer
        except Exception:  # noqa: BLE001 - a viewer is never a tool's problem
            if installed:
                self.close(sock)
        finally:
            if not installed:
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()
                with self._cond:
                    given_up = signal is not None and signal.is_set()
                    if refused:
                        if signal is not None and self._attempted == identity:
                            self._grant = identity  # the one more try was not made
                    elif not given_up:
                        self._attempted = identity
                if unread and not given_up:
                    self._forget_if_changed(identity)

    def _forget_if_changed(self, identity: tuple[int, int, int]) -> None:
        """Drop the memory of a file that is no longer the one that was read.

        :meth:`_open` has just written this file's identity down as tried.
        When the read failed only because the viewer rewrote the file between
        that ``lstat`` and the ``fstat`` after the open, what stands here now
        is a different file, and a link that refused to look at it again would
        ignore a viewer that is behaving perfectly well. A file
        that has not moved is tried once, as the stale-file rule asks.
        """
        try:
            info = os.lstat(self._path)
        except OSError:
            return
        if (info.st_mtime_ns, info.st_size, info.st_ino) != identity:
            with self._cond:
                self._attempted = None

    def _queue_locked(self, line: bytes, *, seq: int, step: bool = False) -> bool:
        """Queue one finished line; the caller holds the link's lock.

        Args:
            line: The bytes to send, the terminating newline included.
            seq: The line's sequence number, which is how the writer puts the
                pending lines back in the order they were published in.
            step: Whether this is a ``step`` event, which takes the single
                overwritable slot instead of the FIFO.

        Returns:
            True when the FIFO was already full and the caller must close the
            link: a viewer that slow has gone, and the tool is not made to
            wait for it.
        """
        if self._sock is None:
            return False
        if step:
            self._step = (seq, line)
        elif len(self._lines) >= QUEUE_LIMIT:
            return True
        else:
            self._lines.append((seq, line))
        self._cond.notify_all()
        return False

    def _pending_lines(self) -> list[bytes]:
        """The lines still waiting for the wire, in the order they will go."""
        with self._cond:
            rows = list(self._lines)
            if self._step is not None:
                rows.append(self._step)
        return [line for _, line in sorted(rows, key=lambda row: row[0])]

    def _read_loop(self, sock: socket.socket) -> None:
        """Read the viewer's lines until the link ends, then drop the link.

        Args:
            sock: The socket this thread serves; when the link has moved on to
                another socket, the loop ends.
        """
        buffer = bytearray()
        while True:
            if not self._sock_is(sock):
                break
            try:
                ready, _, _ = select.select([sock], [], [], POLL_WAIT)
            except (OSError, ValueError):
                break
            if not ready:
                continue
            try:
                chunk = sock.recv(_READ_BYTES)
            except TimeoutError:
                continue
            except OSError:
                break
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                head, _, buffer = buffer.partition(b"\n")
                if len(head) > MAX_LINE_BYTES:
                    self.close(sock)
                    return
                if not self._handle_line(head, sock):
                    return
            if len(buffer) > MAX_LINE_BYTES:
                self.close(sock)
                return
        self.close(sock)

    def _sock_is(self, sock: socket.socket) -> bool:
        """Whether ``sock`` is still this link's own socket."""
        with self._cond:
            return self._sock is sock

    def _handle_line(self, line: bytes, sock: socket.socket) -> bool:
        """Act on one inbound line; False when the link had to be dropped.

        Args:
            line: The bytes before the newline.
            sock: The socket this line arrived on; the line is a stale one from
                a replaced link when it is no longer the link's own.

        Returns:
            False when the line was not the JSON this protocol speaks and the
            link was closed, True to keep reading.
        """
        try:
            command = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError, RecursionError):
            self.close(sock)
            return False
        # The viewer may ask for one thing only, and answer one question. A
        # file, a path, an unasked-for lens or a command of any other shape is
        # ignored: nothing the viewer sends can change a lens, run
        # code or touch a file.
        if isinstance(command, dict):
            if command.get("cmd") == "stop":
                self._stop(sock)
            elif command.get("cmd") == "reply":
                self._take_reply(command, sock)
        return True

    def _take_reply(self, command: dict[str, Any], sock: socket.socket) -> None:
        """Hand a reply to the request waiting for it; ignore any other.

        Args:
            command: The parsed line.
            sock: The socket it arrived on.
        """
        number = command.get("id")
        if type(number) is not int:  # ``True`` is not 1
            return
        with self._cond:
            if self._waiting == (number, sock) and self._reply is None:
                self._reply = command
                self._cond.notify_all()

    def _stop(self, sock: socket.socket) -> None:
        """Cancel the armed run and acknowledge it to the viewer.

        The decision and the acknowledgement are one turn of the link's lock:
        the ack is numbered and queued while the lock still says
        this socket is the link's own, so a line buffered by a replaced link
        neither stops a run nor speaks on the viewer that took its place, and
        no event published between the two halves of this method can slip in
        front of an ack it owes.

        Args:
            sock: The socket the line arrived on. A line buffered by a link
                that has since been replaced stops nothing: the run that is
                armed now belongs to the viewer that is connected now, and it
                has not asked to be stopped.
        """
        now = self._clock()
        full = False
        try:
            with self._cond:
                if self._sock is not sock:
                    return
                token = self._token
                due = (
                    self._last_ack is None or now - self._last_ack >= STOP_ACK_INTERVAL
                )
                if due:
                    self._last_ack = now
                if token is not None:
                    token.cancel()  # under the check, so a replaced link cannot stop it
                if due:
                    full = self._publish_locked(
                        {"event": "stop_ack", "active": token is not None}
                    )
        except (TypeError, ValueError, OverflowError, RecursionError):
            return
        if full:
            self.close(sock)

    def _write_loop(self, sock: socket.socket) -> None:
        """Send the queued lines in order until the link ends.

        Args:
            sock: The socket this thread serves; when the link has moved on to
                another socket, the loop ends.
        """
        while True:
            with self._cond:
                while self._sock is sock and not self._lines and self._step is None:
                    self._cond.wait(POLL_WAIT)
                if self._sock is not sock:
                    return
                line = self._take_locked()
            if line is None:
                continue
            try:
                sock.sendall(line)
            except TimeoutError:
                # The viewer has stopped reading: the tool that queued the
                # line is never the one that waits for it.
                self._drop(sock, "send_timeout")
                return
            except OSError:
                # The viewer went away while the line was on its way.
                self._drop(sock, "send_failed")
                return

    def _drop(self, sock: socket.socket, reason: str) -> None:
        """Say why a thread is giving the link up, then give it up.

        Args:
            sock: The socket the thread serves. The reason is recorded only
                while that socket is still the link's own, so the thread of a
                link already replaced cannot mark the live one broken.
            reason: What :attr:`close_reason` is to read.
        """
        with self._cond:
            if self._sock is sock:
                self._close_reason = reason
        self.close(sock)

    def _take_locked(self) -> bytes | None:
        """Pop the line with the lowest sequence number, or ``None``.

        The caller holds the link's lock. Merging the FIFO and the single step
        slot by sequence number is what keeps the wire in publish order: a
        step queued between two other events is sent between them, not after
        them.
        """
        head = self._lines[0][0] if self._lines else None
        slot = self._step[0] if self._step is not None else None
        if head is None and slot is None:
            return None
        if slot is None or (head is not None and head < slot):
            return self._lines.popleft()[1]
        line = self._step[1]
        self._step = None
        return line


def _hello_line(token: str) -> bytes:
    """Return the ``hello`` line that opens a link, newline included.

    Args:
        token: The token the viewer wrote in its port file.
    """
    event = {"event": "hello", "token": token, "proto": PROTOCOL}
    return (json.dumps(json_safe(event), allow_nan=False) + "\n").encode("utf-8")
