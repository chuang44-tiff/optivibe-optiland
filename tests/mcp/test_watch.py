"""Tests of the watch link: the port file, the wire, the two threads.

The mutations these catch: a port file that is a directory, oversized, or a
symbolic link being read anyway; a port file read by name rather than by
descriptor, so a file swapped in after the ``lstat`` is dialled, an oversized
read is taken whole, or another user's file is trusted once opened; a field of
the wrong type -- a bool ``port`` -- being trusted; a connect to a stale file
repeated on every tool call, or a file that has gone away staying remembered; a
link that forgot its one attempt after a successful connect and re-dialled a
viewer that had just dropped its connection, or that kept remembering a file it
never actually read after another was swapped in behind the read;
a dial to whatever host the file names instead of loopback; an event that
blocks the caller when the viewer stops reading instead of the link going on
its send timeout, or going on the outbound queue instead; a step backlog
crowding out the newest design; a sequence number burned by a line that was
never written; a ``stop`` the link ignores, or one it acknowledges when no run
is armed, or acknowledges twice in one tick; a line that is too long or is not
JSON leaving the reader thread running; a greeting lens numbered after the
acknowledgement of a stop the viewer had not yet been allowed to send; and
``close`` joining the very thread that calls it, or one that never started.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from optiland.optimization import CancelToken

import optivibe_optiland.watch as watch
from optivibe_optiland.watch import (
    PROTOCOL,
    PORT_FILE_NAME,
    QUEUE_LIMIT,
    STOP_ACK_INTERVAL,
    WatchLink,
)

from watchfake import TOKEN, FakeViewer, dead_port

TIMEOUT = 5.0


class _StubSocket:
    """A socket that stands still: the link can be opened without a wire."""

    def __init__(self) -> None:
        """Start with nothing sent and nothing shut down."""
        self.sent: list[bytes] = []
        self.closed = False

    def sendall(self, data: bytes) -> None:
        """Take the bytes; a stub never blocks and never loses them."""
        self.sent.append(data)

    def shutdown(self, how: int) -> None:
        """Pretend to stop both directions."""

    def close(self) -> None:
        """Mark the stub closed."""
        self.closed = True


class _Clock:
    """A seconds source a test advances by hand."""

    def __init__(self) -> None:
        """Start at zero."""
        self.value = 0.0

    def __call__(self) -> float:
        """Read the clock."""
        return self.value


class _StatWith:
    """An ``os.stat_result`` that answers a few of its fields differently.

    Every field a test does not name passes through to the honest result, so
    rewriting one never silently drops the ``st_mtime_ns`` or ``st_ino`` the
    link builds its identity from.

    Args:
        info: What the operating system really said.
        **overrides: The fields to report instead, by name.
    """

    def __init__(self, info, **overrides) -> None:
        """Wrap the honest result and remember the fields to replace."""
        self._info = info
        self._overrides = overrides

    def __getattr__(self, name):
        """The replacement, when this field has one, else the real answer."""
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._info, name)


class _OsThatLies:
    """The operating system as watch.py sees it, with the port file restatted.

    Only the port file's two stats are rewritten -- the ``lstat`` the link
    asks before it opens anything and the ``fstat`` it asks after -- and only
    on the link's own view of ``os``, so the rest of the process, pytest's
    file work included, sees the plain filesystem.

    Args:
        rewrite: Called with the honest ``os.stat_result``; returns the fields
            to replace, as keyword arguments.
        path: The port file, the only path whose stat is rewritten.
        where: Which of ``"lstat"`` and ``"fstat"`` may lie. Both is a file
            another user owns; ``fstat`` alone is a file that is not what the
            ``lstat`` described by the time it has been opened.
    """

    def __init__(self, rewrite, path, where=("lstat", "fstat")) -> None:
        """Remember what to change, where, and for which file."""
        self._rewrite = rewrite
        self._path = Path(path)
        self._where = set(where)

    def __getattr__(self, name):
        """Everything else is the operating system the link did not ask about."""
        return getattr(os, name)

    def lstat(self, path):
        """The honest stat, unless this is the port file being looked at."""
        info = os.lstat(path)
        if "lstat" not in self._where or Path(path) != self._path:
            return info
        return _StatWith(info, **self._rewrite(info))

    def fstat(self, fd):
        """The honest stat of the open file, unless this test restates it."""
        info = os.fstat(fd)
        if "fstat" not in self._where:
            return info
        return _StatWith(info, **self._rewrite(info))


class _OsMidRewrite:
    """The port file's two stats as a viewer rewriting it behind a read would give.

    The ABA the guard in :meth:`WatchLink._forget_if_changed` serves: the
    ``fstat`` after the open can catch another file where the ``lstat`` the
    link acted on described this one -- a same-length rewrite under a coarse
    clock can then bring the identity back to exactly what was remembered as
    tried -- so only an explicit clearing of that memory gets the untouched
    file its own attempt. The two switches let a test stage that instant from
    the outside: ``lie_fstat`` reports the open file under another inode, and
    ``lie_lstat`` reports the port file -- and only it, so no stat any other
    machinery asks is touched -- as the file that moved in.

    Args:
        path: The port file, the only path whose ``lstat`` may lie.
    """

    def __init__(self, path) -> None:
        """Start honest on both stats; the test flips the switches."""
        self._path = Path(path)
        self.lie_fstat = False
        self.lie_lstat = False

    def __getattr__(self, name):
        """Everything else is the operating system the link did not ask about."""
        return getattr(os, name)

    def lstat(self, path):
        """The honest stat, or the moved-in file's for the port file."""
        info = os.lstat(path)
        if self.lie_lstat and Path(path) == self._path:
            return _StatWith(info, st_ino=info.st_ino + 1)
        return info

    def fstat(self, fd):
        """The honest stat of the open file, or another file's."""
        info = os.fstat(fd)
        if self.lie_fstat:
            return _StatWith(info, st_ino=info.st_ino + 1)
        return info


class _CountedToken:
    """A cancel token that says how many of the viewer's stops were read.

    The link cancels the armed token for every ``stop`` line it reads, whether
    or not an acknowledgement is due, so the count is the reader thread's own
    progress. A test waits on it to know every line it has sent has been read
    before it asks what the link chose to answer with -- which is what turns
    "wait for the next event" into a barrier rather than a race.
    """

    def __init__(self) -> None:
        """Start uncancelled and unread."""
        self.cancelled = False
        self.cancels = 0
        self._done = threading.Condition()

    def cancel(self) -> None:
        """Note the stop and wake anyone waiting on the count."""
        with self._done:
            self.cancels += 1
            self.cancelled = True
            self._done.notify_all()

    def wait_for(self, count: int, timeout: float = TIMEOUT) -> bool:
        """Whether at least ``count`` stops reached this token in time."""
        deadline = time.monotonic() + timeout
        with self._done:
            while self.cancels < count:
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._done.wait(left)
            return True


class _RefusingOs:
    """``os`` as the link sees it, refusing one of the calls on the port file.

    The named call is refused ``times`` times with ``PermissionError``, as
    Windows refuses a file that is being renamed into place. Every ``open`` and
    ``lstat`` of the port file and every ``read`` is counted, and ``refused`` is
    set by a refusal, also by one of the system's own ``open``.

    Args:
        call: ``"open"``, ``"fstat"`` or ``"read"``.
        times: How many calls are refused before they go through.
        on_refuse: Called with no arguments before each refusal is raised.
    """

    def __init__(self, call: str = "open", times: int = 0, on_refuse=None) -> None:
        """Start with nothing counted and nothing refused."""
        self.call, self.left, self.on_refuse = call, times, on_refuse
        self.refusals = self.opens = self.lstats = self.reads = 0
        self.refused = threading.Event()

    def __getattr__(self, name):
        """Everything else is the operating system's."""
        return getattr(os, name)

    def _refuse(self, call: str) -> None:
        if call != self.call or not self.left:
            return
        self.left -= 1
        self.refusals += 1
        if self.on_refuse is not None:
            self.on_refuse()
        self.refused.set()
        raise PermissionError(13, "Permission denied")

    def lstat(self, path):
        """Count the looks at the port file."""
        self.lstats += Path(path).name == PORT_FILE_NAME
        return os.lstat(path)

    def open(self, path, flags, *args):
        """Open, unless this open of the port file is one to refuse."""
        if Path(path).name == PORT_FILE_NAME:
            self.opens += 1
            self._refuse("open")
        try:
            return os.open(path, flags, *args)
        except PermissionError:
            self.refused.set()
            raise

    def fstat(self, fd):
        """The stat of the open file, unless it is one to refuse."""
        self._refuse("fstat")
        return os.fstat(fd)

    def read(self, fd, count):
        """Read, unless this read is one to refuse."""
        self.reads += 1
        self._refuse("read")
        return os.read(fd, count)


def _no_constants(name: str):
    """Refuse a bare JSON constant, so the wire is proved strict."""
    raise ValueError(f"bare {name} on the wire")


def _stubbed(tmp_path) -> WatchLink:
    """A link holding a stub socket and no threads, to look at its queue."""
    link = WatchLink(tmp_path)
    link._sock = _StubSocket()
    link._hello_sent = True
    return link


def _open(tmp_path, **kwargs) -> tuple[WatchLink, FakeViewer]:
    """Open a link to a fresh fake viewer and hand back both."""
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path, **kwargs)
    link.poll()
    assert link.connected, "a valid port file must open the link"
    return link, viewer


def _wait_for_close(link: WatchLink, timeout: float = TIMEOUT) -> None:
    """Wait until the link has dropped itself."""
    deadline = time.monotonic() + timeout
    while link.connected and time.monotonic() < deadline:
        time.sleep(0.02)


@pytest.fixture
def spy(monkeypatch):
    """Replace the link's dial with a recorder, and return the record.

    The recorder refuses, so no test leaves a half-open connection behind, and
    every entry is the ``(host, port)`` the link asked for.
    """
    attempts: list[tuple[str, int]] = []

    def create_connection(address, **kwargs):
        attempts.append(address)
        raise OSError("the stub never dials")

    monkeypatch.setattr(
        watch,
        "socket",
        SimpleNamespace(create_connection=create_connection, SHUT_RDWR=socket.SHUT_RDWR),
    )
    return attempts


# --- with no viewer at all ----------------------------------------------------


def test_no_port_file_means_no_thread_no_link_and_no_wire(tmp_path):
    before = set(threading.enumerate())
    link = WatchLink(tmp_path)
    for _ in range(3):
        link.poll()
    link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    assert link.connected is False
    assert set(threading.enumerate()) == before
    assert list(tmp_path.iterdir()) == []


def test_a_link_without_a_socket_publishes_nothing(tmp_path):
    link = WatchLink(tmp_path)
    assert link.publish({"event": "lens"}) is None
    assert link.is_active() is False
    assert link.step_due() is True  # the throttle runs, there is just no wire
    assert link.step_due() is False
    assert link.close() is None


# --- the port file ------------------------------------------------------------


def test_the_port_file_is_the_name_the_viewer_writes(tmp_path):
    assert WatchLink(tmp_path).path == tmp_path / PORT_FILE_NAME
    assert WatchLink(str(tmp_path)).path.name == ".optivibe-watch.json"


def test_a_valid_port_file_opens_the_link_and_says_hello(tmp_path):
    viewer = FakeViewer(tmp_path, token="a" * 32)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert link.connected is True
        (hello,) = viewer.wait_for_count(1, timeout=TIMEOUT)
        assert hello == {"event": "hello", "token": "a" * 32, "proto": PROTOCOL}
    finally:
        link.close()
        viewer.close()


def test_the_link_dials_loopback_whatever_the_file_names(tmp_path, spy):
    viewer = FakeViewer(tmp_path)
    try:
        WatchLink(tmp_path).poll()
    finally:
        viewer.close()
    assert spy == [("127.0.0.1", viewer.port)]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("port", True),  # a bool is an int, and it is not a port
        ("port", 0),
        ("port", 65536),
        ("port", "8080"),
        ("port", 8080.0),
        ("proto", True),
        ("proto", "1"),
        ("proto", 2),
        ("token", TOKEN.upper()),  # hex, but not the lowercase the file owes
        ("token", "0" * 31),
        ("token", "g" * 32),
        ("token", 1234),
        ("port", None),  # a missing field is as bad as a bad one
        ("proto", None),
        ("token", None),
    ],
)
def test_a_port_file_with_a_field_this_link_cannot_use_is_ignored(
    tmp_path, spy, field, value
):
    fields = {"port": 1, "token": TOKEN, "proto": 1}
    if value is None:
        del fields[field]
    else:
        fields[field] = value
    (tmp_path / PORT_FILE_NAME).write_text(json.dumps(fields), encoding="utf-8")
    link = WatchLink(tmp_path)
    link.poll()
    assert spy == []
    assert link.connected is False


def test_a_port_file_that_is_a_directory_is_ignored(tmp_path, spy):
    (tmp_path / PORT_FILE_NAME).mkdir()
    WatchLink(tmp_path).poll()
    assert spy == []


def test_an_oversized_port_file_is_ignored(tmp_path, spy):
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": 1, "token": TOKEN, "proto": 1}) + " " * 4096,
        encoding="utf-8",
    )
    assert (tmp_path / PORT_FILE_NAME).stat().st_size > watch.MAX_PORT_FILE_BYTES
    WatchLink(tmp_path).poll()
    assert spy == []


def test_an_empty_or_unparsable_port_file_is_ignored(tmp_path, spy):
    for text in ("", "not json", "[]", "null", '"a string"', "{not json"):
        (tmp_path / PORT_FILE_NAME).write_text(text, encoding="utf-8")
        WatchLink(tmp_path).poll()
    assert spy == []


def test_a_port_file_that_is_not_utf_8_is_ignored(tmp_path, spy):
    # Another program's encoding is not this link's problem: the decode error
    # is a ValueError, which _read_port_file answers with "no port file here".
    payloads = (b"\xff\xfe\x00{\x00", b"\x80\x81\x82\x83", b'{"port": 1, "token": "\xc3"}')
    for payload in payloads:
        (tmp_path / PORT_FILE_NAME).write_bytes(payload)
        WatchLink(tmp_path).poll()
    assert spy == []


def test_a_symbolic_link_at_the_port_file_path_is_ignored(tmp_path, spy):
    real = tmp_path / "elsewhere.json"
    real.write_text(json.dumps({"port": 1, "token": TOKEN, "proto": 1}))
    try:
        os.symlink(real, tmp_path / PORT_FILE_NAME)
    except (OSError, NotImplementedError):  # pragma: no cover - Windows privilege
        pytest.skip("this platform will not make a symbolic link here")
    WatchLink(tmp_path).poll()
    assert spy == []


@pytest.mark.skipif(os.name != "posix", reason="a foreign uid is a POSIX idea")
@pytest.mark.parametrize(
    "where", [("lstat", "fstat"), ("fstat",)], ids=["both stats", "opened file"]
)
def test_a_port_file_another_user_wrote_is_ignored(tmp_path, spy, monkeypatch, where):
    """Another user's file is not this link's, on either of its two looks.

    The ownership is answered for, never set: changing a file's uid asks for a
    privilege the test run does not have, and the rule under test lives in this
    module's two stat checks rather than in the filesystem. ``lstat`` is the
    file as :meth:`WatchLink.poll` first sees it; ``fstat`` is the same path
    once it has actually been opened, which is the second chance the link has
    to notice the file in front of it is not its own.
    """
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": 1, "token": TOKEN, "proto": 1})
    )
    monkeypatch.setattr(
        watch,
        "os",
        _OsThatLies(
            lambda info: {"st_uid": os.getuid() + 1},
            tmp_path / PORT_FILE_NAME,
            where,
        ),
    )
    WatchLink(tmp_path).poll()
    assert spy == []


@pytest.mark.parametrize("field", ["st_ino", "st_size", "st_mtime_ns"])
def test_a_port_file_swapped_between_the_two_stats_is_ignored(
    tmp_path, spy, monkeypatch, field
):
    """The file opened must be the file the ``lstat`` described.

    A file replaced between the stat that decided to dial and the stat of the
    open descriptor is a different viewer's file, and this link never agreed to
    greet whoever wrote it.
    """
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": 1, "token": TOKEN, "proto": 1})
    )

    def restated(info):
        return {field: getattr(info, field) + 1}

    monkeypatch.setattr(
        watch,
        "os",
        _OsThatLies(restated, tmp_path / PORT_FILE_NAME, ("fstat",)),
    )
    WatchLink(tmp_path).poll()
    assert spy == []


def test_a_port_file_longer_than_the_read_cap_is_ignored(tmp_path, spy, monkeypatch):
    """The cap is on the bytes taken, not only on the size a stat claims."""
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": 1, "token": TOKEN, "proto": 1}) + " " * 5000,
        encoding="utf-8",
    )

    def tidy(info):
        return {"st_size": 64}

    monkeypatch.setattr(
        watch, "os", _OsThatLies(tidy, tmp_path / PORT_FILE_NAME)
    )
    WatchLink(tmp_path).poll()
    assert spy == []


def test_a_rejected_port_file_is_read_once_and_not_again_per_poll(
    tmp_path, monkeypatch
):
    """One bad file is one attempt: the link does not re-read it per poll."""
    calls: list = []
    real = watch._read_port_file

    def counted(*args, **kwargs):
        calls.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(watch, "_read_port_file", counted)
    (tmp_path / PORT_FILE_NAME).write_text(json.dumps({"port": "8080"}))
    link = WatchLink(tmp_path)
    for _ in range(5):
        link.poll()
    assert len(calls) == 1


def test_a_port_file_read_once_is_tried_again_after_it_was_rewritten(
    tmp_path, monkeypatch
):
    """A file that moved is not the file the link gave up on.

    The ABA the guard answers, staged rather than raced -- and it has to be
    staged, because only ``_forget_if_changed`` can be shown the moved-in
    file while the link's own later look still sees the old identity. The
    port file on disk never changes here and is a good one throughout. Poll
    one takes its ``lstat`` honest (identity A) but its read an ``fstat``
    from another file, so :func:`_read_port_file` refuses it, while the
    ``lstat`` :meth:`WatchLink._forget_if_changed` then asks reports the file
    that moved in (B, not A) and clears the remembered attempt. Poll two
    sees A again -- the very identity poll one wrote down as tried -- so the
    link reads and dials the file it never actually read only because that
    memory was cleared: delete the ``_forget_if_changed`` call in ``_open``
    and poll two short-circuits on the remembered identity, one read is all
    that ever happens, and this test fails.
    """
    fake = _OsMidRewrite(tmp_path / PORT_FILE_NAME)
    monkeypatch.setattr(watch, "os", fake)
    calls: list = []
    real = watch._read_port_file

    def counted(*args, **kwargs):
        calls.append(args[0])
        fake.lie_fstat = len(calls) == 1  # the first read meets the moved-in file
        result = real(*args, **kwargs)
        fake.lie_fstat = False
        # what _forget_if_changed is about to ask sees the file that moved in
        fake.lie_lstat = result is None
        return result

    monkeypatch.setattr(watch, "_read_port_file", counted)
    viewer = FakeViewer(tmp_path)  # a good file, untouched, behind every lie
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert len(calls) == 1
        assert link.connected is False  # the read refused the unexpected file
        fake.lie_lstat = False  # the ABA closes: the file stands at A again
        link.poll()
        assert len(calls) == 2  # the file never read is read at last
        assert link.connected is True
    finally:
        link.close()
        viewer.close()


def test_unknown_extra_fields_do_not_harm_a_valid_file(tmp_path, spy):
    viewer = FakeViewer(tmp_path)
    try:
        (tmp_path / PORT_FILE_NAME).write_text(
            json.dumps({"port": viewer.port, "token": TOKEN, "proto": 1, "pid": 42})
        )
        stamp = 1_700_000_000_000_000_000
        os.utime(tmp_path / PORT_FILE_NAME, ns=(stamp, stamp))  # a fresh file
        WatchLink(tmp_path).poll()
    finally:
        viewer.close()
    assert spy == [("127.0.0.1", viewer.port)]


# --- a stale file is paid for once --------------------------------------------


def test_a_stale_port_file_costs_one_connect_not_one_per_call(tmp_path, spy):
    port = dead_port()
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": port, "token": TOKEN, "proto": 1})
    )
    link = WatchLink(tmp_path)
    for _ in range(6):
        link.poll()
    assert spy == [("127.0.0.1", port)]


def test_a_changed_port_file_is_dialled_again(tmp_path, spy):
    port = dead_port()
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": port, "token": TOKEN, "proto": 1})
    )
    link = WatchLink(tmp_path)
    link.poll()
    link.poll()
    assert len(spy) == 1
    (tmp_path / PORT_FILE_NAME).write_text(
        json.dumps({"port": port + 1, "token": TOKEN, "proto": 1})
    )
    stamp = os.stat(tmp_path / PORT_FILE_NAME).st_mtime_ns + 10**9
    os.utime(tmp_path / PORT_FILE_NAME, ns=(stamp, stamp))  # a different file
    link.poll()
    assert len(spy) == 2
    assert spy[1] == ("127.0.0.1", port + 1)


def test_a_gone_port_file_drops_the_link(tmp_path):
    link, viewer = _open(tmp_path)
    try:
        assert link.connected is True
        viewer.drop_port_file()
        link.poll()
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


def test_a_dropped_link_is_not_redialled_while_the_file_stands(tmp_path, spy):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert len(spy) == 1
        link.close()  # the viewer went away in the middle of a design
        for _ in range(4):
            link.poll()
        assert len(spy) == 1
    finally:
        viewer.close()


def test_a_dropped_link_redials_when_the_port_file_changes(tmp_path, monkeypatch):
    """A link that lost its viewer dials again when the file says another is up.

    The one-attempt rule is per file, not per path. The drop here is of the
    link only: the first viewer's accepted connection is closed while its
    listening server stays up, so the unchanged port file still names a port
    a dial would reach, and the counted :func:`socket.create_connection`
    pins the zero at the dial itself. Clear ``self._attempted`` after a
    successful connect in ``_open`` and the post-drop poll finds a socket
    waiting and re-dials: the link comes back up and the count climbs, and
    this test fails. The link then goes back up on the
    next poll only once the file is a different one.
    """
    dials: list[tuple[str, int]] = []
    real_connect = socket.create_connection

    class _CountingSocket:
        """The socket module as the link sees it, counting its dials.

        Everything this double does not override is the real module's, so
        the close path keeps its ``SHUT_RDWR`` and anything the link or a later
        change reaches for on ``socket`` is there.
        """

        def __getattr__(self, name):
            """Whatever is not counted here is the real module's own."""
            return getattr(socket, name)

        def create_connection(self, address, **kwargs):
            """Record the dial, then make the real one."""
            dials.append(address)
            return real_connect(address, **kwargs)

    monkeypatch.setattr(watch, "socket", _CountingSocket())
    first = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert link.connected is True
        assert dials == [("127.0.0.1", first.port)]
        first.wait_for_link()  # the hello landed, so the connection is in hand
        # The link broke; the viewer's own server stays up. Shut down first:
        # on Linux a close alone does not end a connection another thread is
        # reading, so the far end would never see it (a dead process does).
        first._conn.shutdown(socket.SHUT_RDWR)
        first._conn.close()
        _wait_for_close(link)
        assert link.connected is False
        link.poll()
        assert link.connected is False  # the same file is not dialled twice
        assert dials == [("127.0.0.1", first.port)]  # and was not reached for
        second = FakeViewer(tmp_path)  # a new viewer wrote a new file
        try:
            stamp = os.stat(link.path).st_mtime_ns + 10**9
            os.utime(link.path, ns=(stamp, stamp))  # a file the link has not seen
            link.poll()
            assert link.connected is True
            assert dials == [("127.0.0.1", first.port), ("127.0.0.1", second.port)]
            events = second.wait_for_count(1, timeout=TIMEOUT)
            assert events[0]["event"] == "hello"
        finally:
            second.close()
    finally:
        link.close()
        first.close()


def test_a_new_port_file_after_the_old_one_went_away_is_dialled(tmp_path):
    """A file that has gone is no longer the file the link gave up on."""
    port = dead_port()
    path = tmp_path / PORT_FILE_NAME
    path.write_text(json.dumps({"port": port, "token": TOKEN, "proto": 1}))
    link = WatchLink(tmp_path)
    link.poll()
    assert link._attempted is not None  # one attempt, remembered
    viewer = FakeViewer(tmp_path)
    try:
        viewer.drop_port_file()  # the viewer quit
        link.poll()
        assert link._attempted is None  # its memory went with the file
        viewer.write_port_file()  # and the very same name is a viewer again
        link.poll()
        assert link.connected is True
    finally:
        link.close()
        viewer.close()


# --- the outbound wire --------------------------------------------------------


def test_events_carry_their_exact_shape_and_one_sequence_counter(tmp_path):
    link = _stubbed(tmp_path)
    link.publish(
        {"event": "lens", "handle": "lens-1", "tool": "set_surface", "optic": {}}
    )
    link.publish(
        {"event": "call", "tool": "set_surface", "ok": False, "code": "bad_input"}
    )
    link.publish(
        {"event": "run", "state": "start", "tool": "optimize", "stop_reason": None}
    )
    link.publish(
        {"event": "step", "handle": "lens-1", "iter": 1, "merit": 4.5, "optic": {}}
    )
    link.publish({"event": "stop_ack", "active": True})
    events = [json.loads(line) for line in link._pending_lines()]
    assert [event["event"] for event in events] == [
        "lens",
        "call",
        "run",
        "step",
        "stop_ack",
    ]
    assert [event["seq"] for event in events] == [1, 2, 3, 4, 5]
    assert set(events[0]) == {"event", "seq", "handle", "tool", "optic"}
    assert set(events[1]) == {"event", "seq", "tool", "ok", "code"}
    assert set(events[2]) == {"event", "seq", "state", "tool", "stop_reason"}
    assert set(events[3]) == {"event", "seq", "handle", "iter", "merit", "optic"}
    assert set(events[4]) == {"event", "seq", "active"}
    assert all(line.endswith(b"\n") for line in link._pending_lines())
    assert link._pending_lines() == link._pending_lines()  # reading is not taking


def test_the_writer_sends_the_step_slot_in_sequence_order(tmp_path):
    """A step queued between two events is sent between them, not after."""
    link = _stubbed(tmp_path)
    link.publish({"event": "run", "state": "start", "tool": "optimize"})
    link.publish({"event": "step", "handle": "lens-1", "iter": 1, "merit": 1.0})
    link.publish({"event": "run", "state": "end", "tool": "optimize"})
    kinds = [json.loads(line)["event"] for line in link._pending_lines()]
    assert kinds == ["run", "step", "run"]
    sock = link._sock
    writer = threading.Thread(target=link._write_loop, args=(sock,), daemon=True)
    writer.start()
    try:
        deadline = time.monotonic() + TIMEOUT
        while link._pending_lines() and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        link.close()
        writer.join(TIMEOUT)
    assert [json.loads(line)["event"] for line in sock.sent] == ["run", "step", "run"]


def test_publish_leaves_the_caller_s_own_event_dict_alone(tmp_path):
    link = _stubbed(tmp_path)
    event = {"event": "call", "tool": "status", "ok": True, "code": None}
    link.publish(event)
    assert event == {
        "event": "call",
        "tool": "status",
        "ok": True,
        "code": None,
    }
    assert json.loads(link._pending_lines()[0])["seq"] == 1


def test_the_sequence_counter_starts_at_one_on_every_link(tmp_path):
    first = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
        events = first.wait_for_count(2, timeout=TIMEOUT)
        assert [event["seq"] for event in events[1:]] == [1]
    finally:
        link.close()
        first.close()
        first.drop_port_file()
    second = FakeViewer(tmp_path)
    try:
        link.poll()
        assert link.connected is True
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
        events = second.wait_for_count(3, timeout=TIMEOUT)
        assert [event["seq"] for event in events[1:]] == [1, 2]
    finally:
        link.close()
        second.close()


def test_a_non_finite_merit_travels_as_the_string_the_readers_expect(tmp_path):
    link = _stubbed(tmp_path)
    link.publish(
        {
            "event": "step",
            "handle": "lens-1",
            "iter": 1,
            "merit": float("inf"),
            "optic": {"radius": float("nan"), "thickness": float("-inf")},
        }
    )
    (line,) = link._pending_lines()
    assert b"Infinity" in line and b"NaN" in line
    # the wire itself stays strict JSON: no bare NaN or Infinity token
    json.loads(line.decode("utf-8"), parse_constant=_no_constants)


def test_a_line_that_cannot_be_written_drops_the_event_not_the_tool(tmp_path):
    link = _stubbed(tmp_path)
    assert link.publish({"event": "call", "tool": b"not json"}) is None
    assert link._pending_lines() == []
    assert len(link._lines) == 0 and link._step is None
    assert link.connected is True


def test_a_line_that_cannot_be_written_burns_no_sequence_number(tmp_path):
    """The number is taken only once the line is a fact.

    A viewer sees a gap-free sequence; an event this link could not serialise
    is no event at all, so the next good line carries the number it would have
    carried had the broken one never been offered.
    """
    link = _stubbed(tmp_path)
    assert link.publish({"event": "call", "tool": b"not json"}) is None
    assert link.publish_log == deque()  # nothing was asked to go out
    link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    assert [json.loads(line)["seq"] for line in link._pending_lines()] == [1, 2]
    assert [entry[0] for entry in link.publish_log] == [1, 2]


def test_only_the_newest_step_waits_for_the_writer(tmp_path):
    link = _stubbed(tmp_path)
    for i in range(5):
        link.publish(
            {
                "event": "step",
                "handle": "lens-1",
                "iter": i,
                "merit": float(i),
                "optic": {},
            }
        )
    link.publish({"event": "call", "tool": "optimize", "ok": True, "code": None})
    assert len(link._lines) == 1  # the steps never queued up behind each other
    events = [json.loads(line) for line in link._pending_lines()]
    assert [event["event"] for event in events] == ["step", "call"]
    assert events[0]["iter"] == 4  # the slot holds the newest step only
    assert events[0]["seq"] == 5 and events[1]["seq"] == 6


def test_the_step_throttle_opens_once_per_quarter_second(tmp_path):
    clock = _Clock()
    link = WatchLink(tmp_path, clock=clock)
    assert link.step_due() is True
    assert link.step_due() is False
    clock.value += 0.2
    assert link.step_due() is False  # 0.2 s is not 0.25 s
    clock.value += 0.06
    assert link.step_due() is True


def test_a_full_fifo_closes_the_link_rather_than_the_tool(tmp_path):
    link = _stubbed(tmp_path)
    began = time.monotonic()
    for _ in range(QUEUE_LIMIT + 200):
        link.publish({"event": "call", "tool": "optimize", "ok": True, "code": None})
    took = time.monotonic() - began
    assert link.connected is False
    assert took < 2.0, "a viewer that is not reading may not make the tool wait"
    assert len(link._lines) <= QUEUE_LIMIT


def _stalled_lens() -> dict:
    """One ``lens`` event too big for a socket nobody is emptying."""
    return {
        "event": "lens",
        "handle": "lens-1",
        "tool": "set_surface",
        "optic": {"pad": "x" * 20000},
    }


def test_a_viewer_that_stops_reading_closes_the_link_on_the_send_timeout(
    tmp_path, monkeypatch
):
    """A viewer that never reads goes, on the writer's send timeout.

    Three things pin that it is the timeout and not the outbound queue that
    ended the link. Fewer events go in than the FIFO holds, so the full-queue
    branch is out of reach. The socket carries :data:`SEND_TIMEOUT` rather than
    the connect timeout ``create_connection`` leaves behind, so the one line
    that sets it is what this outcome rests on: without it the writer sits in
    ``sendall`` forever and the link never closes at all. And the link says
    which branch dropped it. The buffers at both ends are small, so the stall
    arrives after a line or two rather than after megabytes.
    """
    send_timeout = 2.0
    monkeypatch.setattr(watch, "SEND_TIMEOUT", send_timeout)
    viewer = FakeViewer(tmp_path, read=False, recv_buffer=2048)
    link = WatchLink(tmp_path, send_buffer=2048)
    published = 0
    deepest = 0
    began = time.monotonic()
    try:
        link.poll()
        assert link.connected is True
        assert link._sock.gettimeout() == send_timeout
        while link.connected and published < QUEUE_LIMIT // 2:
            published += 1
            link.publish(_stalled_lens())
            deepest = max(deepest, len(link._pending_lines()))
        _wait_for_close(link)
        took = time.monotonic() - began
        assert link.connected is False
        assert published >= 2, "a link that went before one line proves nothing"
        assert deepest < QUEUE_LIMIT  # the FIFO never got near full
        assert link.close_reason == "send_timeout"
        assert took >= send_timeout * 0.8, "the send timeout ended it, not a quick error"
    finally:
        link.close()
        viewer.close()


def test_the_link_sends_events_to_a_real_viewer_in_order(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        link.publish({"event": "run", "state": "start", "tool": "optimize"})
        link.publish({"event": "step", "handle": "lens-1", "iter": 1, "merit": 1.0})
        link.publish({"event": "run", "state": "end", "tool": "optimize"})
        events = viewer.wait_for_count(4, timeout=TIMEOUT)
        assert [event["event"] for event in events] == ["hello", "run", "step", "run"]
        assert [event["seq"] for event in events[1:]] == [1, 2, 3]
    finally:
        link.close()
        viewer.close()


def test_the_greeting_is_queued_before_the_link_has_any_threads(tmp_path):
    """Nothing is heard from the viewer before it has been greeted.

    While the owner's greeting runs, the link has a socket and a queued
    ``hello`` but no reader and no writer: no line the viewer sent has been
    read, so no ``stop_ack`` can have been numbered, and nothing has reached
    the wire yet. Greet the viewer once its threads are running instead and
    the acknowledgement can be numbered ahead of the lens it is shown.
    """
    viewer = FakeViewer(tmp_path)
    seen: dict[str, object] = {}

    def greet() -> None:
        seen["loops"] = [
            thread
            for thread in threading.enumerate()
            if getattr(thread, "_target", None) in (link._read_loop, link._write_loop)
        ]
        seen["lines"] = list(viewer.lines)
        seen["reader"] = link._reader
        seen["writer"] = link._writer
        seen["connected"] = link.connected
        link.publish(
            {"event": "lens", "handle": "lens-1", "tool": "set_surface", "optic": {}}
        )

    link = WatchLink(tmp_path, on_link=greet)
    try:
        link.poll()
        assert link.connected is True
        assert seen["loops"] == []
        assert seen["lines"] == []  # the writer had not started either
        assert seen["reader"] is None
        assert seen["writer"] is None
        assert seen["connected"] is True  # hello is queued, so the link counts
        events = viewer.wait_for_count(2, timeout=TIMEOUT)
        assert [event["event"] for event in events] == ["hello", "lens"]
        assert events[0] == {  # hello is not numbered: it opens the wire
            "event": "hello",
            "token": TOKEN,
            "proto": PROTOCOL,
        }
        assert events[1]["seq"] == 1  # the greeting is the link's first event
    finally:
        link.close()
        viewer.close()


# --- the inbound wire ---------------------------------------------------------


def test_a_stop_cancels_the_armed_run_and_is_acknowledged(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    token = CancelToken()
    try:
        link.poll()
        link.arm(token)
        assert link.is_active() is True
        viewer.send({"cmd": "stop"})
        events = viewer.wait_for(
            lambda seen: any(e["event"] == "stop_ack" for e in seen)
        )
        (ack,) = [e for e in events if e["event"] == "stop_ack"]
        assert ack == {"event": "stop_ack", "seq": 1, "active": True}
        assert token.cancelled is True
    finally:
        link.close()
        viewer.close()


def test_a_stop_with_no_run_armed_says_so_and_changes_nothing(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    token = CancelToken()
    try:
        link.poll()
        link.arm(token)
        link.disarm()
        viewer.send({"cmd": "stop"})
        events = viewer.wait_for(
            lambda seen: any(e["event"] == "stop_ack" for e in seen)
        )
        (ack,) = [e for e in events if e["event"] == "stop_ack"]
        assert ack["active"] is False
        assert token.cancelled is False
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
        assert link.connected is True  # the link is still good
    finally:
        link.close()
        viewer.close()


def test_a_stop_asking_for_nothing_in_particular_is_still_a_stop(tmp_path):
    # The protocol has one command; keys beside it are noise the link may not
    # act on, but the stop itself is honoured (a viewer asking for more than a
    # stop gets a stop, never a lens change).
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    token = CancelToken()
    try:
        link.poll()
        link.arm(token)
        viewer.send({"cmd": "stop", "handle": "lens-1", "path": "../../etc/passwd"})
        events = viewer.wait_for(
            lambda seen: any(e["event"] == "stop_ack" for e in seen)
        )
        (ack,) = [e for e in events if e["event"] == "stop_ack"]
        assert ack["active"] is True
        assert token.cancelled is True
    finally:
        link.close()
        viewer.close()


def test_two_stops_in_one_tick_are_acknowledged_once(tmp_path):
    """One tick, one acknowledgement -- proved by a trailing stop and its ack.

    Both stops of the tick are read before anything is asked of the third: the
    link cancels the armed token for every ``stop`` line it reads, whether or
    not an acknowledgement is due, so the token's count is the reader's own
    progress. Only then is the run disarmed and the trailing stop sent, so its
    acknowledgement is the one event that can read ``active: false``, and it is
    numbered after whatever the first two stops could have earned. The writer
    sends in that order, so when the trailing acknowledgement arrives the
    reckoning is final: a throttle that had let the second stop through is a
    third acknowledgement already on the wire here, not an event that might
    still turn up after the assertion.
    """
    clock = _Clock()
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path, clock=clock)
    token = _CountedToken()
    try:
        link.poll()
        link.arm(token)
        viewer.send({"cmd": "stop"})
        viewer.send({"cmd": "stop"})
        assert token.wait_for(2), "the link never read both stops of the tick"
        assert link._last_ack == 0.0  # the throttle read the clock it was given
        link.disarm()  # the run is over: the trailing stop's ack says so
        clock.value += STOP_ACK_INTERVAL + 0.05  # the next tick lets an ack through
        viewer.send({"cmd": "stop"})
        events = viewer.wait_for(
            lambda seen: any(
                event["event"] == "stop_ack" and event["active"] is False
                for event in seen
            ),
            timeout=TIMEOUT,
        )
        acks = [event for event in events if event["event"] == "stop_ack"]
        assert [ack["active"] for ack in acks] == [True, False]
        assert [ack["seq"] for ack in acks] == [1, 2]
        assert link.connected is True
    finally:
        link.close()
        viewer.close()


@pytest.mark.parametrize(
    "line",
    [
        json.dumps({"cmd": "load_lens", "path": "../../etc/passwd"}),
        json.dumps({"cmd": "publish", "optic": {"radius": 1}}),
        json.dumps({"stop": True}),
        json.dumps([1, 2, 3]),
        json.dumps("stop"),
        json.dumps(None),
    ],
)
def test_a_command_the_protocol_does_not_know_is_ignored(tmp_path, line):
    """Junk is skipped, not fatal -- proved by what the reader does next.

    The trailing stop and its acknowledgement are the barrier: the reader works
    through the viewer's lines in the order they arrive, so an acknowledgement
    can only be seen if the junk line before it was read, answered nothing, and
    the loop kept going. A link that closed the moment it saw a command it does
    not know never reaches the stop, and this wait runs out instead.
    """
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    token = _CountedToken()
    try:
        link.poll()
        viewer.send_raw((line + "\n").encode("utf-8"))
        link.arm(token)
        viewer.send({"cmd": "stop"})  # the trailing stop, behind the junk line
        assert token.wait_for(1), "the reader never reached the stop past the junk"
        events = viewer.wait_for(
            lambda seen: any(event["event"] == "stop_ack" for event in seen),
            timeout=TIMEOUT,
        )
        assert [event["event"] for event in events] == ["hello", "stop_ack"]
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
        events = viewer.wait_for(
            lambda seen: any(event["event"] == "call" for event in seen),
            timeout=TIMEOUT,
        )
        assert [event["event"] for event in events] == ["hello", "stop_ack", "call"]
        assert link.connected is True
    finally:
        link.close()
        viewer.close()


def test_a_stale_reader_can_neither_stop_a_run_nor_drop_the_link(tmp_path):
    # A line a replaced link had already buffered arrives on a socket that is
    # no longer the link's own. It must not stop the run the viewer that is
    # connected now is watching, and its junk must not drop that link either.
    link, viewer = _open(tmp_path)
    token = CancelToken()
    stale = _StubSocket()
    try:
        viewer.wait_for_link()  # hello is on the wire, so the queue is empty
        link.arm(token)
        assert link._handle_line(b'{"cmd": "stop"}\n', stale) is True
        assert token.cancelled is False  # the stop belonged to a dead link
        assert link._pending_lines() == []  # and it is not even acknowledged
        assert link._handle_line(b"not json at all", stale) is False
        assert link.connected is True
        assert link._handle_line(b'{"cmd": "stop"}\n', link._sock) is True
        assert token.cancelled is True  # the live link's own stop still works
    finally:
        link.close()
        viewer.close()


def test_close_only_drops_the_link_it_was_asked_about(tmp_path):
    link, viewer = _open(tmp_path)
    try:
        link.close(_StubSocket())  # the thread of a link that has been replaced
        assert link.connected is True
        link.close(link._sock)  # the thread of this one
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


def test_an_oversized_inbound_line_closes_the_link(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        over = b"x" * ((1 << 20) + 100)
        viewer.send_raw(b'{"cmd": "stop", "pad": "' + over + b'"}\n')
        _wait_for_close(link)
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


def test_an_unterminated_flood_closes_the_link(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        viewer.send_raw(b"x" * ((1 << 20) + 100))  # no newline at all
        _wait_for_close(link)
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


@pytest.mark.parametrize("line", [b"not json\n", b"{\n", b"\xff\xfe\xfd\n"])
def test_a_line_that_is_not_json_closes_the_link(tmp_path, line):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        viewer.send_raw(line)
        _wait_for_close(link)
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


def test_a_line_split_across_two_reads_is_one_event(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        viewer.send_raw(b'{"cmd": "st')
        time.sleep(0.1)
        assert link.connected is True
        viewer.send_raw(b'op"}\n')
        viewer.wait_for_count(2, timeout=TIMEOUT)
        assert viewer.events[1]["event"] == "stop_ack"
    finally:
        link.close()
        viewer.close()


def test_a_viewer_that_dies_without_closing_drops_the_link(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert link.connected is True
        viewer.wait_for_link()  # the hello arrived, so the link is in hand
        # The GUI process died: its kernel ends the connection, which on Linux
        # a close alone does not do while another thread is reading it.
        viewer._conn.shutdown(socket.SHUT_RDWR)
        viewer._conn.close()
        _wait_for_close(link)
        assert link.connected is False
    finally:
        link.close()
        viewer.close()


# --- closing ------------------------------------------------------------------


def test_close_stops_both_threads_and_may_be_called_twice(tmp_path):
    link, viewer = _open(tmp_path)
    threads = [t for t in (link._reader, link._writer) if t is not None]
    assert len(threads) == 2
    assert all(thread.is_alive() for thread in threads)
    began = time.monotonic()
    link.close()
    link.close()
    assert time.monotonic() - began < 4.0
    assert all(not thread.is_alive() for thread in threads)
    assert link.connected is False
    viewer.close()


def test_close_from_the_link_s_own_thread_does_not_join_itself(tmp_path):
    link = _stubbed(tmp_path)
    box: dict[str, object] = {}

    def run() -> None:
        current = threading.current_thread()
        link._reader = current
        link._writer = current
        try:
            link.close()
        except BaseException as exc:  # noqa: BLE001 - the test reports it
            box["error"] = exc
        else:
            box["ok"] = True

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(TIMEOUT)
    assert box.get("ok") is True, box.get("error")


def test_close_asks_nothing_of_a_thread_that_never_started(tmp_path):
    """``close`` joins only threads that actually ran.

    A thread the operating system refused before it started has no ``ident``,
    and joining one is a ``RuntimeError`` -- which would leave the link half
    dropped and the tool that closed it holding someone else's exception.
    """
    link = _stubbed(tmp_path)
    link._reader = threading.Thread(target=lambda: None)
    link._writer = threading.Thread(target=lambda: None)
    assert link._reader.ident is None and link._writer.ident is None
    assert link.close() is None
    assert link.connected is False


def test_a_thread_the_operating_system_refuses_is_never_recorded(
    tmp_path, monkeypatch
):
    """A refused writer leaves no unstarted thread behind, and no raise.

    ``_poll_once`` is called directly, not the guarded ``poll``: the guard
    turns any raise into a closed link, which is what a tool must see but what
    would also hide a ``close`` that tried to join a thread that never ran.
    """
    viewer = FakeViewer(tmp_path)
    real_start = threading.Thread.start
    calls: list[threading.Thread] = []

    def start(self, *args, **kwargs):
        # Only this link's two threads are refused: anything else the process
        # starts in the meantime is left to run.
        if self._target not in (link._read_loop, link._write_loop):
            return real_start(self, *args, **kwargs)
        calls.append(self)
        if len(calls) == 2:
            raise RuntimeError("the operating system refused a thread")
        return real_start(self, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", start)
    link = WatchLink(tmp_path)
    try:
        assert link._poll_once() is None  # the refusal is the link's problem alone
        assert len(calls) == 2
        assert link.connected is False
        assert link._reader is None  # recorded only by a thread that ran
        assert link._writer is None  # never recorded, so never joined
        assert not calls[0].is_alive()  # the reader that did run was stopped
    finally:
        monkeypatch.undo()
        link.close()
        viewer.close()


def test_a_helper_that_blows_up_in_poll_never_reaches_the_tool(
    tmp_path, monkeypatch
):
    """Whatever the link's own machinery raises is a closed link, not a crash."""
    viewer = FakeViewer(tmp_path)

    def boom(*args, **kwargs):
        raise RuntimeError("the port-file reader blew up")

    monkeypatch.setattr(watch, "_read_port_file", boom)
    link = WatchLink(tmp_path)
    before = set(threading.enumerate())
    try:
        assert link.poll() is None
        assert link.connected is False
        assert link._reader is None and link._writer is None
        assert set(threading.enumerate()) == before
        link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    finally:
        link.close()
        viewer.close()


def test_the_link_writes_nothing_under_the_root(tmp_path):
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    link.poll()
    link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    link.close()
    viewer.close()
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {PORT_FILE_NAME}  # the viewer's own file, and nothing else


def test_poll_survives_a_root_the_operating_system_refuses():
    # A root holding a null byte makes os.lstat raise ValueError, not OSError.
    # Nothing the link does may reach the tool call that polled, so a
    # root the OS refuses is a closed link with no thread, not a crash.
    before = set(threading.enumerate())
    link = WatchLink("bad\0root")
    link.poll()
    link.poll()
    link.publish({"event": "call", "tool": "status", "ok": True, "code": None})
    assert link.connected is False
    assert link._pending_lines() == []
    assert link._reader is None and link._writer is None
    assert set(threading.enumerate()) == before
    link.close()  # idempotent on a link that never opened


def test_the_cost_of_polling_is_one_stat(tmp_path):
    began = time.monotonic()
    for _ in range(200):
        WatchLink(tmp_path).poll()  # no port file at all
    assert time.monotonic() - began < 2.0
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    began = time.monotonic()
    for _ in range(200):
        link.poll()  # a link already open to this file is left alone
    assert time.monotonic() - began < 2.0
    assert link.connected is True
    link.close()
    viewer.close()


@pytest.mark.skipif(os.name != "posix", reason="os.mkfifo is POSIX only")
def test_a_fifo_at_the_port_file_path_does_not_park_the_reader(tmp_path):
    """A pipe nobody writes to would hold a blocking ``os.open`` for ever."""
    path = tmp_path / PORT_FILE_NAME
    os.mkfifo(path)
    info = os.lstat(path)
    identity = (info.st_mtime_ns, info.st_size, info.st_ino)
    got: list = []
    reader = threading.Thread(
        target=lambda: got.append(watch._read_port_file(path, identity)), daemon=True
    )
    try:
        reader.start()
        reader.join(TIMEOUT)
        assert not reader.is_alive(), "the reader is parked in os.open"
        assert got == [None]
    finally:
        if reader.is_alive():  # a writer lets the parked open return
            with contextlib.suppress(OSError):
                os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
            reader.join(TIMEOUT)


# --- a refused read of the port file -------------------------------------------


@pytest.fixture
def counted_dials(monkeypatch):
    """The link's dials, each noted and then made."""
    made: list = []
    real = socket.create_connection

    def create_connection(address, **kwargs):
        made.append(address)
        return real(address, **kwargs)

    monkeypatch.setattr(watch.socket, "create_connection", create_connection)
    return made


def test_a_poll_whose_read_is_refused_is_made_again(
    tmp_path, monkeypatch, counted_dials
):
    refusing = _RefusingOs(times=1)
    monkeypatch.setattr(watch, "os", refusing)
    viewer = FakeViewer(tmp_path)
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert refusing.refusals == 1
        assert (link.connected, counted_dials) == (False, [])
        link.poll()
        assert link.connected
        assert len(counted_dials) == 1
    finally:
        link.close()
        viewer.close()


def test_a_refused_read_and_then_a_dead_window_cost_one_dial(
    tmp_path, monkeypatch, counted_dials
):
    refusing = _RefusingOs(times=1)
    monkeypatch.setattr(watch, "os", refusing)
    FakeViewer(tmp_path, port=dead_port(), accept=False).close()
    link = WatchLink(tmp_path)
    link.poll()
    assert (refusing.refusals, counted_dials) == (1, [])
    link.poll()
    link.poll()
    assert len(counted_dials) == 1


@pytest.mark.parametrize("call", ["open", "fstat", "read"])
def test_a_refused_read_is_none_to_a_caller_that_is_not_strict(
    tmp_path, monkeypatch, call
):
    FakeViewer(tmp_path, accept=False).close()
    path = tmp_path / PORT_FILE_NAME
    info = os.lstat(path)
    identity = (info.st_mtime_ns, info.st_size, info.st_ino)
    assert watch._read_port_file(path, identity) is not None
    refusing = _RefusingOs(call, times=1)
    monkeypatch.setattr(watch, "os", refusing)
    assert watch._read_port_file(path, identity) is None
    assert refusing.refusals == 1
