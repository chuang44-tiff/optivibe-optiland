"""``launch.py``: stored answers at once, the server started behind them.

``UV`` names this Python, run in a folder whose script ``run`` stands in for
``uv run``: it notes its arguments and starts a stand-in server as a process of
its own. The server is told by files when to be ready or to fail and notes every
line it reads. Every process is ended after its test, and every wait is on a line,
a file or the end of a process.
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import queue
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from optivibe_optiland import launch

ROOT = Path(__file__).resolve().parents[2]
LAUNCH = ROOT / "src" / "optivibe_optiland" / "launch.py"
STORED = json.loads(
    LAUNCH.with_name("first_answers.json").read_text(encoding="utf-8")
)
LISTS = ["tools/list", "prompts/list", "resources/list", "resources/templates/list"]
_ARGS = json.loads(
    (ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
)["mcpServers"]["optivibe-optiland"]["args"]
# Python's own options for the launcher, as the plugin passes them.
FLAGS = _ARGS[_ARGS.index("python") + 1 : -3]
# Not the venv's redirector: a kill has to reach the process itself.
PYTHON = getattr(sys, "_base_executable", None) or sys.executable
TIMEOUT = 30.0

RUN = textwrap.dedent(
    """
    import sys

    del sys.path[0]
    import json
    import os
    import subprocess

    box = os.environ["STAND_BOX"]
    note = {"argv": sys.argv, "venv": os.environ.get("VIRTUAL_ENV"), "pid": os.getpid()}
    with open(os.path.join(box, "runs"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(note) + "\\n")
    sys.exit(subprocess.call([sys.executable, os.path.join(box, "server.py")]))
    """
)

SERVER = textwrap.dedent(
    """
    import sys

    del sys.path[0]
    import json
    import os
    import pathlib
    import queue
    import subprocess
    import threading
    import time

    box = pathlib.Path(os.environ["STAND_BOX"])
    n = 1
    while True:
        try:
            log = open(box / f"log{n}", "xb")
            break
        except FileExistsError:
            n += 1
    (box / f"pid{n}").write_text(str(os.getpid()))
    out, out_lock = sys.stdout.buffer, threading.Lock()
    inits = queue.Queue()
    may_read = threading.Event()
    end = time.monotonic() + 60


    def raw(data):
        with out_lock:
            out.write(data)
            out.flush()


    def send(**body):
        raw((json.dumps({"jsonrpc": "2.0", **body}) + "\\n").encode())


    def call(ident, message):
        name = (message.get("params") or {}).get("name")
        if name == "die":
            sys.stderr.write("the server's last words\\n")
            sys.stderr.flush()
            os._exit(7)
        if name == "emit":
            raw((box / "emit").read_bytes())
        elif name == "slow":
            (box / "running").write_text("")
        else:
            if name == "window":
                flags = {"start_new_session": True}
                if sys.platform == "win32":
                    group = subprocess.CREATE_NEW_PROCESS_GROUP
                    flags = {"creationflags": group | subprocess.CREATE_NO_WINDOW}
                null = subprocess.DEVNULL
                code = "import time; time.sleep(60)"
                window = subprocess.Popen(
                    [sys.executable, "-c", code],
                    stdin=null, stdout=null, stderr=null, **flags,
                )
                (box / "window").write_text(str(window.pid))
            send(id=ident, result={"n": n, "method": message["method"]})


    def read():
        initialized = False
        for line in sys.stdin.buffer:
            log.write(line)
            log.flush()
            try:
                message = json.loads(line)
                method = message.get("method")
            except (ValueError, AttributeError):
                continue
            if method == "initialize":
                inits.put(message)
                if (box / "hold").exists():
                    may_read.wait(60)
            elif method == "notifications/initialized":
                initialized = True
            elif method is not None and "id" in message:
                if not initialized:
                    error = {"code": -32602, "message": "not initialized"}
                    send(id=message["id"], error=error)
                elif method == "tools/call":
                    call(message["id"], message)
                else:
                    send(id=message["id"], result={"n": n, "method": method})
        (box / f"eof{n}").write_text("")
        if (box / "last").exists():
            raw((box / "last").read_bytes())
            os._exit(3)
        os._exit(0)


    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    go = box / f"go{n}"
    while not go.exists():
        if time.monotonic() > end:
            os._exit(9)
        time.sleep(0.02)
    spec = json.loads(go.read_text())
    if spec["do"] == "fail":
        sys.stderr.buffer.write(spec["stderr"].encode("latin-1"))
        sys.stderr.flush()
        os._exit(spec["exit"])
    first = inits.get(timeout=60)
    for noise in spec.get("before", []):
        raw((noise + "\\n").encode())
    if spec["do"] == "error":
        said = [{"error": {"code": -32603, "message": "no"}}]
        if spec.get("then_result"):
            said.append({"result": {"from": "server"}})
        # in one write: the launcher closes the input after the error
        lines = [{"jsonrpc": "2.0", "id": first["id"], **body} for body in said]
        raw("".join(json.dumps(x) + "\\n" for x in lines).encode())
    else:
        send(id=first["id"], result={"from": "server"})
        for index in range(spec.get("lines", 0)):
            send(method="notifications/message", params={"i": index, "x": "y" * 10000})
        if spec.get("flood"):
            send(method="notifications/message", params={"x": "z" * spec["flood"]})
        may_read.set()
    reader.join(60)
    """
)

SPAWNS = textwrap.dedent(
    """
    import os
    import runpy
    import subprocess
    import sys

    real = subprocess.Popen


    def popen(*args, **kwargs):
        with open(os.path.join(os.environ["STAND_BOX"], "spawns"), "a") as handle:
            handle.write("1")
        return real(*args, **kwargs)


    subprocess.Popen = popen
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
    """
)


def _until(predicate, what: str, timeout: float = TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        code = wintypes.DWORD()
        kernel.GetExitCodeProcess(wintypes.HANDLE(handle), ctypes.byref(code))
        kernel.CloseHandle(wintypes.HANDLE(handle))
        return code.value == 259  # still active
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    # Linux: an orphan stays until the first process collects it, which in a
    # container it may never do. Such a process is over.
    if stat.exists():
        try:
            text = stat.read_text()
        except (FileNotFoundError, ProcessLookupError):
            return False  # it ended and was collected since it was asked for
        return text.rsplit(")", 1)[1].split()[0] != "Z"
    return True


def _line(message) -> bytes:
    if isinstance(message, bytes):
        return message
    return (json.dumps(message) + "\n").encode()


def _request(ident, method, params=None) -> dict:
    message = {"jsonrpc": "2.0", "id": ident, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _call(ident, name="status") -> dict:
    return _request(ident, "tools/call", {"name": name, "arguments": {}})


def _initialize(ident=0, version="2025-06-18") -> dict:
    params = {
        "protocolVersion": version,
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    }
    return _request(ident, "initialize", params)


INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


class _Client:
    """The launcher as a process, both its outputs read.

    With ``read`` false its stdout is left alone until :meth:`read` is called.
    """

    def __init__(self, command, cwd, env, read=True):
        self.process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.lines: queue.Queue = queue.Queue()
        self.errors = bytearray()
        self.threads = [threading.Thread(target=self._err, daemon=True)]
        self.threads[0].start()
        if read:
            self.read()

    def read(self) -> None:
        self.threads.append(threading.Thread(target=self._out, daemon=True))
        self.threads[-1].start()

    def _out(self):
        for line in self.process.stdout:
            self.lines.put(line)

    def _err(self):
        for line in self.process.stderr:
            self.errors += line

    def send(self, *messages):
        for message in messages:
            self.process.stdin.write(_line(message))
        self.process.stdin.flush()

    def send_beside(self, *messages, close=False) -> threading.Thread:
        """Send from a thread: the launcher may not be taking its input."""

        def send():
            with contextlib.suppress(OSError):
                self.send(*messages)
                if close:
                    self.process.stdin.close()

        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        return thread

    def line(self) -> bytes:
        return self.lines.get(timeout=TIMEOUT)

    def answer(self) -> dict:
        return json.loads(self.line())

    def ask(self, message) -> dict:
        self.send(message)
        answer = self.answer()
        assert answer["id"] == message["id"], answer
        return answer

    def handshake(self) -> None:
        self.ask(_initialize())
        self.send(INITIALIZED)

    def close(self, timeout: float = TIMEOUT) -> int:
        """End the launcher's input and give its exit code."""
        self.process.stdin.close()
        return self.process.wait(timeout)

    def rest(self) -> list[bytes]:
        """The lines not taken yet, once the launcher has ended."""
        self.process.wait(TIMEOUT)
        for thread in self.threads:
            thread.join(TIMEOUT)
        found = []
        while not self.lines.empty():
            found.append(self.lines.get())
        return found


class _Stand:
    """The folders of one test and every launcher it started."""

    def __init__(self, tmp_path):
        self.box = tmp_path / "box"
        self.cwd = tmp_path / "cwd"
        self.root = tmp_path / "lenses"
        for folder in (self.box, self.cwd, self.root):
            folder.mkdir()
        (self.cwd / "run").write_text(RUN, encoding="utf-8")
        (self.box / "server.py").write_text(SERVER, encoding="utf-8")
        self.clients: list[_Client] = []

    def start(
        self, uv=PYTHON, shim=False, env=None, root=True, read=True
    ) -> _Client:
        command = [PYTHON, *FLAGS]
        if shim:
            (self.box / "spawns.py").write_text(SPAWNS, encoding="utf-8")
            command.append(str(self.box / "spawns.py"))
        command.append(str(LAUNCH))
        if root:
            command += ["--root", str(self.root)]
        env = {**os.environ, "UV": str(uv), "STAND_BOX": str(self.box), **(env or {})}
        self.clients.append(_Client(command, self.cwd, env, read))
        return self.clients[-1]

    def go(self, n=1, do="ready", **spec):
        (self.box / "go.tmp").write_text(json.dumps({"do": do, **spec}))
        os.replace(self.box / "go.tmp", self.box / f"go{n}")

    def fail(self, n=1, stderr="", code=1):
        self.go(n, "fail", stderr=stderr, exit=code)

    def log(self, n=1) -> list[bytes]:
        path = self.box / f"log{n}"
        data = path.read_bytes() if path.exists() else b""
        return [x for x in data.splitlines(keepends=True) if x.endswith(b"\n")]

    def wait(self, name: str):
        _until((self.box / name).exists, name)

    def servers(self) -> int:
        return len(list(self.box.glob("log*")))

    def pids(self) -> list[int]:
        """Every launcher, stand-in ``uv`` and stand-in server."""
        found = [client.process.pid for client in self.clients]
        runs = self.box / "runs"
        if runs.exists():
            found += [json.loads(x)["pid"] for x in runs.read_text().splitlines()]
        found += [int(x.read_text()) for x in self.box.glob("pid*") if x.read_text()]
        return found

    def end(self):
        for client in self.clients:
            client.process.kill()
            client.process.wait(TIMEOUT)
        window = self.box / "window"
        if window.exists():
            with contextlib.suppress(OSError):
                os.kill(int(window.read_text()), signal.SIGTERM)
        try:
            _until(lambda: not any(map(_alive, self.pids())), "the processes", 10)
        finally:
            for pid in filter(_alive, self.pids()):
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGTERM)


@pytest.fixture
def stand(tmp_path):
    made = _Stand(tmp_path)
    try:
        yield made
    finally:
        made.end()


def _is_json(lines: list[bytes]) -> list:
    assert all(line.endswith(b"\n") for line in lines)
    return [json.loads(line) for line in lines]


def test_before_the_server_is_ready_the_stored_answers_are_given(stand):
    client = stand.start()
    for ident, method in enumerate(["server/discover", *LISTS]):
        error = client.ask(_request(ident, method))["error"]
        assert error["code"] == -32601, method
    assert client.ask(_request("p", "ping"))["result"] == {}

    known = STORED["versions"][0]
    assert known != STORED["latest"]
    result = client.ask(_initialize(1, known))["result"]
    assert result == {**STORED["initialize"], "protocolVersion": known}
    client.send(INITIALIZED)
    for ident, method in enumerate(LISTS, 10):
        assert client.ask(_request(ident, method))["result"] == STORED[method]
    assert client.ask(_request(2, "ping"))["result"] == {}
    second = client.ask(_initialize(3, "1999-01-01"))["result"]
    assert second == {**STORED["initialize"], "protocolVersion": STORED["latest"]}


_GONE = object()


@pytest.mark.parametrize(
    ("broken", "value", "code"),
    [
        ("params", [], -32602),
        ("protocolVersion", _GONE, -32602),
        ("protocolVersion", 1, -32602),
        ("capabilities", _GONE, -32602),
        ("capabilities", [], -32602),
        ("clientInfo", _GONE, -32602),
        ("clientInfo", "test", -32602),
        ("id", None, -32600),
    ],
)
def test_a_refused_initialize_unlocks_nothing(stand, broken, value, code):
    client = stand.start()
    message = _initialize(1)
    if broken in ("params", "id"):
        message[broken] = value
    elif value is _GONE:
        del message["params"][broken]
    else:
        message["params"][broken] = value

    assert client.ask(message)["error"]["code"] == code

    assert client.ask(_request(2, "tools/list"))["error"]["code"] == -32601
    client.handshake()
    client.send(_call(3))
    stand.go()
    assert client.answer()["result"]["n"] == 1
    assert stand.log()[0] == _line(_initialize())


def test_calls_made_early_reach_the_server_in_order_after_one_handshake(stand):
    client = stand.start()
    client.handshake()
    kept = [
        _line(_call(1)),
        b"not json at all\n",
        b'[{"jsonrpc": "2.0"}]\n',
        _line({"jsonrpc": "2.0", "method": "notifications/roots/list_changed"}),
        _line(_call(2)),
    ]
    client.send(*kept)
    noise = [
        "a line of noise",
        '{"id": 99, "result": {}}',
        '{"jsonrpc": "2.0"}',
        '{"jsonrpc": "2.0", "result": {}}',
    ]
    stand.go(before=noise)

    answers = [client.answer(), client.answer()]

    assert [a["id"] for a in answers] == [1, 2]
    assert stand.log() == [_line(_initialize()), _line(INITIALIZED), *kept]
    client.ask(_call(3))  # nothing else has come meanwhile
    client.close()
    assert client.rest() == []
    for text in noise:
        assert text.encode() in client.errors


def test_a_megabyte_each_way_at_the_handover(stand):
    (stand.box / "hold").write_text("")
    client = stand.start()
    client.handshake()
    big = _call(1)
    big["params"]["arguments"] = {"x": "a" * (1 << 20)}
    client.send(big)
    stand.go(flood=1 << 20)

    flood = client.answer()
    assert len(flood["params"]["x"]) == 1 << 20
    assert client.answer()["id"] == 1
    assert stand.log()[-1] == _line(big)


def test_every_line_is_whole_while_the_server_becomes_ready(stand):
    client = stand.start()
    client.handshake()
    client.send(*(_request(i, "tools/list") for i in range(100)))
    stand.go(lines=200)

    answered, told = set(), 0
    while len(answered) < 100 or told < 200:
        message = client.answer()
        if "id" in message:
            answered.add(message["id"])
        else:
            told += 1

    assert answered == set(range(100))


def _lists(count):
    return [_request(f"list-{i}", "tools/list") for i in range(count)]


def test_a_client_that_does_not_read_does_not_hold_the_launcher(stand):
    client = stand.start(read=False)
    calls = [_call(i) for i in range(1, 201)]
    sender = client.send_beside(_initialize(), INITIALIZED, *calls, *_lists(40))
    sender.join(15)
    stand.fail(1, "boom\n")
    _until(lambda: b"boom" in client.errors, "the words of the server")
    assert not sender.is_alive(), "the launcher has stopped taking its input"

    assert client.close(15) == 0


def test_a_client_that_reads_late_gets_every_line_in_order(stand):
    client = stand.start(read=False)
    messages = [_initialize(), *_lists(40), _request("last", "ping")]
    sender = client.send_beside(*messages, close=True)
    sender.join(15)
    assert not sender.is_alive(), "the launcher has stopped taking its input"

    client.read()

    assert client.process.wait(TIMEOUT) == 0
    answers = _is_json(client.rest())
    assert [a["id"] for a in answers] == [m["id"] for m in messages]
    assert all(a["result"] == STORED["tools/list"] for a in answers[1:-1])


def test_after_the_handover_both_ways_are_unchanged(stand):
    from_server = [
        b'{"jsonrpc":"2.0",  "method":"notifications/progress",'
        b'"params":{"progressToken":1,"progress":0.5}}\n',
        b'{"jsonrpc":"2.0","id":5,"result":{"content":[{"type":"image",'
        b'"data":"iVBORw0KGgo=","mimeType":"image/png"}]}}\n',
        b'{"jsonrpc":"2.0","id":6,"error":{"code":-32602,"message":"\xc3\xa9"}}\n',
        b'{"jsonrpc":"2.0","id":7,"result":{ "tools":[] }}\n',
    ]
    (stand.box / "emit").write_bytes(b"".join(from_server))
    client = stand.start()
    client.handshake()
    stand.go()
    client.ask(_call(1))

    to_server = [
        _line(_call(2, "slow")),
        b'{"method":"notifications/cancelled",  "jsonrpc":"2.0",'
        b'"params":{"requestId":2}}\n',
        _line(_request(3, "tools/list")),
        b"  not json\n",
        _line(_call(4, "emit")),
    ]
    client.send(*to_server)

    assert client.answer() == {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {"n": 1, "method": "tools/list"},
    }
    assert [client.line() for _ in from_server] == from_server
    assert stand.log()[-len(to_server) :] == to_server


def _cancel(ident) -> dict:
    params = {"requestId": ident}
    return {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": params}


def test_a_call_cancelled_while_it_waits_is_not_passed_on(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1), _call("x"), _call("1"))
    client.send(_cancel("1"), _cancel(True), _cancel(1), _cancel("y"))
    stand.go()

    assert client.answer()["id"] == "x"
    client.ask(_call(2))  # once this is answered, all before it has arrived
    # "1" took only the call "1", True and "y" took nothing, 1 only the call 1
    assert stand.log() == [
        _line(_initialize()),
        _line(INITIALIZED),
        _line(_call("x")),
        _line(_cancel(True)),
        _line(_cancel("y")),
        _line(_call(2)),
    ]
    client.close()
    assert client.rest() == []


def _not_ready(cause: str) -> str:
    return (
        f"[not_ready] The lens server could not be prepared: {cause} Fix: ask the "
        "person to check the internet connection and the free disk space, then "
        "call again; the next call tries once more."
    )


def _refused(answer: dict) -> str:
    assert answer["result"]["isError"] is True
    (content,) = answer["result"]["content"]
    assert content["type"] == "text"
    return content["text"]


def test_a_failure_is_answered_and_the_next_call_tries_again(stand):
    client = stand.start(shim=True)
    client.handshake()
    note = {"jsonrpc": "2.0", "method": "notifications/roots/list_changed"}
    client.send(note, _call(1), _request(2, "completion/complete"))
    stand.fail(1, "one\ntwo\nthree\nfour\n")

    cause = "two | three | four"
    assert _refused(client.answer()) == _not_ready(cause)
    other = client.answer()
    assert (other["id"], other["error"]) == (
        2,
        {"code": -32603, "message": _not_ready(cause)},
    )
    for word in (b"one", b"two", b"three", b"four"):
        assert word in client.errors

    # what needs no server starts none
    for ident, method in enumerate(["ping", *LISTS], 3):
        assert "result" in client.ask(_request(ident, method))
    client.ask(_initialize(20))
    client.send(note)
    client.ask(_request(19, "ping"))  # the note has been dealt with
    assert (stand.box / "spawns").read_text() == "1"

    client.send(_call(21), _call(22))
    stand.go(2)

    assert [client.answer()["result"]["n"] for _ in range(2)] == [2, 2]
    assert (stand.box / "spawns").read_text() == "11"
    assert stand.log(2) == [
        _line(_initialize()),
        _line(INITIALIZED),
        _line(note),
        _line(_call(21)),
        _line(_call(22)),
    ]


def test_each_failure_has_its_own_words(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    stand.fail(1, "the first words\n")
    assert _refused(client.answer()) == _not_ready("the first words")

    client.send(_call(2))
    stand.fail(2, "the second\n\n \nwords \xff\n\n")

    assert _refused(client.answer()) == _not_ready("the second | words \ufffd")


def test_an_error_in_place_of_the_handshake_is_a_failure(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    stand.go(do="error")

    assert _refused(client.answer()) == _not_ready("it ended with code 0.")
    stand.wait("eof1")
    assert b'"code": -32603' in client.errors


def test_nothing_that_follows_an_error_makes_the_server_ready(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    stand.go(do="error", then_result=True)

    assert _refused(client.answer()) == _not_ready("it ended with code 0.")
    assert b'"from": "server"' in client.errors


def test_uvs_advice_and_its_frame_are_not_the_cause(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    words = (
        "  \u251c\u2500\u25b6 dns error\n"
        "  \u2570\u2500\u25b6 No such host is known. (os error 11001)\n"
        "  help: `parso` (v0.8.8) was included because\n"
        "        depends on `parso`\n"
    )
    stand.fail(1, words.encode("utf-8").decode("latin-1"))

    cause = "dns error | No such host is known. (os error 11001)"
    assert _refused(client.answer()) == _not_ready(cause)
    _until(lambda: words.splitlines()[-1].encode() in client.errors, "all the words")
    assert "\u251c\u2500\u25b6 dns error".encode() in client.errors


@pytest.mark.parametrize(
    ("code", "ending"),
    [
        (0, (0, "it ended with code 0.")),
        (3, (3, "it ended with code 3.")),
        (-9, (137, "it was ended by signal 9.")),
        (0xC0000005, (-1073741819, "it ended with code 3221225477.")),
    ],
)
def test_how_the_launcher_ends_after_its_server(code, ending):
    assert launch._ending(code) == ending


def test_a_failure_with_nothing_waiting_says_nothing(stand):
    client = stand.start()
    client.handshake()
    stand.fail(1, "quiet\n")
    _until(lambda: b"quiet" in client.errors, "the words of the server")

    ident = 0
    while stand.servers() < 2:  # a call kept before the end is seen is refused
        ident += 1
        client.send(_call(ident))
        _until(
            lambda: stand.servers() == 2 or not client.lines.empty(),
            "a new server or an answer",
        )
        if stand.servers() < 2:
            assert client.answer()["id"] == ident
    stand.go(2)

    answer = client.answer()
    assert (answer["id"], answer["result"]["n"]) == (ident, 2)


@pytest.mark.parametrize("uv", ["no file", "a folder"])
def test_a_uv_that_cannot_be_started_is_said(stand, uv):
    client = stand.start(uv=stand.box / "nothing" if uv == "no file" else stand.box)
    client.handshake()

    if uv == "no file":
        cause = "uv was not found."
    else:
        with pytest.raises(OSError) as said:
            subprocess.Popen([str(stand.box)])
        cause = str(said.value)
    for ident in (1, 2):
        assert _refused(client.ask(_call(ident))) == _not_ready(cause)
    assert client.ask(_request(3, "tools/list"))["result"] == STORED["tools/list"]
    assert client.close() == 0


def test_only_the_last_500_characters_are_told(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    words = "".join(chr(ord("a") + i % 26) for i in range(600))
    stand.fail(1, words + "\n")

    assert _refused(client.answer()) == _not_ready(words[-500:])


def test_a_server_that_ends_later_ends_the_launcher_with_its_code(stand):
    client = stand.start()
    client.handshake()
    stand.go()
    client.ask(_call(1))

    client.send(_call(2, "die"))

    assert client.process.wait(TIMEOUT) == 7
    assert client.rest() == []
    assert b"the server's last words" in client.errors


def test_the_last_lines_get_out_when_the_client_goes(stand):
    last = b'{"jsonrpc":"2.0","method":"notifications/message"}\n'
    (stand.box / "last").write_bytes(last)
    client = stand.start()
    client.handshake()
    stand.go()
    client.ask(_call(1))

    assert client.close() == 0

    assert client.rest() == [last]


def test_the_client_goes_after_a_failure(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    stand.fail(1)
    assert _refused(client.answer()) == _not_ready("it ended with code 1.")

    assert client.close() == 0


def test_the_client_goes_before_the_server_is_ready(stand):
    client = stand.start()
    client.handshake()
    client.send(_call(1))
    stand.wait("pid1")

    assert client.close(2) == 0

    stand.wait("eof1")
    _until(lambda: not any(map(_alive, stand.pids())), "the processes", 10)
    assert client.rest() == []


@pytest.mark.parametrize("way", ["end of input", "killed"])
def test_no_process_is_left_of_a_launcher_that_goes_in_a_call(stand, way):
    client = stand.start()
    client.handshake()
    stand.go()
    client.ask(_call(1, "window"))
    client.send(_call(2, "slow"))
    stand.wait("running")
    window = int((stand.box / "window").read_text())
    assert len(stand.pids()) == 3 and all(map(_alive, stand.pids()))

    if way == "killed":
        client.process.kill()
    else:
        client.process.stdin.close()
    # collected first: where there is no /proc an ended child still counts
    client.process.wait(TIMEOUT)

    _until(lambda: not any(map(_alive, stand.pids())), "the processes", 10)
    assert _alive(window)


def test_the_command_for_uv(stand):
    client = stand.start(env={"VIRTUAL_ENV": str(stand.box)})
    stand.wait("pid1")  # before the first message

    (note,) = (stand.box / "runs").read_text().splitlines()
    note = json.loads(note)
    assert note["argv"] == [
        "run",
        "--project",
        str(ROOT),
        "--frozen",
        "--no-dev",
        "--extra",
        "gui",
        "--compile-bytecode",
        "python",
        "-P",
        "-m",
        "optivibe_optiland",
        "--root",
        str(stand.root),
    ]
    assert note["venv"] is None
    assert client.close() == 0


def test_without_a_root_the_current_folder_is_used(stand):
    stand.start(root=False)
    stand.wait("pid1")

    (note,) = (stand.box / "runs").read_text().splitlines()
    assert json.loads(note)["argv"][-2:] == ["--root", str(stand.cwd)]


def test_a_module_in_the_current_folder_is_not_imported(stand):
    (stand.cwd / "json.py").write_text("raise SystemExit(41)\n", encoding="utf-8")
    client = stand.start(uv=stand.box / "nothing", env={"PYTHONPATH": "."})

    assert "result" in client.ask(_initialize())


def test_it_needs_only_the_standard_library():
    names = set()
    for node in ast.walk(ast.parse(LAUNCH.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names.add(node.module.split(".")[0])
    assert "json" in names
    assert names <= set(sys.stdlib_module_names)


def test_a_root_that_is_no_folder(tmp_path):
    done = subprocess.run(
        [PYTHON, *FLAGS, str(LAUNCH), "--root", str(tmp_path / "nothing")],
        input=b"",
        capture_output=True,
        timeout=TIMEOUT,
    )
    assert done.returncode == 2
    assert done.stdout == b""
    assert b"--root is not a directory" in done.stderr


def test_every_line_on_stdout_is_json(stand):
    client = stand.start()
    client.send(b"noise\n", _request(1, "server/discover"), _initialize(2))
    client.send(INITIALIZED, b"noise\n", _call(3))
    stand.go(before=["noise"])
    first = [client.line() for _ in range(3)]

    client.close()

    _is_json(first + client.rest())


def _asked_on_linux(monkeypatch, read, exists=True) -> bool:
    """``_alive`` of a made-up process, ``/proc`` answering as told."""

    def path_exists(self):
        return exists

    def read_text(self):
        if isinstance(read, Exception):
            raise read
        return read

    with monkeypatch.context() as patch:
        patch.setattr(sys, "platform", "linux")
        patch.setattr(os, "kill", lambda pid, number: None)
        patch.setattr(Path, "exists", path_exists)
        patch.setattr(Path, "read_text", read_text)
        return _alive(7)


@pytest.mark.parametrize(
    ("read", "exists", "alive"),
    [
        (ProcessLookupError(), True, False),
        (FileNotFoundError(), True, False),
        ("7 (a) b) S 1", True, True),
        ("7 (a) b) R 1", True, True),
        ("7 (a) b) Z 1", True, False),
        (FileNotFoundError(), False, True),
    ],
    ids=["gone at the read", "gone at the open", "S", "R", "Z", "no /proc"],
)
def test_whether_a_process_lives_is_read_from_proc(monkeypatch, read, exists, alive):
    assert _asked_on_linux(monkeypatch, read, exists) is alive


def test_another_error_of_the_read_goes_up(monkeypatch):
    with pytest.raises(PermissionError):
        _asked_on_linux(monkeypatch, PermissionError())
