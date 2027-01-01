"""Esc in the client: a cancelled tool call ends its run, as STOP does.

The end-to-end tests talk raw JSON lines to the real server in a subprocess
(``esc_server.py``, which holds each run at its first step or trial so that the
cancel always lands inside the run). Nothing here depends on how fast the
machine is: each step waits for a marker the server logged, and how each hold
ended is asserted.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.server import (  # noqa: E402
    _DESIGN_TOOLS,
    _TOOLS,
    _cancel_with_call,
)
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SERVER = Path(__file__).with_name("esc_server.py")
# Far longer than any step of a test takes: a hold that ends by time is a
# failure, which the tests see in the log.
HOLD = 30.0
TIMEOUT = 60.0
RADIUS = 25.0  # the Cooke triplet's first radius is 22.01: room to improve
VARIABLES = [{"type": "radius", "surface": 1}]
RMS = {
    "name": "rms_spot_size",
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 5,
    "wavelength": 0.55,
    "distribution": "hexapolar",
    "target": 0.0,
}


class _Client:
    """A client of ``esc_server.py`` over raw JSON lines."""

    def __init__(self, root: Path, hold: float = HOLD):
        self.root = root
        self.sent = 0
        self.inbox: queue.Queue = queue.Queue()
        self.seen: list = []  # the id of every response received
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER), str(root), str(hold)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        threading.Thread(target=self._read, daemon=True).start()
        first = self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        )
        self.answer(first)
        self.send({"method": "notifications/initialized"})

    def _read(self):
        for line in self.proc.stdout:
            self.inbox.put(json.loads(line))

    def send(self, message):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params) -> int:
        self.sent += 1
        self.send({"id": self.sent, "method": method, "params": params})
        return self.sent

    def start(self, tool, **arguments) -> int:
        return self.request("tools/call", {"name": tool, "arguments": arguments})

    def cancel(self, request_id):
        self.send(
            {
                "method": "notifications/cancelled",
                "params": {"requestId": request_id, "reason": "AbortError"},
            }
        )

    def answer(self, request_id) -> dict:
        while True:
            message = self.inbox.get(timeout=TIMEOUT)
            if "id" not in message:
                continue
            self.seen.append(message["id"])
            if message["id"] == request_id:
                return message

    def call(self, tool, **arguments) -> dict:
        result = self.answer(self.start(tool, **arguments))["result"]
        assert not result.get("isError"), result
        return result["structuredContent"]

    def log(self) -> list[str]:
        path = self.root / "runs.log"
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def wait_for(self, *lines: str, count: int = 1) -> str:
        """Wait until the log holds ``count`` of any of ``lines``; return one."""
        end = time.monotonic() + TIMEOUT
        while True:
            found = [line for line in self.log() if line in lines]
            if len(found) >= count:
                return found[-1]
            assert time.monotonic() < end, f"never logged: {lines}"
            time.sleep(0.02)

    def wait_running(self, count: int = 1):
        self.wait_for("running", count=count)

    def release(self, hold: int):
        """Let the ``hold``-th held run go on."""
        (self.root / f"release-{hold}").touch()

    def holds(self) -> list[str]:
        """How each hold so far ended."""
        return [
            line.split(": ")[1]
            for line in self.log()
            if line.startswith("hold ended")
        ]

    def calls(self) -> int:
        """How many tool calls have asked for the session lock."""
        return sum(line.endswith(" waiting") for line in self.log())

    def close(self):
        with contextlib.suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


@contextlib.contextmanager
def _client(root, hold=HOLD):
    client = _Client(root, hold)
    try:
        yield client
    finally:
        client.close()


def _perturbed(client) -> str:
    handle = client.call("load_lens", sample="CookeTriplet")["handle"]
    client.call("set_surface", handle=handle, index=1, radius=RADIUS)
    return handle


def _optimize_args(handle) -> dict:
    return {
        "handle": handle,
        "variables": VARIABLES,
        "operands": [RMS],
        "floors": None,
        "maxiter": 100000,
        "max_seconds": 60,
    }


def _monte_carlo_args(handle) -> dict:
    return {
        "handle": handle,
        "tolerances": [{"type": "radius", "surface": 1, "limit": 0.05}],
        "operands": [{"type": "rms_spot_size", "Hx": 0.0, "Hy": 0.0}],
        "trials": 20,
    }


def _cancel_then_status(client, request_id):
    """Cancel a held run, and see that the cancel is what ended its hold."""
    ended = len(client.holds())
    client.cancel(request_id)
    client.call("status")
    assert client.holds()[ended:] == ["cancel"]
    assert request_id not in client.seen, "a cancelled request was answered"


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [("optimize", _optimize_args), ("tolerance_monte_carlo", _monte_carlo_args)],
)
def test_a_cancel_from_the_client_ends_the_run(tmp_path, tool, arguments):
    """Mutations: no middleware; the factory ignores the call's token."""
    with _client(tmp_path) as client:
        handle = _perturbed(client)
        running = client.start(tool, **arguments(handle))
        client.wait_running()
        _cancel_then_status(client, running)


def test_a_cancelled_optimize_keeps_what_a_stop_keeps(tmp_path, monkeypatch):
    with _client(tmp_path) as client:
        handle = _perturbed(client)
        start = client.call("describe_lens", handle=handle)
        running = client.start("optimize", **_optimize_args(handle))
        client.wait_running()
        _cancel_then_status(client, running)
        escaped = client.call("describe_lens", handle=handle)

    # The same run in process, stopped at the same step by the STOP's own act:
    # cancelling the run's token.
    token = CancelToken()
    on_step = session_module._StepObserver.on_step

    def stop_on_the_first_step(self, state):
        on_step(self, state)
        token.cancel()

    monkeypatch.setattr(session_module, "_new_cancel_token", lambda: token)
    monkeypatch.setattr(
        session_module._StepObserver, "on_step", stop_on_the_first_step
    )
    session = DesignSession(tmp_path)
    try:
        other = session.load_lens(sample="CookeTriplet")["handle"]
        session.set_surface(other, 1, radius=RADIUS)
        result = session.optimize(**_optimize_args(other))
        stopped = session.describe_lens(other)
    finally:
        session.close()
    assert result["stop_reason"] == "cancelled" and result["verdict"] == "pass"
    assert escaped != start, "the run kept nothing, so there is nothing to compare"
    assert escaped["surface_group"] == json.loads(json.dumps(stopped["surface_group"]))


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("optimize", _optimize_args),
        ("set_surface", lambda h: {"handle": h, "index": 1, "radius": 40.0}),
    ],
)
def test_cancelling_a_waiting_call_leaves_the_running_one_alone(
    tmp_path, tool, arguments
):
    """Mutations: cancel through the link's armed run; no check at the lock."""
    with _client(tmp_path) as client:
        first = _perturbed(client)
        second = _perturbed(client)
        before = client.call("describe_lens", handle=second)
        running = client.start("optimize", **_optimize_args(first))
        client.wait_running()
        number = client.calls() + 1
        waiting = client.start(tool, **arguments(second))
        client.wait_for(f"call {number} waiting")
        client.cancel(waiting)
        client.wait_for(f"call {number} cancel seen")
        client.release(2)  # the hold of the second pass
        client.release(1)  # only now is the lock given up
        result = client.answer(running)["result"]["structuredContent"]
        assert client.holds() == ["release", "release"]
        assert result["stop_reason"] != "cancelled"
        # the lock is not fair: see that the waiting call has had its turn
        turn = client.wait_for(f"call {number} done", f"call {number} refused")
        assert turn == f"call {number} refused"
        assert client.call("describe_lens", handle=second) == before
        assert waiting not in client.seen
        # the waiting call never started a run
        tokens = [line for line in client.log() if line.startswith("token")]
        assert tokens == ["token False"]


def test_a_call_after_a_cancelled_one_is_not_cancelled(tmp_path):
    """Mutation: one token shared by every call."""
    with _client(tmp_path) as client:
        handle = _perturbed(client)
        client.release(1)
        plain = client.call("tolerance_monte_carlo", **_monte_carlo_args(handle))
        assert plain["stop_reason"] == "done" and plain["trials_run"] == 20
        running = client.start("tolerance_monte_carlo", **_monte_carlo_args(handle))
        client.wait_running(2)
        _cancel_then_status(client, running)
        client.release(3)
        again = client.call("tolerance_monte_carlo", **_monte_carlo_args(handle))
        assert again["stop_reason"] == "done" and again["trials_run"] == 20
        assert client.holds() == ["release", "cancel", "release"]
        assert running not in client.seen


def test_a_lost_client_ends_the_run(tmp_path):
    """Mutation: no middleware."""
    with _client(tmp_path) as client:
        handle = _perturbed(client)
        client.start("optimize", **_optimize_args(handle))
        client.wait_running()
        client.proc.stdin.close()
        client.proc.wait(timeout=TIMEOUT)
        assert client.holds() == ["cancel"]


def test_a_refused_call_still_answers_with_its_own_error(tmp_path):
    """The middleware must not wrap what the handler raised (anyio task groups)."""
    with _client(tmp_path) as client:
        reply = client.answer(client.start("no_such_tool"))
        assert "no_such_tool" in json.dumps(reply)
        reply = client.answer(client.request("tools/call", {"arguments": {}}))
        assert reply["error"]["code"] == -32602


def test_the_session_without_a_server_makes_a_new_token_each_time():
    """Mutation: the factory's fallback is one shared token."""
    first = session_module._new_cancel_token()
    first.cancel()
    second = session_module._new_cancel_token()
    assert second is not first and not second.cancelled


@contextlib.contextmanager
def _call_token():
    """A token set as the server sets one for a call."""
    token = CancelToken()
    reset = session_module.CALL_TOKEN.set(token)
    try:
        yield token
    finally:
        session_module.CALL_TOKEN.reset(reset)


def test_every_tool_refuses_a_cancelled_call_and_publishes_nothing(
    tmp_path, monkeypatch
):
    """Mutation: no check at the lock."""
    session = DesignSession(tmp_path)
    published = []
    monkeypatch.setattr(session._watch, "poll", lambda: published.append("poll"))
    monkeypatch.setattr(session._watch, "publish", published.append)
    try:
        with _call_token() as token:
            token.cancel()
            for name in (*_TOOLS, *(name for name, _ in _DESIGN_TOOLS)):
                # no arguments: the refusal comes before the body wants any
                with pytest.raises(ValueError, match=r"^\[cancelled\] "):
                    getattr(session, name)()
        assert published == []
    finally:
        session.close()


def test_a_cancel_inside_a_tool_does_not_refuse_the_tools_it_calls(
    tmp_path, monkeypatch
):
    """Mutation: check the token at every depth."""
    session = DesignSession(tmp_path)
    invoke = DesignSession._watch_invoke
    called = []
    try:
        handle = session.load_lens(sample="CookeTriplet")["handle"]
        with _call_token() as token:

            def record(self, name, call):
                called.append(name)
                return invoke(self, name, call)

            monkeypatch.setattr(DesignSession, "_watch_invoke", record)
            # the outer call polls the link once it is let in: the cancel lands
            # there, inside the tool
            monkeypatch.setattr(session._watch, "poll", token.cancel)
            session.set_system(
                handle,
                aperture_type="EPD",
                aperture_value=9.0,
                field_type="angle",
                fields=[0.0, 10.0],
                wavelengths=[0.55],
                primary_index=0,
            )
        assert called == ["set_system", "check_lens", "first_order"]
    finally:
        session.close()


def test_close_is_never_refused(tmp_path, monkeypatch):
    """Mutation: ``close`` looks at the call token like a tool."""
    session = DesignSession(tmp_path)
    closed = []
    monkeypatch.setattr(session._watch, "close", lambda: closed.append(True))
    with _call_token() as token:
        token.cancel()
        session.close()
    assert closed == [True]


def test_the_middleware_keeps_each_token_to_its_call():
    """Mutations: ``if not finished`` removed; no ``CALL_TOKEN.reset``; no
    method check.
    """
    var = session_module.CALL_TOKEN
    call = SimpleNamespace(method="tools/call")
    seen = []

    async def answer(ctx):
        seen.append(var.get())
        return {}

    async def fail(ctx):
        seen.append(var.get())
        raise LookupError("the handler's own")

    async def run():
        outer = var.get()

        assert await _cancel_with_call(call, answer) == {}
        assert seen[-1] is not outer and not seen[-1].cancelled
        assert var.get() is outer

        with pytest.raises(LookupError, match="the handler's own"):
            await _cancel_with_call(call, fail)
        assert seen[-1] is not seen[0]
        assert var.get() is outer

        with anyio.CancelScope() as scope:

            async def cancelled(ctx):
                seen.append(var.get())
                scope.cancel()
                await anyio.sleep_forever()

            await _cancel_with_call(call, cancelled)
        assert scope.cancelled_caught and seen[-1].cancelled
        assert var.get() is outer

        await _cancel_with_call(SimpleNamespace(method="tools/list"), answer)
        assert seen[-1] is outer

    asyncio.run(run())
