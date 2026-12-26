"""An argument name that a tool does not have is refused.

The SDK drops unknown names, so ``floor`` for ``floors`` ran with the default
floors and nobody noticed. These tests talk to the server through a client in
memory; what a client cannot send goes as raw JSON lines to a real server.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

FIX = "Fix: correct the named argument and call again"
NONE = "It takes no arguments. Fix: call again with no arguments"
VARIABLES = [{"type": "radius", "surface": 1}]


def _talk(server, steps, mode="auto"):
    """Run ``steps(client)`` against ``server`` through a client in memory."""

    async def run():
        async with Client(server, mode=mode) as client:
            return await steps(client)

    return asyncio.run(run())


async def _load(client):
    loaded = await client.call_tool("load_lens", {"sample": "CookeTriplet"})
    return loaded.structured_content["handle"]


def _said(result, tool):
    """The text of a refusal, without the prefix every tool error has."""
    assert result.is_error, result.content[0].text
    (content,) = result.content
    prefix = f"Error executing tool {tool}: [bad_input] "
    assert content.text.startswith(prefix), content.text
    return content.text[len(prefix) :]


def _one(tmp_path, tool, arguments):
    async def steps(client):
        return await client.call_tool(tool, arguments)

    return _said(_talk(srv.create_server(tmp_path), steps), tool)


def _spy(monkeypatch, *names):
    """Record each call of the session methods ``names``."""
    calls = []
    for name in names:
        method = getattr(DesignSession, name)

        def spy(*args, _method=method, _name=name, **kwargs):
            calls.append(_name)
            return _method(*args, **kwargs)

        monkeypatch.setattr(DesignSession, name, functools.wraps(method)(spy))
    return calls


def test_every_tool_refuses_a_name_it_does_not_have(tmp_path):
    server = srv.create_server(tmp_path)

    async def steps(client):
        tools = (await client.list_tools()).tools
        assert {t.name for t in tools} == {*srv._TOOLS} | {
            name for name, _ in srv._DESIGN_TOOLS
        }
        for tool in tools:
            result = await client.call_tool(tool.name, {"zzz_unknown": 1})
            said = _said(result, tool.name)
            takes = list(tool.input_schema.get("properties", {}))
            if takes:
                listed = f"It takes {', '.join(takes)}. {FIX}"
            else:
                listed = NONE
            assert said == f"{tool.name} has no argument 'zzz_unknown'. {listed}"

    _talk(server, steps)


def test_the_tool_is_not_run(tmp_path, monkeypatch):
    calls = _spy(monkeypatch, "optimize", "evaluate", "load_lens")

    async def steps(client):
        handle = await _load(client)
        await client.call_tool("save_lens", {"handle": handle, "path": "a.json"})
        before = (await client.call_tool("status", {})).structured_content
        calls.clear()
        refused = [
            await client.call_tool(
                "optimize",
                {
                    "handle": handle,
                    "variables": VARIABLES,
                    "floor": {"min_edge_glass": 2.0},
                },
            ),
            await client.call_tool(
                "evaluate", {"handle": handle, "metrics": ["efl_mm"], "field": [0]}
            ),
            await client.call_tool(
                "load_lens", {"sample": "CookeTriplet", "name": "a"}
            ),
        ]
        ran = list(calls)
        after = (await client.call_tool("status", {})).structured_content
        await client.call_tool("save_lens", {"handle": handle, "path": "b.json"})
        return refused, ran, before, after

    refused, ran, before, after = _talk(srv.create_server(tmp_path), steps)
    assert ran == []
    assert "optimize has no argument 'floor'. Did you mean: floors? It takes " in (
        _said(refused[0], "optimize")
    )
    assert "evaluate has no argument 'field'. Did you mean: fields? " in (
        _said(refused[1], "evaluate")
    )
    assert "load_lens has no argument 'name'." in _said(refused[2], "load_lens")
    assert after["handles"] == before["handles"]
    assert (tmp_path / "b.json").read_bytes() == (tmp_path / "a.json").read_bytes()


def test_the_right_names_still_work(tmp_path, monkeypatch):
    calls = _spy(monkeypatch, "optimize", "evaluate", "load_lens")

    async def steps(client):
        handle = await _load(client)
        return [
            await client.call_tool(
                "optimize",
                {
                    "handle": handle,
                    "variables": VARIABLES,
                    "floors": {"min_edge_glass": 2.0},
                    "default_merit": {"kind": "spot"},
                    "dry_run": True,
                },
            ),
            await client.call_tool(
                "evaluate", {"handle": handle, "metrics": ["efl_mm"], "fields": [0]}
            ),
            await client.call_tool("status", {}),
            await client.call_tool("status"),
        ]

    for result in _talk(srv.create_server(tmp_path), steps):
        assert not result.is_error, result.content[0].text
    assert calls == ["load_lens", "optimize", "evaluate"]


def _raw(root, *requests):
    """Send ``params`` of tools/call as raw JSON lines; return each answer."""
    process = subprocess.Popen(
        [sys.executable, "-m", "optivibe_optiland", "--root", str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="utf-8",
    )
    # A server that never answers is killed, and the read below ends.
    watchdog = threading.Timer(60.0, process.kill)
    watchdog.daemon = True
    watchdog.start()

    def send(message):
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        process.stdin.flush()

    def answer(request_id):
        for line in process.stdout:
            message = json.loads(line)
            if message.get("id") == request_id:
                return message
        raise AssertionError(f"no answer to request {request_id}")

    try:
        send(
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            }
        )
        answer(1)
        send({"method": "notifications/initialized"})
        answers = []
        for request_id, params in enumerate(requests, 2):
            send({"id": request_id, "method": "tools/call", "params": params})
            answers.append(answer(request_id))
        return answers
    finally:
        try:
            # A server that has gone leaves a broken pipe behind.
            with contextlib.suppress(OSError):
                process.stdin.close()
            try:
                process.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()
        finally:
            watchdog.cancel()


def test_what_a_client_can_only_send_raw_goes_as_before(tmp_path):
    null, name_list, arguments_list, refused = _raw(
        tmp_path,
        {"name": "status", "arguments": None},
        {"name": ["status"], "arguments": {"x": 1}},
        {"name": "status", "arguments": [1]},
        {"name": "status", "arguments": {"x": 1}},
    )
    assert not null["result"].get("isError"), null
    assert "handles" in null["result"]["structuredContent"]
    for answered in (name_list, arguments_list):
        assert answered["error"]["code"] == -32602, answered
        assert answered["error"]["message"] == "Invalid request parameters"
    assert refused["result"]["isError"] is True
    (content,) = refused["result"]["content"]
    assert content == {
        "type": "text",
        "text": "Error executing tool status: [bad_input] "
        f"status has no argument 'x'. {NONE}",
    }


def _context(**changes):
    values = {
        "method": "tools/call",
        "request_id": 1,
        "params": {"name": "status", "arguments": {"x": 1}},
    }
    return SimpleNamespace(**(values | changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"method": "prompts/get"},
        {"request_id": None},
        {"params": None},
        {"params": ["status"]},
        {"params": {"name": ["status"], "arguments": {"x": 1}}},
        {"params": {"arguments": {"x": 1}}},
        {"params": {"name": "status"}},
        {"params": {"name": "status", "arguments": None}},
        {"params": {"name": "status", "arguments": ["x"]}},
        {"params": {"name": "nosuch", "arguments": {"x": 1}}},
    ],
    ids=str,
)
def test_anything_else_goes_on_untouched(tmp_path, changes):
    refuse = srv._refuse_unknown_arguments(srv.create_server(tmp_path))
    context = _context(**changes)
    seen = []
    answer = object()

    async def call_next(ctx):
        seen.append(ctx)
        return answer

    assert asyncio.run(refuse(context, call_next)) is answer
    assert seen == [context]


def test_the_context_of_those_cases_is_refused_when_nothing_is_changed(tmp_path):
    refuse = srv._refuse_unknown_arguments(srv.create_server(tmp_path))

    async def call_next(ctx):
        raise AssertionError("the tool was run")

    assert asyncio.run(refuse(_context(), call_next)).is_error


def test_meta_beside_the_arguments_is_no_argument(tmp_path):
    server = srv.create_server(tmp_path)
    seen = []

    async def record(ctx, call_next):
        if ctx.method == "tools/call":
            seen.append(ctx.params)
        return await call_next(ctx)

    server.middleware.append(record)

    async def progress(*args):
        pass

    async def steps(client):
        beside = await client.call_tool("status", {}, progress_callback=progress)
        inside = await client.call_tool("status", {"_meta": {}})
        return beside, inside

    # "legacy" frames JSON-RPC as a real client does, token included.
    beside, inside = _talk(server, steps, mode="legacy")
    assert not beside.is_error, beside.content[0].text
    (params,) = seen  # the refused call never got this far
    assert "progressToken" in params["_meta"]
    assert "status has no argument '_meta'." in _said(inside, "status")


def test_a_misspelled_required_argument_is_named_before_it_is_missed(tmp_path):
    said = _one(tmp_path, "lens_at_temperature", {"handle": "q", "temperature_c": 40})
    assert said.startswith(
        "lens_at_temperature has no argument 'temperature_c'. "
        "Did you mean: temperature"
    )
    assert "Field required" not in said


def test_a_wrong_value_under_a_right_name_keeps_its_text(tmp_path):
    async def steps(client):
        return await client.call_tool("set_surface", {"handle": "q", "index": "abc"})

    plain = srv.create_server(tmp_path)
    del plain.middleware[plain.middleware.index(srv._cancel_with_call) - 1]
    expected = _talk(plain, steps)
    result = _talk(srv.create_server(tmp_path), steps)
    assert expected.is_error
    assert "validation error" in expected.content[0].text
    assert (result.is_error, result.content) == (True, expected.content)


def test_an_unknown_tool_gets_the_sdk_s_answer(tmp_path):
    async def steps(client):
        return await client.call_tool("nosuch", {"a": 1})

    result = _talk(srv.create_server(tmp_path), steps)
    assert result.is_error
    assert [c.text for c in result.content] == ["Unknown tool: nosuch"]


@pytest.mark.parametrize(
    ("sent", "said"),
    [
        (
            # Not in alphabetical order; only the second has a close match.
            ["zzz", "floor"],
            "no arguments 'zzz', 'floor'. Did you mean: floors?",
        ),
        (
            # The first with a suggestion is the one that is answered.
            ["zzz", "floor", "maxite"],
            "no arguments 'zzz', 'floor', 'maxite'. Did you mean: floors?",
        ),
        (
            ["zz", "yy", "xx", "ww", "vv", "uu", "tt"],
            "no arguments 'zz', 'yy', 'xx', 'ww', 'vv' and 2 more.",
        ),
        (
            ["zz", "yy", "xx", "ww", "floor"],
            "no arguments 'zz', 'yy', 'xx', 'ww', 'floor'. Did you mean: floors?",
        ),
        (
            # A name that is not shown gets no suggestion.
            ["zz", "yy", "xx", "ww", "vv", "floor"],
            "no arguments 'zz', 'yy', 'xx', 'ww', 'vv' and 1 more.",
        ),
        (["q" * 40], f"no argument '{'q' * 40}'."),
        (["q" * 41], f"no argument '{'q' * 37}...'."),
        (["q" * 100], f"no argument '{'q' * 37}...'."),
        (["a\nb"], "no argument 'a\\nb'."),
        # Cut first, quoted after: the quoted form may be longer than 40.
        (["\n" * 40], "no argument '" + "\\n" * 40 + "'."),
    ],
    ids=[
        "two",
        "first-suggestion",
        "seven",
        "fifth",
        "sixth",
        "40",
        "41",
        "100",
        "newline",
        "cut-before-repr",
    ],
)
def test_the_form_of_the_text(tmp_path, sent, said):
    text = _one(tmp_path, "optimize", dict.fromkeys(sent, 1))
    takes = (
        "handle, variables, operands, floors, maxiter, max_seconds, default_merit, "
        "dry_run"
    )
    assert text == f"optimize has {said} It takes {takes}. {FIX}"


def test_a_tool_registered_later_is_covered(tmp_path, monkeypatch):
    def made_up(self, alpha: int = 0, beta: int = 0) -> dict[str, int]:
        """A tool nothing has today."""
        return {"sum": alpha + beta}

    monkeypatch.setattr(DesignSession, "made_up", made_up, raising=False)
    monkeypatch.setattr(
        srv, "_DESIGN_TOOLS", (*srv._DESIGN_TOOLS, ("made_up", srv._ANNOTATIONS))
    )

    async def steps(client):
        return [
            await client.call_tool("made_up", {"alfa": 1}),
            await client.call_tool("made_up", {"alpha": 1}),
        ]

    refused, answered = _talk(srv.create_server(tmp_path), steps)
    assert _said(refused, "made_up") == (
        f"made_up has no argument 'alfa'. Did you mean: alpha? It takes alpha, beta. "
        f"{FIX}"
    )
    assert answered.structured_content == {"sum": 1}


def test_a_refused_call_starts_no_cancel_task(tmp_path, monkeypatch):
    tokens = []
    real = srv.CancelToken

    def counted():
        tokens.append(real())
        return tokens[-1]

    monkeypatch.setattr(srv, "CancelToken", counted)

    async def steps(client):
        await client.call_tool("status", {"x": 1})
        refused = len(tokens)
        await client.call_tool("status", {})
        return refused

    assert _talk(srv.create_server(tmp_path), steps) == 0
    assert len(tokens) == 1


def _stand_in(*tools, failures=0):
    """A server that only publishes ``tools``; each read of them is counted."""
    reads = []

    async def list_tools():
        reads.append(None)
        if len(reads) <= failures:
            raise RuntimeError("not yet")
        return [
            SimpleNamespace(name=name, input_schema={"properties": {}}) for name in tools
        ]

    return SimpleNamespace(list_tools=list_tools), reads


async def _ran(ctx):
    return "ran"


@pytest.mark.parametrize("tools", [("status",), ()], ids=["one-tool", "no-tool"])
def test_the_names_are_read_once(tools):
    server, reads = _stand_in(*tools)
    refuse = srv._refuse_unknown_arguments(server)

    async def calls():
        for _ in range(3):
            await refuse(_context(), _ran)

    asyncio.run(calls())
    assert len(reads) == 1


def test_a_read_that_failed_is_done_again():
    server, reads = _stand_in("status", failures=1)
    refuse = srv._refuse_unknown_arguments(server)
    with pytest.raises(RuntimeError, match="not yet"):
        asyncio.run(refuse(_context(), _ran))
    assert asyncio.run(refuse(_context(), _ran)).is_error
    assert len(reads) == 2


def test_request_id_0_is_a_request():
    server, _ = _stand_in("status")
    refuse = srv._refuse_unknown_arguments(server)
    assert asyncio.run(refuse(_context(request_id=0), _ran)).is_error


def test_the_instructions_name_the_unknown_argument():
    assert (
        "only their unknown handle, unknown sample, unknown argument and zoom "
        "refusals are coded."
    ) in " ".join(srv._DESIGN_INSTRUCTIONS.split())
