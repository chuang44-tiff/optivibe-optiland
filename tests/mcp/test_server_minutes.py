"""``server_minutes``: the clock the server adds to four tools' answers.

A model has no clock of its own. The minutes since the server started stand in
the answers of status, optimize, ramp_aperture and grade, as the server gives
them; the session's own answers, the trail files and the watch events do not
change.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from test_assess import _passing_document  # noqa: E402
from test_two_stage_floors import _recording  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SKILL = Path(__file__).resolve().parents[2] / "skills/optiland-design/SKILL.md"
TIMED = ("status", "optimize", "ramp_aperture", "grade")
NOTE = (
    "The answer also has server_minutes, the minutes since the server started "
    "(see status)."
)
STATUS_NOTE = (
    "Through this server the answer also has server_minutes, the minutes since the "
    "server started. Note it when a task begins: the difference is the time you "
    "have used."
)
ROWS = [{"name": "f2", "target": 50.0}]
RADIUS = [{"type": "radius", "surface": 1}]


class _Clock:
    """A clock that stands where the test puts it."""

    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


def _server(tmp_path, monkeypatch, start=100.0):
    """A server made at ``start``, with its clock and its own session."""
    clock = _Clock(start)
    monkeypatch.setattr(srv, "_clock", clock)
    made = []

    class Session(DesignSession):
        def __init__(self, root):
            super().__init__(root)
            made.append(self)

    monkeypatch.setattr(srv, "DesignSession", Session)
    server = srv.create_server(tmp_path)
    (session,) = made
    return server, session, clock


def _call(server, name, /, **arguments):
    """The structured content and the text of one call."""
    result = asyncio.run(server.call_tool(name, arguments))
    assert not result.is_error, result
    return result.structured_content, json.loads(result.content[0].text)


def _four(server, handle):
    """Each timed tool once, and optimize as a dry run too."""
    run = {"handle": handle, "variables": RADIUS, "operands": ROWS, "floors": None}
    return [
        ("status", {}),
        ("optimize", {**run, "maxiter": 5}),
        ("optimize", {**run, "dry_run": True}),
        ("ramp_aperture", {**run, "target": 10.2, "step": 0.2, "maxiter": 5}),
        ("grade", {"handle": handle, "criteria_path": "task.criteria.json"}),
    ]


def _criteria(tmp_path):
    path = tmp_path / "task.criteria.json"
    path.write_text(json.dumps(_passing_document()), encoding="utf-8")


@pytest.mark.parametrize(
    ("now", "minutes"), [(100.0, 0.0), (190.0, 1.5), (200.0, 1.7)]
)
def test_the_four_tools_say_the_minutes_since_the_server_was_made(
    tmp_path, monkeypatch, now, minutes
):
    """Mutations: no / 60; no rounding; counted from the call; one of the four
    left out.
    """
    _criteria(tmp_path)
    server, _, clock = _server(tmp_path, monkeypatch)
    handle = _call(server, "load_lens", sample="CookeTriplet")[0]["handle"]
    clock.now = now
    for name, arguments in _four(server, handle):
        structured, text = _call(server, name, **arguments)
        assert structured["server_minutes"] == minutes, name
        assert text["server_minutes"] == minutes, name


def test_the_minutes_are_read_after_the_tool_has_run(tmp_path, monkeypatch):
    """Mutation: the clock read before the tool."""
    status = DesignSession.status

    @functools.wraps(status)  # the server needs the docstring
    def slow(*args, **kwargs):
        srv._clock.now = 190.0  # the clock moves on during the call
        return status(*args, **kwargs)

    # before the server is made: it binds its methods then
    monkeypatch.setattr(DesignSession, "status", slow)
    server, _, _ = _server(tmp_path, monkeypatch)
    structured, text = _call(server, "status")
    assert structured["server_minutes"] == 1.5
    assert text["server_minutes"] == 1.5


def test_each_server_counts_from_its_own_start(tmp_path, monkeypatch):
    """Mutation: started at import."""
    first, _, clock = _server(tmp_path, monkeypatch, start=100.0)
    assert _call(first, "status")[0]["server_minutes"] == 0.0
    second, _, later = _server(tmp_path, monkeypatch, start=400.0)
    later.now = 460.0
    assert _call(second, "status")[0]["server_minutes"] == 1.0
    monkeypatch.setattr(srv, "_clock", _Clock(460.0))
    assert _call(first, "status")[0]["server_minutes"] == 6.0


def test_no_other_tool_has_the_key(tmp_path, monkeypatch):
    """Mutation: added to every tool."""
    server, _, clock = _server(tmp_path, monkeypatch)
    clock.now = 190.0
    handle = _call(server, "load_lens", sample="CookeTriplet")[0]["handle"]
    for name, arguments in [
        ("load_lens", {"sample": "CookeTriplet"}),
        ("describe_lens", {"handle": handle}),
        ("first_order", {"handle": handle}),
        ("list_samples", {}),
        ("new_lens", {}),
        ("copy_lens", {"handle": handle}),
        ("verify_lens", {"handle": handle}),
        ("evaluate", {"handle": handle, "metrics": ["efl_mm"]}),
    ]:
        structured, text = _call(server, name, **arguments)
        assert "server_minutes" not in structured, name
        assert "server_minutes" not in text, name


def test_the_session_the_trail_and_the_window_have_no_clock(tmp_path, monkeypatch):
    """Mutation: the time added inside the session."""
    _criteria(tmp_path)
    server, session, _ = _server(tmp_path, monkeypatch)
    sent = _recording(session, monkeypatch)
    handle = _call(server, "load_lens", sample="CookeTriplet")[0]["handle"]
    session.set_surface(handle, 1, radius=22.01359 * 1.15)
    _, text = _call(
        server,
        "optimize",
        handle=handle,
        variables=RADIUS,
        operands=ROWS,
        floors=None,
        maxiter=20,
    )
    assert text["trail"], text
    trail = (tmp_path / text["trail"]).read_text(encoding="utf-8")
    assert "server_minutes" not in trail
    ramp = session.ramp_aperture(
        handle, 10.2, RADIUS, ROWS, floors=None, step=0.2, maxiter=5
    )
    assert "server_minutes" not in ramp
    assert ramp["trail"], ramp
    climbed = (tmp_path / ramp["trail"]).read_text(encoding="utf-8")
    assert "server_minutes" not in climbed
    assert sent
    assert "server_minutes" not in json.dumps(sent)
    assert "server_minutes" not in session.status()
    assert "server_minutes" not in session.grade(handle, "task.criteria.json")
    dry = session.optimize(handle, RADIUS, ROWS, floors=None, dry_run=True)
    assert "server_minutes" not in dry


def test_a_refused_call_has_no_clock(tmp_path, monkeypatch):
    """Mutation: the time added to the text of a refusal."""
    server, session, _ = _server(tmp_path, monkeypatch)
    with pytest.raises(ValueError) as own:
        session.optimize("lens-9", RADIUS, ROWS)
    with pytest.raises(ToolError) as said:
        asyncio.run(
            server.call_tool(
                "optimize",
                {"handle": "lens-9", "variables": RADIUS, "operands": ROWS},
            )
        )
    assert str(said.value).endswith(str(own.value))
    assert "server_minutes" not in str(said.value)


def test_the_four_descriptions_end_with_the_clock(tmp_path):
    """Mutations: the sentence left out; appended before cleandoc."""
    tools = asyncio.run(srv.create_server(tmp_path).list_tools())
    said = {tool.name: tool.description for tool in tools}
    for name in TIMED:
        note = STATUS_NOTE if name == "status" else NOTE
        own = inspect.getdoc(getattr(DesignSession, name))
        assert said[name] == f"{own}\n\n{note}", name
    others = [n for n, d in said.items() if "server_minutes" in d]
    assert sorted(others) == sorted(TIMED)


def test_the_skill_names_the_clock():
    """Mutation: the sentence left out of step 1, step 8 or the reserve."""
    text = " ".join(SKILL.read_text(encoding="utf-8").split())
    assert "Note `server_minutes`: it is your only clock." in text
    assert "Do not estimate time, and do not stop for time before" in text
    assert "with elements and time of the brief left (by `server_minutes`)" in text
    assert "Keep a time reserve for the end (by `server_minutes`)." in text
