"""``get_viewer_lens``, the link half and the session half.

A fake viewer answers the ``request`` event; the real viewer's half is in
``tests/viewer/test_viewer_pull.py``. Every wait is on an event or on a
condition of the link, never on a sleep.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
import warnings

import pytest

pytest.importorskip("mcp")

from optiland.materials import Material  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland._compat import json_restore, json_safe  # noqa: E402
from optivibe_optiland.session import CALL_TOKEN, DesignSession  # noqa: E402
from optivibe_optiland.watch import WatchLink  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

TIMEOUT = 20.0
# a plain build and a zoom of it, for a session that holds a zoom already
ROWS = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7"},
    {"radius": -50.0, "thickness": 1.0, "material": "air", "is_stop": True},
    {"radius": 60.0, "thickness": 6.0, "material": "N-BK7"},
    {"radius": -80.0, "thickness": 5.0, "material": "air"},
]
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
OTHER = [("near", 1.0), ("far", 2.0)]


def _sample_optic() -> Optic:
    """A lens with an infinite object, a glass, an asphere and three lines."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=40.0,
        thickness=4.0,
        material="N-BK7",
        is_stop=True,
        coefficients=[1.0e-5, 2.0e-8],
    )
    lens.surfaces.add(index=2, radius=float("inf"), thickness=20.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=7.0)
    lens.wavelengths.add(0.48)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.wavelengths.add(0.65)
    return lens


def _wire(lens: Optic) -> dict:
    """``lens`` as the viewer puts it on the wire."""
    return json.loads(json.dumps(json_safe(lens.to_dict()), allow_nan=False))


def _ok(number: int, optic: dict, source: str = "edited", kept: int = 0) -> dict:
    return {
        "cmd": "reply",
        "id": number,
        "ok": True,
        "optic": optic,
        "source": source,
        "kept_left": kept,
    }


class _Answering:
    """A fake viewer that answers each request with what ``answer`` returns.

    ``answer(number, viewer)`` gives a dict to send, a list of dicts or bytes
    to send in order, or ``None`` to stay silent.
    """

    def __init__(self, root, answer):
        self.answer = answer
        self.requests: list[dict] = []
        self.viewer = FakeViewer(root, on_event=self._on_event)

    def _on_event(self, viewer, event):
        if event.get("event") != "request":
            return
        self.requests.append(event)
        replies = self.answer(event["id"], viewer)
        if replies is None:
            return
        for reply in replies if isinstance(replies, list) else [replies]:
            if isinstance(reply, bytes):
                viewer.send_raw(reply)
            else:
                viewer.send(reply)


@pytest.fixture
def make(tmp_path):
    """Build a session and, per answer function, a fake viewer under one root."""
    made = []

    def _make(answer):
        fake = _Answering(tmp_path, answer)
        session = DesignSession(tmp_path)
        made.append((session, fake))
        return session, fake

    yield _make
    for session, fake in made:
        session.close()
        fake.viewer.close()


def _events(viewer, kind: str) -> list[dict]:
    return [event for event in viewer.events if event.get("event") == kind]


def _wait_call(viewer, tool: str, count: int = 1) -> None:
    """Wait until the ``call`` event closing ``count`` calls of ``tool`` arrived."""
    viewer.wait_for(
        lambda events: (
            sum(e.get("event") == "call" and e.get("tool") == tool for e in events)
            >= count
        ),
        timeout=TIMEOUT,
    )


def _refused(session, code: str) -> str:
    with pytest.raises(ValueError) as info:
        session.get_viewer_lens()
    assert str(info.value).startswith(f"[{code}] "), str(info.value)
    assert " Fix: " in str(info.value)
    return str(info.value)


# -- the decoder -------------------------------------------------------------


def test_the_decoder_is_the_inverse_of_json_safe():
    value = {
        "a": float("inf"),
        "b": [float("-inf"), {"c": float("nan")}, [float("inf")]],
        "d": "N-BK7",
        "e": 1,
        "f": None,
        "g": True,
    }
    back = json_restore(json.loads(json.dumps(json_safe(value), allow_nan=False)))
    assert back["a"] == float("inf")
    assert back["b"][0] == float("-inf")
    assert math.isnan(back["b"][1]["c"])
    assert back["b"][2] == [float("inf")]
    assert (back["d"], back["e"], back["f"], back["g"]) == ("N-BK7", 1, None, True)


# -- the pull -----------------------------------------------------------------


def test_the_pulled_lens_is_rebuilt_under_a_new_handle(make):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic, "edited", 2))
    old = session.new_lens()["handle"]
    before = json_safe(session._get(old).to_dict())

    result = session.get_viewer_lens()

    assert result["handle"] != old
    assert (result["source"], result["kept_left"]) == ("edited", 2)
    assert result["num_surfaces"] == 4
    assert result["readback"] == {"num_surfaces": 4, "has_stop": True}
    pulled = session._get(result["handle"])
    assert _wire(pulled) == optic
    assert pulled.surfaces.radii[0] == float("inf")
    assert pulled.surfaces[0].thickness == float("inf")  # not the string
    assert json_safe(session._get(old).to_dict()) == before
    _wait_call(fake.viewer, "get_viewer_lens")
    kinds = [e["event"] for e in fake.viewer.events]
    after = kinds[kinds.index("request") :]
    assert after == ["request", "taken", "call"]  # no lens event for a pull
    assert fake.requests[0]["what"] == "lens"
    assert _events(fake.viewer, "taken")[0]["id"] == fake.requests[0]["id"]


def test_taken_goes_out_only_after_the_handle_is_stored(make, monkeypatch):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic))
    stored_at: list[int] = []
    publish = session._watch.publish

    def spy(event):
        if event.get("event") == "taken":
            stored_at.append(len(session._lenses))
        publish(event)

    monkeypatch.setattr(session._watch, "publish", spy)
    session.get_viewer_lens()
    assert stored_at == [1]


def test_a_lens_without_a_stop_is_allowed(make):
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(index=1)
    session, _fake = make(lambda n, _v: _ok(n, _wire(lens), "unchanged"))
    result = session.get_viewer_lens()
    assert result["source"] == "unchanged"
    assert result["readback"]["has_stop"] is False


def test_it_works_without_the_gui_installed(make, monkeypatch):
    optic = _wire(_sample_optic())
    session, _fake = make(lambda n, _v: _ok(n, optic))
    for name in ("optiland_gui", "PySide6"):
        for key in [k for k in sys.modules if k.split(".")[0] == name]:
            monkeypatch.setitem(sys.modules, key, None)
        monkeypatch.setitem(sys.modules, name, None)
    assert session.get_viewer_lens()["source"] == "edited"


def test_a_later_viewer_is_greeted_with_the_pulled_lens(make, tmp_path):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic))
    handle = session.get_viewer_lens()["handle"]
    fake.viewer.close()
    later = FakeViewer(tmp_path)
    try:
        session.status()
        _wait_call(later, "status")
        (lens_event,) = _events(later, "lens")
        assert (lens_event["handle"], lens_event["tool"]) == (handle, "get_viewer_lens")
    finally:
        session.close()
        later.close()


def test_the_pull_as_the_first_tool_opens_the_link_without_a_greeting(make, tmp_path):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic))
    session.new_lens()
    _wait_call(fake.viewer, "new_lens")
    fake.viewer.close()
    later = _Answering(tmp_path, lambda n, _v: _ok(n, optic))
    try:
        session.get_viewer_lens()
        _wait_call(later.viewer, "get_viewer_lens")
        assert _events(later.viewer, "lens") == []
    finally:
        session.close()
        later.viewer.close()


def test_any_other_first_tool_greets_as_before(make, tmp_path):
    session, fake = make(lambda n, _v: None)
    handle = session.new_lens()["handle"]
    _wait_call(fake.viewer, "new_lens")
    fake.viewer.close()
    later = FakeViewer(tmp_path)
    try:
        session.status()
        _wait_call(later, "status")
        assert [e["handle"] for e in _events(later, "lens")] == [handle]
    finally:
        session.close()
        later.close()


# -- the refusals -------------------------------------------------------------


def test_no_viewer_is_refused(tmp_path):
    session = DesignSession(tmp_path)
    try:
        _refused(session, "no_viewer")
    finally:
        session.close()


def test_a_link_lost_while_waiting_is_refused_at_once(make, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 60.0)
    session, _fake = make(lambda n, viewer: viewer.close())
    started = time.monotonic()
    _refused(session, "no_viewer")
    assert time.monotonic() - started < 1.0


def test_a_full_queue_is_refused_as_no_viewer(make, monkeypatch):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic))
    session.get_viewer_lens()
    _wait_call(fake.viewer, "get_viewer_lens")
    monkeypatch.setattr(watch, "QUEUE_LIMIT", 0)
    _refused(session, "no_viewer")


def test_a_silent_viewer_is_refused(make, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 0.3)
    session, _fake = make(lambda n, _v: None)
    _refused(session, "viewer_no_answer")


def test_the_reply_timeout_is_five_seconds():
    assert session_module.VIEWER_REPLY_TIMEOUT == 5.0


def test_a_busy_viewer_is_refused(make):
    session, fake = make(
        lambda n, _v: {"cmd": "reply", "id": n, "ok": False, "why": "busy"}
    )
    _refused(session, "viewer_busy")
    assert session.status()["handles"] == []


def _one_surface() -> dict:
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    return _wire(lens)


@pytest.mark.parametrize(
    "change",
    [
        {"ok": False, "why": "failed"},
        {"ok": False, "why": "whatever"},
        {"ok": "true"},
        {"ok": 1},
        {"optic": []},
        {"optic": None},
        {"source": "x"},
        {"source": None},
        {"kept_left": True},
        {"kept_left": -1},
        {"kept_left": 1.5},
        {"kept_left": None},
        {"optic": {"nonsense": 1}},
        {"optic": _one_surface()},
    ],
    ids=lambda change: repr(change)[:40],
)
def test_a_bad_reply_is_viewer_failed_and_stores_nothing(make, change):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: {**_ok(n, optic), **change})
    _refused(session, "viewer_failed")
    assert session.status()["handles"] == []
    _wait_call(fake.viewer, "status")
    assert _events(fake.viewer, "taken") == []  # never confirmed


# -- a call the client cancels (Esc) -----------------------------------------


@pytest.fixture
def token():
    """This thread's call token, as the server's middleware sets one."""
    value = CancelToken()
    reset = CALL_TOKEN.set(value)
    yield value
    CALL_TOKEN.reset(reset)


def test_a_cancel_ends_the_wait_for_the_reply(make, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 300.0)
    token = CancelToken()
    session, fake = make(lambda n, _v: token.cancel())  # never answers
    ended = threading.Event()
    errors: list[BaseException] = []

    def work() -> None:
        CALL_TOKEN.set(token)
        try:
            session.get_viewer_lens()
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)
        ended.set()

    threading.Thread(target=work, daemon=True).start()
    prompt = ended.wait(TIMEOUT)
    fake.viewer.close()  # frees a wait the cancel did not end, before teardown
    assert prompt, "the wait went on towards the 300 s reply timeout"
    assert str(errors[0]).startswith("[cancelled] ")


def _cancelled_after(monkeypatch, owner, name: str, token: CancelToken) -> None:
    """Cancel ``token`` as soon as ``owner.name`` has returned."""
    real = getattr(owner, name)

    def call(*args, **kwargs):
        value = real(*args, **kwargs)
        token.cancel()
        return value

    monkeypatch.setattr(owner, name, call)


@pytest.mark.parametrize("after", ["request", "_store"])
def test_a_cancel_after_the_reply_takes_nothing(make, token, monkeypatch, after):
    optic = _wire(_sample_optic())
    session, fake = make(lambda n, _v: _ok(n, optic))
    handle = session.new_lens()["handle"]
    stored: list[object] = []
    real_store = session._store
    monkeypatch.setattr(
        session, "_store", lambda lens: stored.append(lens) or real_store(lens)
    )
    last = session._watch._kept_lens
    owner = session._watch if after == "request" else session
    _cancelled_after(monkeypatch, owner, after, token)

    _refused(session, "cancelled")

    assert len(stored) == (0 if after == "request" else 1)
    assert list(session._lenses) == [handle]  # the new handle is dropped
    assert session._watch._kept_lens == last
    token.reset()
    session.status()
    _wait_call(fake.viewer, "status")
    assert _events(fake.viewer, "taken") == []


# -- ids, caps and STOP -------------------------------------------------------


def test_other_ids_are_ignored_and_true_is_not_one(make, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 0.5)
    optic = _wire(_sample_optic())

    def answer(n, _viewer):
        if n == 1:  # nothing that names request 1 properly
            return [_ok(True, optic), _ok(1.0, optic), _ok(2, optic), _ok("1", optic)]
        return [_ok(n - 1, optic, "edited", 7), _ok(n, optic, "unchanged", 0)]

    session, _fake = make(answer)
    _refused(session, "viewer_no_answer")
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", TIMEOUT)
    result = session.get_viewer_lens()
    assert (result["source"], result["kept_left"]) == ("unchanged", 0)


def test_a_reply_over_four_kib_is_taken(make):
    optic = _wire(_sample_optic())
    optic["pad"] = "x" * 200_000
    session, _fake = make(lambda n, _v: _ok(n, optic))
    assert session.get_viewer_lens()["source"] == "edited"


def test_the_inbound_cap_is_one_mib():
    assert watch.MAX_LINE_BYTES == 1 << 20


@pytest.mark.parametrize("end", [b"\n", b""], ids=["terminated", "unterminated"])
def test_a_reply_over_the_cap_drops_the_link(make, end, monkeypatch):
    monkeypatch.setattr(session_module, "VIEWER_REPLY_TIMEOUT", 30.0)

    def answer(n, _viewer):
        head = b'{"cmd": "reply", "id": %d, "pad": "' % n
        return head + b"x" * ((1 << 20) + 100) + end

    session, _fake = make(answer)
    _refused(session, "no_viewer")
    assert session._watch.connected is False


def test_stop_during_a_wait_still_cancels_the_armed_run(tmp_path):
    fake = _Answering(
        tmp_path,
        lambda n, _v: [{"cmd": "stop"}, {"cmd": "reply", "id": n, "ok": False}],
    )
    link = WatchLink(tmp_path)
    token = CancelToken()
    try:
        link.poll()
        link.arm(token)
        status, number, reply = link.request({"what": "lens"}, TIMEOUT)
        assert (status, number, reply["ok"]) == ("reply", 1, False)
        assert token.cancelled
    finally:
        link.close()
        fake.viewer.close()


def test_the_request_number_grows_across_links(tmp_path):
    fake = _Answering(tmp_path, lambda n, _v: {"cmd": "reply", "id": n})
    link = WatchLink(tmp_path)
    try:
        link.poll()
        assert link.request({"what": "lens"}, TIMEOUT)[1] == 1
        link.close()
        fake.viewer.close()
        fake = _Answering(tmp_path, lambda n, _v: {"cmd": "reply", "id": n})
        link.poll()
        assert link.request({"what": "lens"}, TIMEOUT)[1] == 2
    finally:
        link.close()
        fake.viewer.close()


def test_a_reply_from_another_socket_is_ignored(tmp_path):
    link = WatchLink(tmp_path)
    live, other = object(), object()
    link._waiting = (3, live)
    link._take_reply({"cmd": "reply", "id": 3}, other)
    assert link._reply is None
    link._take_reply({"cmd": "reply", "id": 3}, live)
    assert link._reply == {"cmd": "reply", "id": 3}


def test_a_request_that_was_not_queued_takes_no_reply(tmp_path, monkeypatch):
    fake = _Answering(tmp_path, lambda n, _v: None)
    link = WatchLink(tmp_path)
    taken: list[object] = []
    try:
        link.poll()
        _wait_hello(fake)
        sock, close = link._sock, link.close

        def reply_while_closing(expect=None):
            link._take_reply({"cmd": "reply", "id": 1}, sock)
            taken.append(link._reply)
            close(expect)

        monkeypatch.setattr(link, "close", reply_while_closing)
        monkeypatch.setattr(watch, "QUEUE_LIMIT", 0)
        assert link.request({"what": "lens"}, TIMEOUT) == ("lost", 1, None)
        assert taken and all(value is None for value in taken)
        assert link._waiting is None
    finally:
        monkeypatch.undo()
        link.close()
        fake.viewer.close()


def test_a_request_that_cannot_be_published_leaves_nothing_waiting(
    tmp_path, monkeypatch
):
    fake = _Answering(tmp_path, lambda n, _v: None)
    link = WatchLink(tmp_path)

    def fail(_event):
        raise TypeError("cannot be written")

    try:
        link.poll()
        monkeypatch.setattr(link, "_publish_locked", fail)
        with pytest.raises(TypeError):
            link.request({"what": "lens"}, TIMEOUT)
        assert link._waiting is None
    finally:
        link.close()
        fake.viewer.close()


def _wait_hello(fake) -> None:
    """Wait until the fake viewer has the link's first line."""
    fake.viewer.wait_for_count(1, timeout=TIMEOUT)


def test_a_request_is_never_overwritten_by_a_step(tmp_path):
    fake = _Answering(tmp_path, lambda n, _v: {"cmd": "reply", "id": n})
    link = WatchLink(tmp_path)
    try:
        link.poll()
        with link._cond:  # the writer cannot take a line while this is held
            link.publish({"event": "request", "id": 9, "what": "lens"})
            link.publish({"event": "step"})
            link.publish({"event": "step"})
            queued = [json.loads(line)["event"] for line in link._pending_lines()]
        assert queued[-2:] == ["request", "step"]
    finally:
        link.close()
        fake.viewer.close()


# -- the window's table of positions -----------------------------------------


def _zoom_lens(*, stop: bool = True, glass: str = "N-BK7", gap: float = 1.0) -> Optic:
    """Two glasses; the air gaps after surfaces 2 and 4 can move."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(index=1, radius=30.0, thickness=4.0, material="N-BK7")
    lens.surfaces.add(index=2, radius=-50.0, thickness=gap, is_stop=stop)
    lens.surfaces.add(index=3, radius=60.0, thickness=6.0, material="N-BK7")
    lens.surfaces.add(index=4, radius=-80.0, thickness=5.0)
    lens.surfaces.add(index=5)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.fields.add(y=7.0)
    lens.wavelengths.add(0.48)
    lens.wavelengths.add(0.55, is_primary=True)
    lens.wavelengths.add(0.65)
    if glass != "N-BK7":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lens.updater.set_material(Material(glass), 1)
    return lens


# the last position has a longer track than the first, which set_zoom warns of
TABLE = {
    "names": ["wide", "mid", "tele"],
    "surfaces": [2, 4],
    "gaps": [[1.0, 5.0], [2.0, 4.0], [3.0, 3.5]],
}


def _rows(table: dict) -> list[dict]:
    """``table`` in the form describe_lens gives it."""
    return [
        {
            "index": index,
            "name": name,
            "gaps": {str(s): g for s, g in zip(table["surfaces"], gaps, strict=True)},
        }
        for index, (name, gaps) in enumerate(
            zip(table["names"], table["gaps"], strict=True)
        )
    ]


def _zoomed(lens: Optic, table, source: str = "edited"):
    """An answer function: the reply carries the lens and the table."""
    optic = _wire(lens)
    return lambda n, _v: {**_ok(n, optic, source), "zoom": table}


def _taken(fake) -> list[int]:
    return [event["id"] for event in _events(fake.viewer, "taken")]


@pytest.mark.parametrize("source", ["edited", "unchanged"])
def test_a_table_of_the_window_makes_the_new_handle_a_zoom(make, source):
    session, fake = make(_zoomed(_zoom_lens(), TABLE, source))
    other = session.new_lens()["handle"]
    session.build_lens(other, ROWS, system=SYSTEM)
    session.set_zoom(other, [{"name": n, "gaps": {"2": g}} for n, g in OTHER])
    positions = [{"name": r["name"], "gaps": r["gaps"]} for r in _rows(TABLE)]
    expected = session_module._make_zoom(_zoom_lens(), positions)[3]
    assert any(w.startswith("track_moves: tele:") for w in expected)

    result = session.get_viewer_lens()

    handle = result["handle"]
    assert result["source"] == source
    assert result["zoom"] == _rows(TABLE)
    assert result["warnings"] == expected  # no zoom_not_taken beside the other zoom
    assert session.describe_lens(handle)["zoom"] == result["zoom"]
    assert session.first_order(handle, 2)["position"] == {"index": 2, "name": "tele"}
    assert session.verify_lens(handle, position=2)["position"]["name"] == "tele"
    session.save_lens(handle, "taken.json")
    loaded = session.load_lens(path="taken.json")
    assert loaded["zoom_positions"] == 3
    assert session.describe_lens(loaded["handle"])["zoom"] == result["zoom"]
    _wait_call(fake.viewer, "load_lens")
    assert _taken(fake) == [fake.requests[0]["id"]]


def test_a_first_row_within_the_tolerance_is_taken(make):
    table = {**TABLE, "gaps": [[1.0 + 5e-10, 5.0], *TABLE["gaps"][1:]]}
    session, _fake = make(_zoomed(_zoom_lens(), table))
    result = session.get_viewer_lens()
    assert result["zoom"] == _rows(table)  # the window's first row, not the lens's
    stored = session._get(result["handle"])
    assert float(stored.surfaces[2].thickness) == 1.0 + 5e-10


def test_whole_number_gaps_are_taken_and_answered_as_floats(make):
    table = {**TABLE, "gaps": [[1, 5], [2, 4], [3, 4]]}
    session, _fake = make(_zoomed(_zoom_lens(), table))
    result = session.get_viewer_lens()
    assert result["handle"] in session._zooms
    assert result["zoom"] == _rows(table)
    assert {type(g) for row in result["zoom"] for g in row["gaps"].values()} == {float}


def test_two_positions_and_eight_surfaces_are_taken(make):
    table = {
        "names": ["wide", "tele"],
        "surfaces": list(range(1, 9)),
        "gaps": [[1.0] * 8, [2.0] * 8],
    }
    session, _fake = make(_zoomed(_spaces(10, 50.0), table))
    result = session.get_viewer_lens()
    assert result["handle"] in session._zooms
    assert result["zoom"] == _rows(table)


def test_eight_positions_are_taken(make):
    table = {
        "names": [f"p{i}" for i in range(8)],
        "surfaces": [2],
        "gaps": [[1.0 + i] for i in range(8)],
    }
    session, _fake = make(_zoomed(_zoom_lens(), table))
    assert len(session.get_viewer_lens()["zoom"]) == 8


@pytest.mark.parametrize("refused", [False, True], ids=["taken", "refused"])
def test_a_loose_glass_is_warned_of_with_a_table(make, refused):
    table = TABLE
    if refused:
        table = {**TABLE, "gaps": [TABLE["gaps"][0]] * 3}
    session, _fake = make(_zoomed(_zoom_lens(glass="n-bk"), table))
    warns = session.get_viewer_lens()["warnings"]
    assert sum(w.startswith('loose_glass: surface 1: "n-bk"') for w in warns) == 1
    assert sum(w.startswith("zoom_not_taken: ") for w in warns) == int(refused)


def _bad(**change) -> dict:
    return {**TABLE, **change}


def _gaps(value) -> list:
    """The table's gaps with ``value`` in the last cell."""
    return [*TABLE["gaps"][:2], [3.0, value]]


BAD_TABLES = {
    "a list": [TABLE],
    "a list of the keys": ["names", "surfaces", "gaps"],
    "false": False,
    "a text": "zoom",
    "an empty dict": {},
    "a key less": {k: TABLE[k] for k in ("names", "surfaces")},
    "a key more": _bad(index=0),
    "names no list": _bad(names="abc"),
    "one name": {"names": ["a"], "surfaces": [2], "gaps": [[1.0]]},
    "nine names": {
        "names": [f"p{i}" for i in range(9)],
        "surfaces": [2],
        "gaps": [[1.0 + i] for i in range(9)],
    },
    "a number for a name": _bad(names=["wide", 2, "tele"]),
    "a blank name": _bad(names=["wide", "  ", "tele"]),
    "equal names": _bad(names=["wide", "mid", "wide"]),
    "surfaces no list": _bad(surfaces={"2": 0, "4": 1}),
    "no surface": _bad(surfaces=[], gaps=[[], [], []]),
    "surface True": _bad(surfaces=[True], gaps=[[4.0], [2.0], [3.0]]),
    "surface twice": _bad(surfaces=[2, 2], gaps=[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]),
    "surfaces descending": _bad(
        surfaces=[4, 2], gaps=[[5.0, 1.0], [4.0, 2.0], [3.5, 3.0]]
    ),
    "beyond the image": _bad(surfaces=[2, 6]),
    "a float surface": _bad(surfaces=[2.0, 4]),
    "gaps no list": _bad(gaps=None),
    "a row less": _bad(gaps=TABLE["gaps"][:2]),
    "a row more": _bad(gaps=[*TABLE["gaps"], [4.0, 2.0]]),
    "a row no list": _bad(gaps=[*TABLE["gaps"][:2], {"2": 3.0, "4": 3.5}]),
    "a short row": _bad(gaps=[*TABLE["gaps"][:2], [3.0]]),
    "a long row": _bad(gaps=[*TABLE["gaps"][:2], [3.0, 3.5, 1.0]]),
    "gap True": _bad(gaps=_gaps(True)),
    "gap too large": _bad(gaps=_gaps(10**400)),
    "gap NaN": _bad(gaps=_gaps(float("nan"))),
    "gap inf": _bad(gaps=_gaps(float("inf"))),
    "gap text": _bad(gaps=_gaps("3.5")),
    "gap null": _bad(gaps=_gaps(None)),
    "first row differs": _bad(gaps=[[1.0, 5.0 + 2e-9], *TABLE["gaps"][1:]]),
}


@pytest.mark.parametrize("table", BAD_TABLES.values(), ids=BAD_TABLES)
def test_a_table_of_a_wrong_shape_is_viewer_failed(make, table):
    session, fake = make(_zoomed(_zoom_lens(), table))
    assert "the viewer sent a bad reply." in _refused(session, "viewer_failed")
    assert session.status()["handles"] == []
    assert session._zooms == {}
    _wait_call(fake.viewer, "status")
    assert _taken(fake) == []


def _spaces(count: int, object_distance: float) -> Optic:
    """A lens of ``count`` plane surfaces, 1 mm apart, the object in reach."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=object_distance)
    for index in range(1, count + 1):
        lens.surfaces.add(
            index=index, radius=float("inf"), thickness=1.0, is_stop=index == 1
        )
    lens.surfaces.add(index=count + 1)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


# Each table holds the lens's own gaps as its first row, so only the named rule
# refuses it: the object's gap, the image's, and a ninth moving surface.
BEYOND = {
    "surface 0": ([0], [50.0]),
    "the image": ([2, 11], [1.0, 0.0]),
    "nine surfaces": (list(range(1, 10)), [1.0] * 9),
}


@pytest.mark.parametrize("case", BEYOND.values(), ids=BEYOND)
def test_a_surface_beyond_the_limits_is_viewer_failed(make, case):
    surfaces, first = case
    table = {
        "names": ["wide", "tele"],
        "surfaces": surfaces,
        "gaps": [first, [gap + 1.0 for gap in first]],
    }
    lens = _spaces(10, 50.0)
    assert [float(lens.surfaces[s].thickness) for s in surfaces] == first
    session, _fake = make(_zoomed(lens, table))
    assert "the viewer sent a bad reply." in _refused(session, "viewer_failed")
    assert session.status()["handles"] == []


@pytest.mark.parametrize("gap", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_a_gap_of_the_lens_that_is_no_number_is_not_the_first_row(make, gap):
    session, _fake = make(_zoomed(_zoom_lens(gap=gap), TABLE))
    _refused(session, "viewer_failed")
    assert session.status()["handles"] == []


NOT_TAKEN = (
    "zoom_not_taken: this handle is configuration {name} alone, because the "
    "window's table was refused ({reason}). The table is in zoom: tell the user, "
    "and give its names and gaps to set_zoom once the reason is gone."
)
REFUSED = {
    "a glass gap": (
        {},
        _bad(surfaces=[1], gaps=[[4.0], [3.0], [2.0]]),
        "[bad_input] the gap after surface 1 is filled with glass",
    ),
    "no gap moves": (
        {},
        _bad(gaps=[TABLE["gaps"][0]] * 3),
        "[bad_input] the gap after surface 2 is declared to move but does not",
    ),
    "no stop": ({"stop": False}, TABLE, "[no_stop] "),
}


@pytest.mark.parametrize("case", REFUSED.values(), ids=REFUSED)
def test_a_table_that_is_refused_leaves_a_plain_lens(make, case):
    changes, table, start = case
    lens = _zoom_lens(**changes)
    session, fake = make(_zoomed(lens, table))
    other = session.new_lens()["handle"]
    session.build_lens(other, ROWS, system=SYSTEM)
    session.set_zoom(other, [{"name": n, "gaps": {"2": g}} for n, g in OTHER])

    result = session.get_viewer_lens()

    handle = result["handle"]
    assert handle not in session._zooms
    assert _wire(session._get(handle)) == _wire(lens)
    assert result["zoom"] == _rows(table)
    (warning,) = result["warnings"]
    reason = warning.partition("was refused (")[2].rpartition("). The table")[0]
    assert reason.startswith(start), reason
    assert len(reason) <= 200
    assert warning == NOT_TAKEN.format(name="wide", reason=reason)
    _wait_call(fake.viewer, "get_viewer_lens")
    assert _taken(fake) == [fake.requests[0]["id"]]
    json.dumps(result, allow_nan=False)


def test_a_name_and_a_reason_are_cut_and_any_error_is_caught(make, monkeypatch):
    table = _bad(names=["   " + "n" * 31 + "xy  ", "mid", "tele"])
    session, fake = make(_zoomed(_zoom_lens(), table))

    def fail(*_args):
        raise KeyError("k" * 500)

    monkeypatch.setattr(session_module, "_make_zoom", fail)

    result = session.get_viewer_lens()

    reason = ("KeyError: '" + "k" * 500)[:200]
    assert result["warnings"] == [NOT_TAKEN.format(name="n" * 31 + "x", reason=reason)]
    assert result["zoom"] == _rows(table)  # the names as the window has them
    assert result["handle"] not in session._zooms
    _wait_call(fake.viewer, "get_viewer_lens")
    assert _taken(fake) == [fake.requests[0]["id"]]


def _pull_beside_a_zoom(make, **reply):
    """Pull with ``reply`` added to the answer, the session holding a zoom."""
    optic = _wire(_zoom_lens())
    session, _fake = make(lambda n, _v: {**_ok(n, optic), **reply})
    other = session.new_lens()["handle"]
    session.build_lens(other, ROWS, system=SYSTEM)
    session.set_zoom(other, [{"name": n, "gaps": {"2": g}} for n, g in OTHER])
    result = session.get_viewer_lens()
    assert result["handle"] not in session._zooms
    return other, result


@pytest.mark.parametrize("reply", [{}, {"zoom": None}], ids=["left out", "null"])
def test_a_reply_without_a_table_is_answered_as_before(make, reply):
    other, result = _pull_beside_a_zoom(make, **reply)
    assert "zoom" not in result
    assert result["warnings"] == [
        "zoom_not_taken: this handle is a plain lens without positions. The "
        "window shows one position of a zoom at most; the zooms of this session "
        f"({other}) are unchanged. If this lens came from one of them, set its "
        "positions again with set_zoom. Tell the user."
    ]


def test_a_table_with_too_long_a_name_is_refused(make):
    table = _bad(names=["w" * 33, "mid", "tele"])
    _other, result = _pull_beside_a_zoom(make, zoom=table)
    (warning,) = result["warnings"]
    assert warning.startswith(
        f"zoom_not_taken: this handle is configuration {'w' * 32} alone, "
    )
    assert "1 to 32 characters" in warning


@pytest.mark.parametrize("where", ["_store", "_make_zoom"])
def test_a_cancel_takes_the_zoom_with_the_handle(make, token, monkeypatch, where):
    session, fake = make(_zoomed(_zoom_lens(), TABLE))
    if where == "_store":
        _cancelled_after(monkeypatch, session, "_store", token)
    else:  # cancelled, and the table cannot be taken either: still a cancel

        def fail(*_args):
            token.cancel()
            raise RuntimeError("stopped")

        monkeypatch.setattr(session_module, "_make_zoom", fail)

    _refused(session, "cancelled")

    assert session._lenses == {}
    assert session._zooms == {}
    token.reset()
    session.status()
    _wait_call(fake.viewer, "status")
    assert _taken(fake) == []
