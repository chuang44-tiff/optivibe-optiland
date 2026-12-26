"""The viewer hands the person's lens to the agent, and loses none.

The agent is the plain-socket fake except in the last group, where a real
``DesignSession`` pulls from the real viewer. Every test that could pass by
luck with the apply timer sets it far away, so only a ``request`` or a
``taken`` can drain the queue.
"""

from __future__ import annotations

import json
import threading

import pytest

pytest.importorskip("PySide6")

from optiland.optic import Optic  # noqa: E402
from optiland.optimization import CancelToken  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QDialog  # noqa: E402

from optivibe_optiland import viewer as viewer_module  # noqa: E402
from optivibe_optiland import watch  # noqa: E402
from optivibe_optiland._compat import json_restore, json_safe  # noqa: E402
from optivibe_optiland.session import CALL_TOKEN, DesignSession  # noqa: E402
from optivibe_optiland.viewer import _NO_PENDING  # noqa: E402

TIMEOUT = 40.0
KEPT_NOTE = (
    "Your edits were replaced on screen. They are kept: ask the agent to pick them up."
)


def _optic(radius: float, *, stop: bool = True) -> dict:
    """A small singlet on the wire, told apart by its first radius."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(
        index=1, radius=radius, thickness=4.0, material="N-BK7", is_stop=stop
    )
    lens.surfaces.add(index=2, radius=-radius, thickness=20.0)
    lens.surfaces.add(index=3)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return json.loads(json.dumps(json_safe(lens.to_dict())))


def _radius(optic: dict) -> float:
    return json_restore(optic)["surface_group"]["surfaces"][1]["geometry"]["radius"]


@pytest.fixture
def rig(tmp_path, make_viewer, make_agent, pump_until, watch_window, monkeypatch):
    """A viewer, its fake agent and the few moves the tests are made of."""
    connector = watch_window.connector

    class Rig:
        def __init__(self) -> None:
            self.viewer = None
            self.agent = None
            self.number = 0
            self.connector = connector

        def start(self) -> None:
            connector.new_system()
            self.viewer = make_viewer(tmp_path)
            self.connect()

        def connect(self) -> None:
            self.agent = make_agent(self.viewer)
            self.agent.hello()
            assert pump_until(lambda: self.viewer.connected, TIMEOUT)

        def shown(self) -> float:
            return float(connector.get_optic().surfaces.radii[1])

        def lens(self, radius: float) -> None:
            self.agent.send({"event": "lens", "optic": _optic(radius)})
            assert pump_until(lambda: self.shown() == radius, TIMEOUT)

        def edit(self, radius: float) -> None:
            connector.get_optic().updater.set_radius(radius, 1)
            connector.notify_change()
            connector.set_modified(True)
            assert self.shown() == radius

        def ask(self, *events: dict) -> int:
            """Send ``events`` then a request, all in one write."""
            self.number += 1
            request = {"event": "request", "id": self.number, "what": "lens"}
            lines = [*events, request]
            self.agent.send_raw("".join(json.dumps(e) + "\n" for e in lines).encode())
            return self.number

        def replies(self) -> list[dict]:
            return [json.loads(line) for line in self.agent.received_lines()]

        def reply(self, number: int) -> dict:
            assert pump_until(
                lambda: any(r.get("id") == number for r in self.replies()), TIMEOUT
            ), f"no reply to request {number}"
            (reply,) = [r for r in self.replies() if r.get("id") == number]
            assert reply["cmd"] == "reply"
            return reply

        def taken(self, number: int) -> None:
            self.agent.send({"event": "taken", "id": number})

        def pull(self, *, take: bool = True) -> tuple[str, float, int]:
            number = self.ask()
            reply = self.reply(number)
            assert reply["ok"] is True, reply
            if take:
                self.taken(number)
            return reply["source"], _radius(reply["optic"]), reply["kept_left"]

        def note(self) -> str:
            return self.viewer.kept_label.text()

    return Rig()


@pytest.fixture
def slow_timer(monkeypatch):
    """Put the apply timer out of reach: only a request or taken drains."""
    monkeypatch.setattr(viewer_module, "APPLY_INTERVAL_MS", 10**7)


def test_an_edit_is_pulled(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    assert rig.pull() == ("edited", 41.0, 0)
    assert rig.shown() == 41.0


def test_replaced_edits_are_kept_newest_first_and_the_note_stays(rig, pump_until):
    rig.start()
    rig.lens(40.0)
    rig.viewer.dock.hide()
    rig.edit(41.0)
    assert rig.note() == ""
    rig.lens(50.0)
    assert rig.note() == KEPT_NOTE
    assert not rig.viewer.kept_label.isHidden()
    assert not rig.viewer.dock.isHidden()  # the panel was brought back
    rig.edit(51.0)
    rig.lens(60.0)
    rig.lens(70.0)
    assert rig.note() == KEPT_NOTE
    assert rig.pull() == ("edited", 51.0, 1)
    assert rig.pull() == ("edited", 41.0, 0)
    assert pump_until(lambda: rig.note() == "", TIMEOUT)
    assert rig.pull() == ("unchanged", 70.0, 0)
    assert rig.shown() == 70.0


def test_a_window_hand_over_does_not_empty_the_kept_edits(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    rig.lens(50.0)
    rig.edit(51.0)
    assert rig.pull() == ("edited", 51.0, 1)
    assert rig.pull() == ("edited", 41.0, 0)
    assert rig.pull() == ("unchanged", 51.0, 0)


def test_a_reopened_link_still_gets_the_edit(rig, pump_until):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    rig.agent.close()
    assert pump_until(lambda: not rig.viewer.connected, TIMEOUT)
    rig.connect()
    assert rig.pull() == ("edited", 41.0, 0)


def test_an_edit_marked_saved_is_still_pulled(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    rig.connector.set_modified(False)
    assert rig.pull() == ("edited", 41.0, 0)


def _analyse(watch_window, pump_until) -> None:
    """Draw, run one analysis and wait for the window's jobs to end."""
    panels = watch_window.panel_manager
    panels.activate_workspace("analysis")
    panels.analysis_panel.run_analysis_slot()
    jobs = watch_window.connector.calculation_jobs
    assert pump_until(lambda: not jobs.running, TIMEOUT)
    panels.activate_workspace("design")
    assert pump_until(lambda: not jobs.running, TIMEOUT)


def _new_lens_optic() -> dict:
    lens = Optic()
    lens.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
    lens.surfaces.add(index=1)
    return json.loads(json.dumps(json_safe(lens.to_dict())))


def _sample_optic(name: str) -> dict:
    from optiland.samples import objectives

    lens = getattr(objectives, name)()
    return json.loads(json.dumps(json_safe(lens.to_dict())))


@pytest.mark.parametrize("which", ["start-up", "new_lens", "CookeTriplet", "shown"])
def test_an_untouched_lens_is_unchanged(rig, which, watch_window, pump_until):
    rig.start()
    if which == "shown":
        watch_window.show()
    try:
        if which in ("new_lens", "CookeTriplet"):
            optic = (
                _new_lens_optic() if which == "new_lens" else _sample_optic(which)
            )
            before = watch_window.connector.get_optic()
            rig.agent.send({"event": "lens", "optic": optic})
            assert pump_until(
                lambda: watch_window.connector.get_optic() is not before, TIMEOUT
            )
        _analyse(watch_window, pump_until)
        number = rig.ask()
        reply = rig.reply(number)
        assert (reply["source"], reply["kept_left"]) == ("unchanged", 0)
    finally:
        if which == "shown":
            watch_window.hide()


def test_a_lens_waiting_for_the_timer_is_applied_before_the_reply(rig, slow_timer):
    rig.start()
    reply = rig.reply(rig.ask({"event": "lens", "optic": _optic(40.0)}))
    assert (reply["source"], _radius(reply["optic"])) == ("unchanged", 40.0)


def test_a_pull_leaves_the_window_as_it_was(rig, pump):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    connector = rig.connector
    optic = connector.get_optic()
    depth = len(connector._undo_redo_manager._undo_stack)
    modified = connector.is_modified()
    assert rig.pull()[0] == "edited"
    pump(0.3)  # an absence check: nothing may follow the pull
    assert connector.get_optic() is optic
    assert rig.shown() == 41.0
    assert len(connector._undo_redo_manager._undo_stack) == depth
    assert connector.is_modified() is modified is True
    assert len(rig.replies()) == 1


def test_a_taken_edit_is_unchanged_until_the_next_edit(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    assert rig.pull() == ("edited", 41.0, 0)
    assert rig.pull() == ("unchanged", 41.0, 0)
    rig.edit(42.0)
    assert rig.pull() == ("edited", 42.0, 0)


def test_an_unconfirmed_hand_over_is_offered_again(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    assert rig.pull(take=False) == ("edited", 41.0, 0)
    assert rig.pull(take=False) == ("edited", 41.0, 0)


def test_a_late_taken_confirms_nothing(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    first = rig.ask()
    rig.reply(first)
    rig.edit(42.0)
    rig.reply(rig.ask())
    rig.taken(first)
    assert rig.pull() == ("edited", 42.0, 0)


def test_a_taken_after_the_link_closed_confirms_nothing(rig, pump_until):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    number = rig.ask()
    rig.reply(number)
    rig.agent.close()
    assert pump_until(lambda: not rig.viewer.connected, TIMEOUT)
    rig.connect()
    rig.taken(number)
    assert rig.pull() == ("edited", 41.0, 0)


def test_a_lens_that_could_not_be_shown_fails_the_pull(rig):
    rig.start()
    rig.lens(40.0)
    bad = {"event": "lens", "optic": {"nonsense": 1}}
    number = rig.ask(bad)  # before the timer
    assert rig.reply(number) == {
        "cmd": "reply",
        "id": number,
        "ok": False,
        "why": "failed",
    }
    again = rig.ask()  # after it
    assert rig.reply(again)["why"] == "failed"


def test_an_edit_is_still_handed_over_after_a_failed_lens(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    number = rig.ask({"event": "lens", "optic": {"nonsense": 1}})
    reply = rig.reply(number)
    assert (reply["source"], _radius(reply["optic"])) == ("edited", 41.0)
    rig.taken(number)
    assert rig.pull() == ("unchanged", 41.0, 0)


def test_a_lens_applied_after_the_hand_over_keeps_the_base(rig):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    number = rig.ask()
    rig.reply(number)
    rig.agent.send({"event": "lens", "optic": {"nonsense": 1}})
    rig.taken(number)
    # a lens that failed to load since the hand-over: base stays
    assert rig.pull()[0] == "edited"


def _packet(rig, *events: dict) -> None:
    """Send ``events`` in one write."""
    rig.agent.send_raw("".join(json.dumps(e) + "\n" for e in events).encode())


def _request(number: int) -> dict:
    return {"event": "request", "id": number, "what": "lens"}


def _summary(reply: dict) -> tuple[str, float, int]:
    return reply["source"], _radius(reply["optic"]), reply["kept_left"]


def test_one_packet_is_taken_in_order(rig, slow_timer):
    rig.start()
    reply = rig.reply(rig.ask({"event": "lens", "optic": _optic(40.0)}))
    assert _summary(reply) == ("unchanged", 40.0, 0)
    rig.edit(41.0)
    _packet(
        rig, _request(11), {"event": "lens", "optic": _optic(50.0)}, _request(12)
    )
    assert _summary(rig.reply(11)) == ("edited", 41.0, 0)
    assert _summary(rig.reply(12)) == ("edited", 41.0, 0)
    assert rig.shown() == 50.0
    assert rig.note() == KEPT_NOTE
    rig.taken(12)
    assert rig.pull() == ("unchanged", 50.0, 0)


def test_a_request_between_two_lenses_sees_the_first(rig, slow_timer):
    rig.start()
    _packet(
        rig,
        {"event": "lens", "optic": _optic(60.0)},
        _request(11),
        {"event": "lens", "optic": _optic(70.0)},
    )
    assert _summary(rig.reply(11)) == ("unchanged", 60.0, 0)


def test_the_ninth_kept_edit_drops_the_oldest_and_says_so(rig):
    rig.start()
    rig.lens(40.0)
    for index in range(9):
        rig.edit(100.0 + index)
        rig.lens(50.0 + index)
    assert rig.note().startswith(KEPT_NOTE)
    assert "oldest" in rig.note()
    radii = [rig.pull()[1] for _ in range(8)]
    assert radii == [108.0 - index for index in range(8)]
    assert rig.pull() == ("unchanged", 58.0, 0)
    assert rig.note() == ""


@pytest.mark.parametrize("how", ["dialog", "optimizer"])
def test_a_busy_window_answers_busy_and_holds_the_lens(
    rig, how, watch_window, qapp, pump, pump_until, monkeypatch
):
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    dialog = QDialog(watch_window)
    try:
        if how == "dialog":
            dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
            dialog.show()
            qapp.setActiveWindow(dialog)
            assert pump_until(lambda: qapp.activeModalWidget() is not None, TIMEOUT)
        else:
            monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
        number = rig.ask({"event": "lens", "optic": _optic(50.0)})
        assert rig.reply(number) == {
            "cmd": "reply",
            "id": number,
            "ok": False,
            "why": "busy",
        }
        pump(0.6)  # past the apply interval: the lens still waits
        assert rig.shown() == 41.0
        assert rig.viewer._pending_optic is not _NO_PENDING
        assert rig.note() == ""
    finally:
        dialog.close()
        dialog.deleteLater()
        monkeypatch.undo()
    assert pump_until(lambda: rig.shown() == 50.0, TIMEOUT)
    assert rig.pull() == ("edited", 41.0, 0)


def test_a_lens_over_the_cap_fails_and_the_link_lives(rig, monkeypatch):
    rig.start()
    rig.lens(40.0)
    monkeypatch.setattr(watch, "MAX_LINE_BYTES", 100)
    assert rig.reply(rig.ask())["why"] == "failed"
    monkeypatch.undo()
    assert rig.viewer.connected
    assert rig.pull() == ("unchanged", 40.0, 0)


def test_an_unknown_what_fails_and_a_bad_id_is_ignored(rig):
    rig.start()
    rig.agent.send({"event": "request", "id": True, "what": "lens"})
    rig.agent.send({"event": "request", "id": "5", "what": "lens"})
    rig.agent.send({"event": "request", "id": 77, "what": "image"})
    assert rig.reply(77) == {"cmd": "reply", "id": 77, "ok": False, "why": "failed"}
    assert len(rig.replies()) == 1


def test_the_hello_budget_is_still_four_kib():
    assert viewer_module.HELLO_MAX_BYTES == 4096


def test_the_note_says_edits_wait_to_be_asked_for(rig):
    rig.start()
    assert rig.viewer.note_label.text() == (
        "Your edits stay here until you ask the agent to pick them up."
    )


# -- a ``taken`` that arrived before the link ended still counts ----------------


def _leave_and_return(rig, pump_until) -> None:
    rig.agent.close()
    assert pump_until(lambda: not rig.viewer.connected, TIMEOUT)


def _offered(rig) -> int:
    """An edited window whose lens was offered and not yet confirmed."""
    rig.start()
    rig.lens(40.0)
    rig.edit(41.0)
    number = rig.ask()
    rig.reply(number)
    return number


def test_taken_then_close_confirms(rig, pump_until):
    number = _offered(rig)
    rig.taken(number)
    _leave_and_return(rig, pump_until)
    rig.connect()
    assert rig.pull() == ("unchanged", 41.0, 0)


def test_taken_lens_close_does_not_keep_the_edit_again(rig, pump_until):
    number = _offered(rig)
    _packet(
        rig,
        {"event": "taken", "id": number},
        {"event": "lens", "optic": _optic(50.0)},
    )
    _leave_and_return(rig, pump_until)
    assert pump_until(lambda: rig.shown() == 50.0, TIMEOUT)
    assert rig.note() == ""
    rig.connect()
    assert rig.pull() == ("unchanged", 50.0, 0)


def test_close_without_taken_offers_the_edit_again(rig, pump_until):
    _offered(rig)
    _leave_and_return(rig, pump_until)
    rig.connect()
    assert rig.pull() == ("edited", 41.0, 0)


@pytest.mark.parametrize("end", ["close", "bad line", "listen off"])
def test_a_queued_taken_survives_however_the_link_ends(
    rig, end, pump_until, monkeypatch
):
    number = _offered(rig)
    viewer = rig.viewer
    with monkeypatch.context() as patch:
        # the window is busy, so the lens and the taken behind it both wait
        patch.setattr(rig.connector, "is_optimization_running", lambda: True)
        _packet(
            rig,
            {"event": "lens", "optic": _optic(50.0)},
            {"event": "taken", "id": number},
        )
        assert pump_until(
            lambda: any(item[0] == "taken" for item in viewer._queue), TIMEOUT
        )
        if end == "close":
            rig.agent.close()
        elif end == "bad line":
            patch.setattr(viewer_module, "MAX_VIEWER_LINE_BYTES", 200)
            rig.agent.send_raw(b"x" * 500 + b"\n")
        else:
            viewer.listen_button.click()
        assert pump_until(lambda: not viewer.connected, TIMEOUT)
    assert pump_until(lambda: not viewer._queue, TIMEOUT)
    if end == "listen off":
        viewer.listen_button.click()
    rig.connect()
    if end == "close":  # the lens survives a normal parting; the others drop it
        assert rig.pull() == ("unchanged", 50.0, 0)
    else:
        assert rig.pull() == ("unchanged", 41.0, 0)


# -- the start-up lens ---------------------------------------------------------


def test_an_edit_of_the_start_up_lens_is_pulled(rig, pump):
    rig.start()
    pump(0.05)  # one turn of the loop
    rig.edit(41.0)
    assert rig.pull() == ("edited", 41.0, 0)


def test_an_edit_of_the_start_up_lens_is_kept(rig, pump):
    rig.start()
    pump(0.05)
    rig.edit(41.0)
    rig.lens(50.0)
    assert rig.note() == KEPT_NOTE
    assert rig.pull() == ("edited", 41.0, 0)


# -- state transitions ---------------------------------------------------------


def test_a_lens_shown_after_the_hand_over_keeps_the_base(rig):
    number = _offered(rig)
    rig.lens(50.0)
    rig.taken(number)
    assert rig.pull() == ("unchanged", 50.0, 0)


def test_a_good_lens_clears_an_earlier_failure(rig):
    rig.start()
    rig.lens(40.0)
    rig.reply(rig.ask({"event": "lens", "optic": {"nonsense": 1}}))
    rig.lens(50.0)
    assert rig.pull() == ("unchanged", 50.0, 0)


def test_an_unchanged_answer_forgets_the_earlier_offer(rig):
    number = _offered(rig)
    rig.edit(40.0)  # undone by hand
    assert rig.pull(take=False) == ("unchanged", 40.0, 0)
    rig.taken(number)
    assert rig.pull() == ("unchanged", 40.0, 0)


def test_a_failed_answer_forgets_the_earlier_offer(rig):
    number = _offered(rig)
    rig.agent.send({"event": "request", "id": 99, "what": "image"})
    assert rig.reply(99)["why"] == "failed"
    rig.taken(number)
    assert rig.pull() == ("edited", 41.0, 0)


# -- errors, an unreadable lens and repeated edits --------------------------------


def _raise_once(monkeypatch, owner, name: str) -> None:
    real = getattr(owner, name)
    raised: list[bool] = []

    def call(*args, **kwargs):
        if not raised:
            raised.append(True)
            raise RuntimeError("once")
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, call)


def test_a_dock_call_that_raises_does_not_strand_the_queue(
    rig, monkeypatch, slow_timer
):
    rig.start()
    rig.reply(rig.ask({"event": "lens", "optic": _optic(40.0)}))
    rig.edit(41.0)
    _raise_once(monkeypatch, rig.viewer, "_show_dock")
    number = rig.ask({"event": "lens", "optic": _optic(50.0)})
    assert _summary(rig.reply(number)) == ("edited", 41.0, 0)
    assert rig.viewer.status_label.text() == "viewer error: RuntimeError"


@pytest.mark.parametrize("busy", [False, True], ids=["free", "busy"])
def test_a_reply_that_raises_does_not_strand_the_queue(
    rig, busy, monkeypatch, slow_timer
):
    rig.start()
    rig.reply(rig.ask({"event": "lens", "optic": _optic(40.0)}))
    if busy:
        monkeypatch.setattr(rig.connector, "is_optimization_running", lambda: True)
    _raise_once(monkeypatch, rig.viewer, "_reply_line")
    _packet(rig, _request(21), _request(22))
    assert rig.reply(22)["ok"] is not busy
    assert not any(reply.get("id") == 21 for reply in rig.replies())


def test_a_check_that_raises_is_tried_again_by_the_timer(rig, monkeypatch):
    rig.start()
    rig.lens(40.0)
    _raise_once(monkeypatch, rig.viewer, "_busy")
    assert rig.pull() == ("unchanged", 40.0, 0)


def test_a_lens_whose_text_cannot_be_read_leaves_the_base(rig, monkeypatch, pump_until):
    rig.start()
    rig.lens(40.0)
    real = viewer_module._lens_text

    def unreadable(optic):
        if float(optic.surfaces.radii[1]) == 50.0:
            raise RuntimeError("cannot be read")
        return real(optic)

    with monkeypatch.context() as patch:
        patch.setattr(viewer_module, "_lens_text", unreadable)
        rig.agent.send({"event": "lens", "optic": _optic(50.0)})
        assert pump_until(
            lambda: rig.viewer.status_label.text() == viewer_module.BAD_LENS_NOTE,
            TIMEOUT,
        )
    rig.edit(41.0)
    assert rig.pull() == ("edited", 41.0, 0)


def test_the_same_edit_kept_twice_is_handed_over_once(rig):
    rig.start()
    for _ in range(2):
        rig.lens(40.0)
        rig.edit(41.0)
    rig.lens(50.0)
    assert rig.pull() == ("edited", 41.0, 0)
    assert rig.pull() == ("unchanged", 50.0, 0)


def test_a_repeated_edit_moves_to_the_front_and_evicts_nothing(rig):
    rig.start()
    for index in [*range(8), 0]:
        rig.lens(40.0)
        rig.edit(100.0 + index)
    rig.lens(40.0)
    assert rig.note() == KEPT_NOTE  # nothing dropped
    radii = [rig.pull()[1] for _ in range(8)]
    assert radii == [100.0, *(107.0 - index for index in range(7))]


# -- a real session pulls from a real viewer ----------------------------------


def _call(pump_until, action):
    """Run a session call on a worker while the Qt loop turns."""
    box: dict = {}

    def work() -> None:
        try:
            box["value"] = action()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    assert pump_until(lambda: not worker.is_alive(), TIMEOUT)
    assert "error" not in box, box.get("error")
    return box["value"]


@pytest.fixture
def real(tmp_path, make_viewer, pump_until, watch_window):
    """A real session and viewer with one lens shown and then edited."""
    watch_window.connector.new_system()
    viewer = make_viewer(tmp_path)
    session = DesignSession(tmp_path)

    def build(radius: float) -> str:
        handle = session.new_lens()["handle"]
        session.insert_surface(handle, 1, radius, 4.0, "N-BK7", is_stop=True)
        return handle

    handle = _call(pump_until, lambda: build(40.0))
    connector = watch_window.connector

    def shown() -> float:
        return float(connector.get_optic().surfaces.radii[1])

    assert pump_until(lambda: len(connector.get_optic().surfaces) == 3, TIMEOUT)
    assert pump_until(lambda: shown() == 40.0, TIMEOUT)
    connector.get_optic().updater.set_radius(41.0, 1)
    connector.notify_change()
    yield session, viewer, handle, shown
    session.close()


@pytest.mark.parametrize("first", ["pull", "status"])
def test_a_real_pull_after_the_link_was_reopened(real, first, pump_until):
    session, viewer, handle, shown = real
    viewer.listen_button.click()  # off: the link ends
    assert pump_until(lambda: not session._watch.connected, TIMEOUT)
    viewer.listen_button.click()  # on again, with a new port file
    if first == "status":
        _call(pump_until, session.status)
        assert pump_until(lambda: shown() == 40.0, TIMEOUT)  # greeted
    result = _call(pump_until, session.get_viewer_lens)
    assert (result["source"], result["kept_left"]) == ("edited", 0)
    assert result["handle"] != handle
    assert float(session._get(result["handle"]).surfaces.radii[1]) == 41.0
    assert float(session._get(handle).surfaces.radii[1]) == 40.0
    assert shown() == (41.0 if first == "pull" else 40.0)


def test_a_lens_the_server_cannot_rebuild_is_offered_again(
    real, pump_until, monkeypatch
):
    session, _viewer, _handle, _shown = real

    def refuse_to_build(_data):
        raise RuntimeError("cannot build")

    with monkeypatch.context() as patch:
        patch.setattr(Optic, "from_dict", staticmethod(refuse_to_build))
        with pytest.raises(ValueError, match=r"^\[viewer_failed\] "):
            _call_raising(pump_until, session.get_viewer_lens)
    result = _call(pump_until, session.get_viewer_lens)
    assert result["source"] == "edited"


@pytest.mark.parametrize("between", [False, True], ids=["at once", "after a lens"])
def test_an_edit_survives_a_pull_the_client_cancelled(
    real, between, pump_until, monkeypatch
):
    session, _viewer, _handle, shown = real
    token = CancelToken()
    request = session._watch.request

    def cancel_after_the_reply(*args, **kwargs):
        value = request(*args, **kwargs)
        token.cancel()
        return value

    def cancelled_pull():
        CALL_TOKEN.set(token)  # this worker thread's own context
        session.get_viewer_lens()

    with monkeypatch.context() as patch:
        patch.setattr(session._watch, "request", cancel_after_the_reply)
        with pytest.raises(ValueError, match=r"^\[cancelled\] "):
            _call_raising(pump_until, cancelled_pull)
    if between:
        _call(pump_until, session.new_lens)  # replaces the edit on screen
        assert pump_until(lambda: shown() != 41.0, TIMEOUT)
    result = _call(pump_until, session.get_viewer_lens)
    assert (result["source"], result["kept_left"]) == ("edited", 0)
    assert float(session._get(result["handle"]).surfaces.radii[1]) == 41.0


def _call_raising(pump_until, action):
    box: dict = {}

    def work() -> None:
        try:
            action()
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    assert pump_until(lambda: not worker.is_alive(), TIMEOUT)
    raise box["error"]
