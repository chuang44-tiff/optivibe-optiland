"""The mounting rim of a lens: the tools that give it, keep it, write and tell it.

The mutations each test catches are named in it.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from optiland.fileio import save_optiland_file
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope

pytest.importorskip("mcp")

from test_floor_left_out import GIVEN, THICK  # noqa: E402
from test_floor_left_out import _lens as _floor_lens  # noqa: E402
from test_get_viewer_lens import _Answering, _ok, _wire  # noqa: E402
from test_setup_viewer_optimizer import readings  # noqa: E402, F401

import optivibe_optiland.design.metrics as design_metrics  # noqa: E402
import optivibe_optiland.design.verify as design_verify  # noqa: E402
import optivibe_optiland.session as ses  # noqa: E402
from optivibe_optiland.design.verify import Rim  # noqa: E402
from optivibe_optiland.server import _DESIGN_TOOLS, _TOOLS  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

INF = math.inf
RIM = {"margin_mm": 0.5, "ratio": 1.0}
NARROW = {"margin_mm": 0.1, "ratio": 1.0}
WIDE = {"margin_mm": 2.0, "ratio": 1.0}
NO_MIRRORS = "a rim is for lenses without mirrors; take the rim off"
RADIUS = [{"type": "radius", "surface": 1}]
F50 = [{"name": "f2", "target": 50.0}]
RUN = {"variables": RADIUS, "operands": F50, "floors": None, "maxiter": 20}
SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 9.0,
    "field_type": "angle",
    "fields": [0.0, 14.0, 20.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
#: a table of two surfaces for build_lens
ROWS = [
    {"radius": 30.0, "thickness": 5.0, "material": "N-BK7", "is_stop": True},
    {"radius": -30.0, "thickness": 30.0, "material": "air"},
]
ZOOM = [{"name": "a", "gaps": {"2": 4.75}}, {"name": "b", "gaps": {"2": 5.25}}]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _cooke(session, rim=RIM):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    if rim is not None:
        session.set_system(handle, rim=dict(rim))
    return handle


def _rim_of(session, handle):
    told = session.describe_lens(handle)
    json.dumps(told, allow_nan=False)
    return told.get("rim")


def _code(info):
    return str(info.value).split("]")[0].lstrip("[")


def _lens(*rows, stop=1, epd=6.0, field=0.0):
    """Surfaces 1 to n from ``rows`` (radius, thickness, index), then the image."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    for index, (radius, thickness, n) in enumerate(rows, start=1):
        kwargs = {} if n is None else {"material": IdealMaterial(n)}
        lens.surfaces.add(
            index=index,
            radius=radius,
            thickness=thickness,
            is_stop=index == stop,
            **kwargs,
        )
    lens.surfaces.add(index=len(rows) + 1)
    lens.set_aperture("EPD", epd)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    if field:
        lens.fields.add(y=field)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _one_element():
    """A free stop, 1 mm of air and one element."""
    rows = ((INF, 1.0, None), (-15.0, 3.0, 1.5), (INF, 20.0, None))
    return _lens(*rows, field=1.0)


# --- set_system ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "code", "text"),
    [
        ({"margin": 1}, "bad_input", "unknown key"),
        ({}, "bad_input", "give margin_mm, ratio or both"),
        ({"margin_mm": None}, "bad_input", "give margin_mm, ratio or both"),
        ({"margin_mm": "0.5"}, "bad_input", "rim.margin_mm: expected a number"),
        ({"ratio": True}, "bad_input", "rim.ratio: expected a number"),
        ("off", "bad_input", "rim: expected an object"),
        (0.5, "bad_input", "rim: expected an object"),
        ({"margin_mm": -0.1}, "out_of_range", "margin_mm must be at least 0"),
        ({"ratio": 0}, "out_of_range", "ratio must be above 0 and at most 1"),
        ({"ratio": 1.1}, "out_of_range", "the clear part of the diameter, 0.9"),
        ({"margin_mm": 0}, "out_of_range", "is no rim"),
        ({"ratio": 1}, "out_of_range", "is no rim"),
    ],
)
def test_set_system_refuses_a_broken_rim(session, given, code, text):
    """Caught: each check left out; one code for both kinds."""
    handle = _cooke(session, rim=None)
    with pytest.raises(ValueError, match=text) as info:
        session.set_system(handle, rim=given)
    assert _code(info) == code
    assert _rim_of(session, handle) is None


@pytest.mark.parametrize(
    ("given", "told"),
    [
        ({"margin_mm": 0.5}, RIM),
        ({"ratio": 0.9}, {"margin_mm": 0.0, "ratio": 0.9}),
        ({"margin_mm": 0.5, "ratio": 0.9}, {"margin_mm": 0.5, "ratio": 0.9}),
        ({"margin_mm": 0.5, "ratio": None}, RIM),
    ],
    ids=["margin", "ratio", "both", "a_null"],
)
def test_set_system_takes_a_rim_alone(session, given, told):
    """Caught: the readback without it."""
    handle = _cooke(session, rim=None)
    before = session.describe_lens(handle)
    result = session.set_system(handle, rim=given)
    json.dumps(result, allow_nan=False)
    assert result["readback"]["rim"] == told
    assert session.describe_lens(handle) == {**before, "rim": told}


def test_none_takes_the_rim_off_and_is_no_effect_without_one(session):
    """Caught: "none" refused; "none" without a rim taken."""
    handle = _cooke(session, rim=None)
    with pytest.raises(ValueError) as info:
        session.set_system(handle, rim="none")
    assert _code(info) == "no_effect"
    session.set_system(handle, rim=RIM)
    with pytest.raises(ValueError) as info:
        session.set_system(handle, rim=RIM)
    assert _code(info) == "no_effect"
    session.set_system(handle, rim=WIDE)
    result = session.set_system(handle, rim="none")
    assert "rim" not in result["readback"]
    assert _rim_of(session, handle) is None


def test_the_six_and_a_rim(session):
    """Caught: ``[no_effect]`` asked without the rim; the rim lost by the six."""
    handle = _cooke(session, rim=None)
    session.set_system(handle, **SYSTEM)
    with pytest.raises(ValueError) as info:
        session.set_system(handle, **SYSTEM)
    assert _code(info) == "no_effect"
    result = session.set_system(handle, **SYSTEM, rim=RIM)
    assert result["readback"]["rim"] == RIM
    for again in ({**SYSTEM, "rim": RIM}, SYSTEM):
        with pytest.raises(ValueError) as info:
            session.set_system(handle, **again)
        assert _code(info) == "no_effect"
    changed = {**SYSTEM, "aperture_value": 8.0}
    assert session.set_system(handle, **changed)["readback"]["rim"] == RIM
    assert _rim_of(session, handle) == RIM


def test_ray_aiming_and_a_rim(session):
    """Caught: the aiming the lens has refused beside a new rim."""
    handle = _cooke(session, rim=None)
    aiming = session.describe_lens(handle)
    now = session.set_system(handle, ray_aiming="iterative")["readback"]["ray_aiming"]
    assert now["mode"] == "iterative", aiming
    result = session.set_system(handle, ray_aiming="iterative", rim=RIM)
    assert result["readback"]["rim"] == RIM
    both = session.set_system(handle, ray_aiming="robust", rim=WIDE)["readback"]
    assert (both["rim"], both["ray_aiming"]["mode"]) == (WIDE, "robust")
    alone = session.set_system(handle, ray_aiming="iterative")["readback"]
    assert alone["rim"] == WIDE
    with pytest.raises(ValueError) as info:
        session.set_system(handle, ray_aiming="iterative", rim=WIDE)
    assert _code(info) == "no_effect"


@pytest.mark.parametrize(
    ("extra", "text"),
    [
        ({"aperture_type": "EPD"}, "together; missing"),
        ({"field_weights": [1.0, 1.0, 1.0]}, "the whole system is needed"),
    ],
    ids=["one_of_six", "weights"],
)
def test_a_rim_does_not_stand_in_for_the_system(session, extra, text):
    handle = _cooke(session, rim=None)
    with pytest.raises(ValueError, match=text):
        session.set_system(handle, rim=RIM, **extra)
    assert _rim_of(session, handle) is None


def test_the_floors_are_said_to_stay_at_the_beam():
    for tool in (DesignSession.set_system, DesignSession.optimize):
        text = " ".join(tool.__doc__.split())
        assert "floors" in text
        assert "hold edges at the beam" in text


# --- a mirror and a rim -------------------------------------------------------


def _mirrored(session, tmp_path, rim=RIM):
    """A lens with mirrors and a rim, as a file can hold it."""
    lens = session._store(HubbleTelescope())["handle"]
    session.save_lens(lens, "plain.json")
    data = json.loads((tmp_path / "plain.json").read_text(encoding="utf-8"))
    (tmp_path / "m.json").write_text(
        json.dumps({**data, "optivibe_rim": rim}), encoding="utf-8"
    )
    return session.load_lens(path="m.json")["handle"]


def test_a_file_with_a_rim_and_a_mirror_loads_and_the_tools_say_so(session, tmp_path):
    """Caught: the load refused; ``optimize`` runs; "none" refused."""
    handle = _mirrored(session, tmp_path)
    assert _rim_of(session, handle) == RIM
    result = session.verify_lens(handle)
    assert (result["verdict"], result["why"]) == ("refused", NO_MIRRORS)
    with pytest.raises(ValueError, match=NO_MIRRORS) as info:
        session.optimize(
            handle,
            [{"type": "radius", "surface": 2}],
            F50,
            floors=None,
            dry_run=True,
        )
    assert _code(info) == "unsupported_system"
    with pytest.raises(ValueError) as info:
        session.set_system(handle, rim=WIDE)
    assert _code(info) == "unsupported_system"
    assert _rim_of(session, handle) == RIM
    session.set_system(handle, ray_aiming="iterative")
    assert "rim" not in session.set_system(handle, rim="none")["readback"]


def test_a_mirrored_lens_takes_no_rim(session):
    handle = session._store(HubbleTelescope())["handle"]
    with pytest.raises(ValueError, match=NO_MIRRORS) as info:
        session.set_system(handle, rim=RIM)
    assert _code(info) == "unsupported_system"
    with pytest.raises(ValueError) as info:
        session.set_system(handle, rim="none")
    assert _code(info) == "no_effect"
    assert handle not in session._rims


def test_build_lens_asks_the_new_surfaces_for_a_mirror(session):
    """Caught: the old surfaces asked."""
    handle = session._store(HubbleTelescope())["handle"]
    result = session.build_lens(handle, ROWS, {**SYSTEM, "rim": RIM})
    assert result["readback"]["system"]["rim"] == RIM


# --- build_lens ---------------------------------------------------------------


def test_build_lens_takes_a_rim_in_its_system(session):
    """Caught: ``[no_effect]`` asked without the rim; the rim of before kept."""
    handle = _cooke(session, rim=None)
    session.set_system(handle, **SYSTEM)
    rows = [dict(row) for row in ROWS]
    session.build_lens(handle, rows, SYSTEM)
    assert _rim_of(session, handle) is None
    result = session.build_lens(handle, rows, {**SYSTEM, "rim": RIM})
    json.dumps(result, allow_nan=False)
    assert result["readback"]["system"]["rim"] == RIM
    with pytest.raises(ValueError) as info:
        session.build_lens(handle, rows, {**SYSTEM, "rim": RIM})
    assert _code(info) == "no_effect"
    rows[0]["thickness"] = 6.0
    kept = session.build_lens(handle, rows, SYSTEM)
    assert kept["readback"]["system"]["rim"] == RIM
    off = session.build_lens(handle, rows, {**SYSTEM, "rim": "none"})
    assert "rim" not in off["readback"]["system"]
    assert _rim_of(session, handle) is None
    with pytest.raises(ValueError) as info:
        session.build_lens(handle, rows, {**SYSTEM, "rim": {"ratio": 2}})
    assert _code(info) == "out_of_range"


def test_a_refused_build_lens_leaves_the_rim(session):
    """Caught: the rim stored before the lens."""
    handle = _cooke(session)
    rows = [dict(ROWS[0], material="NO-SUCH-GLASS"), *ROWS[1:]]
    for given in (WIDE, "none"):
        with pytest.raises(ValueError):
            session.build_lens(handle, rows, {**SYSTEM, "rim": given})
        assert _rim_of(session, handle) == RIM


# --- every tool ---------------------------------------------------------------


def _keeps(call):
    """A tool that leaves the rim of its handle, and of no other, as it is."""

    def check(session, handle, tmp_path):
        call(session, handle)
        assert session._rims == {handle: Rim(**RIM)}
        assert _rim_of(session, handle) == RIM

    return check


def _gives(call):
    """A tool that makes a handle with the rim of its source."""

    def check(session, handle, tmp_path):
        new = call(session, handle)["handle"]
        assert new != handle
        assert _rim_of(session, new) == RIM

    return check


def _starts(call):
    """A tool that makes a handle without a rim."""

    def check(session, handle, tmp_path):
        new = call(session, handle)["handle"]
        assert _rim_of(session, new) is None
        assert _rim_of(session, handle) == RIM

    return check


def _file_holds(path):
    assert json.loads(path.read_text(encoding="utf-8"))["optivibe_rim"] == RIM


def _saves(session, handle, tmp_path):
    session.save_lens(handle, "a.json")
    _file_holds(tmp_path / "a.json")


def _saves_candidates(session, handle, tmp_path):
    kept = session.save_candidate(handle, "x")
    _file_holds(tmp_path / kept["path"])
    promoted = session.promote_best("x", kept["seq"], force=True, reason="a test")
    _file_holds(tmp_path / promoted["best_path"])


def _loads(session, handle, tmp_path):
    session.save_lens(handle, "a.json")
    assert _rim_of(session, session.load_lens(path="a.json")["handle"]) == RIM
    plain = session.load_lens(sample="CookeTriplet")["handle"]
    assert _rim_of(session, plain) is None


TOLERANCES = {
    "handle": None,
    "operands": [{"type": "rms_wavefront", "Hx": 0, "Hy": 0}],
    "tolerances": [{"type": "radius", "surface": 1, "limit": 0.05}],
}


def _tolerance(name, **extra):
    def call(session, handle):
        getattr(session, name)(**{**TOLERANCES, "handle": handle, **extra})

    return _keeps(call)


# A new tool fails the first test below until it has a row here. None: the tool
# needs a window or another package; get_viewer_lens and setup_viewer_optimizer
# have their own tests, open_viewer takes no lens, and starting_points makes
# lenses of its own, which have no rim.
TOOLS = {
    "load_lens": _loads,
    "describe_lens": _keeps(lambda s, h: s.describe_lens(h)),
    "check_lens": _keeps(lambda s, h: s.check_lens(h)),
    "first_order": _keeps(lambda s, h: s.first_order(h)),
    "analyze": _keeps(lambda s, h: s.analyze(h, "distortion")),
    "status": _keeps(lambda s, h: s.status()),
    "new_lens": _starts(lambda s, h: s.new_lens()),
    "copy_lens": _gives(lambda s, h: s.copy_lens(h)),
    "list_samples": _keeps(lambda s, h: s.list_samples()),
    "set_system": _keeps(lambda s, h: s.set_system(h, **SYSTEM)),
    "save_lens": _saves,
    "insert_surface": _keeps(lambda s, h: s.insert_surface(h, 7, "Infinity", 1, "air")),
    "remove_surface": _keeps(lambda s, h: s.remove_surface(h, 1)),
    "set_surface": _keeps(lambda s, h: s.set_surface(h, 1, radius=25.0)),
    "set_asphere": _keeps(lambda s, h: s.set_asphere(h, 1, [1e-6])),
    "image_solve": _keeps(lambda s, h: s.image_solve(h)),
    "scale_lens": _keeps(lambda s, h: s.scale_lens(h, 80.0)),
    "build_lens": _keeps(lambda s, h: s.build_lens(h, ROWS)),
    "verify_lens": _keeps(lambda s, h: s.verify_lens(h)),
    "evaluate": _keeps(lambda s, h: s.evaluate(h, ["efl_mm"])),
    "grade": _keeps(lambda s, h: s.grade(h, _brief(s.root, None))),
    "render_layout": _keeps(lambda s, h: s.render_layout(h)),
    "optimize": _keeps(lambda s, h: s.optimize(h, **RUN)),
    "ramp_aperture": _keeps(lambda s, h: s.ramp_aperture(h, 10.4, step=0.4, **RUN)),
    "save_candidate": _saves_candidates,
    "promote_best": _saves_candidates,
    "find_glasses": _keeps(lambda s, h: s.find_glasses(name="N-BK7")),
    "tolerance_sensitivity": _tolerance("tolerance_sensitivity"),
    "tolerance_monte_carlo": _tolerance("tolerance_monte_carlo", trials=3),
    "tolerance_inverse": _tolerance("tolerance_inverse", max_change=[0.1]),
    "lens_at_temperature": _gives(lambda s, h: s.lens_at_temperature(h, 40.0)),
    "set_zoom": _keeps(lambda s, h: s.set_zoom(h, ZOOM)),
    "get_viewer_lens": None,
    "open_viewer": None,
    "setup_viewer_optimizer": None,
    "starting_points": None,
}


def test_every_tool_of_the_server_has_a_row_here():
    assert set(TOOLS) == set(_TOOLS) | {name for name, _ in _DESIGN_TOOLS}


@pytest.mark.parametrize("tool", [k for k, v in TOOLS.items() if v is not None])
def test_every_tool_keeps_gives_or_writes_the_rim(session, tmp_path, tool):
    """Caught: one way without it."""
    handle = _cooke(session)
    TOOLS[tool](session, handle, tmp_path)


def test_a_zoom_keeps_its_rim(session):
    handle = _cooke(session)
    session.set_zoom(handle, ZOOM)
    assert _rim_of(session, handle) == RIM
    result = session.optimize(
        handle,
        RADIUS,
        floors=None,
        maxiter=20,
        operands=[dict(F50[0], position=k) for k in (0, 1)],
    )
    assert result["verdict"] == "pass", result["why"]
    assert _rim_of(session, session.copy_lens(handle)["handle"]) == RIM
    session.set_zoom(handle, None)
    assert _rim_of(session, handle) == RIM


def test_a_copy_has_a_rim_of_its_own(session):
    handle = _cooke(session)
    new = session.copy_lens(handle)["handle"]
    session.set_system(new, rim="none")
    assert (_rim_of(session, handle), _rim_of(session, new)) == (RIM, None)


def test_scale_lens_says_that_the_margin_stays(session):
    """Caught: the warning for a ratio too; none for a margin."""
    handle = _cooke(session)
    result = session.scale_lens(handle, 80.0)
    (said,) = [w for w in result["warnings"] if w.startswith("rim_kept:")]
    assert "0.5 mm" in said
    session.set_system(handle, rim={"ratio": 0.9})
    result = session.scale_lens(handle, 60.0)
    assert not [w for w in result["warnings"] if w.startswith("rim_kept:")]


# --- ramp_aperture's private lens ---------------------------------------------


def test_a_ramp_gives_its_private_lens_the_rim_and_takes_it_off(session, monkeypatch):
    """Caught: the private lens without it, or keeping it."""
    handle = _cooke(session)
    seen = []
    real = DesignSession.optimize

    def watched(self, handle, **kwargs):
        seen.append(self._rims.get(handle))
        return real(self, handle=handle, **kwargs)

    monkeypatch.setattr(DesignSession, "optimize", watched)
    session.ramp_aperture(handle, 10.4, step=0.4, **RUN)
    assert seen and set(seen) == {Rim(**RIM)}
    assert set(session._rims) == {handle}
    seen.clear()
    plain = _cooke(session, rim=None)
    session.ramp_aperture(plain, 10.4, step=0.4, **RUN)
    assert seen and set(seen) == {None}


def test_a_ramp_that_breaks_leaves_no_rim_behind(session, monkeypatch):
    handle = _cooke(session)
    real = DesignSession.optimize

    def broken(self, handle, **kwargs):
        if handle == ses._RAMP_KEY:
            raise RuntimeError("broken")
        return real(self, handle=handle, **kwargs)

    monkeypatch.setattr(DesignSession, "optimize", broken)
    with pytest.raises(RuntimeError):
        session.ramp_aperture(handle, 10.4, step=0.4, **RUN)
    assert set(session._rims) == {handle}


# --- files ---------------------------------------------------------------------


def _plain_file(session, handle):
    session.save_lens(handle, "plain.json")
    return "plain.json"


def _zoom_file(session, handle):
    session.set_zoom(handle, ZOOM)
    session.save_lens(handle, "zoom.json")
    return "zoom.json"


def _trail(session, handle):
    result = session.optimize(handle, **RUN)
    assert result["trail"], result["why"]
    return result["trail"]


def _zoom_trail(session, handle):
    session.set_zoom(handle, ZOOM)
    operands = [dict(F50[0], position=k) for k in (0, 1)]
    result = session.optimize(handle, **{**RUN, "operands": operands})
    assert result["trail"], result["why"]
    return result["trail"]


def _ramp_trail(session, handle):
    result = session.ramp_aperture(handle, 10.4, step=0.4, **RUN)
    assert result["trail"], result["warnings"]
    return result["trail"]


def _linked_file(session, handle):
    path = session.root / _plain_file(session, handle)
    data = json.loads(path.read_text(encoding="utf-8"))
    lens = CookeTriplet()
    lens.pickups.add(1, "radius", 6, scale=-1.0, offset=0.0)
    save_optiland_file(lens, str(session.root / "linked.json"))
    linked = json.loads((session.root / "linked.json").read_text(encoding="utf-8"))
    linked["optivibe_rim"] = data["optivibe_rim"]
    (session.root / "linked.json").write_text(json.dumps(linked), encoding="utf-8")
    return "linked.json"


WAYS = {
    "plain": _plain_file,
    "links": _linked_file,
    "zoom": _zoom_file,
    "trail": _trail,
    "zoom_trail": _zoom_trail,
    "ramp_trail": _ramp_trail,
}


@pytest.mark.parametrize("way", list(WAYS))
def test_each_way_of_a_json_file_holds_and_gives_the_rim(session, tmp_path, way):
    """Caught: one way without it, written or read."""
    path = WAYS[way](session, _cooke(session))
    _file_holds(tmp_path / path)
    loaded = session.load_lens(path=path)
    assert _rim_of(session, loaded["handle"]) == RIM
    zoomed = way in ("zoom", "zoom_trail")
    assert ("zoom_positions" in loaded) is zoomed
    saved = session.save_lens(loaded["handle"], "again.json")
    assert not [w for w in saved["warnings"] if w.startswith("rim_not_saved:")]
    if way == "links":
        assert any(w.startswith("links_fixed:") for w in loaded["warnings"])


@pytest.mark.parametrize("way", ["plain", "links", "zoom", "zoom_trail"])
@pytest.mark.parametrize(
    ("given", "code"),
    [({"ratio": 2}, "out_of_range"), ("none", "bad_input"), ({}, "bad_input")],
    ids=["range", "none_text", "empty"],
)
def test_a_file_with_a_broken_rim_leaves_no_handle(session, tmp_path, way, given, code):
    """Caught: the handle stored before the check."""
    path = tmp_path / WAYS[way](session, _cooke(session))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["optivibe_rim"] = given
    path.write_text(json.dumps(data), encoding="utf-8")
    before = [row["handle"] for row in session.status()["handles"]]
    with pytest.raises(ValueError, match="optivibe_rim") as info:
        session.load_lens(path=path.relative_to(tmp_path).as_posix())
    assert _code(info) == code
    assert [row["handle"] for row in session.status()["handles"]] == before


@pytest.mark.parametrize("way", ["plain", "zoom"])
@pytest.mark.parametrize("absent", [True, False], ids=["absent", "null"])
def test_a_file_without_a_rim_loads_without_one(session, tmp_path, way, absent):
    path = tmp_path / WAYS[way](session, _cooke(session, rim=None))
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "optivibe_rim" not in data
    if not absent:
        data["optivibe_rim"] = None
        path.write_text(json.dumps(data), encoding="utf-8")
    handle = session.load_lens(path=path.name)["handle"]
    assert _rim_of(session, handle) is None


@pytest.mark.parametrize("suffix", [".zmx", ".seq", ".len"])
def test_another_format_says_that_the_rim_is_not_saved(session, suffix):
    """Caught: no warning; a warning without a rim."""
    result = session.save_lens(_cooke(session), f"a{suffix}")
    assert [w for w in result["warnings"] if w.startswith("rim_not_saved:")]
    plain = session.save_lens(_cooke(session, rim=None), f"b{suffix}")
    assert not [w for w in plain["warnings"] if w.startswith("rim_not_saved:")]


# --- numbers no rim can have ----------------------------------------------------

UNFIT = [10**400, INF, -INF, math.nan]
UNFIT_IDS = ["huge", "inf", "minus_inf", "nan"]


def _unfit_text(key, value):
    words = (
        "is too large to be a number" if isinstance(value, int) else "must be finite"
    )
    return f"{key} {words}"


@pytest.mark.parametrize("value", UNFIT, ids=UNFIT_IDS)
@pytest.mark.parametrize("key", ["margin_mm", "ratio"])
@pytest.mark.parametrize("tool", ["set_system", "build_lens"])
def test_a_tool_refuses_a_number_no_rim_can_have(session, tool, key, value):
    """Caught: OverflowError let through; infinity and NaN as bad_input."""
    handle = _cooke(session)
    before = [row["handle"] for row in session.status()["handles"]]
    with pytest.raises(ValueError, match=_unfit_text(key, value)) as info:
        if tool == "set_system":
            session.set_system(handle, rim={key: value})
        else:
            session.build_lens(handle, ROWS, {**SYSTEM, "rim": {key: value}})
    assert _code(info) == "out_of_range"
    assert [row["handle"] for row in session.status()["handles"]] == before
    assert _rim_of(session, handle) == RIM


@pytest.mark.parametrize("value", UNFIT, ids=UNFIT_IDS)
@pytest.mark.parametrize("key", ["margin_mm", "ratio"])
def test_a_file_with_a_number_no_rim_can_have_leaves_no_handle(
    session, tmp_path, key, value
):
    """Caught: OverflowError let through; infinity and NaN as bad_input."""
    handle = _cooke(session)
    path = tmp_path / _plain_file(session, handle)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["optivibe_rim"] = {key: value}
    path.write_text(json.dumps(data), encoding="utf-8")
    before = [row["handle"] for row in session.status()["handles"]]
    with pytest.raises(ValueError, match=_unfit_text(key, value)) as info:
        session.load_lens(path=path.relative_to(tmp_path).as_posix())
    assert _code(info) == "out_of_range"
    assert [row["handle"] for row in session.status()["handles"]] == before
    assert _rim_of(session, handle) == RIM


@pytest.mark.parametrize("value", UNFIT, ids=UNFIT_IDS)
@pytest.mark.parametrize("key", ["margin_mm", "ratio"])
def test_a_criteria_file_with_a_number_no_rim_can_have_is_bad_input(
    session, tmp_path, key, value
):
    """Caught: OverflowError let through."""
    handle = _cooke(session)
    brief = _brief(tmp_path, {key: value})
    # the criteria loader refuses Infinity and NaN as it reads the JSON
    huge = isinstance(value, int)
    words = _unfit_text(key, value) if huge else "non-finite number"
    with pytest.raises(ValueError, match=words) as info:
        session.grade(handle, brief)
    assert _code(info) == "bad_input"


# --- failures after the lens is built ------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda s, h: s.build_lens(h, ROWS, {**SYSTEM, "rim": WIDE}),
        lambda s, h: s.build_lens(h, ROWS, {**SYSTEM, "rim": "none"}),
        lambda s, h: s.set_system(h, **SYSTEM, rim=WIDE),
        lambda s, h: s.set_system(h, rim=WIDE),
        lambda s, h: s.set_system(h, rim="none"),
    ],
    ids=["build", "build_none", "six", "alone", "alone_none"],
)
def test_a_failure_in_the_check_of_the_new_lens_leaves_the_rim(
    session, monkeypatch, call
):
    """Caught: the rim stored before the lens is checked and stored."""
    handle = _cooke(session)

    def broken(name):
        raise RuntimeError("no check")

    monkeypatch.setattr(session, "check_lens", broken)
    with pytest.raises(ValueError, match="no check"):
        call(session, handle)
    monkeypatch.undo()
    assert _rim_of(session, handle) == RIM


# --- answers -------------------------------------------------------------------


def _brief(root, rim, metric="min_edge_glass_mm", name="c.json"):
    system = {
        "aperture_type": "EPD",
        "aperture_value": 10.0,
        "aperture_rel_tol": 0.5,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.48, 0.55, 0.65],
        "primary_wavelength_um": 0.55,
        "require_real_glass": False,
    }
    if rim is not None:
        system["rim"] = rim
    brief = {
        "task_id": "t",
        "system": system,
        "criteria": [
            {
                "id": "edge",
                "metric": metric,
                "comparator": "ge",
                "threshold": 0.0,
                "class": "required",
                "sources": [{"section": "acceptance", "quote": "q"}],
                "note": "",
            }
        ],
    }
    (root / name).write_text(json.dumps(brief), encoding="utf-8")
    return name


@pytest.mark.parametrize("rim", [RIM, None], ids=["rim", "none"])
@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
def test_the_answers_tell_the_rim_once(session, tmp_path, rim, zoom):
    """Caught: left out in one; told per position; null told."""
    handle = _cooke(session, rim=rim)
    if zoom:
        session.set_zoom(handle, ZOOM)
    answers = {
        "verify_lens": session.verify_lens(handle),
        "evaluate": session.evaluate(handle, ["efl_mm", "min_edge_glass_mm"]),
        "grade": session.grade(handle, _brief(tmp_path, None)),
        "describe_lens": session.describe_lens(handle),
    }
    if zoom:
        answers["one_position"] = session.verify_lens(handle, position=1)
        answers["evaluate_position"] = session.evaluate(handle, ["efl_mm"], position=1)
    for name, answer in answers.items():
        json.dumps(answer, allow_nan=False)
        assert answer.get("rim") == rim, name
        assert ("rim" in answer) is (rim is not None), name
    assert "rim" not in answers["grade"]["system"]
    for position in answers["verify_lens"].get("positions", []):
        assert "rim" not in position


@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
def test_the_edges_are_read_at_the_lens_s_rim(session, tmp_path, zoom):
    """Caught: the rim not passed to the check."""
    handle = _cooke(session)
    plain = _cooke(session, rim=None)
    if zoom:
        session.set_zoom(handle, ZOOM)
        session.set_zoom(plain, ZOOM)
    for tool in (
        lambda h: session.verify_lens(h),
        lambda h: session.verify_lens(h, position=1 if zoom else None),
    ):
        report = tool(handle)
        checks = report["positions"][0] if "positions" in report else report
        (check,) = [c for c in checks["checks"] if c["name"] == "edge_thickness_s1"]
        assert ", rim " in check["why"]
    values = [
        session.evaluate(h, ["min_edge_glass_mm"])["rows"][0]["value"]
        for h in (handle, plain)
    ]
    assert values[0] < values[1]
    graded = [
        session.grade(h, _brief(tmp_path, None))["rows"][0] for h in (handle, plain)
    ]
    assert graded[0]["value"] < graded[1]["value"]
    assert graded[0]["basis"].endswith("at a rim of beam + 0.5 mm")


@pytest.mark.parametrize(
    ("rim", "words"),
    [
        ({"margin_mm": 0.5}, "at a rim of beam + 0.5 mm"),
        ({"ratio": 0.9}, "at a rim of beam / 0.9"),
        (
            {"margin_mm": 0.5, "ratio": 0.9},
            "at a rim of the larger of beam + 0.5 mm and beam / 0.9",
        ),
    ],
    ids=["margin", "ratio", "both"],
)
def test_evaluate_says_the_rim_in_both_bases(session, rim, words):
    handle = _cooke(session, rim=rim)
    rows = session.evaluate(handle, ["min_edge_glass_mm", "min_edge_air_mm"])["rows"]
    assert all(row["basis"].endswith(words) for row in rows), rows


@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
def test_evaluate_reads_one_element_and_a_free_stop_with_a_rim(
    session, monkeypatch, zoom
):
    """Caught: the shortcut without a trace; asked without the rim."""
    handle = session._store(_one_element())["handle"]
    if zoom:
        positions = [
            {"name": "a", "gaps": {"1": 1.0}},
            {"name": "b", "gaps": {"1": 1.2}},
        ]
        session.set_zoom(handle, positions)
    calls = []
    for module in (design_verify, design_metrics):

        def counted(*args, _real=module.verify_system, **kwargs):
            calls.append(args)
            return _real(*args, **kwargs)

        monkeypatch.setattr(module, "verify_system", counted)
    before = session.evaluate(handle, ["min_edge_air_mm"])
    (row,) = before["rows"]
    assert row["value"] is None
    assert row["why"] == "the lens has no air space between two elements"
    assert "largest_semi_diameters" not in before
    assert calls == []
    session.set_system(handle, rim=RIM)
    result = session.evaluate(handle, ["min_edge_air_mm"])
    assert calls
    (row,) = result["rows"]
    assert row["value"] is not None, row["why"]
    assert ("largest_semi_diameters" in result) is zoom
    assert row["basis"].startswith("air between the free stop at surface 1")


@pytest.mark.parametrize("metric", ["min_edge_air_mm", "min_edge_glass_mm"])
def test_evaluate_hands_edge_rim_on_for_either_edge_metric(session, metric):
    """Caught: the note lost for the air edge."""
    rows = ((-4.0, 5.0, 1.5), (-30.0, 5.0, None), (INF, 3.0, 1.5), (INF, 30.0, None))
    lens = _lens(*rows, field=1.0)
    handle = session._store(lens)["handle"]
    session.set_system(handle, rim={"margin_mm": 1.5})
    kept = [
        w for w in session.verify_lens(handle)["warnings"] if w.startswith("edge_rim:")
    ]
    assert kept
    result = session.evaluate(handle, [metric])
    assert [w for w in result["warnings"] if w.startswith("edge_rim:")] == kept


def test_evaluate_hands_edge_rim_on_for_one_element_and_a_free_stop(session):
    """Caught: the lens not traced for the air edge alone."""
    rows = ((INF, 1.0, None), (-4.0, 5.0, 1.5), (-30.0, 30.0, None))
    handle = session._store(_lens(*rows, field=1.0))["handle"]
    session.set_system(handle, rim={"margin_mm": 1.5})
    kept = [
        w for w in session.verify_lens(handle)["warnings"] if w.startswith("edge_rim:")
    ]
    assert kept
    result = session.evaluate(handle, ["min_edge_air_mm"])
    assert [w for w in result["warnings"] if w.startswith("edge_rim:")] == kept


def test_evaluate_says_that_no_free_stop_stands_beside_a_glass_either(session):
    """Caught: the rim not handed to a metric that needs no trace."""
    lens = _lens((20.0, 5.0, 1.5), (-20.0, 20.0, None), field=1.0)
    handle = session._store(lens)["handle"]
    session.set_system(handle, rim=RIM)
    (row,) = session.evaluate(handle, ["min_edge_air_mm"])["rows"]
    assert row["why"] == (
        "the lens has no air space between two elements and no free stop beside a glass"
    )


# --- grade ---------------------------------------------------------------------


def _differs(result):
    return [w for w in result["warnings"] if w.startswith("rim_differs:")]


@pytest.mark.parametrize("zoom", [False, True], ids=["plain", "zoom"])
@pytest.mark.parametrize(
    ("lens_rim", "brief_rim"),
    [
        (WIDE, NARROW),
        (NARROW, WIDE),
        (RIM, None),
        (None, RIM),
        (None, None),
        (RIM, RIM),
    ],
    ids=["narrower", "wider", "lens_only", "brief_only", "neither", "same"],
)
def test_grade_judges_with_the_brief_s_rim_else_the_lens_s(
    session, tmp_path, zoom, lens_rim, brief_rim
):
    """Caught: the larger of both; the lens's first."""
    handle = _cooke(session, rim=lens_rim)
    other = _cooke(session, rim=brief_rim or lens_rim)
    if zoom:
        session.set_zoom(handle, ZOOM)
        session.set_zoom(other, ZOOM)
    result = session.grade(handle, _brief(tmp_path, brief_rim))
    json.dumps(result, allow_nan=False)
    judged = brief_rim or lens_rim
    assert result.get("rim") == judged
    want = session.grade(other, _brief(tmp_path, None, name="d.json"))
    assert result["rows"][0]["value"] == want["rows"][0]["value"]
    if brief_rim is None or brief_rim == lens_rim:
        assert _differs(result) == []
        return
    (said,) = _differs(result)
    assert f'set_system(handle="{handle}", rim={json.dumps(brief_rim)})' in said
    assert f"the lens has {json.dumps(lens_rim) if lens_rim else 'none'}," in said


def test_grade_by_a_brief_without_a_rim_reads_the_free_stop(session, tmp_path):
    """Caught: ``system.rim`` asked."""
    handle = session._store(_one_element())["handle"]
    session.set_system(handle, rim=RIM)
    brief = json.loads(
        (tmp_path / _brief(tmp_path, None, "min_edge_air_mm")).read_text()
    )
    brief["system"].update(
        aperture_value=6.0,
        field_max_deg=1.0,
        wavelengths_um=[0.55],
        primary_wavelength_um=0.55,
    )
    brief["system"]["field_rel_tol"] = 1.0
    (tmp_path / "f.json").write_text(json.dumps(brief), encoding="utf-8")
    (row,) = session.grade(handle, "f.json")["rows"]
    assert row["value"] is not None, row["why"]


# --- the window ----------------------------------------------------------------


@pytest.fixture
def window(tmp_path):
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


def _done(number, _viewer):
    return {"cmd": "reply", "id": number, "ok": True}


BEAM_WORDS = "window_edges: the window holds edges at the beam, not at the mounting"


@pytest.mark.parametrize(
    ("rim", "floors", "said"),
    [
        (RIM, {"min_edge_glass": 0.1}, True),
        (RIM, {"min_edge_air": 0.1}, True),
        (RIM, "default", True),
        (RIM, {"min_center_glass": 1.0}, False),
        (RIM, None, False),
        (None, "default", False),
    ],
    ids=["glass", "air", "default", "center", "none", "no_rim"],
)
def test_the_window_is_told_today_s_rows_and_that_they_stand_at_the_beam(
    window, rim, floors, said
):
    """Caught: said always or never."""
    session, fake = window(_done)
    handle = _cooke(session, rim=rim)
    result = session.setup_viewer_optimizer(handle, RADIUS, F50, floors)
    json.dumps(result, allow_nan=False)
    assert bool([w for w in result["warnings"] if w.startswith(BEAM_WORDS)]) is said
    (request,) = [r for r in fake.requests if r.get("what") == "setup"]
    assert "rim_edge" not in json.dumps(request)


def test_the_window_is_told_nothing_of_another_lens_s_rim(window):
    """Caught: any rim in the session asked."""
    session, _ = window(_done)
    _cooke(session)
    handle = _cooke(session, rim=None)
    result = session.setup_viewer_optimizer(handle, RADIUS, F50, "default")
    assert not [w for w in result["warnings"] if w.startswith(BEAM_WORDS)]


@pytest.mark.parametrize("dropped", ["one", "all"])
def test_the_window_is_told_also_when_floor_rows_are_dropped(
    window,
    readings,  # noqa: F811
    dropped,
):
    """Caught: said only without a dropped row, or only with a kept one."""
    session, _ = window(_done)
    handle = session._store(_floor_lens())["handle"]
    session.set_system(handle, rim=RIM)
    floors = GIVEN
    if dropped == "all":
        readings.table.update({1: (1.0, "raises"), 3: (1.0, "raises")})
        floors = {"min_edge_glass": 0.5}
    result = session.setup_viewer_optimizer(
        handle, THICK, [{"name": "f2", "target": 16.0}], floors
    )
    assert [w for w in result["warnings"] if "does not watch these" in w]
    assert (result["rows"]["floors"] == 0) is (dropped == "all")
    assert [w for w in result["warnings"] if w.startswith(BEAM_WORDS)]


@pytest.mark.parametrize("rim", [RIM, None], ids=["rim", "none"])
def test_a_lens_from_the_window_has_no_rim_and_says_so(window, rim):
    """Caught: no warning; a warning without a rim in the session."""
    wire = _wire(CookeTriplet())
    session, _ = window(lambda number, _v: _ok(number, wire))
    handle = _cooke(session, rim=rim)
    result = session.get_viewer_lens()
    assert _rim_of(session, result["handle"]) is None
    said = [w for w in result["warnings"] if w.startswith("rim_not_taken:")]
    if rim is None:
        assert said == []
    else:
        (text,) = said
        assert handle in text
        assert _rim_of(session, handle) == RIM


def test_a_rim_alone_that_fails_names_no_aiming(session, monkeypatch):
    """Mutation: the fix of a rim alone tells to try another ray aiming."""
    handle = _cooke(session, rim=None)

    def broken(value, memo=None):
        raise RuntimeError("no copy")

    monkeypatch.setattr(ses.copy, "deepcopy", broken)
    with pytest.raises(ValueError) as info:
        session.set_system(handle, rim=dict(RIM))
    monkeypatch.undo()
    assert str(info.value) == (
        "[optic_refused] the system was not accepted: RuntimeError: no copy. "
        "Fix: the lens is unchanged; check it with verify_lens"
    )
    assert _rim_of(session, handle) is None
