"""set_system with only handle and ray_aiming changes the aiming alone.

The whole system cannot be given again for every lens (a color of weight 0, 8
colors, 13 fields, x fields), so the aiming has to be changeable on its own.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.raytrace.real_ray_tracer import RealRayTracer  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SIX = {
    "aperture_type": "EPD",
    "aperture_value": 10.0,
    "field_type": "angle",
    "fields": [0.0, 14.0, 20.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
NAMES = list(SIX)
FIX = "Fix: give all six, or only handle and ray_aiming to change the ray aiming alone"
TOGETHER = (
    "set_system takes aperture_type, aperture_value, field_type, fields, "
    "wavelengths and primary_index together; missing: "
)
ALONE = "set_system needs the whole system, or ray_aiming alone."


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _parts(lens):
    """The lens as text, part by part."""
    return {
        key: json.dumps(value, sort_keys=True, default=str)
        for key, value in lens.to_dict().items()
    }


def _changed(before, lens):
    after = _parts(lens)
    assert set(after) == set(before)
    return [key for key in after if after[key] != before[key]]


def _refused(call):
    with pytest.raises(ValueError) as info:
        call()
    return str(info.value)


def _spot(session, handle, **kwargs):
    rows = session.evaluate(handle, ["rms_spot_um"], fields=[1.0], **kwargs)["rows"]
    return rows[0]["value"]


# --- nothing but the aiming --------------------------------------------------


def _weight_0(lens):
    lens.wavelengths.wavelengths[0].weight = 0.0


def _eight_colors(lens):
    for wavelength in (0.5, 0.52, 0.58, 0.6, 0.62):
        lens.wavelengths.add(wavelength)


def _thirteen_fields(lens):
    for y in range(1, 11):
        lens.fields.add(y=float(y))


def _x_and_vignetting(lens):
    lens.fields.add(y=5.0, x=5.0, vx=0.1, vy=0.2)


def _zernike(lens):
    lens.surfaces.remove(1)
    lens.surfaces.add(
        index=1,
        surface_type="zernike",
        radius=22.01359,
        thickness=3.25896,
        material="N-SK16",
        coefficients=[0.0, 0.0, 0.0, 1e-4],
    )


@pytest.mark.parametrize(
    "change",
    [_weight_0, _eight_colors, _thirteen_fields, _x_and_vignetting, _zernike],
)
def test_only_the_ray_tracer_of_the_lens_changes(session, cooke, change):
    change(session._lenses[cooke])
    before = _parts(session._lenses[cooke])
    result = session.set_system(cooke, ray_aiming="iterative")
    assert _changed(before, session._lenses[cooke]) == ["ray_tracer"]
    assert result["readback"]["ray_aiming"]["mode"] == "iterative"
    assert not [w for w in result["warnings"] if w.startswith("x_fields:")]


# --- the mode ----------------------------------------------------------------


def test_the_new_mode_is_read_back_and_traced_with(session, cooke):
    own = session.load_lens(sample="CookeTriplet")["handle"]
    session._lenses[own].ray_tracer.set_aiming("iterative")
    session._lenses[cooke].ray_tracer.set_aiming("paraxial")
    paraxial = _spot(session, cooke)
    result = session.set_system(cooke, ray_aiming="iterative")
    assert set(result) == {
        "handle",
        "readback",
        "check",
        "warnings",
        "first_order",
        "first_order_reason",
    }
    assert result["readback"]["ray_aiming"]["mode"] == "iterative"
    assert result["check"] == session.check_lens(cooke)
    assert result["first_order"] == session.first_order(cooke)
    assert result["first_order_reason"] is None
    assert _spot(session, cooke) == _spot(session, own) != paraxial
    for mode in ("robust", "paraxial"):
        result = session.set_system(cooke, ray_aiming=mode)
        assert result["readback"]["ray_aiming"]["mode"] == mode
    assert _spot(session, cooke) == paraxial


def test_the_same_mode_has_no_effect_and_keeps_its_settings(session, cooke):
    lens = session._lenses[cooke]
    lens.ray_tracer.set_aiming("robust", cache=True)
    before = dict(lens.ray_tracer.ray_aiming_config)
    text = _refused(lambda: session.set_system(cooke, ray_aiming="robust"))
    assert text.startswith("[no_effect] These settings are already on the lens.")
    assert session._lenses[cooke] is lens
    assert lens.ray_tracer.ray_aiming_config == before and before["cache"] is True


def test_an_unknown_mode_is_refused(session, cooke):
    before = _parts(session._lenses[cooke])
    text = _refused(lambda: session.set_system(cooke, ray_aiming="iterativ"))
    assert text.startswith("[unknown_name] Unknown ray_aiming 'iterativ'.")
    assert "Did you mean: iterative?" in text
    assert _changed(before, session._lenses[cooke]) == []


# --- neither the whole system nor the aiming alone ---------------------------


def _without(*names):
    return {name: value for name, value in SIX.items() if name not in names}


def _only(name):
    return {name: SIX[name]}


@pytest.mark.parametrize("aiming", [{}, {"ray_aiming": "iterative"}])
@pytest.mark.parametrize("name", NAMES)
def test_one_of_the_six_left_out_or_given_alone(session, cooke, name, aiming):
    before = _parts(session._lenses[cooke])
    others = ", ".join(n for n in NAMES if n != name)
    for arguments, missing in ((_without(name), name), (_only(name), others)):
        text = _refused(lambda a=arguments: session.set_system(cooke, **a, **aiming))
        assert text == f"[bad_input] {TOGETHER}{missing}. {FIX}"
    assert _changed(before, session._lenses[cooke]) == []


def test_some_of_the_six_with_weights_names_the_missing(session, cooke):
    text = _refused(
        lambda: session.set_system(cooke, field_type="angle", field_weights=[1.0])
    )
    assert text.startswith(f"[bad_input] {TOGETHER}aperture_type, aperture_value, ")


@pytest.mark.parametrize("aiming", [{}, {"ray_aiming": "iterative"}])
@pytest.mark.parametrize(
    ("extras", "names"),
    [
        ({"field_weights": [1.0, 1.0, 1.0]}, "field_weights"),
        ({"wavelength_weights": [1.0, 1.0, 1.0]}, "wavelength_weights"),
        ({"vignetting": [[0.0, 0.0]] * 3}, "vignetting"),
        (
            {"vignetting": [[0.0, 0.0]], "field_weights": [1.0]},
            "field_weights, vignetting",
        ),
    ],
    ids=["field_weights", "wavelength_weights", "vignetting", "two"],
)
def test_weights_and_vignetting_go_with_the_whole_system(
    session, cooke, extras, names, aiming
):
    before = _parts(session._lenses[cooke])
    text = _refused(lambda: session.set_system(cooke, **extras, **aiming))
    assert text == f"[bad_input] the whole system is needed with {names}. {FIX}"
    assert _changed(before, session._lenses[cooke]) == []


def test_the_handle_alone_is_refused(session, cooke):
    assert _refused(lambda: session.set_system(cooke)) == f"[bad_input] {ALONE} {FIX}"


@pytest.mark.parametrize(
    "arguments", [{}, {"ray_aiming": "iterative"}, {"field_type": "angle"}, SIX]
)
def test_an_unknown_handle_is_said_first(session, arguments):
    text = _refused(lambda: session.set_system("lens-9", **arguments))
    assert text.startswith("[unknown_handle] ")


# --- the whole system, and x values ------------------------------------------


def _x_text(listed):
    return (
        "x_fields: this lens had fields with an x value, and set_system gives y "
        f"fields only, so they are gone (x was {listed}). Tell the user."
    )


def test_dropped_x_values_are_the_first_warning(session, cooke):
    lens = session._lenses[cooke]
    for x in (1.234567, 2.0, 2.0, -3.0, 4.0, 5.0):
        lens.fields.add(y=0.0, x=x)
    lens.surfaces[lens.surfaces.stop_index].is_stop = False
    lens.surfaces[1].is_stop = True
    result = session.set_system(cooke, **SIX)
    assert result["warnings"][0] == _x_text("1.235, 2, 2, -3, 4, and 1 more")
    assert any("surface 1" in warning for warning in result["warnings"][1:])
    assert [f.x for f in session._lenses[cooke].fields] == [0.0, 0.0, 0.0]


def test_five_x_values_are_all_named(session, cooke):
    for x in (1.0, 2.0, 3.0, 4.0, 5.0):
        session._lenses[cooke].fields.add(y=0.0, x=x)
    result = session.set_system(cooke, **SIX)
    assert result["warnings"][0] == _x_text("1, 2, 3, 4, 5")


def test_without_an_x_value_nothing_is_said(session, cooke):
    result = session.set_system(cooke, **(SIX | {"fields": [0.0, 10.0]}))
    assert not [w for w in result["warnings"] if w.startswith("x_fields:")]


def test_primary_index_0_is_given(session, cooke):
    result = session.set_system(cooke, **(SIX | {"primary_index": 0}))
    assert result["readback"]["wavelengths"][0]["primary"] is True


# --- a zoom ------------------------------------------------------------------


def _zoom(session):
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session.set_zoom(
        handle,
        [
            {"name": name, "gaps": {"2": gap}}
            for name, gap in (("wide", 6.00755), ("mid", 6.5), ("tele", 8.0))
        ],
    )
    return handle


def _tele(session, handle):
    report = session.verify_lens(handle, position=2)
    return _spot(session, handle, position=2), report["semi_diameters"]


def test_every_position_of_a_zoom_takes_the_aiming(session):
    handle, own, untouched = _zoom(session), _zoom(session), _zoom(session)
    session._lenses[own].ray_tracer.set_aiming("iterative")
    table = session.describe_lens(handle)["zoom"]
    result = session.set_system(handle, ray_aiming="iterative")
    assert any(w.startswith("zoom:") for w in result["warnings"])
    assert session.describe_lens(handle)["zoom"] == table
    spot, sizes = _tele(session, handle)
    assert (spot, sizes) == _tele(session, own)
    before_spot, before_sizes = _tele(session, untouched)
    assert spot != before_spot and sizes != before_sizes
    session.save_lens(handle, "zoom.json")
    loaded = session.load_lens(path="zoom.json")["handle"]
    assert session._lenses[loaded].ray_tracer.ray_aiming_config["mode"] == "iterative"
    assert _tele(session, loaded)[0] == spot


# --- over MCP ----------------------------------------------------------------


def _talk(tmp_path, steps):
    """Run ``steps(call)`` against the server through a client in memory."""

    async def run():
        async with Client(create_server(tmp_path)) as client:

            async def call(tool, **arguments):
                return await client.call_tool(tool, arguments)

            return await steps(client, call)

    return asyncio.run(run())


def _text(result):
    assert result.is_error, result.content[0].text
    return result.content[0].text


def test_the_published_schema_and_null_arguments(tmp_path):
    nulls = dict.fromkeys(SIX)

    async def steps(client, call):
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert tools["set_system"].input_schema["required"] == ["handle"]
        loaded = await call("load_lens", sample="CookeTriplet")
        handle = loaded.structured_content["handle"]

        async def aim(**arguments):
            return await call("set_system", handle=handle, **arguments)

        alone = await aim(**nulls, ray_aiming="iterative")
        assert not alone.is_error, alone.content[0].text
        assert alone.structured_content["readback"]["ray_aiming"]["mode"] == "iterative"
        one_null = await aim(**(SIX | {"fields": None}))
        assert f"[bad_input] {TOGETHER}fields. " in _text(one_null)
        whole = await aim(**(SIX | {"fields": [0.0, 10.0]}), ray_aiming=None)
        assert not whole.is_error, whole.content[0].text
        readback = whole.structured_content["readback"]
        assert [f["y"] for f in readback["fields"]] == [0.0, 10.0]
        assert readback["ray_aiming"]["mode"] == "iterative"
        name = await aim(ray_aim="robust")
        assert "set_system has no argument 'ray_aim'." in _text(name)
        mode = await aim(ray_aiming="iterativ")
        assert "[unknown_name] Unknown ray_aiming 'iterativ'." in _text(mode)

    _talk(tmp_path, steps)


def test_the_advice_of_the_warning_can_be_followed(tmp_path):
    lens = CookeTriplet()
    _weight_0(lens)
    session = DesignSession(tmp_path)
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    session._lenses[handle] = lens
    lens.ray_tracer.set_aiming("paraxial")  # the warning is of a paraxial lens
    session.save_lens(handle, "weight0.json")
    advice = "call set_system with only handle and ray_aiming "

    async def steps(client, call):
        loaded = await call("load_lens", path="weight0.json")
        handle = loaded.structured_content["handle"]
        # load_lens turned real aiming on
        await call("set_system", handle=handle, ray_aiming="paraxial")

        async def evaluate():
            result = await call(
                "evaluate", handle=handle, metrics=["rms_spot_um"], fields=[1.0]
            )
            return result.structured_content["warnings"]

        (warning,) = await evaluate()
        mode = json.loads(warning.split(advice, 1)[1].split(".", 1)[0])
        aimed = await call("set_system", handle=handle, ray_aiming=mode)
        assert not aimed.is_error, aimed.content[0].text
        assert aimed.structured_content["readback"]["wavelengths"][0]["weight"] == 0
        assert await evaluate() == []

    _talk(tmp_path, steps)


# --- a lens first order cannot be given for ----------------------------------


def test_a_new_lens_takes_the_aiming_without_first_order(session):
    handle = session.new_lens()["handle"]
    result = session.set_system(handle, ray_aiming="iterative")
    assert result["readback"]["ray_aiming"]["mode"] == "iterative"
    assert result["first_order"] is None
    assert result["first_order_reason"] == (
        "first order needs an aperture, fields and wavelengths"
    )


@pytest.mark.parametrize("missing", ["aperture", "fields", "wavelengths"])
def test_first_order_needs_all_three(session, cooke, missing):
    lens = session._lenses[cooke]
    if missing == "aperture":
        lens.aperture = None
    else:
        group = getattr(lens, missing)
        while len(group):
            group.remove(0)
    result = session.set_system(cooke, ray_aiming="iterative")
    assert result["first_order"] is None
    assert result["first_order_reason"] == (
        "first order needs an aperture, fields and wavelengths"
    )


def test_a_lens_without_a_stop_keeps_that_reason(session, cooke):
    lens = session._lenses[cooke]
    lens.surfaces[lens.surfaces.stop_index].is_stop = False
    result = session.set_system(cooke, ray_aiming="iterative")
    assert result["first_order"] is None
    assert result["first_order_reason"].startswith("first order needs a stop")


# --- the window --------------------------------------------------------------


def test_the_window_gets_one_lens_event(tmp_path):
    viewer = FakeViewer(tmp_path)
    try:
        session = DesignSession(tmp_path)
        handle = session.load_lens(sample="CookeTriplet")["handle"]

        def answered(events):
            return any(
                e["event"] == "call" and e["tool"] == tool for e in events
            )

        tool = "load_lens"
        viewer.wait_for(answered, timeout=30.0)
        viewer.reset()
        tool = "set_system"
        session.set_system(handle, ray_aiming="iterative")
        events = viewer.wait_for(answered, timeout=30.0)
        assert [e["event"] for e in events] == ["lens", "call"]
        assert events[0]["handle"] == handle
        assert events[0]["optic"]["ray_tracer"]["ray_aiming_config"]["mode"] == (
            "iterative"
        )
    finally:
        viewer.close()


# --- a failure ---------------------------------------------------------------


@pytest.mark.parametrize("broken", ["set_aiming", "check_lens", "deepcopy"])
def test_a_failure_is_a_coded_refusal_and_the_old_lens_stands(
    session, cooke, monkeypatch, broken
):
    lens = session._lenses[cooke]
    before = _parts(lens)

    def fail(*args, **kwargs):
        raise RuntimeError("broken on purpose")

    if broken == "set_aiming":
        monkeypatch.setattr(RealRayTracer, "set_aiming", fail)
    elif broken == "check_lens":
        monkeypatch.setattr(DesignSession, "check_lens", fail)
    else:
        monkeypatch.setattr(Optic, "__deepcopy__", fail, raising=False)
    text = _refused(lambda: session.set_system(cooke, ray_aiming="iterative"))
    monkeypatch.undo()
    what = (
        f"the edit of '{cooke}' was refused"
        if broken == "check_lens"
        else "the system was not accepted"
    )
    assert text == (
        f"[optic_refused] {what}: RuntimeError: broken on purpose. "
        "Fix: the lens is unchanged; try another ray aiming"
    )
    assert session._lenses[cooke] is lens
    assert _changed(before, lens) == []
