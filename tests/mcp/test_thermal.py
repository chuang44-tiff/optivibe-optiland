"""``lens_at_temperature``, a thin wrapper of Optiland's thermal model.

Each test names the mutation it kills. The lenses are built through the
session tools; the expected numbers come from Optiland called directly.
"""

from __future__ import annotations

import asyncio
import json
import math

import numpy as np
import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.analysis.thermal_focus_shift import ThermalFocusShift  # noqa: E402
from optiland.environment import optic_at_temperature  # noqa: E402
from optiland.materials import IdealMaterial, MaterialAtConditions  # noqa: E402
from optiland.paraxial_path import UnsupportedParaxialGeometryError  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland.design import thermal  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 8.0,
    "field_type": "angle",
    "fields": [0.0, 5.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}
# N-BK7 and N-SF6 both carry Schott thermal coefficients in Optiland's data.
THERMAL_ROWS = [
    {"radius": 50.0, "thickness": 5.0, "material": "N-BK7", "is_stop": True},
    {"radius": -50.0, "thickness": 2.0, "material": "N-SF6"},
    {"radius": -200.0, "thickness": 45.0, "material": "air"},
]
# SK16 has no thermal coefficients (the Cooke triplet's first glass).
MIXED_ROWS = [
    {"radius": 50.0, "thickness": 5.0, "material": "N-BK7", "is_stop": True},
    {"radius": -50.0, "thickness": 2.0, "material": "SK16"},
    {"radius": -200.0, "thickness": 45.0, "material": "air"},
]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _built(session, rows):
    handle = session.new_lens()["handle"]
    session.build_lens(handle, rows, system=SYSTEM)
    return handle


def _no_cte(session):
    """A lens whose first solid (surface 1) is an ideal glass: no expansion data."""
    handle = _built(session, THERMAL_ROWS)
    session._get(handle).updater.set_material(IdealMaterial(n=1.5), 1)
    return handle


def _cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _efl(lens):
    return float(np.ravel(be.to_numpy(lens.paraxial.f2()))[0])


def _signature(lens):
    return [
        (
            float(np.ravel(be.to_numpy(s.geometry.radius))[0]),
            float(np.ravel(be.to_numpy(s.thickness))[0])
            if s is not lens.surfaces[-1]
            else 0.0,
            getattr(s.material_post, "display_name", None),
        )
        for s in lens.surfaces
    ]


def _refusal(code, call, *args, **kwargs):
    with pytest.raises(ValueError, match=rf"^\[{code}\]") as info:
        call(*args, **kwargs)
    return str(info.value)


def test_new_handle_equals_optiland_and_source_is_untouched(session):
    """EFL equals optic_at_temperature direct; the source lens does not change.

    Mutation: the source is modified, or the wrong kwargs reach Optiland.
    """
    handle = _cooke(session)
    source = session._get(handle)
    before = _signature(source)
    efl_before = _efl(source)
    result = session.lens_at_temperature(handle, 40.0, mount_cte=23.6e-6)
    direct = optic_at_temperature(source, 40.0, mount_cte=23.6e-6)
    new = session._get(result["handle"])
    assert result["handle"] != handle and result["source"] == handle
    assert abs(_efl(new) - _efl(direct)) < 1e-6
    assert result["efl"]["at_temperature"] == pytest.approx(_efl(direct), abs=1e-6)
    assert abs(result["efl"]["at_temperature"] - 50.01566) < 1e-4
    assert _efl(source) == efl_before
    assert _signature(source) == before  # all radii, thicknesses, materials
    assert result["temperature"] == 40.0
    assert result["reference_temperature"] == 20.0
    assert result["mount_cte"] == 23.6e-6
    json.dumps(result, allow_nan=False)


def test_mount_cte_is_forwarded(session):
    """0 and 23.6e-6 give different image-gap thicknesses.

    Mutation: mount_cte dropped on the way to Optiland.
    """
    handle = _cooke(session)
    cold = session._get(
        session.lens_at_temperature(handle, 60.0, mount_cte=0.0)["handle"]
    )
    warm = session._get(
        session.lens_at_temperature(handle, 60.0, mount_cte=23.6e-6)["handle"]
    )
    gap0 = float(be.to_numpy(cold.surfaces[-2].thickness))
    gap1 = float(be.to_numpy(warm.surfaces[-2].thickness))
    assert abs(gap0 - gap1) > 1e-6


def test_pressure_is_forwarded(session):
    """Pressure 2.0 vs 1.0 changes the EFL on a lens with thermal glass data.

    Mutation: pressure dropped.
    """
    handle = _built(session, THERMAL_ROWS)
    one = session.lens_at_temperature(handle, 20.0, pressure=1.0)
    two = session.lens_at_temperature(handle, 20.0, pressure=2.0)
    assert one["efl"]["at_temperature"] != two["efl"]["at_temperature"]
    direct = optic_at_temperature(session._get(handle), 20.0, pressure=2.0)
    assert two["efl"]["at_temperature"] == pytest.approx(_efl(direct), abs=1e-9)


def test_reference_efl_is_the_lens_at_the_reference_temperature(session):
    """efl.reference is optic_at_temperature(source, reference), not the nominal.

    Mutation: efl.reference read from the nominal source lens.
    """
    handle = _built(session, THERMAL_ROWS)
    source = session._get(handle)
    result = session.lens_at_temperature(
        handle, 60.0, reference_temperature=40.0, pressure=1.5, mount_cte=10e-6
    )
    direct_ref = optic_at_temperature(
        source, 40.0, reference_temperature=40.0, pressure=1.5, mount_cte=10e-6
    )
    direct_new = optic_at_temperature(
        source, 60.0, reference_temperature=40.0, pressure=1.5, mount_cte=10e-6
    )
    assert result["efl"]["reference"] == pytest.approx(_efl(direct_ref), abs=1e-9)
    assert result["efl"]["at_temperature"] == pytest.approx(_efl(direct_new), abs=1e-9)
    assert abs(result["efl"]["reference"] - _efl(source)) > 1e-7


def test_medium_cte_maps_the_string_key_to_an_int_key(session):
    """medium_cte {"1": v} reaches Optiland as {1: v} and matches it numerically.

    Mutation: the key stays a string, or the value is dropped.
    """
    handle = _no_cte(session)
    source = session._get(handle)
    result = session.lens_at_temperature(handle, 50.0, medium_cte={"1": 6e-6})
    direct = optic_at_temperature(source, 50.0, mount_cte=23.6e-6, medium_cte={1: 6e-6})
    assert result["efl"]["at_temperature"] == pytest.approx(_efl(direct), abs=1e-9)
    other = session.lens_at_temperature(handle, 50.0, medium_cte={"1": 12e-6})
    assert other["efl"]["at_temperature"] != result["efl"]["at_temperature"]


def test_empty_medium_cte_is_none(session, monkeypatch):
    """An empty mapping behaves as None and reaches Optiland as None.

    Mutation: {} forwarded as overrides (the ``if not medium_cte`` branch removed).
    """
    seen = []
    real = thermal.optic_at_temperature

    def spy(optic, temperature, **kwargs):
        seen.append(kwargs["medium_cte"])
        return real(optic, temperature, **kwargs)

    monkeypatch.setattr(thermal, "optic_at_temperature", spy)
    handle = _cooke(session)
    a = session.lens_at_temperature(handle, 40.0, medium_cte={})
    assert seen and all(value is None for value in seen)
    b = session.lens_at_temperature(handle, 40.0, medium_cte=None)
    assert a["efl"] == b["efl"]


def test_a_glass_without_expansion_data_names_medium_cte(session):
    """An ideal glass without medium_cte is [unsupported_system] and keeps Optiland's hint.

    Mutation: the medium_cte hint is lost.
    """
    handle = _no_cte(session)
    count = len(session._lenses)
    text = _refusal("unsupported_system", session.lens_at_temperature, handle, 40.0)
    assert "medium_cte={1:" in text  # Optiland's own hint, not the static fix
    assert len(session._lenses) == count


def test_focus_shift_equals_optiland_and_forwards_settings(session):
    """focus_shift equals ThermalFocusShift direct, settings forwarded.

    Mutation: reference, mount, pressure or medium_cte not forwarded.
    """
    handle = _built(session, THERMAL_ROWS)
    source = session._get(handle)
    temps = [-20.0, 20.0, 40.0, 60.0]
    kwargs = {
        "reference_temperature": 30.0,
        "mount_cte": 12e-6,
        "pressure": 1.3,
        "medium_cte": {1: 8e-6},
    }
    result = session.lens_at_temperature(
        handle,
        50.0,
        reference_temperature=30.0,
        mount_cte=12e-6,
        pressure=1.3,
        medium_cte={"1": 8e-6},
        focus_shift_temperatures=temps,
    )
    data = ThermalFocusShift(source, temperatures=temps, **kwargs).data
    shift = result["focus_shift"]
    assert shift["temperatures"] == temps
    assert shift["defocus_mm"] == pytest.approx(
        be.to_numpy(data["defocus"]).tolist(), abs=1e-12
    )
    assert shift["focal_length_change_mm"] == pytest.approx(
        be.to_numpy(data["focal_length_change"]).tolist(), abs=1e-12
    )
    assert any(abs(v) > 1e-9 for v in shift["defocus_mm"])
    json.dumps(result, allow_nan=False)


def test_focus_shift_is_null_when_omitted(session):
    """Mutation: a table is always computed."""
    assert session.lens_at_temperature(_cooke(session), 30.0)["focus_shift"] is None


@pytest.mark.parametrize("bad", ["defocus", "focal_length_change"])
def test_non_finite_focus_shift_is_refused(session, monkeypatch, bad):
    """A non-finite Optiland answer in either array is [unsupported_system].

    Mutation: NaN passed through, or the check dropped for one array.
    """

    class _Fake:
        def __init__(self, *args, **kwargs):
            data = {
                "defocus": np.array([0.0, 1.0]),
                "focal_length_change": np.array([0.0, 1.0]),
            }
            data[bad] = np.array([math.nan, 1.0])
            self.data = data

    monkeypatch.setattr(thermal, "ThermalFocusShift", _Fake)
    handle = _cooke(session)
    count = len(session._lenses)
    text = _refusal(
        "unsupported_system",
        session.lens_at_temperature,
        handle,
        30.0,
        focus_shift_temperatures=[10.0, 20.0],
    )
    assert "not finite" in text
    assert len(session._lenses) == count


def test_no_thermal_index_data_lists_exactly_the_right_media(session):
    """Mixed lens lists SK16 only; thermal glasses give an empty list, no warning.

    Mutation: the list is always full, or always empty.
    """
    mixed = session.lens_at_temperature(_built(session, MIXED_ROWS), 40.0)
    assert mixed["no_thermal_index_data"] == [{"surface": 2, "material": "SK16"}]
    assert any("room-temperature index" in w for w in mixed["warnings"])
    clean = session.lens_at_temperature(_built(session, THERMAL_ROWS), 40.0)
    assert clean["no_thermal_index_data"] == []
    assert clean["warnings"] == []
    cooke = session.lens_at_temperature(_cooke(session), 40.0)
    names = {row["material"] for row in cooke["no_thermal_index_data"]}
    assert "SK16" in names and "F2" not in names  # F2 carries coefficients here


def test_lens_already_at_a_temperature_is_refused(session):
    """Chaining on a thermal lens is refused; a nested thermal lens is not accepted.

    Mutation: the nested check removed (the glass would be wrapped twice).
    """
    first = session.lens_at_temperature(_built(session, THERMAL_ROWS), 40.0)
    count = len(session._lenses)
    text = _refusal(
        "unsupported_system", session.lens_at_temperature, first["handle"], 60.0
    )
    assert "room-temperature lens" in text
    assert len(session._lenses) == count


def test_folded_system_is_refused_with_a_cut_message(session, monkeypatch):
    """UnsupportedParaxialGeometryError becomes [unsupported_system], cut to 300.

    Mutation: the error escapes uncoded, or the message is not cut.
    """

    def folded(*args, **kwargs):
        raise UnsupportedParaxialGeometryError("folded " + "x" * 400)

    monkeypatch.setattr(thermal, "optic_at_temperature", folded)
    handle = _cooke(session)
    count = len(session._lenses)
    text = _refusal("unsupported_system", session.lens_at_temperature, handle, 40.0)
    assert "unfolded systems only" in text
    problem = text.split(" Fix:")[0]
    assert len(problem) <= len("[unsupported_system] ") + 300 + 1  # + closing "."
    assert "x" * 300 not in problem
    assert len(session._lenses) == count


@pytest.mark.parametrize("bad_call", [0, 1])
def test_afocal_lens_is_refused(session, monkeypatch, bad_call):
    """A non-finite EFL (reference or new) is [unsupported_system], no handle.

    Mutation: inf passed through, or the check covers only one of the two EFLs.
    """
    real = thermal._scalar
    calls = []

    def scalar(value):
        calls.append(None)
        # f2() is read twice: first the reference lens, then the new one.
        return math.inf if len(calls) == bad_call + 1 else real(value)

    monkeypatch.setattr(thermal, "_scalar", scalar)
    handle = _cooke(session)
    count = len(session._lenses)
    text = _refusal("unsupported_system", session.lens_at_temperature, handle, 40.0)
    assert "needs a focal lens" in text
    assert len(session._lenses) == count


@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("other")])
def test_unexpected_optiland_error_is_optic_refused(session, monkeypatch, error):
    """Any other Optiland failure is [optic_refused] and stores no handle.

    Mutation: the _fail_as guard removed, or a non-CTE ValueError re-coded.
    """

    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(thermal, "optic_at_temperature", broken)
    handle = _cooke(session)
    count = len(session._lenses)
    text = _refusal("optic_refused", session.lens_at_temperature, handle, 40.0)
    assert "lens_at_temperature failed" in text
    assert len(session._lenses) == count


def test_material_failure_while_checking_medium_cte_is_optic_refused(
    session, monkeypatch
):
    """An Optiland error while finding the solid media is [optic_refused].

    Mutation: the medium_cte solid lookup runs outside the _fail_as guard.
    """
    handle = _built(session, THERMAL_ROWS)

    def broken(material, wavelength):
        raise RuntimeError("index table out of bounds")

    monkeypatch.setattr(thermal, "_is_solid", broken)
    count = len(session._lenses)
    text = _refusal(
        "optic_refused",
        session.lens_at_temperature,
        handle,
        40.0,
        medium_cte={"1": 6e-6},
    )
    assert "lens_at_temperature failed" in text
    assert len(session._lenses) == count


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"temperature": 201.0}, "out_of_range"),
        ({"temperature": -101.0}, "out_of_range"),
        ({"temperature": math.nan}, "out_of_range"),
        ({"temperature": math.inf}, "out_of_range"),
        ({"temperature": True}, "bad_input"),
        ({"temperature": "hot"}, "bad_input"),
        ({"temperature": 40.0, "reference_temperature": 500.0}, "out_of_range"),
        ({"temperature": 40.0, "reference_temperature": False}, "bad_input"),
        ({"temperature": 40.0, "mount_cte": 1.0}, "out_of_range"),
        ({"temperature": 40.0, "mount_cte": -1e-3}, "out_of_range"),
        ({"temperature": 40.0, "pressure": 0.0}, "out_of_range"),
        ({"temperature": 40.0, "pressure": 11.0}, "out_of_range"),
        ({"temperature": 40.0, "medium_cte": [1]}, "bad_input"),
        ({"temperature": 40.0, "medium_cte": {"x": 1e-6}}, "bad_input"),
        ({"temperature": 40.0, "medium_cte": {"01": 1e-6}}, "bad_input"),
        ({"temperature": 40.0, "medium_cte": {1: 1e-6}}, "bad_input"),
        ({"temperature": 40.0, "medium_cte": {"1": True}}, "bad_input"),
        ({"temperature": 40.0, "medium_cte": {"1": 1.0}}, "out_of_range"),
        ({"temperature": 40.0, "medium_cte": {"99": 1e-6}}, "out_of_range"),
        ({"temperature": 40.0, "medium_cte": {"4": 1e-6}}, "out_of_range"),  # N-1
        ({"temperature": 40.0, "medium_cte": {"3": 1e-6}}, "bad_input"),  # air gap
        ({"temperature": 40.0, "focus_shift_temperatures": [20.0]}, "out_of_range"),
        (
            {"temperature": 40.0, "focus_shift_temperatures": [20.0] * 10},
            "out_of_range",
        ),
        (
            {"temperature": 40.0, "focus_shift_temperatures": [20.0, 999.0]},
            "out_of_range",
        ),
        ({"temperature": 40.0, "focus_shift_temperatures": [20.0, True]}, "bad_input"),
        ({"temperature": 40.0, "focus_shift_temperatures": "ab"}, "bad_input"),
    ],
)
def test_bad_arguments_are_refused_and_leave_no_handle(session, kwargs, code):
    """Every refusal has a test and stores no handle.

    Mutation: a bound or type check removed; a handle stored before a refusal.
    """
    handle = _built(session, THERMAL_ROWS)
    count = len(session._lenses)
    _refusal(code, session.lens_at_temperature, handle, **kwargs)
    assert len(session._lenses) == count


def test_unknown_handle_is_refused(session):
    """Mutation: the handle is looked up outside the shared guard."""
    _refusal("unknown_handle", session.lens_at_temperature, "lens-9", 40.0)


def test_a_lens_with_no_stop_is_refused(session):
    """The drawable-system guard runs first. Mutation: guard dropped."""
    handle = session.new_lens()["handle"]
    _refusal("no_stop", session.lens_at_temperature, handle, 40.0)


def test_the_tool_is_registered_like_copy_lens(tmp_path):
    """Listed with copy_lens's annotation and named in the instructions.

    Mutation: wrong annotation, or the instructions sentence dropped.
    """
    server = create_server(tmp_path)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert tools["lens_at_temperature"].annotations == tools["copy_lens"].annotations
    sentence = (
        "lens_at_temperature returns a new handle for the lens at another "
        "temperature (Optiland's thermal model); measure it with the usual tools."
    )
    assert sentence in " ".join(server.instructions.split())
    assert "lens_at_temperature" in session_module._WATCH_LENS_TOOLS


def test_design_module_helpers():
    """The solid rule is exactly index != 1; MaterialAtConditions is wrapped.

    Mutation: gaps counted as solids.
    """
    from optiland.samples.objectives import CookeTriplet

    assert thermal.solid_surfaces(CookeTriplet()) == [1, 3, 5]
    assert isinstance(IdealMaterial(1.5), IdealMaterial)
    assert MaterialAtConditions(IdealMaterial(1.5), 20.0).n(0.55) is not None
