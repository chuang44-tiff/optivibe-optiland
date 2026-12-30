"""Four small things a smaller model stumbles over.

``surface_number`` in a variable of ``optimize``, a material as a list of one
name, ``evaluate``'s names for the floors, and an operand whose inputs are
refused all at once.

The mutations these catch: the second name not mapped, ``surface_number`` or the
``_mm`` names put into the list of keys, an ending cut from any floor key, the
caller's dict changed, equal values under both names let through, the first entry
of any material list taken; of the operands, only the first missing input named,
an optional input asked for, a null counted as given, an unknown null dropped, and
the row's own keys called unknown.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import json

import numpy as np
import pytest

from optiland import operand_registry

pytest.importorskip("mcp")

from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from test_floor_left_out import F2, GIVEN, THICK, _lens  # noqa: E402
from test_get_viewer_lens import _Answering  # noqa: E402
from test_zoom import _zoom  # noqa: E402

from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

RADIUS = [{"type": "radius", "surface": 1}]
SPOT = {"kind": "spot"}
FLOORS = ("min_center_glass", "min_edge_glass", "min_center_air", "min_edge_air")
KEYS = ", ".join(FLOORS)
AOI = {
    "surface_number": 1,
    "Hx": 0.0,
    "Hy": 1.0,
    "Px": 0.0,
    "Py": 0.0,
    "wavelength": 0.55,
}
AOI_TAKES = "it takes surface_number, Hx, Hy, Px, Py, wavelength."
CHECK_FIX = "check the operand's inputs against its name and call again"
ROW_FIX = "give the inputs in the row itself, beside name"


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _refusal(call) -> str:
    with pytest.raises(ValueError) as refused:
        call()
    return str(refused.value)


def _says(call, message: str, fix: str | None = None, code: str = "bad_input"):
    text = _refusal(call)
    said, _, fixed = text.partition(" Fix: ")
    assert said == f"[{code}] {message}"
    if fix is not None:
        assert fixed == fix


def _dry(session, handle, **kwargs):
    kwargs.setdefault("variables", RADIUS)
    if "operands" not in kwargs:
        kwargs.setdefault("default_merit", SPOT)
    answer = session.optimize(handle, dry_run=True, **kwargs)
    json.dumps(answer, allow_nan=False)
    return answer


# -- 1. surface_number in a variable ------------------------------------------


def _variables(session, handle, *rows):
    return _dry(session, handle, variables=list(rows))


@pytest.mark.parametrize(
    "extra",
    [{"surface_number": 1}, {"surface": 1, "surface_number": None}],
)
def test_surface_number_is_surface(session, cooke, extra):
    row = {"type": "radius", **extra}
    kept = dict(row)

    answer = _variables(session, cooke, row)

    assert answer == _variables(session, cooke, RADIUS[0])
    assert row == kept


def test_a_null_surface_beside_surface_number(session, cooke):
    row = {"type": "radius", "surface": None, "surface_number": 1}
    kept = dict(row)

    assert _variables(session, cooke, row) == _variables(session, cooke, RADIUS[0])
    assert row == kept


@pytest.mark.parametrize(("surface", "other"), [(1, 1), (1, 2), (0, 1)])
def test_surface_and_surface_number_together_are_refused(
    session, cooke, surface, other
):
    row = {"type": "radius", "surface": surface, "surface_number": other}
    first = {"type": "radius", "surface": 2}

    _says(
        lambda: _variables(session, cooke, first, row),
        "variables[1] gives both surface and surface_number.",
        "give surface only",
    )


def test_both_names_null_is_a_missing_surface(session, cooke):
    row = {"type": "radius", "surface": None, "surface_number": None}

    _says(lambda: _variables(session, cooke, row), "variables[0] must give surface.")


@pytest.mark.parametrize("value", [True, 1.0, 0])
def test_surface_number_is_checked_as_surface(session, cooke, value):
    wanted = _refusal(
        lambda: _variables(session, cooke, {"type": "radius", "surface": value})
    )

    text = _refusal(
        lambda: _variables(session, cooke, {"type": "radius", "surface_number": value})
    )

    assert text == wanted


def test_one_surface_under_two_names_in_two_rows_is_a_duplicate(session, cooke):
    rows = (RADIUS[0], {"type": "radius", "surface_number": 1})

    _says(
        lambda: _variables(session, cooke, *rows),
        "variables[1] repeats the variable of type 'radius' on surface 1; a "
        "variable is added once.",
    )


def test_the_list_of_variable_keys_is_unchanged(session, cooke):
    row = {"type": "radius", "surface_number": 1, "nope": 1}

    _says(
        lambda: _variables(session, cooke, row),
        "variables[0] has unknown keys ['nope']; the keys are type, surface, "
        "coeff, min, max.",
    )


def test_ramp_aperture_takes_surface_number(session, cooke, tmp_path):
    row = {"type": "radius", "surface_number": 1}
    kept = dict(row)
    goal = {"operands": [{"name": "f2", "target": 50.0}], "maxiter": 5}
    other = session.load_lens(sample="CookeTriplet")["handle"]
    wanted = session.ramp_aperture(other, 10.5, RADIUS, step=0.5, **goal)

    result = session.ramp_aperture(cooke, 10.5, [row], step=0.5, **goal)

    assert (result["stop_reason"], result["final_value"]) == ("target", 10.5)
    assert [step["value"] for step in result["steps"]] == [
        step["value"] for step in wanted["steps"]
    ]
    assert row == kept
    record = json.loads((tmp_path / result["trail"]).read_text(encoding="utf-8"))
    # the file of a kept run holds the arguments as they were given
    assert record["optivibe_run"]["arguments"]["variables"] == [kept]


def test_setup_viewer_optimizer_takes_surface_number(tmp_path):
    fake = _Answering(
        tmp_path, lambda number, _viewer: {"cmd": "reply", "id": number, "ok": True}
    )
    session = DesignSession(tmp_path)
    try:
        handle = session._store(_lens(r3=50.0))["handle"]
        rows = [
            {
                **{k: v for k, v in row.items() if k != "surface"},
                "surface_number": row["surface"],
            }
            for row in THICK
        ]
        kept = copy.deepcopy(rows)

        session.setup_viewer_optimizer(handle, rows, F2, GIVEN)
        session.setup_viewer_optimizer(handle, THICK, F2, GIVEN)

        first, second = fake.requests
        assert first["setup"] == second["setup"]
        assert rows == kept
    finally:
        session.close()
        fake.viewer.close()


# -- 2. a material as a list of one name --------------------------------------

ONE_NAME = [["air"], ["AIR"], ["N-BK7"], ("air",)]
TABLE = [
    {"radius": 30.0, "thickness": 4.0, "material": "N-BK7", "is_stop": True},
    {"radius": -50.0, "thickness": 40.0, "material": "air"},
]


def _set(session, handle, material):
    session.set_surface(handle, 1, material=material)


def _insert(session, handle, material):
    session.insert_surface(handle, 1, 40.0, 2.0, material)


def _build(session, handle, material):
    rows = [dict(TABLE[0], material=material), TABLE[1]]
    session.build_lens(handle, rows)


EDITS = {"set_surface": _set, "insert_surface": _insert, "build_lens": _build}


def _edited(session, edit, material) -> str:
    handle = session.load_lens(sample="CookeTriplet")["handle"]
    EDITS[edit](session, handle, material)
    return json.dumps(session._get(handle).to_dict(), sort_keys=True, default=str)


@pytest.mark.parametrize("material", ONE_NAME, ids=repr)
@pytest.mark.parametrize("edit", EDITS)
def test_a_list_of_one_name_is_that_name(session, edit, material):
    wanted = _edited(session, edit, material[0])

    assert _edited(session, edit, material) == wanted


@pytest.mark.parametrize(
    "material",
    [
        [],
        ["N-BK7", "schott", "x"],
        [1],
        [None],
        [["air"]],
        ["N-BK7", None],
        ["air", "schott"],
    ],
    ids=repr,
)
def test_other_lists_are_refused_as_before(session, material):
    text = _refusal(lambda: _edited(session, "set_surface", material))

    assert text.startswith("[bad_input] ")
    assert f"got {material!r}." in text


def test_a_list_of_one_unknown_name_is_an_unknown_material(session, cooke):
    text = _refusal(lambda: _set(session, cooke, ["NO_SUCH_GLASS"]))

    assert text.startswith("[unknown_material] ")


# -- 3. evaluate's names for the floors ---------------------------------------


@pytest.mark.parametrize(
    "names",
    [*((name,) for name in FLOORS), ("min_center_glass", "min_edge_air")],
    ids="+".join,
)
def test_the_name_evaluate_has_is_the_floor(session, cooke, names):
    floors = {f"{name}_mm": 1.0 for name in names}
    kept = dict(floors)
    wanted = _dry(session, cooke, floors=dict.fromkeys(names, 1.0))

    answer = _dry(session, cooke, floors=floors)

    assert answer == wanted
    assert floors == kept


@pytest.mark.parametrize("name", FLOORS)
@pytest.mark.parametrize("other", [1.0, 2.0, 0.0])
def test_both_names_of_a_floor_are_refused(session, cooke, name, other):
    floors = {f"{name}_mm": 1.0, name: other}

    _says(
        lambda: _dry(session, cooke, floors=floors),
        f"floors gives both {name} and {name}_mm.",
        f"give {name} only",
    )


@pytest.mark.parametrize(
    "floors",
    [
        {"min_center_glass": None, "min_center_glass_mm": 1.0},
        {"min_center_glass": 1.0, "min_center_glass_mm": None},
    ],
    ids=["null plain", "null mm"],
)
def test_a_null_beside_a_floor_value(session, cooke, floors):
    kept = dict(floors)
    wanted = _dry(session, cooke, floors={"min_center_glass": 1.0})

    assert _dry(session, cooke, floors=floors) == wanted
    assert floors == kept


@pytest.mark.parametrize(
    "floors",
    [
        {"min_center_glass_mm": None},
        {"min_center_glass": None, "min_center_glass_mm": None},
    ],
    ids=["mm", "both"],
)
def test_floors_that_are_all_null_are_refused(session, cooke, floors):
    _says(
        lambda: _dry(session, cooke, floors=floors),
        f"floors must give at least one of {KEYS} as a number greater than 0; "
        "pass null to run without floors.",
    )


@pytest.mark.parametrize("name", ["center_glass_mm", "min_center_glass_um", "nope"])
def test_another_floor_key_is_refused_by_its_name(session, cooke, name):
    _says(
        lambda: _dry(session, cooke, floors={name: 1.0}),
        f"floors has unknown keys ['{name}']; the keys are {KEYS}.",
    )


@pytest.mark.parametrize("value", [True, 0.0])
def test_a_floor_under_its_other_name_is_checked_the_same(session, cooke, value):
    wanted = _refusal(lambda: _dry(session, cooke, floors={"min_center_glass": value}))

    text = _refusal(lambda: _dry(session, cooke, floors={"min_center_glass_mm": value}))

    assert text == wanted


# -- 4. the inputs of an operand, all at once ---------------------------------


def _operand(session, handle, name="AOI", **inputs):
    row = {"name": name, "target": 0.0, **inputs}
    return _dry(session, handle, operands=[row])


def _must(names, operand="AOI"):
    return f"operands[0] must give {names} for the operand '{operand}'."


@pytest.mark.parametrize(
    ("inputs", "missing"),
    [
        ({}, "surface_number, Hx, Hy, Px, Py, wavelength"),
        ({"surface_number": 1}, "Hx, Hy, Px, Py, wavelength"),
        ({**AOI, "Hx": None, "Hy": None}, "Hx, Hy"),
    ],
    ids=["nothing", "one of six", "two null"],
)
def test_every_missing_input_is_named(session, cooke, inputs, missing):
    _says(
        lambda: _operand(session, cooke, **inputs),
        _must(missing),
        CHECK_FIX,
    )


def test_a_wrong_name_is_told_with_what_is_missing(session, cooke):
    inputs = {k: v for k, v in AOI.items() if k != "wavelength"}

    _says(
        lambda: _operand(session, cooke, **inputs, wave=0.55),
        f"{_must('wavelength')} operands[0]: 'AOI' does not take wave; {AOI_TAKES}",
        CHECK_FIX,
    )


def test_an_unknown_input_given_as_null_is_refused(session, cooke):
    _says(
        lambda: _operand(session, cooke, **AOI, colour=None),
        f"operands[0]: 'AOI' does not take colour; {AOI_TAKES}",
        CHECK_FIX,
    )


def test_inputs_in_input_data_are_told_to_go_in_the_row(session, cooke):
    _says(
        lambda: _operand(session, cooke, input_data=AOI),
        f"{_must('surface_number, Hx, Hy, Px, Py, wavelength')} operands[0]: "
        f"'AOI' does not take input_data; {AOI_TAKES}",
        ROW_FIX,
    )


def test_a_complete_row_is_taken(session, cooke):
    answer = _operand(session, cooke, **AOI, position=None)

    assert answer["ready"] is True


@pytest.mark.parametrize("key", ["colour", "input_data"])
def test_an_operand_without_inputs(session, cooke, key):
    _says(
        lambda: _operand(session, cooke, "f2", **{key: 1}),
        f"operands[0]: 'f2' does not take {key}; it takes no inputs.",
        CHECK_FIX,
    )


def test_every_unknown_input_is_named_in_the_rows_order(session, cooke):
    _says(
        lambda: _operand(
            session, cooke, "rms_spot_size", **SPOT_INPUTS, zeta=1, alpha=2
        ),
        "operands[0]: 'rms_spot_size' does not take zeta, alpha; it takes "
        "surface_number, Hx, Hy, num_rays, wavelength, distribution, nan_policy.",
        CHECK_FIX,
    )


def test_input_data_beside_a_complete_row(session, cooke):
    _says(
        lambda: _operand(session, cooke, **AOI, colour=1, input_data={}),
        f"operands[0]: 'AOI' does not take colour, input_data; {AOI_TAKES}",
        ROW_FIX,
    )


def test_a_key_that_is_no_text_is_named_as_text(session, cooke):
    row = {"name": "f2", "target": 50.0, 1: 2}

    _says(
        lambda: _dry(session, cooke, operands=[row]),
        "operands[0]: 'f2' does not take 1; it takes no inputs.",
    )


SPOT_INPUTS = {
    "surface_number": -1,
    "Hx": 0.0,
    "Hy": 0.0,
    "num_rays": 3,
    "wavelength": 0.55,
}


@pytest.mark.parametrize(
    "optional", [{}, {"distribution": None}], ids=["left out", "null"]
)
def test_an_optional_input_is_not_asked_for(session, cooke, optional):
    answer = _operand(session, cooke, "rms_spot_size", **SPOT_INPUTS, **optional)

    assert answer["ready"] is True


def test_only_the_required_inputs_are_named(session, cooke):
    _says(
        lambda: _operand(session, cooke, "rms_spot_size"),
        _must("surface_number, Hx, Hy, num_rays, wavelength", "rms_spot_size"),
    )


def test_position_is_a_key_of_the_row_on_a_zoom(session):
    handle = _zoom(session)

    answer = _operand(session, handle, "f2", position=1)

    assert answer["ready"] is True


def test_an_operand_with_any_keyword(session, cooke, monkeypatch):
    seen = []

    def any_inputs(optic, surface_number, **kwargs):
        seen.append(kwargs)
        return np.asarray(float(len(kwargs)))

    monkeypatch.setitem(operand_registry._registry, "test_any", any_inputs)

    _says(
        lambda: _operand(session, cooke, "test_any", colour=1),
        _must("surface_number", "test_any"),
    )
    answer = _operand(
        session, cooke, "test_any", surface_number=1, colour=1, shade=None
    )
    assert answer["gates"]
    # the null is not handed to the operand
    assert seen and all(kwargs == {"colour": 1} for kwargs in seen)


def test_an_input_no_keyword_reaches_is_unknown(session, cooke, monkeypatch):
    def fixed(optic, hidden=1, /, *, need):
        return np.asarray(0.0)

    monkeypatch.setitem(operand_registry._registry, "test_fixed", fixed)

    _says(
        lambda: _operand(session, cooke, "test_fixed", hidden=None),
        f"{_must('need', 'test_fixed')} operands[0]: 'test_fixed' does not take "
        "hidden; it takes need.",
    )


# -- over MCP -----------------------------------------------------------------


def test_the_four_over_mcp(tmp_path, monkeypatch):
    # a clock that moves 6 s at each reading: no two answers have the same minutes
    monkeypatch.setattr(
        "optivibe_optiland.server._clock", itertools.count(0, 6).__next__
    )

    async def run():
        server = create_server(tmp_path)

        async def call(tool, **args):
            result = await server.call_tool(tool, args)
            return result.structured_content

        handle = (await call("load_lens", sample="CookeTriplet"))["handle"]
        dry = {"handle": handle, "dry_run": True, "default_merit": SPOT}

        named = await call(
            "optimize",
            variables=[{"type": "radius", "surface_number": 1}],
            floors={"min_center_glass_mm": 1.0},
            **dry,
        )
        plain = await call(
            "optimize",
            variables=RADIUS,
            floors={"min_center_glass": 1.0},
            **dry,
        )
        # the minutes since the server started differ from call to call
        assert named.pop("server_minutes") < plain.pop("server_minutes")
        assert named == plain

        changed = await call("set_surface", handle=handle, index=1, material=["air"])
        assert changed["changed"]["material"] == "Air"

        with pytest.raises(ToolError) as refused:
            await call(
                "optimize",
                variables=RADIUS,
                operands=[{"name": "AOI", "target": 0.0}],
                **dry,
            )
        assert _must("surface_number, Hx, Hy, Px, Py, wavelength") in str(refused.value)

    asyncio.run(run())
