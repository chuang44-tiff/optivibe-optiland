"""Every build of a tolerance run has all the errors that were drawn for it.

The lens state of these tests is one row of numbers, per surface behind the object its
vertex, the three columns of its rotation, two sags and three indices. The size of a
change is the root of the sum of squares over the whole row.

The mutations these catch: Optiland's index or Abbe type in place of ours; the errors
applied in Optiland's order; a sort that looks at the first or the last element only, at
the list given in place of Optiland's list by phase, or that sorts when nothing is lost;
only the first position of a zoom handled; an offset counted twice; and for the list
that gives one error twice: the refusal in a helper the other tools share, before the
other refusals, on rows only, on what a row replaced, or without the axis.
"""

from __future__ import annotations

import copy
import itertools
import math
import time
from types import SimpleNamespace

import numpy as np
import optiland.backend as be
import pytest
from optiland.materials.offset import OffsetMaterial
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import Tolerancing as OptilandTolerancing
from optiland.tolerancing.registry import tolerance_registry
from optiland.tolerancing.types.element import ElementTiltTolerance
from optiland.tolerancing.types.material import MaterialTolerance
from optiland.tolerancing.types.surface import (
    SurfaceDecenterTolerance,
    SurfaceTiltTolerance,
)

from optivibe_optiland.design import numpy_backend, tolerance
from optivibe_optiland.session import DesignSession

S1 = {"surface_number": 1}
ELEMENT = {"first": 1, "last": 2}
GROUP = {"first": 1, "last": 4}


def _row(kind, limit, where, **more):
    return {"type": kind, "limit": limit, **where, **more}


def _kinds():
    """One row of every tolerance the tools take, by a name of its own."""
    rows = {
        "radius": _row("radius", 0.0005, S1),
        "fringes": _row("fringes", 0.05, S1),
        "conic": _row("conic", 0.001, S1),
        "irregularity": _row("irregularity", 0.02, S1),
        "index": _row("index", 0.00001, S1),
        "abbe": _row("abbe", 0.02, S1),
        "thickness 1": _row("thickness", 0.0005, S1),
        "thickness 2": _row("thickness", 0.0005, {"surface_number": 2}),
        "element_roll": _row("element_roll", 0.0005, ELEMENT),
        "group_roll": _row("element_roll", 0.0005, GROUP),
    }
    for axis in "xy":
        for kind in ("surface_decenter", "surface_tilt"):
            rows[f"{kind} {axis}"] = _row(kind, 0.0005, S1, axis=axis)
        for kind in ("element_decenter", "element_tilt"):
            rows[f"{kind} {axis}"] = _row(kind, 0.0005, ELEMENT, axis=axis)
            group = kind.replace("element", "group")
            rows[f"{group} {axis}"] = _row(kind, 0.0005, GROUP, axis=axis)
    return rows


KINDS = _kinds()


def _adds(name):
    """Whether a tolerance given twice is there twice."""
    return KINDS[name]["type"] == "irregularity" or name.startswith(
        ("element", "group")
    )


PAIRS = [
    (a, b)
    for a, b in itertools.combinations_with_replacement(KINDS, 2)
    if (a != b or _adds(a)) and {a, b} != {"radius", "fringes"}
]


def _lens():
    """A triplet whose surface 1 is off the axis, so that a roll moves its vertex."""
    lens = CookeTriplet()
    lens.surfaces[1].geometry.cs.x = 1.0
    return lens


def _second(lens):
    """The second position of a zoom of ``lens``."""
    second = copy.deepcopy(lens)
    gap = float(np.ravel(be.to_numpy(second.surfaces.get_thickness(2)))[0])
    second.updater.set_thickness(gap + 0.3, 2)
    return second


def _number(value):
    return float(np.ravel(be.to_numpy(value))[0])


def _state(lens):
    row = []
    for surface in list(lens.surfaces)[1:]:
        cs, geometry = surface.geometry.cs, surface.geometry
        row += [_number(cs.x), _number(cs.y), _number(cs.z)]
        row += np.ravel(be.to_numpy(cs.get_rotation_matrix())).tolist()
        row += [_number(geometry.sag(2.0, 0.5)), _number(geometry.sag(1.0, 3.0))]
        row += [_number(surface.material_post.n(w)) for w in (0.486, 0.55, 0.656)]
    return np.array(row)


def _change(rows, zoomed=False, lens=_lens):
    """Apply every row at its upper limit through ``_build``; return the change.

    It has one row per position, a plain lens one. After ``reset`` the state of every
    position is what it was and every glass is the object it was.
    """
    lenses = [lens()]
    keywords = {}
    if zoomed:
        lenses.append(_second(lenses[0]))
        keywords = {"positions": lenses, "names": ["a", "b"]}
    before = [_state(seen) for seen in lenses]
    glasses = [[s.material_post for s in seen.surfaces] for seen in lenses]
    built = tolerance._build(lenses[0], rows, [], "none", None, None, None, **keywords)
    for perturbation in built.ordered_perturbations():
        perturbation.apply_value(perturbation.plus)
    changed = np.array([_state(s) - b for s, b in zip(lenses, before, strict=True)])
    built.reset()
    for seen, state, own in zip(lenses, before, glasses, strict=True):
        assert np.array_equal(_state(seen), state), rows
        assert all(
            surface.material_post is glass
            for surface, glass in zip(seen.surfaces, own, strict=True)
        ), rows
    return changed


def _lost(rows, alone, zoomed=False, lens=_lens):
    """How much of the smallest error is missing or doubled with all of ``rows``.

    It is that of the position where it is most.
    """
    both = _change(rows, zoomed, lens)
    smallest = np.min([np.linalg.norm(one, axis=1) for one in alone], axis=0)
    return float(np.max(np.linalg.norm(both - sum(alone), axis=1) / smallest))


def _losing(pairs, zoomed=False):
    """The pairs, in their order, of which more than 1 % of one error is wrong."""
    alone = {
        name: _change([KINDS[name]], zoomed)
        for name in {n for pair in pairs for n in pair}
    }
    assert all(np.linalg.norm(one) > 0 for one in alone.values())
    out = []
    for a, b in pairs:
        for first, second in ((a, b), (b, a)):
            part = _lost([KINDS[first], KINDS[second]], [alone[a], alone[b]], zoomed)
            if part > 0.01:
                out.append((first, second, round(part, 3)))
    return out


def test_every_pair_of_errors_is_in_the_build_in_both_orders():
    """Of a pair that adds, what is wrong stays far under 1 % of the smaller error.

    A pair of which one error is lost is far over it.
    """
    assert {row["type"] for row in KINDS.values()} == set(tolerance_registry.names())
    assert _losing(PAIRS) == []


def _three():
    """Element 1-2, group 1-4 and an error of one surface of the group.

    Surface 1 is the first of both, 2 the last of the element, 3 only in the group
    and 4 the last of the group.
    """
    cases = []
    for surface, axis, number in itertools.product(
        ("surface_decenter", "surface_tilt"), "xy", (1, 2, 3, 4)
    ):
        move = surface.replace("surface", "element")
        case = pytest.param(
            [
                _row(move, 0.0005, ELEMENT, axis=axis),
                _row(move, 0.0005, GROUP, axis=axis),
                _row(surface, 0.0005, {"surface_number": number}, axis=axis),
            ],
            id=f"{surface} {axis} S{number}",
        )
        cases.append(case)
    return cases


@pytest.mark.parametrize("rows", _three())
def test_three_errors_are_in_the_build_in_all_orders(rows):
    alone = [_change([row]) for row in rows]
    parts = [_lost(list(order), alone) for order in itertools.permutations(rows)]
    assert max(parts) <= 0.01, parts


def test_element_moves_come_last_and_the_phases_stay():
    rows = [
        KINDS["element_tilt x"],
        KINDS["surface_tilt x"],
        KINDS["irregularity"],
        KINDS["thickness 1"],
        KINDS["index"],
    ]
    built = tolerance._build(_lens(), rows, [], "none", None, None, None)

    assert [p.label for p in built.ordered_perturbations()] == [
        "Thickness S1",
        "Index S1",
        "Irregularity S1",
        "Tilt X S1",
        "Element Tilt X S1-2",
    ]
    assert [p.label for p in built.perturbations][0] == "Element Tilt X S1-2"


@pytest.mark.parametrize(
    "pair",
    [
        ("index", "abbe"),
        ("surface_decenter x", "element_decenter x"),
        ("surface_tilt y", "element_tilt y"),
        ("surface_decenter y", "element_tilt x"),
        ("surface_tilt x", "group_tilt x"),
    ],
    ids=" + ".join,
)
def test_both_positions_of_a_zoom_have_every_error(pair):
    assert _losing([pair], zoomed=True) == []


# --- the trials of a run against lenses built by hand -------------------------------

OPERAND = {"type": "rms_wavefront", "Hx": 0.0, "Hy": 1.0, "num_rays": 6}
BOTH_OFFSETS = [_row("index", 0.001, S1), _row("abbe", 0.5, S1)]
ROWS = [_row("element_tilt", 0.1, ELEMENT, axis="x"), *BOTH_OFFSETS]
TABLE = {"surface_tilt": {"limit": 0.05}}


def _by_hand(lens, trial):
    """The value of one trial: one glass, the surfaces first, then the element."""
    lens = copy.deepcopy(lens)
    glass = OffsetMaterial(
        lens.surfaces[1].material_post,
        delta_nd=trial["Index S1"],
        delta_vd=trial["Abbe S1"],
    )
    lens.updater.set_material(glass, 1)
    for surface in (1, 2):
        cs = lens.surfaces[surface].geometry.cs
        cs.rx = cs.rx + math.radians(trial[f"Tilt X S{surface}"])
        cs.ry = cs.ry + math.radians(trial[f"Tilt Y S{surface}"])
    ElementTiltTolerance(lens, 1, 2, "x").apply(trial["Element Tilt X S1-2"])
    return tolerance.nominal_values(lens, [OPERAND], "quick_focus")[0]


def _monte_carlo(rows, table, table_surfaces=None, trials=3):
    return tolerance.run_monte_carlo(
        CookeTriplet(),
        rows,
        [OPERAND],
        trials,
        3,
        3,
        None,
        "quick_focus",
        True,
        table=table,
        table_surfaces=table_surfaces,
        cancel_token=SimpleNamespace(cancelled=False),
        deadline=math.inf,
        clock=time.monotonic,
    )


def test_every_trial_is_the_lens_built_by_hand():
    result = _monte_carlo(ROWS, TABLE, [1, 2])

    assert result["trials_run"] == 3
    for trial in result["trials"]:
        value = _by_hand(CookeTriplet(), trial)
        assert trial[result["operands"][0]] == pytest.approx(value, rel=1e-9)


def test_the_order_of_the_rows_changes_no_trial():
    surfaces = [
        _row("surface_tilt", 0.05, S1, axis="x"),
        _row("surface_decenter", 0.05, {"surface_number": 3}, axis="y"),
    ]
    elements = [
        _row("element_tilt", 0.05, ELEMENT, axis="x"),
        _row("element_decenter", 0.05, GROUP, axis="y"),
    ]
    one = _monte_carlo(surfaces + elements, None)
    other = _monte_carlo(elements + surfaces, None)

    # the keys of a trial may stand in another order
    assert one["trials"] == other["trials"]
    labels = [entry["tolerance"] for entry in one["tolerances"]]
    turned = [entry["tolerance"] for entry in other["tolerances"]]
    assert turned == labels[2:] + labels[:2]


# --- the numbers that were right stay -----------------------------------------------

AS_BEFORE = {
    "index alone": [BOTH_OFFSETS[0]],
    "abbe alone": [BOTH_OFFSETS[1]],
    "surfaces then element": [
        KINDS["surface_tilt x"],
        KINDS["surface_tilt y"],
        KINDS["element_tilt x"],
    ],
    "element before the surfaces of another": [
        KINDS["element_tilt x"],
        _row("surface_tilt", 0.0005, {"surface_number": 3}, axis="x"),
        _row("surface_decenter", 0.0005, {"surface_number": 5}, axis="y"),
    ],
}
FULL_TABLE = {
    "radius": 0.05,
    "fringes": 1.0,
    "conic": 0.001,
    "irregularity": 0.2,
    "surface_decenter": 0.02,
    "surface_tilt": 0.02,
    "thickness": 0.02,
    "element_decenter": 0.02,
    "element_tilt": 0.02,
    "element_roll": 0.02,
    "index": 0.001,
}


def _two_trials(tolerancing_class, rows, table):
    """The draws, labels and lens state of two trials, as a run makes them."""
    tolerancing = tolerancing_class(_lens())
    for row in rows:
        keywords = {key: value for key, value in row.items() if key != "type"}
        tolerancing.add_tolerance(row["type"], **keywords)
    if table:
        tolerancing.add_default_tolerances(table)
    out = []
    for child in np.random.SeedSequence(5).spawn(2):
        rng = np.random.default_rng(child)
        tolerancing.reset()
        for perturbation in tolerancing.ordered_perturbations():
            perturbation.apply(rng)
        draws = [(p.label, p.value) for p in tolerancing.perturbations]
        out.append((draws, _state(tolerancing.optic).tobytes()))
    tolerancing.reset()
    return out


@pytest.mark.parametrize(
    ("rows", "table"),
    [*((rows, None) for rows in AS_BEFORE.values()), ([], FULL_TABLE)],
    ids=[*AS_BEFORE, "full table"],
)
def test_a_list_that_was_right_gives_the_same_bits(rows, table):
    ours = _two_trials(tolerance.Tolerancing, rows, table)

    assert ours == _two_trials(OptilandTolerancing, rows, table)


def test_index_and_abbe_of_one_glass_draw_as_before():
    ours = _two_trials(tolerance.Tolerancing, BOTH_OFFSETS, None)
    theirs = _two_trials(OptilandTolerancing, BOTH_OFFSETS, None)

    assert [draws for draws, _ in ours] == [draws for draws, _ in theirs]


# --- types of Optiland that add to what is there ------------------------------------


def _adding(self, delta):
    """A surface error that adds to what is there."""
    if getattr(self, "_before", None) is None:
        self._before = self.variable.value
    self.variable.update(self._before + self.scale * delta)


def _taking_back(self):
    if getattr(self, "_before", None) is not None:
        self.variable.update(self._before)
        self._before = None


def _keeping(self, delta):
    """A material error that keeps the other offset."""
    now = self.surface.material_post
    offsets = {"delta_nd": 0.0, "delta_vd": 0.0}
    if isinstance(now, OffsetMaterial) and now.material is self.nominal:
        offsets = {"delta_nd": now.delta_nd, "delta_vd": now.delta_vd}
    offsets[self.offset] = delta
    material = self.nominal
    if any(offsets.values()):
        material = OffsetMaterial(self.nominal, **offsets)
    self.optic.updater.set_material(material, self.surface_number)


def test_types_that_add_by_themselves_double_no_error(monkeypatch):
    monkeypatch.setattr(MaterialTolerance, "apply", _keeping)
    monkeypatch.setattr(MaterialTolerance, "reset", lambda self: _keeping(self, 0.0))
    for surface in (SurfaceDecenterTolerance, SurfaceTiltTolerance):
        monkeypatch.setattr(surface, "apply", _adding)
        monkeypatch.setattr(surface, "reset", _taking_back)
    surfaces = [name for name in KINDS if name.startswith("surface")]
    moves = [name for name in KINDS if name.startswith(("element", "group"))]

    assert _losing([("index", "abbe"), *itertools.product(surfaces, moves)]) == []


# --- one error given twice ----------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def cooke(session):
    return session.load_lens(sample="CookeTriplet")["handle"]


def _tool_row(kind, surface=1, **more):
    return {"type": kind, "surface": surface, "limit": 0.01, **more}


def _run(session, handle, **kwargs):
    kwargs.setdefault("operands", [{"type": "rms_wavefront", "Hx": 0, "Hy": 0}])
    kwargs.setdefault("trials", 1)
    return session.tolerance_monte_carlo(handle, **kwargs)


@pytest.fixture
def events(session, monkeypatch):
    log = []
    monkeypatch.setattr(session, "_watch_run", lambda *event: log.append(event))
    return log


def _refused(session, handle, events, **kwargs):
    before = session._get(handle).to_dict()
    with pytest.raises(ValueError) as info:
        _run(session, handle, **kwargs)
    assert events == []
    assert str(session._get(handle).to_dict()) == str(before)
    return str(info.value)


RADIUS, FRINGES = _tool_row("radius"), _tool_row("fringes")
ONE_OUT = "take one out"
OUT_OF_THE_TABLE = "table_surfaces"


@pytest.mark.parametrize(
    ("rows", "table", "first", "second", "way_out"),
    [
        ([RADIUS, FRINGES], None, "tolerances[0]", "tolerances[1]", ONE_OUT),
        ([RADIUS], "fringes", "tolerances[0]", "table.fringes", OUT_OF_THE_TABLE),
        ([FRINGES], "radius", "tolerances[0]", "table.radius", OUT_OF_THE_TABLE),
        ([], "radius fringes", "table.radius", "table.fringes", ONE_OUT),
    ],
    ids=["two rows", "radius row", "fringes row", "table alone"],
)
def test_radius_and_fringes_of_one_surface_are_refused(
    session, cooke, events, rows, table, first, second, way_out
):
    entries = None if table is None else dict.fromkeys(table.split(), 0.01)

    said = _refused(session, cooke, events, tolerances=rows or None, table=entries)

    assert said.startswith("[bad_input]")
    for part in (first, second, "radius", "fringes", "surface 1", way_out):
        assert part in said, said
    assert "only one of them" in said
    if way_out == ONE_OUT:
        assert OUT_OF_THE_TABLE not in said


@pytest.mark.parametrize(
    "row",
    [
        RADIUS,
        FRINGES,
        _tool_row("conic"),
        _tool_row("thickness"),
        _tool_row("index"),
        _tool_row("abbe"),
        _tool_row("surface_decenter", axis="x"),
        _tool_row("surface_tilt", axis="y"),
    ],
    ids=lambda row: row["type"],
)
def test_one_kind_given_twice_is_refused(session, cooke, events, row):
    rows = [_tool_row("irregularity"), row, dict(row, limit=0.02)]

    said = _refused(session, cooke, events, tolerances=rows)

    assert said.startswith("[bad_input]")
    for part in ("tolerances[1]", "tolerances[2]", row["type"], "surface 1", ONE_OUT):
        assert part in said, said
    assert "more" not in said


@pytest.mark.parametrize(
    ("rows", "table", "counted"),
    [
        ([RADIUS, RADIUS, FRINGES], None, "(1 more such clash)"),
        ([], {"radius": 0.01, "fringes": 0.01}, "(5 more such clashes)"),
    ],
    ids=["three on one surface", "table alone"],
)
def test_every_further_error_is_counted(session, cooke, events, rows, table, counted):
    said = _refused(session, cooke, events, tolerances=rows or None, table=table)

    assert counted in said, said


def test_the_first_clash_is_named_and_the_others_counted(session, cooke, events):
    conic = _tool_row("conic", 2)
    rows = [RADIUS, conic, conic, FRINGES]

    said = _refused(session, cooke, events, tolerances=rows)

    assert "tolerances[0]" in said and "tolerances[3]" in said, said
    assert "tolerances[1]" not in said and "(1 more such clash)" in said, said


@pytest.mark.parametrize(
    ("code", "change"),
    [
        ("out_of_range", {"trials": 0}),
        ("out_of_range", {"table": {"thickness": 0.01}, "table_surfaces": [6]}),
        (
            "out_of_range",
            {"tolerances": [RADIUS] * 201, "table": {"thickness": 0.01}},
        ),
        ("unsupported_system", {}),
    ],
    ids=["trials", "table places nothing", "too many", "folded"],
)
def test_the_other_refusals_come_first(session, cooke, events, code, change):
    if code == "unsupported_system":
        # the image plane turned out of the beam makes a folded lens
        session._get(cooke).surfaces[-1].geometry.cs.rx = be.array(math.radians(20))
    kwargs = {"tolerances": [RADIUS, FRINGES], **change}

    said = _refused(session, cooke, events, **kwargs)

    assert said.startswith(f"[{code}]"), said


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tolerances": [_tool_row("irregularity")] * 2},
        {"tolerances": [_row("element_roll", 1, ELEMENT)] * 2},
        {
            "tolerances": [
                _tool_row("surface_decenter", axis="x"),
                _tool_row("surface_decenter", axis="y"),
            ]
        },
        {"tolerances": [FRINGES], "table": {"fringes": 1}},
        {"tolerances": [RADIUS], "table": {"fringes": 1}, "table_surfaces": [2]},
    ],
    ids=["irregularity", "element", "two axes", "row replaces", "kept out"],
)
def test_what_adds_or_is_replaced_is_allowed(session, cooke, kwargs):
    assert _run(session, cooke, **kwargs)["trials_run"] == 1


def test_a_flat_surface_has_no_radius_to_clash_with(session, cooke):
    session._get(cooke).updater.set_radius(be.inf, 2)
    rows = [_tool_row("fringes", 2)]

    result = _run(session, cooke, tolerances=rows, table={"radius": 0.01})

    assert result["trials_run"] == 1


@pytest.mark.parametrize("size", [0.0, math.nan])
def test_a_stored_size_is_not_read_while_looking_for_clashes(session, cooke, size):
    """Mutation: the copy keeps its stored sizes."""
    session._get(cooke).surfaces[3].semi_aperture = size

    assert _run(session, cooke, table={"fringes": 1})["trials_run"] == 1


def test_the_other_tools_take_radius_and_fringes(session, cooke):
    operands = [{"type": "rms_wavefront", "Hx": 0, "Hy": 0}]
    swept, searched = [], []
    for rows in ([RADIUS, FRINGES], [RADIUS], [FRINGES]):
        swept.append(
            session.tolerance_sensitivity(cooke, operands, tolerances=rows)["rows"]
        )
        searched.append(
            session.tolerance_inverse(
                cooke, operands, [0.1], tolerances=rows, max_seconds=60
            )["rows"]
        )

    assert swept[0] == swept[1] + swept[2]
    assert searched[0] == searched[1] + searched[2]


def test_a_trial_under_torch_is_the_lens_built_by_hand(session, cooke):
    pytest.importorskip("torch")
    rows = [
        {"type": "element_tilt", "first": 1, "last": 2, "axis": "x", "limit": 0.1},
        _tool_row("index", limit=0.001),
        _tool_row("abbe", limit=0.5),
    ]
    be.set_backend("torch")
    try:
        result = _run(
            session,
            cooke,
            tolerances=rows,
            table={"surface_tilt": 0.05},
            table_surfaces=[1, 2],
            operands=[OPERAND],
            trials=3,
            include_trials=True,
        )
        assert be.get_backend() == "torch"
    finally:
        be.set_backend("numpy")

    with numpy_backend():
        for trial in result["trials"]:
            value = _by_hand(session._get(cooke), trial)
            assert trial[result["operands"][0]] == pytest.approx(value, rel=1e-9)


def _saved_with_offsets():
    """A triplet whose first glass has offsets of its own, saved and loaded again."""
    lens = CookeTriplet()
    glass = OffsetMaterial(lens.surfaces[1].material_post, 0.001, 0.5)
    lens.updater.set_material(glass, 1)
    return Optic.from_dict(lens.to_dict())


def test_a_glass_that_has_offsets_already_takes_both_errors():
    assert isinstance(_saved_with_offsets().surfaces[1].material_post, OffsetMaterial)
    rows = [_row("index", 0.00001, S1), _row("abbe", 0.02, S1)]
    alone = [_change([row], lens=_saved_with_offsets) for row in rows]
    assert all(np.linalg.norm(one) > 0 for one in alone)

    for order in (rows, rows[::-1]):
        assert _lost(order, alone, lens=_saved_with_offsets) <= 0.01


def _picked_up():
    """A triplet whose third glass and last radius follow surface 1."""
    lens = CookeTriplet()
    lens.pickups.add(1, "surfaces.surfaces[i].material_post", 5)
    lens.pickups.add(1, "radius", 6, scale=-1)
    return lens


def test_a_follower_of_a_pickup_has_every_error_too():
    follower = {"surface_number": 5}
    rows = [
        _row("index", 0.00001, S1),
        _row("abbe", 0.02, S1),
        _row("index", 0.00001, follower),
        _row("abbe", 0.02, follower),
        _row("radius", 0.0005, S1),
        _row("radius", 0.0005, {"surface_number": 6}),
    ]
    alone = [_change([row], lens=_picked_up) for row in rows]

    assert _lost(rows, alone, lens=_picked_up) <= 0.01
