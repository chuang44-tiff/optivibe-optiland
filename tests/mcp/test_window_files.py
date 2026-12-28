"""load_lens reads the zoom of a file the window saved with its table of positions.

The files are built by hand: the lens of test_zoom at one row of the table, with
the ``gui`` part beside it. The mutations these catch are named in each test.
"""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from optiland.fileio.optiland_handler import OptilandEncoder  # noqa: E402
from optiland.materials import Material  # noqa: E402

from optivibe_optiland import server as srv  # noqa: E402
from optivibe_optiland import session as ses  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from test_watch_events import _await, _linked, _only  # noqa: E402
from test_zoom import GAPS, NAMES, _base, _bytes, _positions, _zoom  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

KEPT = (
    "The file is unchanged; save under another name to keep its links. The other "
    "positions here differ from the first in the gaps of the table only."
)
CLAUSE = (
    "A ``.json`` file the window saved with its table of positions, or a file of "
    "``trail/``, loads as a zoom too; a ``zoom_not_taken`` warning says when only "
    "one position was loaded."
)


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _lens(gaps=None, prepare=None):
    """The three-group lens with those gaps, as the window holds a position."""
    lens = _base()
    if prepare is not None:
        prepare(lens)
    for surface, value in (gaps or {2: 8.0, 4: 17.0}).items():
        lens.updater.set_thickness(value, surface)
    lens.updater.update()
    return lens


def _section(rows=GAPS, surfaces=(2, 4), active=0, names=NAMES, **changed):
    return {
        "schema": 1,
        "names": list(names),
        "surfaces": list(surfaces),
        "gaps": [list(row) for row in rows],
        "active": active,
        "fits": True,
        **changed,
    }


def _write(tmp_path, lens, gui, name="w.json") -> str:
    data = lens.to_dict()
    if gui is not _NO_GUI:
        data["gui"] = gui
    (tmp_path / name).write_text(
        json.dumps(data, cls=OptilandEncoder), encoding="utf-8"
    )
    return name


_NO_GUI = object()


def _ours(section):
    return {"schema": 1, "multi_configuration": section}


def _load(session, tmp_path, name="w.json"):
    """load_lens, which answers strict JSON and leaves the file as it was."""
    before = (tmp_path / name).read_bytes()
    result = session.load_lens(path=name)
    json.dumps(result, allow_nan=False)
    assert (tmp_path / name).read_bytes() == before
    return result


def _window_file(
    tmp_path, rows=GAPS, surfaces=(2, 4), active=0, prepare=None, name="w.json"
):
    """The file the window saves with position ``active`` on screen."""
    gaps = dict(zip(surfaces, rows[active], strict=True))
    section = _section(rows, surfaces, active, NAMES[: len(rows)])
    return _write(tmp_path, _lens(gaps, prepare), _ours(section), name)


def _table(session, handle):
    return [
        [row["gaps"][str(s)] for s in session._zooms[handle].surfaces]
        for row in session.describe_lens(handle)["zoom"]
    ]


def _kinds(warns):
    return [text.split(":")[0] for text in warns]


def _not_taken(count, reason):
    return (
        f"zoom_not_taken: the file holds a table of {count}positions, and only the "
        f"lens it stands at was loaded ({reason}). Saving over the file loses the "
        "other positions. Tell the user."
    )


def test_the_same_zoom_whatever_position_was_open(session, tmp_path):
    """Mutation: the table made from the lens as it stands."""
    handles = []
    for active in (0, 2):
        _window_file(tmp_path, active=active, name=f"{active}.json")
        result = _load(session, tmp_path, f"{active}.json")
        assert set(result) == {"handle", "num_surfaces", "zoom_positions", "warnings"}
        assert result["zoom_positions"] == 3 and result["num_surfaces"] == 9
        assert "zoom_not_taken" not in _kinds(result["warnings"])
        handles.append(result["handle"])
    first, second = handles
    assert _table(session, first) == [list(row) for row in GAPS]
    assert session._zooms[first] == session._zooms[second]
    assert session._zooms[first].names == NAMES
    assert _bytes(session._get(first)) == _bytes(session._get(second))


def _pickup_outside(lens):
    lens.pickups.add(2, "thickness", 5, scale=0.1, offset=0.4)


def test_links_are_taken_off_at_the_first_position(session, tmp_path):
    """Mutation: the links taken off before the row is applied."""
    handles = []
    for active in (0, 2):
        _window_file(
            tmp_path, active=active, prepare=_pickup_outside, name=f"{active}.json"
        )
        result = _load(session, tmp_path, f"{active}.json")
        assert result["zoom_positions"] == 3
        fixed = [w for w in result["warnings"] if w.startswith("links_fixed:")]
        assert len(fixed) == 1
        assert "stays as it is in the first position of the file," in fixed[0]
        assert f" {KEPT} Tell the user." in fixed[0]
        handles.append(result["handle"])
    first, second = (session._get(handle) for handle in handles)
    assert _bytes(first) == _bytes(second)
    assert float(first.surfaces[5].thickness) == pytest.approx(1.2)
    assert not len(first.pickups)
    saved = session.save_lens(handles[0], "0.json", overwrite=True)
    assert saved["warnings"][0].startswith("links_lost:")


def test_a_file_without_links_clears_the_links_of_its_path(session, tmp_path):
    """Mutation: no ``discard``."""
    _window_file(tmp_path, prepare=_pickup_outside)
    assert "links_fixed" in _kinds(_load(session, tmp_path)["warnings"])
    _window_file(tmp_path)
    result = _load(session, tmp_path)
    assert "links_fixed" not in _kinds(result["warnings"])
    saved = session.save_lens(result["handle"], "w.json", overwrite=True)
    assert "links_lost" not in _kinds(saved["warnings"])


def _on_the_gap(lens):
    """Gap 4 copies gap 5 (1 mm) plus 16 mm: 17 mm, row 0 or row 1."""
    lens.pickups.add(5, "thickness", 4, scale=1.0, offset=16.0)


def _inside(lens):
    lens.pickups.add(2, "thickness", 4, scale=1.0, offset=0.0)


def _height_solve(lens):
    """Hold the paraxial height on surface 5 as it is with gap 4 at 17 mm."""
    lens.updater.set_thickness(17.0, 4)
    height = float(lens.paraxial.marginal_ray()[0][5].ravel()[0])
    lens.solves.add("marginal_ray_height", 5, height)


@pytest.mark.parametrize(
    ("rows", "surfaces", "active", "prepare", "reason"),
    [
        pytest.param(
            [(17.0,), (13.0,)],
            (4,),
            0,
            _on_the_gap,
            "the gap after surface 4 is ",
            id="pickup on the gap, its value is row 0",
        ),
        pytest.param(
            [(13.0,), (17.0,)],
            (4,),
            1,
            _on_the_gap,
            "the gap after surface 4 is ",
            id="pickup on the gap, the rows exchanged",
        ),
        pytest.param(
            [(5.0, 5.0), (8.0, 9.0)],
            (2, 4),
            0,
            _inside,
            "the gap after surface 4 is ",
            id="pickup in the table, second row broken",
        ),
    ],
)
def test_a_link_against_the_table_is_refused_at_every_row(
    session, tmp_path, rows, surfaces, active, prepare, reason
):
    """Mutations: only row 0 looked at; no comparison after the links are off."""
    _window_file(tmp_path, rows, surfaces, active, prepare)
    result = _load(session, tmp_path)
    assert "zoom_positions" not in result and not session._zooms
    last = result["warnings"][-1]
    assert last.startswith(
        "zoom_not_taken: the file holds a table of 2 positions, and only the lens "
        f"it stands at was loaded ({reason}"
    ), last


@pytest.mark.parametrize(
    ("rows", "active", "position"),
    [([(17.0,), (13.0,)], 0, 1), ([(13.0,), (17.0,)], 1, 0)],
    ids=["position 1", "position 0"],
)
def test_a_height_solve_on_the_gap_is_refused(
    session, tmp_path, rows, active, position
):
    """Mutation: position 0 not compared after the links are off."""
    _window_file(tmp_path, rows, (4,), active, _height_solve)
    result = _load(session, tmp_path)
    assert "zoom_positions" not in result and not session._zooms
    assert result["warnings"][-1] == _not_taken(
        "2 ", f"the gap after surface 4 does not hold at position {position}"
    )


def test_a_pickup_that_agrees_with_every_row_is_taken(session, tmp_path):
    _window_file(tmp_path, [(5.0, 5.0), (8.0, 8.0)], prepare=_inside)
    result = _load(session, tmp_path)
    assert result["zoom_positions"] == 2
    assert _table(session, result["handle"]) == [[5.0, 5.0], [8.0, 8.0]]
    assert "links_fixed" in _kinds(result["warnings"])


def test_the_last_gap_before_the_image_may_move(session, tmp_path):
    """Mutation: the last gap before the image refused."""
    rows = [(8.0, 50.0), (12.0, 45.0)]
    _window_file(tmp_path, rows, (2, 7))
    result = _load(session, tmp_path)
    assert result["zoom_positions"] == 2, result["warnings"]
    assert _table(session, result["handle"]) == [list(row) for row in rows]


@pytest.mark.parametrize(
    ("off", "taken"), [(5e-10, True), (2e-9, False)], ids=["5e-10", "2e-9"]
)
def test_how_far_the_lens_may_be_from_row_active(session, tmp_path, off, taken):
    """Mutations: the gaps compared exactly; compared to within 1 mm."""
    _write(tmp_path, _lens({2: 8.0 + off, 4: 17.0}), _ours(_section()))
    result = _load(session, tmp_path)
    assert ("zoom_positions" in result) is taken, result["warnings"]


@pytest.mark.parametrize("broken", ["glass_range_warnings", "_loose_glass_warnings"])
@pytest.mark.parametrize("linked", [True, False], ids=["linked", "plain"])
def test_a_warning_that_fails_stores_nothing(
    session, tmp_path, monkeypatch, linked, broken
):
    """Mutations: the lens stored before the warnings are made; the linked files
    changed before the lens is stored.
    """
    _window_file(tmp_path, prepare=_pickup_outside if linked else None)
    # a linked file would add the path, a plain one would take it away
    before = set() if linked else {session._resolve("w.json")}
    session._linked_files = set(before)

    def fail(lens):
        raise RuntimeError("no warning")

    monkeypatch.setattr(ses, broken, fail)
    with pytest.raises(RuntimeError, match="no warning"):
        session.load_lens(path="w.json")
    assert not session._lenses and not session._zooms
    assert session._linked_files == before


def test_the_trail_file_of_a_zoom_run_loads_as_the_zoom(session, tmp_path):
    """Mutation: the table of a file with ``optivibe_run`` not looked at."""
    handle = _zoom(session)
    before = session.describe_lens(handle)["zoom"]
    run = session.optimize(
        handle,
        [{"type": "thickness", "surface": 2, "position": 1}],
        [
            {
                "name": "center_thickness",
                "surface_number": 2,
                "position": 1,
                "target": before[1]["gaps"]["2"] + 2.0,
            }
        ],
        floors=None,
    )
    assert run["trail"] == "trail/001.json", run["warnings"]
    result = _load(session, tmp_path, run["trail"])
    assert result["zoom_positions"] == 3, result["warnings"]
    loaded = result["handle"]
    assert session._zooms[loaded] == session._zooms[handle]
    assert _table(session, loaded) == _table(session, handle)


def _refusal(positions) -> str:
    """What set_zoom says of ``positions`` on a plain lens, as the warning cuts it."""
    other = DesignSession(".")
    handle = other._store(_lens())["handle"]
    with pytest.raises(ValueError) as caught:
        other.set_zoom(handle, positions)
    return str(caught.value).split(" Fix: ")[0][:200]


def _by_position(rows, surfaces=(2, 4), names=NAMES):
    return [
        {"name": name, "gaps": {str(s): g for s, g in zip(surfaces, row, strict=True)}}
        for name, row in zip(names, rows, strict=False)
    ]


LONG_NAMES = ("w" * 33, "mid", "tele")
BELOW_0 = ((8.0, 17.0), (-1.0, 13.0), (20.0, 5.0))
SAME = ((8.0, 17.0), (12.0, 17.0), (20.0, 17.0))
GLASS = ((4.0,), (6.0,), (7.0,))
NEWER = "it comes from a newer version"
UNREADABLE = "it cannot be read"
CHANGED = "the surfaces were changed after it was made"


@pytest.mark.parametrize(
    ("section", "count", "reason"),
    [
        pytest.param(_section(schema=2), "3 ", NEWER, id="schema 2"),
        pytest.param(_section(schema=True), "3 ", UNREADABLE, id="schema True"),
        pytest.param(_section(schema=0), "3 ", UNREADABLE, id="schema 0"),
        pytest.param(
            _section(schema=2, fits=False), "3 ", NEWER, id="newer and not fitting"
        ),
        pytest.param(_section(fits=False), "3 ", CHANGED, id="fits False"),
        pytest.param(_section(fits=1), "3 ", UNREADABLE, id="fits 1"),
        pytest.param(_section(fits=0), "3 ", UNREADABLE, id="fits 0"),
        pytest.param(_section(fits=None), "3 ", UNREADABLE, id="fits None"),
        pytest.param(
            _section(names=NAMES) | {"names": 3},
            "",
            "names, surfaces and gaps are lists or tuples",
            id="names a number",
        ),
        pytest.param(
            _section(names=("wide",)),
            "",
            "a table has 2 to 8 configurations",
            id="one name",
        ),
        pytest.param(
            {k: v for k, v in _section().items() if k != "names"},
            "",
            UNREADABLE,
            id="no names",
        ),
        pytest.param(
            _section(rows=[(8.0, 17.0), (12.0,), (20.0, 5.0)]),
            "3 ",
            "a row of gaps has one value per surface",
            id="row too short",
        ),
        pytest.param(_section(active=True), "3 ", UNREADABLE, id="active True"),
        pytest.param(_section(active=-1), "3 ", UNREADABLE, id="active -1"),
        pytest.param(_section(active=3), "3 ", UNREADABLE, id="active past the end"),
        pytest.param(
            _section(surfaces=(2, 8)),
            "3 ",
            "every surface must lie between object and image",
            id="the image in the table",
        ),
        pytest.param(
            _section(active=1),
            "3 ",
            "its gaps are not those of the lens",
            id="lens not at row active",
        ),
        pytest.param(
            _section(rows=((8.0, 17.5), (12.0, 13.0), (20.0, 5.0))),
            "3 ",
            "its gaps are not those of the lens",
            id="second surface not at row active",
        ),
    ],
)
def test_a_table_that_is_not_taken(tmp_path, section, count, reason):
    """Mutation: the check left out."""
    _assert_not_taken(tmp_path, _lens(), section, count, reason)


@pytest.mark.parametrize(
    ("gaps", "section", "positions"),
    [
        pytest.param(
            None,
            _section(names=LONG_NAMES),
            _by_position(GAPS, names=LONG_NAMES),
            id="name of 33 letters",
        ),
        pytest.param(
            None,
            _section(rows=BELOW_0),
            _by_position(BELOW_0),
            id="gap below 0",
        ),
        pytest.param(
            None, _section(rows=SAME), _by_position(SAME), id="gap the same everywhere"
        ),
        pytest.param(
            {1: 4.0},
            _section(rows=GLASS, surfaces=(1,)),
            _by_position(GLASS, surfaces=(1,)),
            id="gap in glass",
        ),
    ],
)
def test_what_set_zoom_refuses_is_not_taken(tmp_path, gaps, section, positions):
    """Mutation: the refusal of set_zoom read as ``it cannot be read``."""
    reason = _refusal(positions)
    assert reason.startswith("[") and " Fix: " not in reason
    _assert_not_taken(tmp_path, _lens(gaps), section, "3 ", reason)


def test_the_text_of_an_error_is_cut(tmp_path, monkeypatch):
    """Mutations: no cut at 200 characters; no cut before the fix; cut at 200
    before the fix is cut off.
    """

    def refuse_long(*args):
        raise ValueError("[optic_refused] " + "y" * 150 + " Fix: " + "z" * 100)

    def refuse_longer(*args):
        raise ValueError("[optic_refused] " + "y" * 300)

    def refuse_across(*args):
        # " Fix: " starts at character 197 and ends after 200
        raise ValueError("[optic_refused] " + "y" * 181 + " Fix: " + "z" * 20)

    for call, reason in (
        (refuse_long, "[optic_refused] " + "y" * 150),
        (refuse_longer, "[optic_refused] " + "y" * 184),
        (refuse_across, "[optic_refused] " + "y" * 181),
    ):
        monkeypatch.setattr(ses, "_make_zoom", call)
        _assert_not_taken(tmp_path, _lens(), _section(), "3 ", reason)


def _assert_not_taken(tmp_path, lens, section, count, reason):
    """The lens is that of the file without its table, plus the one warning."""
    _write(tmp_path, lens, _ours(section))
    _write(tmp_path, lens, _NO_GUI, "plain.json")
    session, other = DesignSession(tmp_path), DesignSession(tmp_path)
    result = _load(session, tmp_path)
    plain = _load(other, tmp_path, "plain.json")
    assert result == {
        **plain,
        "warnings": [*plain["warnings"], _not_taken(count, reason)],
    }
    assert list(session._lenses) == [result["handle"]] and not session._zooms
    assert _bytes(session._get(result["handle"])) == _bytes(
        other._get(plain["handle"])
    )


@pytest.mark.parametrize("ours", [False, True], ids=["alone", "beside ours"])
@pytest.mark.parametrize(
    ("entries", "count"),
    [([{}] * 4, "4 "), ([{}], ""), (7, "")],
    ids=["four", "one", "no list"],
)
def test_optilands_own_table_is_not_read(tmp_path, ours, entries, count):
    """Mutation: our table asked first."""
    gui = {
        "schema": 1,
        "configurations": {"schema": 1, "configurations": entries},
        **({"multi_configuration": _section()} if ours else {}),
    }
    _write(tmp_path, _lens(), gui)
    session = DesignSession(tmp_path)
    result = _load(session, tmp_path)
    assert "zoom_positions" not in result and not session._zooms
    assert result["warnings"][-1] == _not_taken(
        count, "it is Optiland's own table, which this server does not read"
    )


@pytest.mark.parametrize(
    "gui",
    [
        None,
        [1],
        {"schema": 1, "multi_configuration": {"schema": 1}},
        {"schema": 1, "multi_configuration": {}},
        {"schema": 1, "multi_configuration": [1]},
        {"schema": 1, "configurations": {"schema": 1}},
        {"schema": 1, "configurations": {}},
        {"schema": 1, "configurations": [1]},
    ],
    ids=repr,
)
def test_a_file_without_a_table_answers_as_without_gui(tmp_path, gui):
    """Mutations: the warning whenever the key is there; ``gui`` taken for a dict."""
    lens = _lens()
    _write(tmp_path, lens, gui)
    _write(tmp_path, lens, _NO_GUI, "plain.json")
    result = _load(DesignSession(tmp_path), tmp_path)
    assert result == _load(DesignSession(tmp_path), tmp_path, "plain.json")


def _loose(lens):
    lens.surfaces[1].material_post = Material("n-bk")
    lens.wavelengths.add(3.0)


def test_the_order_of_the_warnings(session, tmp_path):
    """Mutations: links_fixed or the aiming out of its place; zoom_not_taken not
    last.
    """

    def linked(lens):
        _loose(lens)
        _pickup_outside(lens)

    _window_file(tmp_path, [(8.0, 17.0), (12.0, 17.5)], prepare=linked)
    result = _load(session, tmp_path)
    kinds = _kinds(result["warnings"])
    assert kinds == [
        "ray_aiming",
        "links_fixed",
        "track_moves",
        "stop_size",
        "loose_glass",
        "glass_range",
        "glass_range",
    ], result["warnings"]
    _write(tmp_path, _lens(prepare=_loose), _ours(_section(fits=False)), "no.json")
    result = _load(session, tmp_path, "no.json")
    assert _kinds(result["warnings"]) == [
        "ray_aiming",
        "loose_glass",
        "glass_range",
        "glass_range",
        "zoom_not_taken",
    ], result["warnings"]


def test_the_lens_event_has_the_table(tmp_path):
    """Mutation: the table not stored under the handle."""
    _window_file(tmp_path)
    session, viewer = _linked(tmp_path)
    try:
        session.load_lens(path="w.json")
        event = _only(_await(viewer, "load_lens"), "lens")[0]
        assert event["zoom"]["names"] == list(NAMES)
        assert event["zoom"]["surfaces"] == [2, 4]
        assert event["zoom"]["gaps"] == [list(row) for row in GAPS]
    finally:
        session.close()
        viewer.close()


def test_through_the_server(tmp_path):
    """Mutation: the sentence left out of the tool's description."""
    _window_file(tmp_path, active=2)
    server = srv.create_server(tmp_path)

    async def run():
        answer = await server.call_tool("load_lens", {"path": "w.json"})
        told = {t.name: t.description for t in await server.list_tools()}
        return answer.structured_content, told["load_lens"]

    result, description = asyncio.run(run())
    json.dumps(result, allow_nan=False)
    assert result["zoom_positions"] == len(_positions())
    assert CLAUSE in " ".join(description.split())
