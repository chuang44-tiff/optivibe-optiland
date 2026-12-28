"""evaluate and grade say when real ray aiming changes the result.

With the default (paraxial) aiming the rays of an off-axis field need not fill
the stop. The rows are measured once more on an aimed copy; values and verdicts
stay as they are, and one ``ray_aiming`` warning says what moved.

Most tests set the readings: a stand-in for ``measure`` answers by the aiming
of the lens it is given. The real runs take their numbers from two lenses of
their own.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

import optiland.backend as be  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optiland.raytrace.real_ray_tracer import RealRayTracer  # noqa: E402
from optiland.samples.objectives import CookeTriplet  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import FIELD_GRID, Criterion  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")

SAME_RAYS = "Every other ray-traced value of this lens uses the same rays."
SAME_METRICS = "Every other ray-traced metric of this lens uses the same rays."
SAME_BEAM = "The MTF is of the same beam and can move either way."
AIRY = 1.22 * 0.55 * 5.0  # um, the Cooke triplet with its F-number set to 5
WFE_METRICS = ["rms_wfe_waves", "rms_wfe_poly_waves"]


def _cure(mode="robust"):
    return (
        "To measure with the real stop, call set_system with only handle and "
        f'ray_aiming "{mode}".'
    )


def _warning(*parts, mode="robust"):
    return " ".join(["ray_aiming:", *parts, _cure(mode), "Tell the user."])


def _moved(name, before, after, unit="um", tail=SAME_RAYS):
    return (
        f"{name} is {before:.3g} {unit}, but {after:.3g} {unit} "
        f"({100 * (after - before) / before:+.0f} %) with rays aimed at the real "
        f"stop instead of the paraxial pupil. {tail}"
    )


def _not_compared(listed):
    return f"Not compared, iterative aiming gave no value: {listed}."


def _aiming(result):
    return [w for w in result["warnings"] if w.startswith("ray_aiming:")]


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


def _load(session, **kwargs):
    """Load a lens and set the paraxial aiming the warning is about."""
    result = session.load_lens(**kwargs)
    session._get(result["handle"]).ray_tracer.set_aiming("paraxial")
    return result


@pytest.fixture
def cooke(session):
    return _load(session, sample="CookeTriplet")["handle"]


def _readings(monkeypatch, table=(), unreliable=()):
    """Stand in for ``measure``; return the calls as (mode, criterion).

    ``table`` maps a criterion id, or ``(metric, field)``, to the values on the
    paraxial and on the aimed lens. Anything else reads 1.0 on both.
    """
    table = dict(table)
    calls = []

    def measure(lens, criterion, system, **kwargs):
        mode = lens.ray_tracer.ray_aiming_config["mode"]
        calls.append((mode, criterion))
        pair = table.get(
            criterion.id,
            table.get((criterion.metric, criterion.field_fraction), (1.0, 1.0)),
        )
        value = pair[mode != "paraxial"]
        return design_metrics.Measurement(
            value,
            "set",
            "" if value is not None else "set to no value",
            unreliable="set unreliable" if criterion.metric in unreliable else "",
        )

    monkeypatch.setattr(design_metrics, "measure", measure)
    monkeypatch.setattr(sys.modules["optivibe_optiland.design.grade"], "measure", measure)
    return calls


def _aimed(calls, metric=None):
    return [c for mode, c in calls if mode != "paraxial" and metric in (None, c.metric)]


def _fno(monkeypatch, value):
    def fno(self):
        if value is None:
            raise ValueError("no F-number")
        return value

    monkeypatch.setattr(Paraxial, "FNO", fno)


def _row(cid, metric, *, field=None, comparator="le", threshold=1e4, **more):
    row = {
        "id": cid,
        "metric": metric,
        "class": "required",
        "comparator": comparator,
        "threshold": threshold,
        "sources": [{"section": "acceptance", "quote": "synthetic"}],
        **more,
    }
    if field is not None:
        row["field_fraction"] = field
    if metric == "mtf_poly":
        row.setdefault("sample", {"frequency_lpmm": 30})
    return row


def _grade(session, handle, *rows, aperture=5.0, position=None):
    system = {
        "aperture_type": "FNO",
        "aperture_value": aperture,
        "aperture_rel_tol": 0.02,
        "field_type": "angle",
        "field_max_deg": 20.0,
        "field_rel_tol": 0.005,
        "wavelengths_um": [0.48, 0.55, 0.65],
        "primary_wavelength_um": 0.55,
    }
    document = {"task_id": "synthetic-aiming", "system": system, "criteria": list(rows)}
    (session.root / "aiming.json").write_text(json.dumps(document), encoding="utf-8")
    return session.grade(handle, "aiming.json", position=position)


def _real(lens, metric, field):
    """The value on the lens as it is and on an aimed copy of it."""
    criterion = Criterion("own", metric, field, {}, "le", 0.0, "target", (), "")
    system = assess._system_from_lens(lens)
    aimed = copy.deepcopy(lens)
    aimed.ray_tracer.set_aiming("iterative")
    return tuple(
        design_metrics.measure(one, criterion, system).value for one in (lens, aimed)
    )


# --- real runs ---------------------------------------------------------------


def test_cooke_spot_says_the_field_that_moves_most(session, cooke):
    result = session.evaluate(cooke, ["rms_spot_um"], fields=[0.0, 0.7, 1.0])
    before, after = _real(CookeTriplet(), "rms_spot_um", 1.0)
    assert after / before > 1.15
    assert result["rows"][2]["value"] == before
    assert result["warnings"] == [
        _warning(_moved("rms_spot_um at field 1", before, after))
    ]


def test_a_lens_the_aiming_hardly_moves_is_silent(session):
    handle = _load(session, sample="DoubleGauss")["handle"]
    result = session.evaluate(handle, ["rms_spot_um"], fields=[0.0, 0.7, 1.0])
    assert result["warnings"] == []


def test_a_diffraction_limited_wavefront_is_silent_on_a_real_lens(session):
    handle = _load(session, sample="ReverseTelephoto")["handle"]
    result = session.evaluate(handle, ["rms_wfe_poly_waves"], fields=[1.0])
    before, after = _real(session._lenses[handle], "rms_wfe_poly_waves", 1.0)
    assert after / before > 1.05 and after < 0.07  # only the 0.07 rule is left
    assert result["warnings"] == []


# --- set readings ------------------------------------------------------------


def _evaluate_set(session, handle, monkeypatch, metric, *pairs):
    """evaluate ``metric`` at one field per pair of set readings."""
    fields = [0.5, 0.7, 1.0][: len(pairs)]
    table = {(metric, f): pair for f, pair in zip(fields, pairs, strict=True)}
    _readings(monkeypatch, table)
    return _aiming(session.evaluate(handle, [metric], fields=fields))


def _spot(field, before, after):
    return [_warning(_moved(f"rms_spot_um at field {field}", before, after))]


@pytest.mark.parametrize(
    ("pairs", "said"),
    [
        (((100.0, 115.0), (100.0, 75.0)), ("0.7", 100.0, 75.0)),
        (((100.0, 120.0), (100.0, 80.0)), ("0.5", 100.0, 120.0)),
    ],
    ids=["largest-and-its-sign", "first-on-a-tie"],
)
def test_the_largest_change_is_the_one_said(
    session, cooke, monkeypatch, pairs, said
):
    warnings = _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", *pairs)
    assert warnings == _spot(*said)


@pytest.mark.parametrize(
    ("after", "speaks"), [(105.0, False), (95.0, False), (105.1, True), (94.9, True)]
)
def test_only_more_than_5_percent_counts(session, cooke, monkeypatch, after, speaks):
    pair = (100.0, after)
    warnings = _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", pair)
    assert warnings == (_spot("0.5", *pair) if speaks else [])


@pytest.mark.parametrize(
    ("pair", "speaks"),
    [
        ((AIRY, AIRY / 2), True),
        ((AIRY / 2, AIRY), True),
        ((AIRY * 0.999, AIRY / 2), False),
        ((AIRY / 2, AIRY * 0.999), False),
    ],
    ids=["before-at", "after-at", "both-under", "both-under-reversed"],
)
def test_two_spots_under_the_airy_radius_are_silent(
    session, cooke, monkeypatch, pair, speaks
):
    _fno(monkeypatch, 5.0)
    warnings = _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", pair)
    assert warnings == (_spot("0.5", *pair) if speaks else [])


@pytest.mark.parametrize("metric", WFE_METRICS)
@pytest.mark.parametrize(
    ("pair", "speaks"),
    [
        ((0.07, 0.035), True),
        ((0.035, 0.07), True),
        ((0.0699, 0.035), False),
        ((0.035, 0.0699), False),
    ],
)
def test_two_wavefronts_under_0_07_waves_are_silent(
    session, cooke, monkeypatch, metric, pair, speaks
):
    warnings = _evaluate_set(session, cooke, monkeypatch, metric, pair)
    said = _warning(_moved(f"{metric} at field 0.5", *pair, unit="waves"))
    assert warnings == ([said] if speaks else [])


def test_a_negative_f_number_silences_by_its_size(session, cooke, monkeypatch):
    _fno(monkeypatch, -5.0)
    pair = (AIRY / 2, AIRY * 0.9)
    assert _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", pair) == []


@pytest.mark.parametrize(
    "fno", [math.inf, -math.inf, math.nan, None], ids=["inf", "-inf", "nan", "raises"]
)
def test_without_an_f_number_no_spot_is_silenced(session, cooke, monkeypatch, fno):
    _fno(monkeypatch, fno)
    warnings = _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", (1.0, 2.0))
    assert warnings == _spot("0.5", 1.0, 2.0)


def test_a_value_of_0_never_counts(session, cooke, monkeypatch):
    warnings = _evaluate_set(
        session, cooke, monkeypatch, "rms_spot_um", (0.0, 5.0), (10.0, 20.0)
    )
    assert warnings == _spot("0.7", 10.0, 20.0)


# --- nothing is copied or traced ---------------------------------------------


def _deepcopies(monkeypatch):
    made = []

    def deepcopy(lens):
        made.append(lens)
        return copy.deepcopy(lens)

    monkeypatch.setattr(assess, "copy", SimpleNamespace(deepcopy=deepcopy))
    return made


@pytest.mark.parametrize("mode", ["iterative", "robust"])
def test_a_lens_that_aims_already_is_not_copied(session, cooke, monkeypatch, mode):
    session._lenses[cooke].ray_tracer.set_aiming(mode)
    calls = _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    made = _deepcopies(monkeypatch)
    result = session.evaluate(cooke, ["rms_spot_um", "mtf_poly"], [1.0], [30.0])
    assert made == [] and len(calls) == 2
    assert result["warnings"] == []


@pytest.mark.parametrize(
    ("metrics", "table"),
    [
        (["efl_mm", "distortion_pct", "lateral_color_um"], {}),
        (
            ["rms_spot_um", "rms_wfe_poly_waves", "mtf_poly"],
            {
                (metric, 1.0): (None, 20.0)
                for metric in ("rms_spot_um", "rms_wfe_poly_waves", "mtf_poly")
            },
        ),
    ],
    ids=["other-metrics", "refused-rows"],
)
def test_with_nothing_to_compare_nothing_is_copied(
    session, cooke, monkeypatch, metrics, table
):
    calls = _readings(monkeypatch, table)
    made = _deepcopies(monkeypatch)
    result = session.evaluate(cooke, metrics, [1.0], [30.0])
    assert made == [] and len(calls) == len(metrics)
    assert result["warnings"] == []


def test_a_grade_whose_system_check_fails_copies_nothing(session, cooke, monkeypatch):
    calls = _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    made = _deepcopies(monkeypatch)
    result = _grade(
        session, cooke, _row("a", "rms_spot_um", field=1.0), aperture=2.8
    )
    assert result["system"]["verdict"] == "fail"
    assert made == [] and calls == []
    assert result["warnings"] == []


# --- MTF in evaluate ---------------------------------------------------------


def test_the_frequencies_of_one_field_share_one_pair_of_spots(
    session, cooke, monkeypatch
):
    calls = _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    result = session.evaluate(cooke, ["mtf_poly"], [1.0], [10.0, 20.0, 30.0])
    spots = [mode for mode, c in calls if c.metric == "rms_spot_um"]
    assert spots == ["paraxial", "iterative"]
    name = "the spot behind mtf_poly at field 1"
    assert result["warnings"] == [_warning(_moved(name, 10.0, 20.0, tail=SAME_BEAM))]


@pytest.mark.parametrize(
    "metrics",
    [["rms_spot_um", "mtf_poly"], ["mtf_poly", "rms_spot_um"]],
    ids=["spot-first", "spot-last"],
)
def test_a_spot_row_of_the_field_stands_in(session, cooke, monkeypatch, metrics):
    calls = _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    result = session.evaluate(cooke, metrics, [1.0], [30.0])
    assert [c.id.startswith("eval_rms_spot_um") for c in _aimed(calls)] == [True]
    assert len([c for _, c in calls if c.metric == "rms_spot_um"]) == 2
    assert result["warnings"] == _spot("1", 10.0, 20.0)


def test_a_refused_spot_row_does_not_stand_in(session, cooke, monkeypatch):
    _readings(
        monkeypatch,
        {"eval_rms_spot_um_0": (None, None), ("rms_spot_um", 1.0): (10.0, 20.0)},
    )
    result = session.evaluate(cooke, ["rms_spot_um", "mtf_poly"], [1.0], [30.0])
    name = "the spot behind mtf_poly at field 1"
    assert result["warnings"] == [_warning(_moved(name, 10.0, 20.0, tail=SAME_BEAM))]


def test_cooke_mtf_alone_is_compared_by_its_spot(session, cooke):
    result = session.evaluate(cooke, ["mtf_poly"], [1.0], [30.0])
    before, after = _real(CookeTriplet(), "rms_spot_um", 1.0)
    name = "the spot behind mtf_poly at field 1"
    assert result["warnings"] == [_warning(_moved(name, before, after, tail=SAME_BEAM))]


def test_an_mtf_row_without_a_value_is_not_compared(session, cooke, monkeypatch):
    calls = _readings(
        monkeypatch,
        {("mtf_poly", 1.0): (None, None), ("rms_spot_um", 1.0): (10.0, 20.0)},
    )
    result = session.evaluate(cooke, ["mtf_poly"], [1.0], [30.0])
    assert len(calls) == 1
    assert result["warnings"] == []


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-count"])
def test_a_default_spot_without_a_value_is_left_out(
    session, cooke, monkeypatch, beside
):
    calls = _readings(
        monkeypatch,
        {("rms_spot_um", 0.7): (None, 20.0), ("rms_spot_um", 1.0): (10.0, 20.0)},
    )
    fields = [0.7, 1.0] if beside else [0.7]
    result = session.evaluate(cooke, ["mtf_poly"], fields, [30.0])
    assert [c.field_fraction for c in _aimed(calls)] == ([1.0] if beside else [])
    name = "the spot behind mtf_poly at field 1"
    said = _warning(_moved(name, 10.0, 20.0, tail=SAME_BEAM))
    assert result["warnings"] == ([said] if beside else [])


# --- MTF in grade ------------------------------------------------------------


def _behind(cid, field, before, after):
    name = f"the spot at field {field} behind criterion {cid} (mtf_poly)"
    return [_warning(_moved(name, before, after, tail=SAME_BEAM))]


def test_grade_mtf_row_with_a_field(session, cooke, monkeypatch):
    _readings(monkeypatch, {("rms_spot_um", 0.7): (10.0, 20.0)})
    result = _grade(
        session, cooke, _row("m", "mtf_poly", field=0.7, comparator="ge", threshold=0)
    )
    assert result["warnings"] == _behind("m", "0.7", 10.0, 20.0)


def test_grade_worst_mtf_row_compares_every_field_of_the_grid(
    session, cooke, monkeypatch
):
    table = {("rms_spot_um", f): (10.0, 10.0) for f in FIELD_GRID}
    table["rms_spot_um", 1.0] = (30.0, 30.0)  # the worst spot does not move
    table["rms_spot_um", 0.9] = (10.0, 20.0)
    calls = _readings(monkeypatch, table)
    result = _grade(
        session, cooke, _row("m", "mtf_poly", comparator="ge", threshold=0)
    )
    assert result["warnings"] == _behind("m", "0.9", 10.0, 20.0)
    assert [c.field_fraction for c in _aimed(calls)] == list(FIELD_GRID)
    assert all(
        c.sample == {} and c.comparator == "le" for c in _aimed(calls)
    )


def test_grade_two_mtf_criteria_of_one_field_share_the_spots(
    session, cooke, monkeypatch
):
    calls = _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    rows = [
        _row(cid, "mtf_poly", field=1.0, comparator="ge", threshold=0, sample=sample)
        for cid, sample in (
            ("first", {"frequency_lpmm": 10}),
            ("second", {"frequency_lpmm": 30}),
        )
    ]
    result = _grade(session, cooke, *rows)
    assert len([c for _, c in calls if c.metric == "rms_spot_um"]) == 2
    assert result["warnings"] == _behind("first", "1", 10.0, 20.0)


@pytest.mark.parametrize(
    "spot_row",
    [
        {"class": "not_graded", "comparator": None, "threshold": None},
        {"id": "refused"},
    ],
    ids=["not-graded", "refused"],
)
def test_grade_spot_row_without_a_value_does_not_stand_in(
    session, cooke, monkeypatch, spot_row
):
    _readings(
        monkeypatch,
        {"refused": (None, None), ("rms_spot_um", 1.0): (10.0, 20.0)},
    )
    spot = _row("s", "rms_spot_um", field=1.0) | spot_row
    spot = {key: value for key, value in spot.items() if value is not None}
    mtf = _row("m", "mtf_poly", field=1.0, comparator="ge", threshold=0)
    result = _grade(session, cooke, spot, mtf)
    assert result["warnings"] == _behind("m", "1", 10.0, 20.0)


# --- what cannot be compared -------------------------------------------------


def test_petzval_judges_the_fields_that_converge(session):
    handle = _load(session, sample="PetzvalLens")["handle"]
    result = session.evaluate(handle, ["rms_spot_um"], fields=[0.0, 0.7])
    pairs = {
        row["field"]: _real(session._lenses[handle], "rms_spot_um", row["field"])
        for row in result["rows"]
    }
    result = session.evaluate(handle, ["rms_spot_um"], fields=[0.0, 0.7, 1.0])
    field = max(pairs, key=lambda f: abs(pairs[f][1] / pairs[f][0] - 1.0))
    assert result["warnings"] == [
        _warning(
            _moved(f"rms_spot_um at field {field:g}", *pairs[field]),
            _not_compared("rms_spot_um at field 1"),
            mode="robust",
        )
    ]


def test_only_what_could_not_be_compared(session, cooke, monkeypatch):
    warnings = _evaluate_set(session, cooke, monkeypatch, "rms_spot_um", (10.0, None))
    assert warnings == [
        _warning(_not_compared("rms_spot_um at field 0.5"), mode="robust")
    ]


@pytest.mark.parametrize(("count", "more"), [(5, ""), (7, "; and 2 more")])
def test_five_failures_are_named_and_the_rest_counted(
    session, cooke, monkeypatch, count, more
):
    """Mutations: ``>=`` for ``>`` (``and 0 more``); all of them named."""
    fields = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7][:count]
    _readings(monkeypatch, {("rms_spot_um", f): (10.0, None) for f in fields})
    result = session.evaluate(cooke, ["rms_spot_um"], fields=fields)
    listed = "; ".join(f"rms_spot_um at field {f}" for f in fields[:5])
    assert result["warnings"] == [
        _warning(_not_compared(f"{listed}{more}"), mode="robust")
    ]


@pytest.mark.parametrize("broken", ["set_aiming", "deepcopy"])
def test_a_copy_that_cannot_be_aimed_names_every_comparison(
    session, cooke, monkeypatch, broken
):
    def fail(*args, **kwargs):
        raise RuntimeError("no")

    if broken == "deepcopy":
        monkeypatch.setattr(assess, "copy", SimpleNamespace(deepcopy=fail))
    else:
        monkeypatch.setattr(RealRayTracer, "set_aiming", fail)
    result = session.evaluate(
        cooke, ["rms_wfe_poly_waves", "mtf_poly"], [0.7, 1.0], [30.0]
    )
    assert all(row["value"] is not None for row in result["rows"])
    listed = (
        "rms_wfe_poly_waves at field 0.7; rms_wfe_poly_waves at field 1; "
        "the spot behind mtf_poly at field 0.7; the spot behind mtf_poly at field 1"
    )
    assert result["warnings"] == [_warning(_not_compared(listed), mode="robust")]


def test_a_copy_that_cannot_be_aimed_names_each_name_once(session, cooke, monkeypatch):
    """Mutation: the early return without the names made unique."""

    def fail(*args, **kwargs):
        raise RuntimeError("no")

    monkeypatch.setattr(RealRayTracer, "set_aiming", fail)
    result = session.evaluate(cooke, ["rms_spot_um"], fields=[0.70001, 0.70002])
    assert len(result["rows"]) == 2
    listed = "rms_spot_um at field 0.7"
    assert result["warnings"] == [_warning(_not_compared(listed), mode="robust")]


# --- grade -------------------------------------------------------------------


def test_grade_names_the_criterion(session, cooke, monkeypatch):
    _readings(monkeypatch, {("rms_spot_um", 0.7): (10.0, 20.0)})
    result = _grade(session, cooke, _row("s", "rms_spot_um", field=0.7))
    assert result["warnings"] == [
        _warning(_moved("criterion s (rms_spot_um)", 10.0, 20.0, tail=SAME_METRICS))
    ]


def test_grade_worst_row_compares_worst_with_worst(session, cooke, monkeypatch):
    calls = _readings(monkeypatch, {("rms_wfe_poly_waves", None): (0.1, 0.2)})
    result = _grade(session, cooke, _row("w", "rms_wfe_poly_waves"))
    (aimed,) = _aimed(calls)
    assert aimed.id == "w" and aimed.field_fraction is None
    name = "criterion w (rms_wfe_poly_waves)"
    assert result["warnings"] == [
        _warning(_moved(name, 0.1, 0.2, unit="waves", tail=SAME_METRICS))
    ]


@pytest.mark.parametrize(
    ("first", "second", "measured"),
    [
        (("le", 1.0), ("le", 2.0), 1),
        (("le", 1.0), ("ge", 1.0), 2),
        (("within", [1.0, 2.0]), ("within", [1.0, 2.0]), 1),
        (("within", [1.0, 2.0]), ("within", [1.0, 3.0]), 2),
    ],
    ids=["threshold", "comparator", "within-same", "within-differs"],
)
def test_grade_equal_questions_are_measured_once(
    session, cooke, monkeypatch, first, second, measured
):
    calls = _readings(monkeypatch)
    rows = [
        _row(cid, "rms_spot_um", comparator=comparator, threshold=threshold)
        for cid, (comparator, threshold) in (("a", first), ("b", second))
    ]
    _grade(session, cooke, *rows)
    assert len(_aimed(calls)) == measured


@pytest.mark.parametrize(
    ("first", "second", "measured"),
    [
        (
            ("rms_wfe_waves", "le", {"wavelength": "primary"}),
            ("rms_wfe_waves", "le", {"wavelength": "worst"}),
            2,
        ),
        (("rms_spot_um", "le", {}), ("rms_spot_um", "ge", {}), 1),
    ],
    ids=["another-sample", "a-field-and-another-comparator"],
)
def test_grade_what_makes_a_question_with_a_field(
    session, cooke, monkeypatch, first, second, measured
):
    """Mutations: the sample not in the question; the comparator always in it."""
    calls = _readings(monkeypatch)
    rows = [
        _row(cid, metric, field=0.7, comparator=comparator, sample=sample)
        for cid, (metric, comparator, sample) in (("a", first), ("b", second))
    ]
    _grade(session, cooke, *rows)
    assert len(_aimed(calls)) == measured


def test_grade_values_and_verdicts_are_those_without_the_warning(
    session, cooke, monkeypatch
):
    rows = [
        _row("spot", "rms_spot_um", threshold=13.0),
        _row("wfe", "rms_wfe_poly_waves"),
        _row("mtf", "mtf_poly", comparator="ge", threshold=0.0),
    ]
    result = _grade(session, cooke, *rows)
    assert len(_aiming(result)) == 1
    monkeypatch.setattr(assess, "_aiming_warning", lambda *args: None)
    without = _grade(session, cooke, *rows)
    assert without.pop("warnings") == result.pop("warnings")[:-1] == []
    assert result == without


def test_evaluate_without_the_warning_is_as_before(session, cooke, monkeypatch):
    call = (cooke, ["rms_spot_um", "efl_mm"], [1.0])
    result = session.evaluate(*call)
    monkeypatch.setattr(assess, "_aiming_warning", lambda *args: None)
    without = session.evaluate(*call)
    assert without.pop("warnings") == [] and len(result.pop("warnings")) == 1
    assert result == without


@pytest.mark.parametrize("tool", ["evaluate", "grade"])
def test_the_warning_comes_after_unreliable_mtf(session, cooke, monkeypatch, tool):
    _readings(
        monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)}, unreliable=("mtf_poly",)
    )
    if tool == "evaluate":
        result = session.evaluate(cooke, ["mtf_poly"], [1.0], [30.0])
    else:
        row = _row("m", "mtf_poly", field=1.0, comparator="ge", threshold=0)
        result = _grade(session, cooke, row)
    first, second = result["warnings"]
    assert first.startswith("unreliable_mtf:") and second.startswith("ray_aiming:")


def _zoom(session, handle):
    session.set_zoom(
        handle,
        [
            {"name": name, "gaps": {"2": gap}}
            for name, gap in (("wide", 6.00755), ("mid", 6.5), ("tele", 8.0))
        ],
    )


def test_zoom_sizes_stays_last_in_grade(session, cooke, monkeypatch):
    _zoom(session, cooke)
    monkeypatch.setattr(
        DesignSession,
        "_zoom_sizes",
        lambda self, handle: ({}, ["tele"], [], [None, None, None]),
    )
    _readings(monkeypatch, {("rms_spot_um", 1.0): (10.0, 20.0)})
    result = _grade(session, cooke, _row("s", "rms_spot_um", field=1.0))
    first, second = result["warnings"]
    assert first.startswith("ray_aiming:") and second.startswith("zoom_sizes:")


# --- the lens, the zoom, the backend -----------------------------------------


def test_the_lens_is_not_changed_or_aimed(session, cooke):
    lens = session._lenses[cooke]
    before = lens.to_dict()
    result = session.evaluate(cooke, ["rms_spot_um"], fields=[1.0])
    assert len(_aiming(result)) == 1
    assert lens.to_dict() == before
    assert lens.ray_tracer.ray_aiming_config["mode"] == "paraxial"


def test_a_zoom_position_is_compared_on_its_own_lens(session, cooke):
    _zoom(session, cooke)
    said = {}
    for position, gap in ((0, 6.00755), (2, 8.0)):
        own = CookeTriplet()
        own.updater.set_thickness(gap, 2)
        before, after = _real(own, "rms_spot_um", 1.0)
        result = session.evaluate(
            cooke, ["rms_spot_um"], fields=[1.0], position=position
        )
        said[position] = _warning(_moved("rms_spot_um at field 1", before, after))
        assert result["warnings"][-1] == said[position]
    assert said[0] != said[2]


def test_a_torch_caller_reads_the_same_text(session, cooke, monkeypatch):
    if "torch" not in be.list_available_backends():
        pytest.skip("torch is not installed")
    lens = session._lenses[cooke]
    call = (lens, ["rms_spot_um"], [1.0])
    expected = assess.evaluate_result(*call)["warnings"]
    assert len(expected) == 1
    measure = design_metrics.measure
    on_the_copy = []

    def spy(measured, criterion, system, **kwargs):
        if measured is not lens:
            on_the_copy.append(be.get_backend())
        return measure(measured, criterion, system, **kwargs)

    monkeypatch.setattr(design_metrics, "measure", spy)
    be.set_backend("torch")
    assert assess.evaluate_result(*call)["warnings"] == expected
    assert on_the_copy == ["numpy"]
    assert be.get_backend() == "torch"
