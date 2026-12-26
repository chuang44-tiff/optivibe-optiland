"""Every refusal carries a fix, and so does every row.

``refuse`` builds ``"[code] problem. Fix: remedy"`` from the :data:`FIX` table or a
call-site override; the call-site overrides (the ``not_found`` pair, the criteria-file
refusals, and those of ``scale_lens``, ``image_solve`` and ``set_system``) are pinned to
their exact full string; and the rows of ``verify_lens``, ``evaluate`` and ``grade``
carry ``fix`` — a string where ``code`` is set, ``None`` where it is not. The
refused-row builders follow ``tests/mcp/test_assess.py``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from optiland.fields import FieldGroup  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.paraxial import Paraxial  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design import verify as design_verify  # noqa: E402
from optivibe_optiland.design.result import Check, SystemReport  # noqa: E402
from optivibe_optiland.refusals import FIX, Refusal, refuse  # noqa: E402
from optivibe_optiland.server import create_server  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from optivibe_optiland import session as session_module  # noqa: E402

CHECK_KEYS = {"name", "status", "why", "code", "fix"}
EVALUATE_ROW_KEYS = {
    "metric",
    "field",
    "value",
    "unit",
    "basis",
    "why",
    "code",
    "fix",
    "by_wavelength",
    "by_wavelength_why",
}
GRADE_ROW_KEYS = {
    "criterion_id",
    "metric",
    "klass",
    "verdict",
    "value",
    "threshold",
    "comparator",
    "basis",
    "why",
    "code",
    "fix",
}


@pytest.fixture
def session(tmp_path):
    return DesignSession(tmp_path)


@pytest.fixture
def triplet(set_test_backend, session):
    """CookeTriplet: the lens the assessment tests already know verifies clean."""
    return session.load_lens(sample="CookeTriplet")["handle"]


# --- the FIX table and refuse() -----------------------------------------------


def test_fix_table_covers_every_refusal_code():
    assert set(FIX) == set(Refusal)
    for code in Refusal:
        remedy = FIX[code]
        assert isinstance(remedy, str), code
        assert remedy.strip(), code


def test_refuse_without_a_fix_appends_the_default():
    for code in Refusal:
        text = str(refuse(code, "Something is wrong."))
        assert text == f"[{code.value}] Something is wrong. Fix: {FIX[code]}"
        assert text.endswith(f" Fix: {FIX[code]}")


def test_override_replaces_the_default_and_fix_is_said_once():
    text = str(
        refuse(
            Refusal.BAD_INPUT,
            "thickness must be a number.",
            fix="pass a finite millimetre value",
        )
    )
    assert text == (
        "[bad_input] thickness must be a number. Fix: pass a finite millimetre value"
    )
    assert text.count("Fix:") == 1
    assert FIX[Refusal.BAD_INPUT] not in text


def test_separator_no_extra_period_after_ending_punctuation():
    default = FIX[Refusal.OUT_OF_RANGE]
    for end in (".", "?", "!"):
        message = f"The number is out of range{end}"
        text = str(refuse(Refusal.OUT_OF_RANGE, message))
        assert text == f"[out_of_range] {message} Fix: {default}"
        assert ".." not in text


def test_separator_period_added_when_the_message_has_none():
    default = FIX[Refusal.OUT_OF_RANGE]
    assert str(refuse(Refusal.OUT_OF_RANGE, "The number is out of range")) == (
        f"[out_of_range] The number is out of range. Fix: {default}"
    )


@pytest.mark.parametrize("blank", ["", " ", "\t", "\n  \t"], ids=repr)
def test_blank_fix_raises_a_type_error(blank):
    with pytest.raises(TypeError):
        refuse(Refusal.BAD_INPUT, "Anything at all.", fix=blank)


def test_fix_argument_is_keyword_only():
    with pytest.raises(TypeError):
        refuse(Refusal.BAD_INPUT, "msg", "remedy")


def test_fix_values_are_the_named_strings_and_say_no_fix_prefix():
    assert FIX[Refusal.BAD_INPUT] == "correct the named argument and call again"
    assert FIX[Refusal.OPTIC_REFUSED] == (
        "check the lens with verify_lens and fix what it names"
    )
    assert FIX[Refusal.UNKNOWN_HANDLE] == (
        "pass one of the known handles the message lists, or call load_lens "
        "or new_lens to make one"
    )
    assert FIX[Refusal.OUT_OF_RANGE] == (
        "give a value that meets the bound the message names"
    )
    assert FIX[Refusal.UNSUPPORTED_SYSTEM] == (
        "update the lens with set_system or its surfaces so it has what the "
        "message names"
    )
    assert FIX[Refusal.NO_EFFECT] == "omit the call"
    for code in Refusal:
        # "Fix:" anywhere (not just " Fix: ") would double the prefix in
        # refuse()'s output and break a split-at-last-" Fix: " parser.
        assert "Fix:" not in FIX[code], code


def test_separator_period_added_when_the_fix_override_message_has_none():
    text = str(
        refuse(
            Refusal.BAD_INPUT,
            "the value is bad",
            fix="give a better value",
        )
    )
    assert text == "[bad_input] the value is bad. Fix: give a better value"
    assert text.count("Fix:") == 1


def test_instructions_state_the_refusal_form(tmp_path):
    server = create_server(tmp_path)
    assert "[code] problem. Fix: remedy" in server.instructions


# --- the two named not_found overrides (exact full strings) --------------------


def test_save_lens_missing_folder_says_how_to_fix_it(session):
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.save_lens(handle, "nowhere/deep/lens.json")
    assert str(info.value) == (
        "[not_found] The folder of 'nowhere/deep/lens.json' does not exist. "
        "Fix: save into an existing folder under the root"
    )
    assert str(info.value).count("Fix:") == 1
    assert FIX[Refusal.NOT_FOUND] not in str(info.value)


def test_grade_missing_criteria_says_how_to_fix_it(session, triplet):
    with pytest.raises(ValueError) as info:
        session.grade(triplet, "absent.criteria.json")
    assert str(info.value) == (
        "[not_found] No such criteria file: 'absent.criteria.json'. "
        "Fix: pass the path of an existing .json criteria file under the root"
    )
    assert str(info.value).count("Fix:") == 1
    assert FIX[Refusal.NOT_FOUND] not in str(info.value)


def test_write_failed_message_without_ending_punctuation_gets_a_period(
    session, monkeypatch
):
    """The OSError text ends in a word, so the separator joins it to the fix."""
    error = OSError(28, "No space left on device")

    def boom(lens, temp):
        raise error

    handle = session.new_lens()["handle"]
    monkeypatch.setattr(session_module, "save_optiland_file", boom)
    with pytest.raises(ValueError) as info:
        session.save_lens(handle, "out.json")
    assert str(info.value) == (
        f"[write_failed] Could not write 'out.json': {error}. "
        f"Fix: {FIX[Refusal.WRITE_FAILED]}"
    )


# --- the rows of the three assessment tools -----------------------------------


def test_verify_checks_carry_fix_only_when_refused(session, triplet, monkeypatch):
    healthy = session.verify_lens(triplet)
    assert healthy["verdict"] == "pass", healthy["why"]
    assert healthy["checks"], "no checks to look at"
    for row in healthy["checks"]:
        assert set(row) == CHECK_KEYS
        assert row["code"] is None and row["fix"] is None
    report = SystemReport(
        "refused",
        "one judged, one not",
        (Check("a", "fail", "the edge is thin"), Check("b", "refused", "cannot tell")),
        (),
        {},
        {},
    )
    monkeypatch.setattr(design_verify, "verify_system", lambda *a, **k: report)
    result = session.verify_lens(triplet)
    judged, refused = result["checks"]
    assert set(judged) == set(refused) == CHECK_KEYS
    assert judged["code"] is None and judged["fix"] is None
    assert refused["code"] == "metric_refused"
    assert refused["fix"] == "fix the lens so this check can be measured (see why)"
    json.dumps(result, allow_nan=False)


def test_evaluate_rows_carry_fix_only_when_refused(session, triplet, monkeypatch):
    def flaky(lens, system, hy, crit):
        raise design_metrics.MetricRefused("the marginal ring is gone")

    result = session.evaluate(triplet, ["efl_mm"], fields=[0.7])
    (measured,) = result["rows"]
    assert set(measured) == EVALUATE_ROW_KEYS
    assert measured["code"] is None and measured["fix"] is None
    monkeypatch.setitem(design_metrics._FIELD_METRICS, "distortion_pct", flaky)
    result = session.evaluate(triplet, ["distortion_pct"], fields=[0.7])
    (refused,) = result["rows"]
    assert set(refused) == EVALUATE_ROW_KEYS
    assert refused["value"] is None
    assert refused["code"] == "metric_refused"
    assert refused["fix"] == "drop this metric or fix the lens property it names"
    json.dumps(result, allow_nan=False)
    # mtf_poly is refused too, and its row carries the fix like any other
    # refused row — even though it alone carries the extra "frequency" key.
    monkeypatch.setitem(design_metrics._FIELD_METRICS, "mtf_poly", flaky)
    result = session.evaluate(triplet, ["mtf_poly"], fields=[0.7], frequencies=[30.0])
    (refused_mtf,) = result["rows"]
    assert set(refused_mtf) == EVALUATE_ROW_KEYS | {"frequency"}
    assert refused_mtf["frequency"] == 30.0
    assert refused_mtf["value"] is None
    assert refused_mtf["code"] == "metric_refused"
    assert refused_mtf["fix"] == "drop this metric or fix the lens property it names"
    json.dumps(result, allow_nan=False)


def _criteria_document():
    """A synthetic criteria file for CookeTriplet with one refused target row."""
    return {
        "task_id": "synthetic-a2",
        "system": {
            "aperture_type": "FNO",
            "aperture_value": 5.0,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": 20.0,
            "field_rel_tol": 0.005,
            "wavelengths_um": [0.48, 0.55, 0.65],
            "primary_wavelength_um": 0.55,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "require_real_glass": True,
        },
        "criteria": [
            {
                "id": "efl",
                "metric": "efl_mm",
                "class": "required",
                "sources": [{"section": "acceptance", "quote": "efl, in the brief"}],
                "comparator": "within",
                "threshold": [49.0, 51.0],
            },
            {
                "id": "sharp",
                "metric": "strehl",
                "class": "target",
                "sources": [{"section": "acceptance", "quote": "strehl, in the brief"}],
                "field_fraction": 0.7,
                "comparator": "le",
                "threshold": 0.8,
            },
        ],
    }


def test_grade_rows_carry_fix_only_when_refused(session, triplet, tmp_path):
    path = tmp_path / "task.criteria.json"
    path.write_text(json.dumps(_criteria_document()), encoding="utf-8")
    result = session.grade(triplet, path.name)
    assert result["verdict"] == "pass", result["why"]
    measured, refused = result["rows"]
    assert set(measured) == set(refused) == GRADE_ROW_KEYS
    assert measured["verdict"] == "pass"
    assert measured["code"] is None and measured["fix"] is None
    assert refused["verdict"] == "refused"
    assert refused["code"] == "metric_refused"
    assert refused["fix"] == "fix the lens property named in why, or the criterion"
    for row in result["system"]["checks"]:
        assert set(row) == CHECK_KEYS
        assert row["code"] is None and row["fix"] is None
    json.dumps(result, allow_nan=False)
    # A "fail" row and a "not_graded" row are not refused either: no code and
    # no fix on either, only on the "refused" row above.
    mixed = _criteria_document()
    mixed["criteria"] = [
        {
            "id": "far",
            "metric": "efl_mm",
            "class": "required",
            "sources": [{"section": "acceptance", "quote": "efl, in the brief"}],
            "comparator": "ge",
            "threshold": 100.0,
        },
        {
            "id": "note",
            "metric": "strehl",
            "class": "not_graded",
            "sources": [{"section": "notes", "quote": "kept for information"}],
            "note": "informative only",
        },
    ]
    mixed_path = tmp_path / "mixed.criteria.json"
    mixed_path.write_text(json.dumps(mixed), encoding="utf-8")
    result = session.grade(triplet, mixed_path.name)
    assert result["verdict"] == "fail", result["why"]
    failed, not_graded = result["rows"]
    assert set(failed) == set(not_graded) == GRADE_ROW_KEYS
    assert failed["verdict"] == "fail"
    assert failed["code"] is None and failed["fix"] is None
    assert not_graded["verdict"] == "not_graded"
    assert not_graded["code"] is None and not_graded["fix"] is None
    json.dumps(result, allow_nan=False)


# --- the call-site overrides: each situation's exact full string -------------

_SYSTEM = {
    "aperture_type": "EPD",
    "aperture_value": 5.0,
    "field_type": "angle",
    "fields": [0.0, 10.0],
    "wavelengths": [0.48, 0.55, 0.65],
    "primary_index": 1,
}


def _resolved(session, name):
    """The path text ``_resolve_criteria`` puts in its file messages."""
    return str(Path(os.path.abspath(session.root / name)).resolve())


def test_scale_lens_on_a_stopless_lens_names_the_setup_fix(session):
    """A lens with no first order: the fix names the setup, not verify_lens."""
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.scale_lens(handle, 30.0)
    assert str(info.value) == (
        "[optic_refused] scale_lens needs first order: No primary wavelength "
        "is defined. Add one with:\n    lens.wavelengths.add(value=0.55, "
        "is_primary=True). Fix: set a stop, aperture, field and wavelength "
        "first (insert_surface/set_surface and set_system)"
    )
    assert str(info.value).count("Fix:") == 1


def test_scale_lens_extreme_target_names_the_target_fix(session, triplet, monkeypatch):
    """The lens is healthy and unchanged; the fault is the extreme efl."""
    monkeypatch.setattr(Paraxial, "f2", lambda self: 36.0)
    monkeypatch.setattr(Paraxial, "FNO", lambda self: 8.0)
    with pytest.raises(ValueError) as info:
        session.scale_lens(triplet, 5e-324)
    assert str(info.value) == (
        "[optic_refused] the scale factor to reach efl 5e-324 mm from f2 "
        "36.0 mm would be 0.0; the handle is unchanged. Fix: pass a target efl "
        "closer to the lens's current focal length"
    )
    assert str(info.value).count("Fix:") == 1


def test_scale_lens_nonfinite_result_names_the_target_fix(
    session, triplet, monkeypatch
):
    """Scaling left a non-finite EFL; the advice is a closer target."""
    values = iter([36.0, math.inf])
    monkeypatch.setattr(Paraxial, "f2", lambda self: next(values))
    monkeypatch.setattr(Paraxial, "FNO", lambda self: 8.0)
    with pytest.raises(ValueError) as info:
        session.scale_lens(triplet, 30.0)
    assert str(info.value) == (
        "[optic_refused] scaling left a non-finite EFL or F/# (EFL Infinity mm, "
        "F/# 8.0); the handle is unchanged. Fix: pass a target efl closer to "
        "the lens's current focal length"
    )
    assert str(info.value).count("Fix:") == 1


def test_image_solve_on_an_afocal_lens_asks_for_power_first(session):
    """The afocal lens of ``test_surfaces.py``: the fix names power, not verify_lens."""
    handle = session.new_lens()["handle"]
    afocal = [
        {"radius": "Infinity", "thickness": 2.0, "material": "air", "is_stop": True}
    ]
    session.build_lens(handle, afocal, system=_SYSTEM)
    with pytest.raises(ValueError) as info:
        session.image_solve(handle)
    assert str(info.value) == (
        "[optic_refused] image_solve could not place the image surface: the "
        "lens is afocal, so the paraxial marginal ray never crosses the axis. "
        "Fix: give the lens optical power first, then run image_solve"
    )
    assert str(info.value).count("Fix:") == 1


def test_set_system_bad_primary_index_names_the_arguments(session):
    """Optiland rejects the index; the fix names the arguments, not verify_lens."""
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.set_system(handle, "EPD", 5.0, "angle", [0.0], [0.48, 0.55, 0.65], 5)
    assert str(info.value) == (
        "[optic_refused] the system was not accepted: Invalid primary "
        "wavelength index, got 5. The system has 3 wavelength(s), so the index "
        "must be between 0 and 2. Fix: check the system arguments (such as "
        "primary_index) and call again"
    )
    assert str(info.value).count("Fix:") == 1


def test_grade_non_utf8_criteria_names_the_file(session, triplet, tmp_path):
    path = tmp_path / "binary.criteria.json"
    path.write_bytes(b"\xff\x00\x01")
    with pytest.raises(ValueError) as info:
        session.grade(triplet, path.name)
    assert str(info.value) == (
        f"[bad_input] '{_resolved(session, path.name)}' is not UTF-8 text: "
        "'utf-8' codec can't decode byte 0xff in position 0: invalid start "
        "byte. Fix: save the criteria file as UTF-8 JSON, or pass another "
        "criteria file"
    )
    assert str(info.value).count("Fix:") == 1


def test_grade_malformed_criteria_names_the_file(session, triplet, tmp_path):
    path = tmp_path / "broken.criteria.json"
    path.write_bytes(b"{ not json")
    with pytest.raises(ValueError) as info:
        session.grade(triplet, path.name)
    assert str(info.value) == (
        f"[bad_input] {_resolved(session, path.name)}: invalid JSON: Expecting "
        "property name enclosed in double quotes: line 1 column 3 (char 2). "
        "Fix: correct that in the criteria file, or pass a valid .json "
        "criteria file"
    )
    assert str(info.value).count("Fix:") == 1


def test_grade_names_the_keys_of_a_criterion(session, triplet, tmp_path):
    path = tmp_path / "klass.criteria.json"
    criteria = [{"id": "a", "klass": "required"}]
    path.write_text(json.dumps({"task_id": "t", "criteria": criteria}))
    with pytest.raises(ValueError) as info:
        session.grade(triplet, path.name)
    assert str(info.value) == (
        "[bad_input] criteria[0]: unknown key(s) ['klass']; the keys are class, "
        "comparator, field_fraction, id, metric, note, sample, sources, threshold. "
        "Fix: correct that in the criteria file, or pass a valid .json criteria file"
    )


def test_grade_criteria_lookup_failure_gives_the_path_fix(
    session, triplet, monkeypatch
):
    error = OSError(13, "Permission denied")

    def boom(self, *args, **kwargs):
        raise error

    monkeypatch.setattr(Path, "resolve", boom)
    with pytest.raises(ValueError) as info:
        session.grade(triplet, "unreadable.criteria.json")
    assert str(info.value) == (
        "[bad_input] Could not look up 'unreadable.criteria.json': [Errno 13] "
        "Permission denied. Fix: pass the path of a readable .json criteria "
        "file under the root"
    )
    assert str(info.value).count("Fix:") == 1


def test_grade_criteria_read_failure_gives_the_path_fix(
    session, triplet, tmp_path, monkeypatch
):
    path = tmp_path / "sealed.criteria.json"
    path.write_text(json.dumps(_criteria_document()), encoding="utf-8")
    error = OSError(13, "Permission denied")

    def boom(self):
        raise error

    monkeypatch.setattr(Path, "read_bytes", boom)
    with pytest.raises(ValueError) as info:
        session.grade(triplet, path.name)
    assert str(info.value) == (
        "[bad_input] Could not read 'sealed.criteria.json': [Errno 13] "
        "Permission denied. Fix: pass the path of a readable .json criteria "
        "file under the root"
    )
    assert str(info.value).count("Fix:") == 1


def test_unknown_handle_fix_points_at_the_known_handles(session, triplet):
    """lens-1 exists: the fix says to pass a known handle, not mint a new lens."""
    with pytest.raises(ValueError) as info:
        session.describe_lens("lens1")
    assert str(info.value) == (
        "[unknown_handle] Unknown handle 'lens1'. Known handles: lens-1. "
        "Did you mean: lens-1? Fix: pass one of the known handles the message "
        "lists, or call load_lens or new_lens to make one"
    )
    assert str(info.value).count("Fix:") == 1


# --- _fail_as' general branch, measured MTF rows, more exact strings -----------


def test_fail_as_carries_the_block_fix_out_of_the_general_exception_branch(
    session, monkeypatch
):
    """A non-ValueError inside _fail_as keeps the block's own fix.

    Mutation: drop ``fix=fix`` from the ``except Exception`` branch of
    ``_fail_as`` — this refusal would fall back to the verify_lens default.
    """

    def boom(self):
        raise RuntimeError("no paraxial rays")

    monkeypatch.setattr(Paraxial, "f2", boom)
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.scale_lens(handle, 30.0)
    assert str(info.value) == (
        "[optic_refused] scale_lens needs first order: RuntimeError: no "
        "paraxial rays. Fix: set a stop, aperture, field and wavelength "
        "first (insert_surface/set_surface and set_system)"
    )
    assert str(info.value).count("Fix:") == 1


def test_apply_system_general_exception_keeps_the_arguments_fix(
    session, monkeypatch
):
    """The same branch, the other override: a RuntimeError from Optiland.

    Mutation: drop ``fix=fix`` from the ``except Exception`` branch of
    ``_fail_as`` — the arguments fix of ``_apply_system`` would be lost.
    """

    def boom(self, *args, **kwargs):
        raise RuntimeError("aperture exploded")

    monkeypatch.setattr(Optic, "set_aperture", boom)
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.set_system(handle, "EPD", 5.0, "angle", [0.0], [0.48, 0.55, 0.65], 0)
    assert str(info.value) == (
        "[optic_refused] the system was not accepted: RuntimeError: aperture "
        "exploded. Fix: check the system arguments (such as primary_index) "
        "and call again"
    )
    assert str(info.value).count("Fix:") == 1


def test_apply_system_postcondition_refusal_names_the_arguments(session, monkeypatch):
    """A silently dropped field is refused with the arguments fix.

    The guard is defensive: a no-op ``add()`` is the only way to reach it.
    Mutation: drop ``fix=`` from that ``refuse()`` — the default verify_lens
    fix would appear instead of the one that fits "nothing changed".
    """

    def noop(self, **kwargs):
        return None

    monkeypatch.setattr(FieldGroup, "add", noop)
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.set_system(handle, "EPD", 5.0, "angle", [0.0], [0.48, 0.55, 0.65], 0)
    assert str(info.value) == (
        "[optic_refused] The system was not replaced cleanly; nothing "
        "changed. Fix: check the system arguments and call again"
    )
    assert str(info.value).count("Fix:") == 1


def test_grade_huge_criteria_integer_gives_the_overflow_fix(
    session, triplet, tmp_path
):
    """An int no float can hold names the file and the remedy.

    Mutation: drop ``fix=`` from the ``OverflowError`` branch of
    ``grade_result`` — the default BAD_INPUT fix would appear instead.
    """
    document = _criteria_document()
    document["system"]["aperture_value"] = 10**400
    path = tmp_path / "huge.criteria.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    try:
        float(10**400)  # the same conversion design.criteria._num performs
    except OverflowError as exc:
        tail = str(exc)
    else:  # pragma: no cover - no float holds 10**400
        pytest.fail("float(10**400) must raise OverflowError")
    with pytest.raises(ValueError) as info:
        session.grade(triplet, path.name)
    assert str(info.value) == (
        f"[bad_input] '{_resolved(session, path.name)}' holds an integer too "
        f"large to be a number: {tail}. Fix: correct that in the criteria "
        "file, or pass a valid .json criteria file"
    )
    assert str(info.value).count("Fix:") == 1


def test_set_surface_object_takes_only_its_thickness(session):
    """The object surface refuses every edit but its thickness.

    Mutation: drop ``fix=`` from the surface-0 branch of ``set_surface`` —
    the default BAD_INPUT fix would appear instead of the specific one.
    """
    handle = session.new_lens()["handle"]
    with pytest.raises(ValueError) as info:
        session.set_surface(handle, 0, radius=50.0)
    assert str(info.value) == (
        "[bad_input] the object surface (index 0) takes only its thickness "
        "(the object distance). Fix: pass only thickness for surface 0, or "
        "edit another surface"
    )
    assert str(info.value).count("Fix:") == 1


def test_measured_mtf_poly_row_carries_no_fix(session, triplet):
    """A frequency on a measured row must not smuggle in a fix.

    Mutation: ``"fix": _EVALUATE_ROW_FIX if (refused or frequency is not
    None) else None`` in ``_measure_row`` — this row is measured and carries
    a frequency, so the fix would show up here.
    """
    result = session.evaluate(triplet, ["mtf_poly"], fields=[0.7], frequencies=[30.0])
    (row,) = result["rows"]
    assert set(row) == EVALUATE_ROW_KEYS | {"frequency"}
    assert row["frequency"] == 30.0
    assert row["value"] is not None
    assert row["code"] is None and row["fix"] is None
    json.dumps(result, allow_nan=False)
