"""Loose glass names and unreliable polychromatic MTF are said out loud.

``load_lens`` and ``get_viewer_lens`` warn about a glass name that is not
exact; the basis of an ``mtf_poly`` row says when lateral color makes it
unreliable, such a row is not graded, and the tools warn.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import replace

import pytest

pytest.importorskip("mcp")

from optiland.materials import IdealMaterial, MatchPolicy, Material  # noqa: E402
from optiland.mcp.tools import LensSession  # noqa: E402
from optiland.optic import Optic  # noqa: E402
from optiland.samples.objectives import CookeTriplet, DoubleGauss  # noqa: E402

from optivibe_optiland import assess  # noqa: E402
from optivibe_optiland import session as session_module  # noqa: E402
from optivibe_optiland._compat import json_safe  # noqa: E402
from optivibe_optiland.design import metrics as design_metrics  # noqa: E402
from optivibe_optiland.design.criteria import Criterion  # noqa: E402
from optivibe_optiland.session import DesignSession  # noqa: E402

from watchfake import FakeViewer  # noqa: E402

pytestmark = pytest.mark.usefixtures("numpy_entry")


def _loose(index: int, name: str, took: str, folder: str, nd: str | None) -> str:
    index_text = "" if nd is None else f", n_d {nd}"
    return (
        f'loose_glass: surface {index}: "{name}" is not an exact glass name; '
        f'Optiland took "{took}" ({folder}){index_text}. Set the glass you mean '
        "with set_surface."
    )


N_BK = ("n-bk", "N-BK7", "schott", "1.5168")
SF = ("SF", "Li", "CsF", "1.4780")
THREE_WARNINGS = [_loose(1, *N_BK), _loose(3, *N_BK), _loose(5, *SF)]


def _lens(*materials, object_material=None, image_material=None) -> Optic:
    """A lens with one surface per material, the first of them the stop."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lens = Optic()
        first = {} if object_material is None else {"material": object_material}
        lens.surfaces.add(index=0, radius=math.inf, thickness=math.inf, **first)
        for i, material in enumerate(materials, 1):
            kwargs = {} if material is None else {"material": material}
            lens.surfaces.add(
                index=i, radius=100.0, thickness=2.0, is_stop=i == 1, **kwargs
            )
        last = {} if image_material is None else {"material": image_material}
        lens.surfaces.add(index=len(materials) + 1, **last)
        lens.set_aperture("EPD", 5.0)
        lens.fields.set_type("angle")
        lens.fields.add(y=0.0)
        lens.fields.add(y=5.0)
        lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _loose_lens() -> Optic:
    lens = _lens("n-bk", "air", "n-bk", "air", "SF", "air")
    lens.ray_tracer.set_aiming("robust")  # a file with it gets no aiming warning
    return lens


@pytest.fixture
def session(tmp_path):
    made = DesignSession(tmp_path)
    yield made
    made.close()


def _pull(tmp_path, lens: Optic) -> tuple[DesignSession, dict]:
    """``lens`` taken from a fake viewer with ``get_viewer_lens``."""
    optic = json.loads(json.dumps(json_safe(lens.to_dict()), allow_nan=False))

    def answer(viewer, event):
        if event.get("event") == "request":
            viewer.send(
                {
                    "cmd": "reply",
                    "id": event["id"],
                    "ok": True,
                    "optic": optic,
                    "source": "edited",
                    "kept_left": 0,
                }
            )

    viewer = FakeViewer(tmp_path, on_event=answer)
    session = DesignSession(tmp_path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = session.get_viewer_lens()
    finally:
        session.close()
        viewer.close()
    return session, result


# -- loose glass --------------------------------------------------------------


def test_the_viewer_lens_warns_once_per_loose_surface(tmp_path):
    _, result = _pull(tmp_path, _loose_lens())
    assert result["warnings"] == THREE_WARNINGS
    json.dumps(result, allow_nan=False)


def test_a_saved_loose_lens_warns_on_load(session):
    handle = session._store(_loose_lens())["handle"]
    session.save_lens(handle, "loose.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = session.load_lens(path="loose.json")
    assert result["warnings"] == THREE_WARNINGS
    assert result["num_surfaces"] == 8


def test_a_warning_of_the_parent_class_stays_first(session, monkeypatch):
    handle = session._store(_loose_lens())["handle"]
    session.save_lens(handle, "loose.json")
    original = LensSession.load_lens

    def with_warning(self, **kwargs):
        return {**original(self, **kwargs), "warnings": ["from the parent"]}

    monkeypatch.setattr(LensSession, "load_lens", with_warning)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = session.load_lens(path="loose.json")
    assert result["warnings"] == ["from the parent", *THREE_WARNINGS]


def test_the_object_and_image_media_are_not_reported():
    lens = _lens("n-bk", object_material="SF", image_material="SF")
    assert lens.surfaces[-1].material_post.name == "SF"
    assert session_module._loose_glass_warnings(lens) == [_loose(1, *N_BK)]


def test_exact_names_give_no_warning():
    lens = _lens(
        "N-BK7",
        "n-bk7",
        "SF5",
        Material("SF5", catalog="schott"),
        IdealMaterial(1.5),
        "mirror",
        "air",
        # A nested database file: the folder is "misc", the catalog "schott".
        "ZERODUR",
        Material("ZERODUR", catalog="schott"),
    )
    assert session_module._loose_glass_warnings(lens) == []


def test_a_loose_name_with_its_own_catalog_still_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        material = Material("SF", catalog="CsF")
    assert session_module._loose_glass_warnings(_lens(material)) == [_loose(1, *SF)]


def test_an_exact_name_is_looked_up_in_its_own_catalog_first():
    material = Material("SF5", catalog="schott")
    # Faked: Optiland files a glass under the catalog it was asked for, so the
    # two cannot differ by themselves.
    material.material_data = {**material.material_data, "catalog_dir": "nowhere"}
    assert session_module._loose_glass_warnings(_lens(material)) == []


def test_a_name_its_own_catalog_does_not_hold_warns():
    material = Material("N-BK7", catalog="schott")
    # Faked: a material cannot be built from a catalog that lacks its name.
    material._catalog = "ohara"
    assert session_module._loose_glass_warnings(_lens(material)) == [
        _loose(1, "N-BK7", "N-BK7", "schott", "1.5168")
    ]


def test_the_brackets_name_the_catalog_of_a_nested_file():
    lens = _lens("zerodu")
    taken = lens.surfaces[1].material_post.filename.replace("\\", "/")
    assert taken.endswith("schott/misc/ZERODUR.yml")
    assert session_module._loose_glass_warnings(lens) == [
        _loose(1, "zerodu", "ZERODUR", "schott", "1.5424")
    ]


def test_the_strict_lookup_keeps_the_reference_and_the_wavelengths(monkeypatch):
    material = Material(
        "SF5", reference="schott", min_wavelength=0.4, max_wavelength=0.7
    )
    lens = _lens(material)
    original = Material.__init__
    looked_up = []

    def init(self, name, *args, **kwargs):
        if kwargs.get("match_policy") is MatchPolicy.STRICT:
            looked_up.append(
                (
                    name,
                    kwargs.get("reference"),
                    kwargs.get("min_wavelength"),
                    kwargs.get("max_wavelength"),
                )
            )
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(Material, "__init__", init)
    assert session_module._loose_glass_warnings(lens) == []
    assert looked_up == [("SF5", "schott", 0.4, 0.7)]


def test_the_check_does_not_change_the_lens():
    lens = _loose_lens()
    before = json_safe(lens.to_dict())
    assert len(session_module._loose_glass_warnings(lens)) == 3
    assert json_safe(lens.to_dict()) == before


@pytest.mark.parametrize("broken", ["raises", "nan"])
def test_no_index_leaves_the_warning_without_it(broken):
    lens = _lens("SF")
    material = lens.surfaces[1].material_post

    def n(wavelength, **kwargs):
        if broken == "raises":
            raise RuntimeError("no data")
        return math.nan

    material.n = n
    assert session_module._loose_glass_warnings(lens) == [
        _loose(1, "SF", "Li", "CsF", None)
    ]


def test_a_lookup_that_fails_otherwise_drops_only_its_own_surface(monkeypatch):
    lens = _lens("SF", "n-bk")
    original = Material.__init__
    tried = []

    def init(self, name, *args, **kwargs):
        if kwargs.get("match_policy") is MatchPolicy.STRICT and name == "SF":
            tried.append(name)
            raise OSError("database unreadable")
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(Material, "__init__", init)
    assert session_module._loose_glass_warnings(lens) == [_loose(2, *N_BK)]
    assert tried == ["SF"]


def test_a_failing_lookup_does_not_fail_the_load(session, monkeypatch):
    lens = _lens("SF")
    lens.ray_tracer.set_aiming("robust")  # no aiming warning on load
    handle = session._store(lens)["handle"]
    session.save_lens(handle, "sf.json")
    original = Material.__init__
    tried = []

    def init(self, name, *args, **kwargs):
        if kwargs.get("match_policy") is MatchPolicy.STRICT:
            tried.append(name)
            raise OSError("database unreadable")
        original(self, name, *args, **kwargs)

    monkeypatch.setattr(Material, "__init__", init)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = session.load_lens(path="sf.json")
    assert result["warnings"] == []
    assert tried == ["SF"]


def test_a_clean_lens_has_an_empty_warning_list(tmp_path, session):
    # the sample comes with paraxial aiming, which load_lens says
    assert session.load_lens(sample="CookeTriplet")["warnings"] == [
        session_module._AIMING_ON
    ]
    _, result = _pull(tmp_path, CookeTriplet())
    assert result["warnings"] == []


# -- polychromatic MTF --------------------------------------------------------

UNRELIABLE = "this tangential MTF is unreliable and can read far too high"
# DoubleGauss lateral color in um with real aiming, at these field fractions:
# 5.18 (0.5), 5.92 (0.7), 3.66 (1.0). At 100 lp/mm that is over 0.5 line period
# at 0.5 and 0.7.
NU = 100.0


def _gauss() -> Optic:
    """A DoubleGauss aimed as load_lens gives it."""
    lens = DoubleGauss()
    lens.ray_tracer.set_aiming("robust")
    return lens


def _spread_mm(lens: Optic, hy: float, wavelengths) -> float:
    ys = [
        float(
            lens.trace_generic(Hx=0.0, Hy=hy, Px=0.0, Py=0.0, wavelength=w).y.item()
        )
        for w in wavelengths
    ]
    return max(ys) - min(ys)


def _note(lens: Optic, hy: float, nu: float, wavelengths) -> str:
    span = _spread_mm(lens, hy, wavelengths)
    return (
        f"; lateral color {span * 1000.0:.3g} um = {span * nu:.2f} line periods "
        f"over {len(wavelengths)} wavelengths: {UNRELIABLE}"
    )


def _mtf(lens: Optic, fraction: float, nu: float, system=None):
    criterion = Criterion(
        id="mtf",
        metric="mtf_poly",
        field_fraction=fraction,
        sample={"frequency_lpmm": nu},
        comparator="ge",
        threshold=0.0,
        klass="target",
        sources=(),
        note="",
    )
    system = system or assess._system_from_lens(lens)
    return design_metrics.measure(lens, criterion, system)


def _wavelengths(lens: Optic) -> list[float]:
    return [float(w) for w in lens.wavelengths.get_wavelengths()]


@pytest.mark.parametrize("periods, noted", [(0.499, False), (0.501, True)])
def test_the_note_starts_above_half_a_line_period(periods, noted):
    lens = _gauss()
    nu = periods / _spread_mm(lens, 1.0, _wavelengths(lens))
    m = _mtf(lens, 1.0, nu)
    assert m.value is not None
    if noted:
        assert m.basis.endswith(_note(lens, 1.0, nu, _wavelengths(lens)))
        assert m.unreliable == _reason(1.0, nu)
    else:
        assert "lateral color" not in m.basis
        assert m.unreliable == ""


def test_evaluate_says_lateral_color_in_the_basis(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    row = session.evaluate(handle, ["mtf_poly"], [0.7], [NU])["rows"][0]
    lens = _gauss()
    assert row["basis"].endswith(_note(lens, 0.7, NU, _wavelengths(lens)))


def test_one_wavelength_gives_no_note():
    lens = DoubleGauss()
    lens.wavelengths.wavelengths = [
        w for w in lens.wavelengths.wavelengths if w.is_primary
    ]
    m = _mtf(lens, 0.7, NU)
    assert m.value is not None
    assert "lateral color" not in m.basis
    assert m.unreliable == ""


def test_a_wavelength_with_weight_zero_does_not_count():
    lens = DoubleGauss()
    system = assess._system_from_lens(lens)
    system = type(system)(**{**vars(system), "wavelength_weights": (0.0, 1.0, 0.0)})
    m = _mtf(lens, 0.7, NU, system)
    assert m.value is not None
    assert "lateral color" not in m.basis
    assert m.unreliable == ""


def test_the_note_changes_no_value():
    lens = DoubleGauss()
    system = assess._system_from_lens(lens)
    t, s = design_metrics.polychromatic_mtf(lens, system, 0.7, NU)
    m = _mtf(lens, 0.7, NU)
    assert m.value == min(t, s)
    plain = f"T = {t:.4f}, S = {s:.4f}, graded min(T, S)"
    assert m.basis.endswith(plain + _note(lens, 0.7, NU, _wavelengths(lens)))


def test_a_chief_ray_refused_for_the_note_keeps_the_value(monkeypatch):
    lens = DoubleGauss()
    real_mtf = design_metrics._poly_mtf
    real_chief = design_metrics._chief
    done = []
    refused = []

    def mtf(*args):
        out = real_mtf(*args)
        done.append(out)
        return out

    def chief(*args):
        if done:
            refused.append(args)
            raise design_metrics.MetricRefused("the chief ray is lost")
        return real_chief(*args)

    monkeypatch.setattr(design_metrics, "_poly_mtf", mtf)
    monkeypatch.setattr(design_metrics, "_chief", chief)
    m = _mtf(lens, 0.7, NU)
    assert refused
    assert m.value == min(done[0].t, done[0].s)
    assert "lateral color" not in m.basis
    assert m.unreliable == ""


def _grade(session, tmp_path, monkeypatch, grid, worst_hy) -> dict:
    """Grade DoubleGauss' MTF over ``grid`` with ``worst_hy`` made the worst.

    The threshold is 0, so the number would pass; the row is refused because
    its MTF is unreliable.

    The criteria weigh the middle wavelength 0; the lens weighs all three 1.
    """
    real = design_metrics._poly_mtf

    def mtf(lens, system, hy, nu):
        result = real(lens, system, hy, nu)
        if math.isclose(hy, worst_hy, abs_tol=1e-9):
            return replace(result, t=0.0, s=0.0)
        return result

    monkeypatch.setattr(design_metrics, "_poly_mtf", mtf)
    lens = DoubleGauss()
    spec = assess._system_from_lens(lens)
    document = {
        "task_id": "synthetic",
        "system": {
            "aperture_type": spec.aperture_type,
            "aperture_value": spec.aperture_value,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": spec.field_max_deg,
            "field_rel_tol": 0.005,
            "wavelengths_um": list(spec.wavelengths_um),
            "primary_wavelength_um": spec.primary_wavelength_um,
            "wavelength_weights": [1.0, 0.0, 1.0],
            "field_grid": list(grid),
            "require_real_glass": False,
        },
        "criteria": [
            {
                "id": "mtf",
                "metric": "mtf_poly",
                "class": "required",
                "sample": {"frequency_lpmm": NU},
                "comparator": "ge",
                "threshold": 0.0,
                "sources": [{"section": "acceptance", "quote": "synthetic"}],
                "note": "",
            }
        ],
    }
    (tmp_path / "criteria.json").write_text(json.dumps(document), encoding="utf-8")
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    result = session.grade(handle, "criteria.json")
    assert result["system"]["verdict"] == "pass", result["why"]
    assert result["rows"][0]["verdict"] == "refused", result["rows"][0]["why"]
    assert result["verdict"] == "refused", result["why"]
    return result["rows"][0]


def _extremes(lens: Optic) -> list[float]:
    return [_wavelengths(lens)[0], _wavelengths(lens)[2]]


def test_grade_names_the_unreliable_fields_the_worst_pick_dropped(
    session, tmp_path, monkeypatch
):
    row = _grade(session, tmp_path, monkeypatch, (0.0, 0.5, 0.7, 1.0), 0.0)
    assert row["basis"].startswith("worst over the field grid at fraction 0:")
    assert row["basis"].endswith(
        "graded min(T, S); unreliable MTF at field 0.5, 0.7: lateral color over "
        "0.5 line period"
    )


def test_grade_does_not_list_the_worst_field_a_second_time(
    session, tmp_path, monkeypatch
):
    row = _grade(session, tmp_path, monkeypatch, (0.0, 0.7, 1.0), 0.7)
    lens = _gauss()
    assert row["basis"].endswith(_note(lens, 0.7, NU, _extremes(lens)))
    assert "unreliable MTF at field" not in row["basis"]


def test_grade_lists_the_others_after_the_worst_fields_own_note(
    session, tmp_path, monkeypatch
):
    row = _grade(session, tmp_path, monkeypatch, (0.0, 0.5, 0.7, 1.0), 0.7)
    lens = _gauss()
    assert row["basis"].endswith(
        _note(lens, 0.7, NU, _extremes(lens))
        + "; unreliable MTF at field 0.5: lateral color over 0.5 line period"
    )


# -- an unreliable MTF is not graded, and the tools say so ----------------

UNRELIABLE_FIX = (
    "reduce lateral color until it is under half a line period at this frequency"
)
NOTICE = "; MTF not graded, unreliable (lateral color): "


def _reason(hy: float, nu: float, fraction: float | None = None, lens=None) -> str:
    lens = _gauss() if lens is None else lens
    span = _spread_mm(lens, hy, _wavelengths(lens))
    end = "" if fraction is None else f" at fraction {fraction:g}"
    return (
        f"lateral color {span * 1000.0:.3g} um is {span * nu:.2f} line periods "
        f"at {nu:g} lp/mm (limit 0.5){end}"
    )


def _grade_warning(cid: str, reason: str) -> str:
    return f"unreliable_mtf: {cid}: {reason}; the row is not graded. Tell the user."


def _evaluate_warning(field: float, nu: float) -> str:
    return (
        f"unreliable_mtf: mtf_poly at field {field:.4g}, {nu:g} lp/mm: "
        f"{_reason(field, nu)}; do not rely on the value. Tell the user."
    )


def _mtf_row(cid="mtf", fraction=0.7, nu=NU, klass="required", threshold=0.0):
    row = {
        "id": cid,
        "metric": "mtf_poly",
        "class": klass,
        "sample": {"frequency_lpmm": nu},
        "comparator": "ge",
        "threshold": threshold,
        "sources": [{"section": "acceptance", "quote": "synthetic"}],
        "note": "",
    }
    if fraction is not None:
        row["field_fraction"] = fraction
    return row


def _efl_row(low: float, high: float) -> dict:
    return {
        "id": "efl",
        "metric": "efl_mm",
        "class": "required",
        "comparator": "within",
        "threshold": [low, high],
        "sources": [{"section": "acceptance", "quote": "synthetic"}],
    }


EFL_PASSES = _efl_row(1.0, 1000.0)
EFL_FAILS = _efl_row(1.0, 2.0)


def _write_rows(tmp_path, rows, grid=(0.0, 0.7, 1.0)) -> str:
    """A criteria file that DoubleGauss matches, every wavelength weighed 1."""
    spec = assess._system_from_lens(DoubleGauss())
    document = {
        "task_id": "synthetic",
        "system": {
            "aperture_type": spec.aperture_type,
            "aperture_value": spec.aperture_value,
            "aperture_rel_tol": 0.02,
            "field_type": "angle",
            "field_max_deg": spec.field_max_deg,
            "field_rel_tol": 0.005,
            "wavelengths_um": list(spec.wavelengths_um),
            "primary_wavelength_um": spec.primary_wavelength_um,
            "wavelength_weights": [1.0, 1.0, 1.0],
            "field_grid": list(grid),
            "require_real_glass": False,
        },
        "criteria": rows,
    }
    (tmp_path / "criteria.json").write_text(json.dumps(document), encoding="utf-8")
    return "criteria.json"


def _graded(session, tmp_path, rows, grid=(0.0, 0.7, 1.0), aiming="robust") -> dict:
    path = _write_rows(tmp_path, rows, grid)
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    session._get(handle).ray_tracer.set_aiming(aiming)
    result = session.grade(handle, path)
    assert result["system"]["verdict"] == "pass", result["why"]
    return result


def test_an_unreliable_row_that_would_pass_is_refused_with_its_value(
    session, tmp_path
):
    # the value is compared bit for bit, so without a solved aim
    result = _graded(session, tmp_path, [_mtf_row()], aiming="paraxial")
    row = result["rows"][0]
    reason = _reason(0.7, NU, lens=DoubleGauss())
    assert row["verdict"] == "refused"
    assert row["why"] == f"not graded: {reason}"
    assert row["code"] == "metric_refused"
    assert row["fix"] == UNRELIABLE_FIX
    assert row["value"] == _mtf(DoubleGauss(), 0.7, NU).value
    assert row["basis"].endswith(UNRELIABLE)
    assert "unreliable" not in row
    assert result["warnings"] == [_grade_warning("mtf", reason)]
    assert result["verdict"] == "refused"
    assert result["why"] == f"required row(s) refused: mtf{NOTICE}mtf"
    json.dumps(result, allow_nan=False)


def test_an_unreliable_row_that_would_miss_is_refused_not_failed(session, tmp_path):
    result = _graded(session, tmp_path, [_mtf_row(threshold=0.999)])
    assert result["rows"][0]["verdict"] == "refused"
    assert result["rows"][0]["value"] < 0.999
    assert result["verdict"] == "refused"


@pytest.mark.parametrize(
    "grid, worst, nu, named",
    [
        # only the worst field is affected
        ((0.0, 0.7, 1.0), 0.7, NU, 0.7),
        # only a field the worst pick dropped
        ((0.0, 0.7, 1.0), 0.0, NU, 0.7),
        # three affected, the largest in the middle and not the worst
        ((0.5, 0.7, 1.0), 0.5, 170.0, 0.7),
    ],
)
def test_a_grid_row_names_the_field_with_the_most_periods(
    session, tmp_path, monkeypatch, grid, worst, nu, named
):
    real = design_metrics._poly_mtf

    def mtf(lens, system, hy, frequency):
        result = real(lens, system, hy, frequency)
        if math.isclose(hy, worst, abs_tol=1e-9):
            return replace(result, t=0.0, s=0.0)
        return result

    monkeypatch.setattr(design_metrics, "_poly_mtf", mtf)
    result = _graded(session, tmp_path, [_mtf_row(fraction=None, nu=nu)], grid)
    row = result["rows"][0]
    assert row["basis"].startswith(f"worst over the field grid at fraction {worst:g}:")
    reason = _reason(named, nu, named)
    assert row["verdict"] == "refused"
    assert row["why"] == f"not graded: {reason}"
    assert result["warnings"] == [_grade_warning("mtf", reason)]


def test_a_grid_row_with_equal_periods_names_the_first_field(
    session, tmp_path, monkeypatch
):
    # Faked: the same chief-ray heights at every field, so the periods tie.
    def chief(lens, hy, wavelength):
        return 0.0, (wavelength - 0.55) * 0.05

    monkeypatch.setattr(design_metrics, "_chief", chief)
    # the blur is measured from the chief ray too: the faked one must not count
    monkeypatch.setattr(design_metrics, "_blur", lambda *a: 0.0)
    result = _graded(session, tmp_path, [_mtf_row(fraction=None)], (0.5, 0.7, 1.0))
    assert result["rows"][0]["why"].endswith("(limit 0.5) at fraction 0.5")


def test_an_unreliable_target_row_leaves_a_pass_with_the_notice(session, tmp_path):
    result = _graded(session, tmp_path, [EFL_PASSES, _mtf_row(klass="target")])
    assert result["rows"][1]["verdict"] == "refused"
    assert result["warnings"] == [_grade_warning("mtf", _reason(0.7, NU))]
    assert result["verdict"] == "pass"
    assert result["why"] == f"all 1 required row(s) pass{NOTICE}mtf"


def test_a_failing_row_wins_and_the_notice_stays(session, tmp_path):
    rows = [_mtf_row("z_mtf"), EFL_FAILS, _mtf_row("a_mtf", 0.5, klass="target")]
    result = _graded(session, tmp_path, rows)
    assert result["verdict"] == "fail"
    assert result["why"] == f"required row(s) fail: efl{NOTICE}z_mtf, a_mtf"
    assert result["warnings"] == [
        _grade_warning("z_mtf", _reason(0.7, NU)),
        _grade_warning("a_mtf", _reason(0.5, NU)),
    ]


@pytest.mark.parametrize("periods, verdict", [(0.499, "pass"), (0.501, "refused")])
def test_a_row_is_refused_above_half_a_line_period(
    session, tmp_path, periods, verdict
):
    lens = _gauss()
    nu = periods / _spread_mm(lens, 1.0, _wavelengths(lens))
    result = _graded(session, tmp_path, [_mtf_row(fraction=1.0, nu=nu)])
    assert result["rows"][0]["verdict"] == verdict
    assert result["verdict"] == verdict
    assert len(result["warnings"]) == (verdict == "refused")
    assert ("MTF not graded" in result["why"]) == (verdict == "refused")


def test_evaluate_warns_once_per_affected_row(session):
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    result = session.evaluate(handle, ["mtf_poly"], [0.5, 0.7], [60.0, NU])
    assert result["warnings"] == [
        _evaluate_warning(0.5, NU),
        _evaluate_warning(0.7, NU),
    ]
    assert len(result["rows"]) == 4
    for row in result["rows"]:
        assert row["value"] is not None
        assert (row["why"], row["code"], row["fix"]) == ("", None, None)
        assert "unreliable" not in row
    json.dumps(result, allow_nan=False)


def test_a_clean_lens_grades_evaluates_and_saves_without_warnings(session, tmp_path):
    path = _write_rows(tmp_path, [_mtf_row(nu=20.0)])
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    graded = session.grade(handle, path)
    assert graded["warnings"] == []
    assert graded["why"] == "all 1 required row(s) pass"
    assert session.evaluate(handle, ["mtf_poly"], [0.7], [20.0])["warnings"] == []
    saved = session.save_candidate(handle, "clean", criteria_path=path)
    assert saved["grade"]["warnings"] == []


@pytest.mark.parametrize("cause", ["rays", "nan"])
def test_an_ordinary_refusal_is_not_called_unreliable(
    session, tmp_path, monkeypatch, cause
):
    nu = NU
    if cause == "nan":
        real = design_metrics._poly_mtf
        monkeypatch.setattr(
            design_metrics,
            "_poly_mtf",
            lambda *a: replace(real(*a), t=math.nan, s=math.nan),
        )
    else:

        def failed(lens, hy, wavelength):
            raise design_metrics.MetricRefused("rays fail (non-finite)")

        monkeypatch.setattr(design_metrics, "_require_no_failed_rays", failed)
    result = _graded(session, tmp_path, [_mtf_row(nu=nu)])
    row = result["rows"][0]
    assert (row["verdict"], row["value"]) == ("refused", None)
    assert row["fix"] == assess._GRADE_ROW_FIX
    assert result["warnings"] == []
    assert result["why"] == "required row(s) refused: mtf"
    assert _mtf(DoubleGauss(), 0.7, nu).unreliable == ""
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    assert session.evaluate(handle, ["mtf_poly"], [0.7], [nu])["warnings"] == []


def test_another_metric_on_the_colored_lens_is_not_called_unreliable():
    lens = DoubleGauss()
    criterion = Criterion(
        id="color",
        metric="lateral_color_um",
        field_fraction=0.7,
        sample={},
        comparator="le",
        threshold=0.0,
        klass="target",
        sources=(),
        note="",
    )
    m = design_metrics.measure(lens, criterion, assess._system_from_lens(lens))
    assert m.value > 5.0
    assert m.unreliable == ""


@pytest.mark.parametrize("klass", ["required", "target"])
def test_the_notice_survives_saving_and_promoting(session, tmp_path, klass):
    path = _write_rows(tmp_path, [EFL_PASSES, _mtf_row(klass=klass)])
    handle = session.load_lens(sample="DoubleGauss")["handle"]
    saved = session.save_candidate(handle, "dg", criteria_path=path)
    assert saved["verify"]["verdict"] == "pass", saved["verify"]["why"]
    assert set(saved["grade"]) == {"verdict", "why", "warnings"}
    assert saved["grade"]["warnings"] == [_grade_warning("mtf", _reason(0.7, NU))]
    assert saved["grade"]["why"].endswith(f"{NOTICE}mtf")
    json.dumps(saved, allow_nan=False)
    if klass == "required":
        assert saved["grade"]["verdict"] == "refused"
        with pytest.raises(ValueError, match=r"\[optic_refused\]"):
            session.promote_best("dg", 1)
        promoted = session.promote_best("dg", 1, force=True, reason="color accepted")
        assert promoted["forced"] is True
    else:
        assert saved["grade"]["verdict"] == "pass"
        promoted = session.promote_best("dg", 1)
        assert promoted["forced"] is False
    assert set(promoted["grade"]) == {"verdict", "why"}
    assert promoted["grade"]["why"].endswith(f"{NOTICE}mtf")
    json.dumps(promoted, allow_nan=False)
    manifest = json.loads(
        (tmp_path / "candidates" / "dg.manifest.json").read_text(encoding="utf-8")
    )
    assert set(manifest["rows"][0]["grade"]) == {
        "verdict",
        "why",
        "criteria_path",
        "criteria_sha256",
    }
    again = session.save_candidate(handle, "dg")
    assert (again["seq"], again["grade"]) == (2, None)
