# Grading and acceptance

What the numbers from `optivibe_optiland.design.grade` mean, which field and wavelength each one
is read at, and what to do before believing a good one. The vocabulary (metric names,
units, `sample` keys) is the table in `SKILL.md`; this file is how to read the result.

Analyses used: `Distortion`, `LateralColor`, `SpotDiagram`.

## What a row is

Every graded row is measured on the NumPy backend at the lens as it stands, with no
refocus, at the fields and wavelengths of the brief's `SystemSpec`. `GradeRow.basis`
says exactly what was measured: the field, the wavelength, the sampling and any
clamp. Quote it beside the number.

The system below has its field by angle. By paraxial image height it is
`field_type="paraxial_image_height", field_max_deg=None, field_max_mm=8.0`. The types
`"object_height"` and `"real_image_height"` take `field_max_mm` too. For a near object the
spec also has `object_distance_mm` (to the first surface) and `object_distance_rel_tol`;
`grade` fails a lens whose object is elsewhere.

```python
import math

import optiland.backend as be
from optiland.analysis import Distortion, LateralColor, SpotDiagram
from optiland.samples.objectives import DoubleGauss
from optivibe_optiland.design import (
    Criteria,
    Criterion,
    SystemSpec,
    grade,
    polychromatic_mtf,
)
from optivibe_optiland.design.criteria import Source

system = SystemSpec(
    aperture_type="FNO",
    aperture_value=5.0,
    aperture_rel_tol=0.02,
    field_type="angle",
    field_max_deg=14.0,
    field_rel_tol=0.01,
    wavelengths_um=(0.4861, 0.5876, 0.6563),
    primary_wavelength_um=0.5876,
    wavelength_weights=(1.0, 1.0, 1.0),
    field_grid=(0.0, 0.7, 1.0),
)


def row(cid, metric, fraction, comparator, threshold, sample=None, klass="required"):
    return Criterion(
        id=cid,
        metric=metric,
        field_fraction=fraction,
        sample=sample or {},
        comparator=comparator,
        threshold=threshold,
        klass=klass,
        sources=(Source(section="demo", quote=f"demo row {cid}"),),
        note="",
    )


mtf20 = {"frequency_lpmm": 20.0}
rows = (
    row("mtf_worst", "mtf_poly", None, "ge", 0.3, mtf20),
    row("mtf_axis", "mtf_poly", 0.0, "ge", 0.3, mtf20),
    row("mtf_edge", "mtf_poly", 1.0, "ge", 0.3, mtf20),
    row("spot_worst", "rms_spot_um", None, "le", 10.0),
    row("wfe_primary", "rms_wfe_waves", 1.0, "le", 0.5),
    row("wfe_worst_wl", "rms_wfe_waves", 1.0, "le", 0.5, {"wavelength": "worst"}),
    row("wfe_poly", "rms_wfe_poly_waves", 1.0, "le", 0.5),
    row("distortion", "distortion_pct", 1.0, "le", 3.0),
    row("lateral", "lateral_color_um", 1.0, "le", 30.0),
    row("illumination", "relative_illumination", 1.0, "ge", 0.6),
)
criteria = Criteria(task_id="demo", system=system, criteria=rows, approved_by=None)

lens = DoubleGauss()
lens.updater.update_paraxial()
result = grade(lens, criteria)
by_id = {r.criterion_id: r for r in result.rows}
for r in result.rows:
    print(r.criterion_id, r.verdict, round(r.value, 4), "|", r.basis[:80])
assert result.verdict == "fail"  # required rows fail, and the overall verdict says so
assert all(r.value is not None and math.isfinite(r.value) for r in result.rows)
```

## Worst field, in the right direction

A row with `field_fraction=None` is graded at the worst field of `system.field_grid`,
and "worst" is the end of the range on the failing side: the **minimum** for a `ge`
row (MTF, relative illumination), the **maximum** for a `le` row (blur, wavefront,
distortion, lateral colour); for a `within` row it is the field whose value is
furthest from the middle of `(lo, hi)`. The basis names the field it picked. Never read a
single headline number as the worst field until its basis says so; an on-axis
number says nothing about astigmatism, coma or field curvature.

Distortion, lateral colour and relative illumination are not measured on axis when
the field is left open, because the on-axis value is zero (or 1) by definition.

```python
per_field = [polychromatic_mtf(lens, system, hy, 20.0) for hy in (0.0, 0.7, 1.0)]
graded = [min(t, s) for t, s in per_field]  # graded as min(tangential, sagittal)
assert abs(by_id["mtf_worst"].value - min(graded)) < 1e-9
assert abs(by_id["mtf_axis"].value - graded[0]) < 1e-9
t0, s0 = per_field[0]
assert abs(t0 - s0) < 1e-6  # on axis the two orientations are equal
t1, s1 = per_field[-1]
assert abs(t1 - s1) > 1e-3  # off axis astigmatism splits them
print([round(g, 3) for g in graded])
```

Tangential and sagittal MTF are equal on axis and split off axis. A gate that
reads only one orientation lets an astigmatic field pass, so rows are graded on the
smaller of the two. If a plot shows the on-axis pair different, the plot is wrong,
not the lens.

## Polychromatic, not primary only

The MTF row is polychromatic: each wavelength's image is shifted to where its chief
ray lands, the images are summed with the brief's weights and the MTF is taken of the
sum, so lateral colour is inside the number. A per-wavelength MTF or Strehl cannot see lateral colour, because each
wavelength images well at its own height; a broadband lens can read well in every
single wavelength and still be blurred. For wavefront the row reads the primary
wavelength by default. Ask for `sample={"wavelength": "worst"}` to read the worst
of the band:

```python
assert by_id["wfe_worst_wl"].value >= by_id["wfe_primary"].value
print(by_id["wfe_worst_wl"].basis)
```

A passing wavefront row at the primary or at the worst wavelength is no proof of a
polychromatic limit: each sees one color and not lateral color. Grade that limit with
`rms_wfe_poly_waves` (all wavelengths together, the system's weights, as Zemax's RWCE
with all wavelengths).

```python
assert by_id["wfe_poly"].value > 0.0
print(by_id["wfe_poly"].basis)
```

## Cross-check an edge number a second way

A number that looks too good gets measured with a different Optiland analysis
before it goes in the report. Three that are independent of the helpers:

```python
LC = LateralColor(lens)
heights = [float(be.to_numpy(a).ravel()[-1]) for a in LC.data["lateral_color"]]
spread_um = (max(heights) - min(heights)) * 1000.0  # mm to um, last field row
assert abs(spread_um - by_id["lateral"].value) < 0.05 * by_id["lateral"].value + 0.1

dist = Distortion(lens).to_dict()["results"]["distortion"][0]  # signed percent
assert abs(abs(dist[-1]) - by_id["distortion"].value) < 0.1

spot = SpotDiagram(lens).rms_spot_radius()  # [field][wavelength], mm
edge_um = 1000.0 * math.sqrt(sum(float(r) ** 2 for r in spot[-1]) / len(spot[-1]))
assert abs(edge_um - by_id["spot_worst"].value) < 0.2 * edge_um
print(round(spread_um, 2), round(dist[-1], 3), round(edge_um, 1))
```

Lateral colour here is the spread of the chief-ray image height over the band (the
helper) against Optiland's height difference from the primary wavelength: they agree.
The spot analysis is per wavelength about its own reference and the row is
polychromatic about one centroid, so agreement is to a fraction, not to the digit.
The two also sample the pupil differently; criteria are graded by `rms_spot_um`.

## Yardsticks

These are optics facts. Use them to say how far a number is from good.

- **Airy radius** of the diffraction spot: `1.22 * wavelength * F/#`. For F/5 at
  0.5876 um that is 3.6 um. An RMS spot radius well above the Airy radius is limited by
  aberration, not by diffraction.
- **Marechal criterion**: RMS wavefront error of 0.07 waves or less is
  diffraction limited. Strehl is about `exp(-(2 * pi * sigma) ** 2)` for `sigma`
  waves, so 0.07 gives 0.82. It is a small-aberration approximation (sigma up to
  about 0.1 waves); beyond that do not quote a Strehl from it.
- **Sensor Nyquist** is `1000 / (2 * pixel_um)` lp/mm: a 5 um pixel is 100 lp/mm,
  a 3 um pixel about 167. Put the frequency the brief names in
  `sample["frequency_lpmm"]`; do not grade at a frequency the optics cannot
  reach (the diffraction cutoff is `1000 / (wavelength_um * F/#)` lp/mm, 340 lp/mm
  at F/5 and 0.5876 um).

```python
fno, wl = 5.0, 0.5876
airy_um = 1.22 * wl * fno
strehl = lambda sigma: math.exp(-((2 * math.pi * sigma) ** 2))
assert abs(airy_um - 3.584) < 0.01
assert 0.80 < strehl(0.07) < 0.85
nyquist = lambda pixel_um: 1000.0 / (2.0 * pixel_um)
assert nyquist(5.0) == 100.0
cutoff = 1000.0 / (wl * fno)
assert round(cutoff) == 340
assert cutoff > nyquist(5.0)  # a 5 um sensor is inside the cutoff at F/5
print(round(airy_um, 2), round(by_id["wfe_primary"].value, 2), round(cutoff))
```

The diffraction yardsticks belong to the **working** F/#, which follows the real
marginal rays; the paraxial image-space F/# that `verify_system` matches to the brief
is what the brief states. They are close for a moderate infinite-conjugate aperture on
axis and drift apart with speed, field and a near object. On axis the metric
`working_fno` gives the working one (`evaluate`, `grade`); for the edge field ask
Optiland:

```python
from optiland.utils import get_working_FNO
from optivibe_optiland.design.metrics import working_fno

paraxial = float(be.to_numpy(lens.paraxial.FNO()))
working_axis = working_fno(lens)
working_edge = float(get_working_FNO(lens, (0, 1), lens.primary_wavelength))
print(paraxial, round(working_axis, 3), round(working_edge, 3))
assert abs(working_axis - paraxial) < 0.02 * paraxial
assert abs(working_edge - working_axis) > 0.01  # the edge field is a slower cone
```

Use the working F/# for the Airy radius and the cutoff when the lens is fast (a fast
lens departs from the paraxial value) or the field is wide, and say which you used.

## When the system does not match, nothing is graded

`grade` runs the system check first. If the lens is not the brief's F/#, field,
object distance or wavelengths, or does not trace, no metric is measured: every graded
row is `refused` with the system's reason and the overall verdict is the system's.

```python
wrong = DoubleGauss()
wrong.updater.update_paraxial()
wrong.set_aperture("imageFNO", 3.0)
wrong.updater.update_paraxial()
refusal = grade(wrong, criteria)
assert refusal.verdict != "pass"
assert all(r.verdict == "refused" for r in refusal.rows)
print(refusal.why[:80])
```

A refused row is not a pass and not a fail of the lens; it says nothing was
measured, except on an unreliable MTF row, which keeps its value. An
`unreliable_mtf` warning names its cause. Lateral color is over half a line period at
that frequency, so the MTF can read far too high: tell the user, and lower the lateral
color (merit rows: [merit reference](merit-and-optimization.md)). Or the blur is over
0.8 of the PSF window, so the image is too wide for this MTF: tell the user, and
refocus the lens or reduce its blur. Do not lower the
frequency, make the row a target, drop it or drop a wavelength to get a pass. A
`ray_aiming` warning from `evaluate` or `grade` says that rays aimed at the real stop give
another spot, wavefront or `working_fno` than the value or verdict beside it, or, under "Not compared",
that iterative aiming gave no value there: tell the user, set the aiming it names with
`set_system`, if it names one, and measure again. A `paraxial_fno` warning from
`evaluate` or `grade` says that the object is at a finite distance, so the F/# behind an `fno`
value or an F/# aperture is the focal length over the entrance pupil, not the working
F/# at that distance, which `working_fno` gives: tell the user. With the system check passing, the
overall verdict is `fail` if any required row fails, else `refused` if any required row is
refused, else `pass`: a failing row outranks a refused one.

## Rules of acceptance

- Only `required` rows decide the verdict. `target` rows are reported and never
  change it. Floors and ceilings come from the brief; never move one after a fail.
- Quote the basis with every number: field, wavelength, plane. The helpers measure
  at the image plane the lens has, without refocusing. Do not mix that with a
  best-focus number from another tool; if you refocus, say so and report both.
- A non-finite value, a lost chief ray, or too few surviving rays refuses the row
  (aperture-clipped rays are dropped in the spot and wavefront rows; a vignetted
  marginal-ring ray refuses relative illumination). Never read a missing number
  as zero, and never read a suspiciously perfect one as perfection: look at the
  basis and measure it a second way.
- Merits from different operands or weights are not comparable. Compare two
  designs on the same criteria, by the graded rows and by one fixed set: EFL,
  F/#, track, worst-field MTF at one frequency, worst-field spot, distortion.
- A falling merit is not an improvement. Re-grade after every keep-or-revert.
- Grade the final lens after reloading it from the saved file.
- Image quality is not one criterion: spot radius, wavefront and MTF rank designs
  differently, so turn "good image quality" into rows before designing.
