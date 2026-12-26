# Reading results

Which Optiland analysis answers which question, how to tell a colour problem from a
monochromatic one, what a ray-fan shape says about the cause, and how to notice that a
field did not trace at all. The analyses live in `optiland.analysis`; for their own
arguments see `references/analysis.md` of the skill that comes with Optiland.

Analyses used: `RayFan`, `SpotDiagram`, `ChromaticFocalShift`, `LateralColor`,
`SeidelDiagram`, `FieldCurvature`, `Distortion`.

## Which analysis for which question

| Question | Analysis | What it returns |
|---|---|---|
| How big is the blur at each field and wavelength? | `SpotDiagram` | `rms_spot_radius()`: `[field][wavelength]`, lens units (mm) |
| What shape is the aberration, and in which direction? | `RayFan` | `data[field_key][wavelength_key]["y"]` against `data["Py"]` (keys as in the snippet) |
| Is there axial colour? | `ChromaticFocalShift` | focal shift (mm) at the lens wavelengths |
| Is there lateral colour? | `LateralColor` | chief-ray height minus the primary wavelength's, per field (mm) |
| Which surface carries each third-order aberration? | `SeidelDiagram` | `data["per_surface"]` (5 rows, SI to SV) and `data["sum"]` |
| Does the image surface curve? | `FieldCurvature` | one entry per wavelength |
| How much does the image height depart from f-tan? | `Distortion` | `to_dict()["results"]["distortion"]`, signed percent |

Read figures for shape and topology and take every magnitude from the data, never off
an axis.

```python
import math

import numpy as np

import optiland.backend as be
from optiland.analysis import (
    ChromaticFocalShift,
    Distortion,
    FieldCurvature,
    LateralColor,
    RayFan,
    SeidelDiagram,
    SpotDiagram,
)
from optiland.samples.objectives import DoubleGauss
from optivibe_optiland.design import rms_wfe_by_wavelength, verify_system


def arr(x):
    return np.asarray(be.to_numpy(x), dtype=float)


lens = DoubleGauss()
lens.updater.update_paraxial()
assert verify_system(lens).verdict == "pass"

spot = SpotDiagram(lens).rms_spot_radius()  # mm
assert len(spot) == 3 and len(spot[0]) == 3
assert all(math.isfinite(float(v)) for field in spot for v in field)
assert len(FieldCurvature(lens).data) == 3  # one per wavelength
seidel = SeidelDiagram(lens).data
assert arr(seidel["per_surface"]).shape[0] == 5
assert np.allclose(arr(seidel["per_surface"]).sum(axis=1), arr(seidel["sum"]))
per_surface = arr(seidel["per_surface"])
carrier = {
    name: int(np.argmax(np.abs(per_surface[i]))) + 1
    for i, name in enumerate(("SI", "SII", "SIII", "SIV", "SV"))
}
print(carrier)  # the surface that contributes most to each term
assert all(1 <= k <= per_surface.shape[1] for k in carrier.values())
dist = np.asarray(Distortion(lens).to_dict()["results"]["distortion"], dtype=float)
assert np.isfinite(dist).all()
```

The five Seidel terms, what each looks like and what drives it (textbook optics):

| Term | Aberration | What you see | What drives it |
|---|---|---|---|
| SI | Spherical | Blur that grows steeply with pupil radius, the same at every field; an S-shaped fan | The bending and power split of the strongly curved surfaces; not the stop position |
| SII | Coma | A one-sided flare off axis; an even `y` fan; zero on axis | Stop position and element bending |
| SIII | Astigmatism | Tangential and sagittal foci apart, growing with the square of the field | Stop position (chief-ray heights on the surfaces), element bending, and the power and spacing layout |
| SIV | Petzval (field curvature) | The best-focus surface bends away from the plane | Surface powers and indices only (the sum of power over index): high-index positive elements, low-index negative elements, and positive and negative power separated. Not the stop, not bending |
| SV | Distortion | Image height off from f-tan, growing with the cube of the field | Stop position, symmetry of the layout about the stop |

Seidel terms are third order and paraxial. They say which surface to look at and the
sign of a cause; they are not the size of the real-ray aberration. A paraxial number
that disagrees with a real-ray one is not a measurement of the lens: read the field
curvature and distortion that matter from real rays (the `Distortion` and `RayFan`
data, or the helper rows).

## Colour first, or monochromatic first

Decide which kind of error you have before moving anything. Compare three numbers:
the wavefront at each wavelength, the axial focal shift and the lateral colour.

```python
by_wl = rms_wfe_by_wavelength(lens, 1.0)  # RMS waves at the edge field
focal = arr(ChromaticFocalShift(lens).data["defined_focal_shift"])  # mm
axial_um = (focal.max() - focal.min()) * 1000.0
edge_heights = [arr(a).ravel()[-1] for a in LateralColor(lens).data["lateral_color"]]
lateral_um = (max(edge_heights) - min(edge_heights)) * 1000.0  # mm to um
spread = max(by_wl.values()) - min(by_wl.values())
print(
    {wl: round(v, 2) for wl, v in by_wl.items()},
    round(axial_um),
    round(lateral_um, 1),
)
assert axial_um > 0 and lateral_um > 0 and spread >= 0
```

If the wavefront errors are about equal across the band and large, the error is
monochromatic: change the form, add freedom, or slow the system. A change of
dispersion will not help, though refractive index itself is a monochromatic lever
(Petzval, SIV; spherical, SI; see the table above and
`references/glass-and-manufacturability.md`). If they differ across the
band, or the axial or lateral number is comparable with the blur, colour is part of
it. A spot radius measured about the chief ray at one wavelength does not see lateral
colour; use the colour analyses for that, and the polychromatic rows of `grade`.

## Reading a ray fan

The fan plots the ray error at the image against pupil position, one curve per
wavelength. The shape names the cause, and the parts are separable: the odd part of the
`y` fan (`y(p) - y(-p)`) carries defocus and spherical aberration, the even part carries
coma. On axis the even part is zero by symmetry.

| Shape of the `y` fan | Cause |
|---|---|
| Straight tilted line | Defocus (move the image plane) |
| Cubic, S-shaped, flat at the centre | Spherical aberration |
| Even, parabolic, only off axis | Coma |
| `x` fan and `y` fan with different slopes | Astigmatism |
| Curves for different wavelengths apart | Axial colour (slope) or lateral colour (offset) |

```python
fan = RayFan(lens).data
assert "Py" in fan and "(0.0, 1.0)" in fan and "0.5876" in fan["(0.0, 1.0)"]
assert arr(fan["Py"]).shape == arr(fan["(0.0, 1.0)"]["0.5876"]["y"]).shape


def parts(field_key):
    y = arr(fan[field_key]["0.5876"]["y"])
    return float(np.nanmax(np.abs((y - y[::-1]) / 2))), float(
        np.nanmax(np.abs((y + y[::-1]) / 2))
    )


odd_axis, even_axis = parts("(0.0, 0.0)")
odd_edge, even_edge = parts("(0.0, 1.0)")
assert even_axis < 1e-9  # symmetry: no coma on axis
assert even_edge > 100 * even_axis + 1e-5  # a coma term appears off axis
print(round(odd_axis * 1000, 1), round(odd_edge * 1000, 1), round(even_edge * 1000, 2))
```

## A field that did not trace is not a clean field

A field whose rays do not trace gives `nan`, not an error. With the sample stretched to
a 70 degree field, `SpotDiagram` gives `nan` for the two outer fields and `RayFan`
all-`nan` curves for the outermost. Count the rays that land before you trust any number
or any figure.

```python
def finite_fraction(optic, hy):
    rays = optic.trace(
        Hx=0, Hy=hy, wavelength=0.5876, num_rays=6, distribution="hexapolar"
    )
    ok = np.isfinite(arr(rays.x)) & np.isfinite(arr(rays.y)) & (arr(rays.i) > 0)
    return float(ok.mean())


assert finite_fraction(lens, 1.0) == 1.0
stretched = DoubleGauss()
stretched.fields.fields.clear()
for y in (0.0, 40.0, 70.0):
    stretched.fields.add(y=y)
stretched.set_aperture("imageFNO", 2.0)
stretched.updater.update_paraxial()
assert finite_fraction(stretched, 1.0) == 0.0
bad = SpotDiagram(stretched).rms_spot_radius()
assert math.isnan(float(bad[1][0])) and math.isnan(float(bad[2][0]))
assert verify_system(stretched).verdict == "fail"  # the system check fails the lens
dead = arr(RayFan(stretched).data["(0.0, 1.0)"]["0.5876"]["y"])
assert np.isnan(dead).all()  # the fan of the outer field has no finite point
```

A field whose rays all fail is a field-coverage failure: reduce the field or open the
limiting aperture, and trace again. A merit
that becomes `nan` after an edit (a glass swap, a big step) means the same thing: find
the failing field and the physical cause; more optimization time never helps.

## Rules for reading

- A number belongs to a field and a wavelength. Name both beside it.
- Read the worst field, and say which. On-axis wavefront says nothing about astigmatism
  or field curvature.
- A layout is a meridional (y-z) projection. Overlaps and clearances read off it are
  not measurements; measure them.
- Compare numbers only within one reference convention (chief-ray or centroid for the
  spot, the same wavelength set), and say which one.
- A falling merit says a burst converged. Judge a change by the graded rows across the
  field, including the fields the merit does not weight.
- Read every verdict on one backend. The helpers pin NumPy and restore yours.
