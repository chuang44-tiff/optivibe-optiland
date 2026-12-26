# Glass and manufacturability

Which glass to move, when to move it, and the thickness floors that keep a design
buildable. Glass is the last lever: get the form right first. Every glass here is a
real catalog glass looked up with `optiland.materials.Material`; a model glass from
an `index` variable is not a design (the helpers warn `index_variable_replaces_glass`).

## Looking a glass up

```python
import math

import optiland.backend as be
from optiland.analysis import ChromaticFocalShift
from optiland.materials import Material
from optiland.materials.material_utils import get_nd_vd, get_neighbour_glasses
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import DoubleGauss, TessarLens
from optivibe_optiland.design import rms_wfe_by_wavelength, verify_system


def num(x):
    return float(be.to_numpy(x).ravel()[0])


def anomaly(name):
    """Departure of Pg,F from the normal line 0.6438 - 0.001682 Vd."""
    return num(Material(name).dPgF())


crown, anomalous = Material("N-BK7"), Material("N-FK51A")
assert 1.51 < num(crown.n(0.5876)) < 1.52 and 63 < num(crown.abbe()) < 65
assert 84 < num(anomalous.abbe()) < 85
assert abs(anomaly("N-BK7")) < 0.005  # an ordinary glass sits on the line
assert anomaly("N-FK51A") > 0.03  # a fluor crown is far above it
print({n: round(anomaly(n), 4) for n in ("N-BK7", "N-SK15", "N-FK51A", "F2", "N-SF6")})
```

`Material.abbe()`, `.PgF()` and `.dPgF()` are computed from the glass's dispersion
formula, at the d, F, C and g lines; `dPgF()` is `PgF - (0.6438 - 0.001682 * Vd)`.
They evaluate the formula at those lines for every glass, so compare the lines with
the glass's fitted range first (see "Reading the band"). Pg,F by itself says little,
because along the normal line it falls as Vd rises; the **departure** from the line,
`dPgF()`, tells you a glass is anomalous.

Neighbours in the glass map are a search in `(n_d, V_d)` only, unweighted. Give
`get_neighbour_glasses` the glasses as `glass_dict`, each name with its `(n_d, V_d)`.

```python
candidates = ["N-BK7", "N-SK15", "N-SK16", "N-SK2", "N-LAK9", "N-F2", "F2", "N-SF6"]
glass_dict = {name: get_nd_vd(name) for name in candidates}
near = get_neighbour_glasses("N-SK15", glass_dict=glass_dict, num_neighbours=3)
print(near)
assert "N-SK15" not in near and len(near) == 3
```

A neighbour in `(n_d, V_d)` is not a substitute: its partial dispersion, edge
thickness and price all differ. Treat the list as candidates to trial, never as an
answer. The same catalog name can exist in more than one vendor catalog, so name the
catalog you mean when it matters.

## Two colour levers

Primary colour is the spread of focus between the blue and red ends of the band; it
is controlled by the **Abbe number** (V) of the crown and flint. Secondary spectrum
is the leftover once those two ends agree; it is controlled by **partial
dispersion**. An Abbe-only pair can fix primary colour and never remove the secondary
spectrum. To reduce secondary colour you need a pair whose Pg,F match while their V
stay far apart, which means one anomalous glass (a fluor or fluor-phosphate crown).
The fluor crowns are the low-dispersion end: `N-FK51A` reads Vd 84.5 here, against
64.2 for `N-BK7`.

Tell which lever to pull from the wavefront at the worst field and the focal shift:

```python
lens = DoubleGauss()
lens.updater.update_paraxial()
assert verify_system(lens).verdict == "pass"
by_wavelength = rms_wfe_by_wavelength(lens, 1.0)  # F, d, C at the edge field
print({wl: round(v, 3) for wl, v in by_wavelength.items()})
focus = ChromaticFocalShift(lens).data["defined_focal_shift"]  # mm at F, d, C
f_f, f_d, f_c = (num(v) for v in focus)
primary = f_c - f_f  # the two ends of the band apart: the Abbe lever
secondary = f_d - 0.5 * (f_f + f_c)  # the middle off the line between them
print(round(primary, 4), round(secondary, 4))
assert len(by_wavelength) == 3
assert abs(primary) > abs(secondary)  # this sample is mostly primary colour
```

- Wavefront errors large and about equal at every wavelength: the limit is
  monochromatic (form, asphere, more elements). Swapping for a different dispersion
  (Abbe number, partial dispersion) will not fix it; the refractive index itself is a
  monochromatic lever (Petzval, SIV; spherical, SI), so a swap chosen for index can
  still help.
- Errors that differ between wavelengths, or a focal shift that is a sizeable part of
  the blur: colour is part of it. If the F and C foci are apart (`primary` large) the
  lever is the Abbe numbers of the crown and flint. If they are close but the d focus
  sits off the line between them (`secondary` large, or a g line that lags) the lever
  is partial dispersion: an anomalous glass, the flint's anomaly down and the crown's
  up, near the incumbent's V first.
- Read the real-ray number beside any paraxial colour estimate; the paraxial terms are
  large and cancel, and a small error in them is a large error in the residual.

## Glass last, on a lens at rest

Optimize radii and thicknesses first (see
`references/merit-and-optimization.md` for the rest test). A glass swap on a lens
that is already tuned to its old glass usually breaks it:

```python
lens = TessarLens()
lens.updater.scale_system(6.0 / num(lens.paraxial.f2()))
assert verify_system(lens).verdict == "pass"
lens.updater.set_material(Material("N-BK7"), 1)
swapped = verify_system(lens)
print(swapped.verdict, swapped.why[:90])
assert swapped.verdict == "fail"  # an edge thickness went negative
```

On a converged 6 mm f/2 Tessar the same kind of swap gave a NaN merit, and
`optimize_and_verify` refused to start ("starting merit is not finite"). The fix that
worked was to restart from a slow aperture (f/8) and run the whole ramp again in eight
stages. Four glass trials made that way all came out worse than the sample's own glass,
and the on-axis wavefront stayed near 4.2 to 4.5 waves in every one. A glass swap does
not repair a form that cannot reach the speed.

Judge a swap the way you judge any change: the same merit, the same number of
evaluations for the control and the trial, and the graded rows, not the merit.

## Thickness floors before the optimizer, not after

Put the floors in the first problem, as one-sided operands (see the builder in
`references/merit-and-optimization.md`). A floor added after a part has gone thin is a
repair, and the optimizer will already be sitting on the wall. Negative thickness is
the quiet failure: it barely moves the RMS spot.

One exception, with the `optimize` tool: a form that still has to move a lot may take one
run without floors first, then runs with them ("When a run with floors gets stuck" in the
merit reference). Only a lens kept by a run with floors on, and
without a floor warning, counts.

```python
lens = DoubleGauss()
lens.updater.update_paraxial()
problem = OptimizationProblem()
for k in range(1, 11):
    for kind in ("center_thickness", "edge_thickness"):
        problem.add_operand(
            kind,
            target=0.0,
            weight=0.0,
            input_data={"optic": lens, "surface_number": k},
        )
values = [num(op.value) for op in problem.operands]
centre, edge = values[0::2], values[1::2]
print([(round(c, 2), round(e, 2)) for c, e in zip(centre, edge)])
assert edge[0] < centre[0]  # a biconvex element is thinner at its rim than on axis

lens.updater.set_thickness(-1.0, 3)
broken = verify_system(lens)
assert broken.verdict == "fail" and "thickness" in broken.why
```

Edge thickness is the one that bites. On a converging element it is smaller than the
centre; the edge of an element is its centre thickness minus the front sag plus the
back sag at the clear aperture. The builder in the merit reference sets floors as fractions of the starting
thickness (glass edge 0.2, glass centre 0.4, air edge 0.1). For a lens of 6 mm focal
length these absolute floors have served: glass edge 0.12 to 0.2 mm, air edge 0.03 to
0.05 mm, glass centre 0.2 to 0.35 mm. Redo floors and bounds at the scale you have, and
if a stage comes back "fail ... restored", read that section of the merit reference
before rerunning.
A cemented join is not a "tight gap": keep it cemented and keep air-gap floors for air.

## Reading the band

Vd needs the fitted range to cover 0.4861 to 0.6563 um, and Pg,F also the g line at
0.4358 um, so check 0.4358 to 0.6563 um. For a band outside that
(SWIR, MWIR, LWIR, UV) take the brief's band edges and use band numbers computed from
`n` at those wavelengths; the visible numbers are not valid there. Check that a
glass's tabulated range covers your band before trusting an index.

```python
def covers(name, low_um, high_um):
    lo, hi = Material(name).spectral_range()
    return lo <= low_um and high_um <= hi


assert covers("N-BK7", 0.4358, 0.6563)  # the visible band: inside 0.3 to 2.5 um
assert not covers("N-BK7", 3.0, 5.0)  # a MWIR band: outside the fitted range
ir = Material("IRG22")  # fitted for 1 to 12 um
assert not covers("IRG22", 0.4358, 0.6563)
print("IRG22 visible Vd", round(num(ir.abbe()), 2), "Pg,F", round(num(ir.PgF()), 2))
assert math.isfinite(num(ir.abbe())) and math.isfinite(
    num(ir.PgF())
)  # finite, though outside the fit
print(Material("N-BK7").spectral_range(), num(Material("N-BK7").n(5.0)))
assert (
    num(Material("N-BK7").n(5.0)) > 1.0
)  # finite and plausible, though outside the fit
```

`IRG22` is fitted for 1 to 12 um and N-BK7 for 0.3 to 2.5 um; as the snippet shows,
the formula gives finite numbers outside these ranges too, so a finite number is no
proof. Compare your band with `spectral_range()`, and quote the range with any band
number you report.
