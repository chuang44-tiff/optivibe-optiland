# Merit function and optimization

How to turn a lens brief into an optimization that improves the lens and cannot
hand back a broken one. The API itself (variables, operands, optimizers) is in
`references/optimization.md` of the skill that comes with Optiland; this file is
about the choices around it. Every call goes through `optimize_and_verify`, never a
bare optimizer.

Operands used: `f2`, `rms_spot_size`, `rms_wavefront`, `edge_thickness`, `center_thickness`.

The examples run on `optiland.samples.objectives.DoubleGauss` at its own scale
(EFL 100 mm, f/5, 14 degrees).

## One problem builder

Build the problem in a function and call it again at every stage: variables hold
bounds, so a problem built for one stage is stale after the lens has moved.

```python
import math

import optiland.backend as be
from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import DoubleGauss
from optivibe_optiland.design import optimize_and_verify, verify_system

lens = DoubleGauss()
lens.updater.update_paraxial()  # fills in the semi-apertures the edge operands read
assert verify_system(lens).verdict == "pass"
wavelengths = lens.wavelengths.get_wavelengths()


def thickness_of(lens, k):
    return float(be.to_numpy(lens.surfaces[k].thickness).ravel()[0])


def is_glass_after(lens, k):
    return (
        float(be.to_numpy(lens.surfaces[k].material_post.n(0.5876)).ravel()[0]) > 1.0001
    )


def make_problem(lens, efl, stage=1):
    """Stage 1 frees the curvatures and both stop gaps; stage 2 frees every gap."""
    problem = OptimizationProblem()
    n = len(lens.surfaces.surfaces) - 1  # surfaces 1 .. n-1 are optical
    stop = lens.surfaces.stop_index
    for k in range(1, n):
        if not math.isinf(
            float(be.to_numpy(lens.surfaces[k].geometry.radius).ravel()[0])
        ):
            problem.add_variable(lens, "radius", surface_number=k)
    for k in range(1, n):
        if stage == 1 and k not in (stop - 1, stop):
            continue  # both gaps next to the stop are free from the first stage on
        t = thickness_of(lens, k)
        problem.add_variable(
            lens, "thickness", surface_number=k, min_val=0.5 * t, max_val=2.0 * t
        )
    problem.add_operand("f2", target=efl, weight=1, input_data={"optic": lens})
    for hy in (0.0, 0.7, 1.0):
        for w in wavelengths:
            problem.add_operand(
                "rms_spot_size",
                target=0.0,
                weight=1.0,
                input_data={
                    "optic": lens,
                    "surface_number": -1,
                    "Hx": 0,
                    "Hy": hy,
                    "wavelength": w,
                    "distribution": "uniform",
                    "num_rays": 12,
                },
            )
    for k in range(1, n):  # thickness floors: one-sided, weighted above the image terms
        t = thickness_of(lens, k)
        glass = is_glass_after(lens, k)
        if glass:
            problem.add_operand(
                "center_thickness",
                min_val=0.4 * t,
                weight=3,
                input_data={"optic": lens, "surface_number": k},
            )
        problem.add_operand(
            "edge_thickness",
            min_val=(0.2 if glass else 0.1) * t,
            weight=3,
            input_data={"optic": lens, "surface_number": k},
        )
    return problem


outcome = optimize_and_verify(
    make_problem(lens, 100.0, stage=1), lens, tol=1e-9, maxiter=15
)
print(outcome.verdict, outcome.merit_before, "->", outcome.merit_after)
assert outcome.verdict == "pass" and outcome.merit_after < outcome.merit_before
```

Spot rows want an even ray pattern: `"uniform"` with `num_rays` 12, never under 6. In
`rms_spot_size` every ray counts the same, so with an uneven pattern or few rays a run can
lower the merit and enlarge the spot. In the `optimize` tool take `default_merit` first, which
weights its rays by area, and rows of your own for what it cannot say.

## Stages

Open the variables in the order the lens can use them, one stage at a time.

1. Curvatures, the focal length operand and **both air spaces next to the stop**.
   The stop gaps are free from the very first stage: a stage that holds them fixed
   freezes the stop, and `optimize_and_verify` warns `stop_frozen`. A `radius`
   variable is for the curved surfaces. A flat one stays out, or takes
   `reciprocal_radius` with `min` and `max` in 1/mm; nearly every lens has a flat
   surface, the stop at least.
2. All the other thicknesses as well, back focus included.
3. Glass last, if at all (see `references/glass-and-manufacturability.md`).

Two passes per stage. The first leaves the lens near a local minimum; a second
pass of the same stage often still lowers the merit by a few percent.

## Bounds, tolerance and iterations

- The default optimizer of `optimize_and_verify` is SciPy's `trf`, because it
  respects variable bounds. SciPy's `lm` does not support bounds: with it
  `LeastSquares` warns and runs without them, so a gap can go negative in a run that
  converges. Do not pass `method_choice="lm"` for a lens with bounds.
- With the default `tol=1e-3` a pass ends after about a hundred evaluations. With
  `tol=1e-9` and a `maxiter` (for example 250 for 20 variables and 9 spots) the merit
  keeps falling until the evaluation cap.
- A bound on a variable is not a constraint on anything else. Edge and centre
  thickness need operands.
- The `optimize` tool's edge floors use the size of the beam traced at the start of the
  run, also on a lens with a mounting rim; a floor the lens under the handle breaks is reported as `floor_violation`.
- After `lens.updater.scale_system(factor)` every length changes (a 0.5 mm gap on a
  100 mm lens is 0.03 mm on a 6 mm lens): rebuild bounds and floors from the scaled
  values, as the builder does.

## When a run with floors gets stuck

In the `optimize` tool the floors you give with a default merit on a plain lens already run in
two stages, light then firm, in one call (see its `stages` and `floors_light`), and a run that
ends `converged` goes on once by itself while budget is left (see `second_pass`). A further call
from the lens kept can still gain, and from a lens that ends a little short of your floors it
brings them back. Without a default merit, and in a ramp, floors heavily
outweigh the image terms (a zoom with a default merit weighs its given floors like the default
ones; `min_edge_air` does not work on a zoom), and a form that still has to move a lot can stop,
`converged`, far from the best lens that meets the same floors. Use this for a new form, after a
large aperture change, or when a run with floors ends on a poor merit. Work on a `copy_lens`
copy:

1. `optimize` with `floors=null`. If that lens does not verify it is not kept, and the
   handle still has the lens from before: go on from there.
2. `optimize` with the floors the design needs.
3. The same call again while it is kept and the merit still falls.

With a default merit the default floors are lighter and fit the lens you start from. Repeated
runs may thin it, so give the floors of the brief before the last runs.

The copy counts only if its last kept run had floors on and ended with no
`floor_violation`, `floor_heights_stale` or `floor_check_failed`. A run that is not kept
(`restored` is true) leaves the handle the lens it had before that run, and its floor
warnings are about that lens. Its `quality_after`, the merit without the floor rows, is the
rejected lens's: compare `quality_after`, not the merit, between runs. If no kept run
without a floor warning comes, change the variables, their bounds or the floors, or drop
the copy.

`floor_start` is about the start: it does not disqualify a kept run that ended without
`floor_violation`, `floor_heights_stale` or `floor_check_failed`. `quality_worse` means:
compare the lens with the one you started from before you keep it.

With floors on the merit holds the penalty for broken floors, so `pass` and a large gain
can mean only that the floors are repaired or less broken (in a run of two stages the merits
are the image part alone, and `why` says when only the floors let the lens stand). Before
you keep the copy, compare it with the original through `evaluate` or `grade`. The floors of `optimize` are soft: a floor
on edge thickness that the brief sets is a `min_edge_glass_mm` row of `grade`.

Measured with one run for each route on three lenses: two gained over starting with floors
on, one did not.

## Targets and one-sided operands

An operand with `target` and `weight` is pulled to the target from both sides.
A floor or a ceiling is an operand with `min_val` or `max_val` instead.

**Weights: work around 1.** Start with every row at 1, the image too. Put what matters
less, or is met with room, under 1. Put a target that you have measured to miss over 1, up
to 3; `optimize` refuses more, except for rows in very small units such as
`lateral_color`, and the default merit's own weight belongs near 1 as well. The merit adds
up (weight x error)^2: 3 pulls 9 times as hard as 1, 50 pulls 2500 times and leaves the
image no room.

Every answer of `optimize`, a dry run too, has `merit_now`: what each of your rows reads
on the lens as it now stands, and its share of the merit. Read it after every run and
before you change a weight. The share alone does not say whether a weight is right: a row
can miss by much and hold most of the merit because its weight is too low. When a row
still misses after a kept run that came to rest, raise its weight within the limits above,
or lower what outweighs it, and run again. If its value then hardly moves, weight is not
the cause: see whether a floor or a bound holds it, and change the variables, their
bounds, a glass or the form.

On six sample lenses `f2` at 1 held the focal length within 0.3 % beside a spot and a
wavefront merit, and heavier weights mostly gave the poorer image. A lens whose image
gains from another focal length can still drift by some percent beside a wavefront merit,
which is in waves and large. Then put the missed target at 3 and lower the image row
(`default_merit` `"weight": 0.3`) until it is back. The floors of `optimize` follow the
image row's weight, so read `floor_violation` after such a run. A target that still misses
is not a matter of weight: go back to the last good lens and change something else: the
variables, a glass, an element, the start.

Thickness: `floors` in the `optimize` tool, which weighs them itself; in a problem of your
own, rows as in `make_problem` above.

A floor is zero while the part is thick enough and a squared shortfall below it.
`rms_wavefront` is built like the spot operand but takes no `surface_number` or
`distribution`:

```python
probe = OptimizationProblem()
probe.add_operand(
    "rms_wavefront",
    target=0.0,
    weight=1.0,
    input_data={
        "optic": lens,
        "Hx": 0,
        "Hy": 0.7,
        "num_rays": 3,
        "wavelength": wavelengths[1],
    },
)
waves = float(be.to_numpy(probe.fun_array()[0]))
assert 0.0 < waves < 5.0
```

## "fail ... restored" means the lens did not move

`optimize_and_verify` re-checks the lens after the optimizer and puts everything
back if the merit rose, was not finite, or the lens no longer verifies. The lens
is exactly where it started. The usual cause is the soft `edge_thickness` operand reading the paraxial
semi-aperture while `verify_system` measures the traced clear semi-diameter at every
field and wavelength (between two elements the operand can so read an open air gap as
negative: read `min_edge_air_mm` with `evaluate`). Running the same stage again gives the same numbers, so change
something: raise the edge margins, or lower the weights of the image terms.

## Ramp the aperture and the field together

A fast lens cannot be traced from a slow form in one jump. Start from the sample's
own f/# and field, move both a little, and optimize at every step. After each aperture
change refresh the paraxial data, because `edge_thickness` operands read the
semi-apertures:

```python
before = float(be.to_numpy(lens.surfaces[1].semi_aperture))
for fno in (5.0, 4.5):
    lens.set_aperture("imageFNO", fno)
    lens.updater.update_paraxial()
    outcome = optimize_and_verify(
        make_problem(lens, 100.0, stage=2), lens, tol=1e-9, maxiter=15
    )
    print(fno, outcome.verdict, outcome.merit_before, "->", outcome.merit_after)
    assert outcome.verdict == "pass"
    assert verify_system(lens).verdict == "pass"
after = float(be.to_numpy(lens.surfaces[1].semi_aperture))
assert after > before  # the faster lens is wider; only update_paraxial() refreshed it
assert abs(float(lens.paraxial.FNO()) - 4.5) < 1e-6
```

If the field grows with the speed, rebuild the fields with
`lens.fields.fields.clear()` and `lens.fields.add(y=...)` at 0, 0.7 and 1 of the
new maximum, in the same stage. A ramp of six steps from f/5 to f/2 took a Double
Gauss to a traceable f/2; a Tessar jumped to f/2 in one step did not trace.

## The rest test

One pass is not convergence. Keep running passes of the same stage, each at least
50 evaluations, until two passes in a row each lower the merit by less than 0.5 %.
Only compare forms, stages or glasses at rest. Read `outcome.optimizer_message`
too: "maximum number of function evaluations is exceeded" means the pass stopped
because it ran out of budget, not because it arrived.

```python
import math

from optivibe_optiland.design import OptimizeOutcome


def gain(outcome):
    """Relative merit drop of a pass that kept its result, else None."""
    if outcome.verdict != "pass" or outcome.merit_after is None:
        return None  # restored or failed: nothing was gained, nothing is at rest
    before, after = outcome.merit_before, outcome.merit_after
    if not (math.isfinite(before) and math.isfinite(after) and before > 0):
        return None
    return (before - after) / before


def at_rest(outcomes, threshold=0.005):
    last = outcomes[-2:]
    gains = [gain(o) for o in last]
    return len(last) == 2 and all(g is not None and 0 <= g < threshold for g in gains)


def _fake(verdict, before, after):
    return OptimizeOutcome(verdict, "demo", before, after, True, "demo", ())


quiet = [_fake("pass", 1.0, 0.999), _fake("pass", 0.999, 0.998)]
assert at_rest(quiet)
assert not at_rest(quiet[:1])  # one pass can never be rest
assert at_rest([_fake("pass", 1.0, 0.5), *quiet])  # only the last two passes count
assert not at_rest([*quiet, _fake("pass", 1.0, 0.5)])
assert not at_rest([_fake("pass", 1.0, 0.5)] * 2)  # still falling fast
assert not at_rest([_fake("fail", 1.0, 1.2)] * 2)  # restored passes are not rest
assert not at_rest([_fake("fail", 1.0, 0.999)] * 2)  # restored, though the merit fell
assert gain(_fake("pass", 1.0, float("nan"))) is None
assert gain(_fake("pass", float("inf"), 1.0)) is None
assert gain(_fake("pass", 0.0, 0.0)) is None
assert not at_rest([quiet[0], _fake("fail", 1.0, None)])  # the optimizer raised


passes = []
for _ in range(2):
    passes.append(
        optimize_and_verify(
            make_problem(lens, 100.0, stage=2), lens, tol=1e-9, maxiter=15
        )
    )
print([round(gain(o), 4) for o in passes], passes[-1].optimizer_message)
assert all(o.verdict == "pass" for o in passes)
assert not at_rest(passes[:1])
assert at_rest([passes[0]] * 2) == (gain(passes[0]) < 0.005)
```

## Back focus: a variable, or an exact solve

The stages above keep the back focus as a thickness variable. Optiland can also place
the image exactly at the paraxial focus:

```python
lens.updater.set_radius(float(be.to_numpy(lens.surfaces[1].geometry.radius)) * 1.02, 1)
ya, _ = lens.paraxial.marginal_ray()
off_focus = abs(float(ya[-1, 0]))
lens.updater.image_solve()
ya, _ = lens.paraxial.marginal_ray()
assert abs(float(ya[-1, 0])) < 1e-9 < off_focus
```

Put a target in a **solve** when it is an exact paraxial identity that should hold
after every change (the focus); put it in the **merit** when it is a preference,
involves real rays, or competes with something else. Other solves are in
`optiland.solves.factory.SolveFactory`; they are not exercised here.

## Which merit

For the image use `default_merit` `{"kind": "spot"}` or `{"kind": "wavefront"}` in
`optimize`; `rms_spot_size` with `max` is a limit beside it.

Spot size is cheap and good for the first stages. `rms_wavefront` returns waves, but
a pass takes about three times as long as for spot, and its merit is in waves
squared; see the weights above. In one trial it gave
the best on-axis wavefront, colour and distortion; one trial is not a conclusion.
A wavefront merit measures each wavelength against its own reference. `optimize` counts lateral
colour in its `"wavefront"` default merit by itself, on a single lens and at every position of a
zoom: the shift from the primary like the tilt it is. In a wavefront merit of your own rows
lateral colour is not seen: there add a `lateral_color` row for each outer wavelength at
the outer fields, target 0. A weight of about 250 / (|F-number| * wavelength in um) makes it
count like waves of wavefront; about 15 times that hurt the wavefront in one trial. Or use
`rms_wavefront_all` rows, which cost more time a step. Both operands exist after
`import optivibe_optiland.design`. These rows protect against lateral colour; they are no cure
for everything. The comparison that follows is against per-colour rows alone, without the added
rows: with the `optimize` tool run to convergence, on the Double Gauss sample neither kind
lowered the all-colour wavefront at full field (0.574 waves without, 0.576 with `lateral_color`,
0.594 with `rms_wavefront_all`); on the Reverse Telephoto they kept it at 0.015 waves or less
instead of 0.136. The watch window lists rows of your own but cannot evaluate them: their value
reads Error, and the window's own Run cannot use them.

A merit is not the grade. On the Tessar, equal spot weights left the on-axis image
the worst of the three fields; on the Double Gauss a weight of 3 on axis bought about
12 % on-axis and cost field and colour. Compare designs by the graded rows, and do
not credit a change smaller than the run-to-run spread (see `SKILL.md`).

### Distortion

The default merit has no distortion row, so `optimize` can trade distortion away for a
smaller spot: on one camera lens at a near object it went from 3.3 to about 8 %.
When the brief limits distortion, add a limit on the chief ray at the full field, in
the `operands` of `optimize`:

```json
{"name": "real_y_intercept", "Hx": 0, "Hy": 1, "Px": 0, "Py": 0,
 "wavelength": 0.5876, "surface_number": -1, "min": -9.39, "max": -8.85}
```

`min` is `ideal - m*abs(ideal)` and `max` is `ideal + m*abs(ideal)`, in mm, with `m` a
little inside the limit (0.03 for 3.5 %). The numbers above are an ideal height of
-9.12 mm at `m` 0.03. `wavelength` is the primary one, in um. `surface_number` and the
ideal height depend on the lens's fields:

| Fields of the lens | `surface_number` | ideal height in mm |
|---|---|---|
| angle, object at infinity | -1 | EFL * tan(half field angle in radians) |
| object height | -1 | magnification * full object height |
| paraxial image height | -1 | the full image height, positive |
| real image height, near object | 0 | full image height / magnification |

Take `EFL` and `magnification`, with their signs, from `first_order`. For a near object
with fields by angle, give the fields by object height first. Keep the `f2` row beside
this one, since the ideal height moves with the focal length. At a near object it moves
with `magnification` too: read `first_order` again after a run and renew the row when
it moved. On a zoom give one row per position, each with its `position` and the ideal
height from that position's `first_order`.

With fields by real image height the image height is given, so the row stands on the
object (surface 0). At a near object only: at infinity, optimize with fields by paraxial
image height, which has a row above, and grade with the brief's.

A height from first-order data is off by some tenths of a percent when the image is not
at the paraxial focus, so for a limit under about 1 % take the row only as a start. It
holds the full field alone: read `distortion_pct` over the field with `evaluate`.

### Chief-ray angle at the sensor

The default merit has no row for the chief-ray angle. When the brief limits it, add a
limit on it in the `operands` of `optimize`:

```json
{"name": "AOI", "surface_number": -1, "Hx": 0, "Hy": 1, "Px": 0, "Py": 0,
 "wavelength": 0.5876, "max": 17.5}
```

`surface_number` -1 is the image, and `wavelength` is the primary one, in um. Take `max`
about half a degree inside the brief's limit, because the row is a penalty. It holds one
field: read `chief_ray_angle_deg` over the field with `evaluate`, and add a row at the
`Hy` of an inner field that is over. On a zoom give one row per position, each with its
`position`. For a limit "at every field", grade with `field_fraction` null.

### Fields by real image height

Keep real ray aiming on for the whole design, also when runs take long: a lens optimized
with paraxial aiming may not trace at full field.

When runs with these fields take too long, optimize with the same heights as
`paraxial_image_height`, which need no solving; that works for a zoom and a near object
too. The real height then differs by the distortion, so before you grade put
`real_image_height` back, run once more and verify. That last run is needed: the beam grows with
the switch, and edges and air gaps that stood on their floors fall under them. Each such
`set_system` call needs
`field_weights`, `wavelength_weights` and `vignetting` again: what is left out goes to
its default.

A distortion row follows the field type, as in the table above. With the object at
infinity there is none for `real_image_height`: when the brief limits distortion, leave
the last run out, or read `distortion_pct` with `evaluate` after it.

## When to change the form instead of optimizing harder

Watch the merit across the ramp. If it climbs steadily with speed (that of a Tessar,
four elements and all spheres, rose about eightfold from f/3.5 to f/2), the form
runs out of freedom, not iterations. Another pass will not fix it. Change the
form: more elements, a faster-capable starting design, a curved cemented
interface instead of a planar one (a planar face takes no radius variable), an
aspheric surface when the brief allows.

A form can also stall short of one row. Before you report a fail with elements and time
of the brief left, name the graded row furthest from its limit. Then try, each on a
copy: split the element that carries the largest share (no tool shows the shares;
Optiland's `SeidelDiagram` gives them in Python, to third order only) or add an element
elsewhere, as far as the brief's element count allows; or start from another sample
or, for an object at infinity,
`starting_points`. Bring each to the brief's f/# and field before you judge it, and
keep the best by the graded rows. Stop when the brief's elements or time are used up,
or when two different forms ended worse, and report which were tried. None of this
promises a pass.

A glass swap on a converged lens can make the merit non-finite; see
`references/glass-and-manufacturability.md` for what to do.
