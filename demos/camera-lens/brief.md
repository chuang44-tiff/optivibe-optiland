# Design brief: a 16 mm f/2.8 machine-vision lens for PCB inspection at 500 mm, nominal design

The lens images a printed circuit board 500 mm away onto a 1.1-inch sensor (17.6 mm image circle). Holding the full
field, f/2.8 and the 500 mm working distance at once is the hard part: contrast falls off in the corners. Done means a
lens that meets every target below, measured, saved and promoted.

The form, the glasses, the stop position and the order of work are yours to decide. Use the `optiland-design` skill and
the `optivibe-optiland` tools. Files you write yourself (a criteria file) go into this folder.

## Starting point

There is no seed file. Build your own starting lens from a documented form for this job: a wide-angle industrial lens
or a reverse-telephoto (retrofocus) form. Say which form you chose and why, in one line. Save the starting lens with
`save_candidate` before you optimize it, and report it as your BEFORE state.

## Targets (the lens you deliver must meet every one)

- **Conjugates:** object plane 500 mm in front of the first vertex. Effective focal length 16.0 +/- 0.2 mm. Entrance
  pupil diameter 5.714 mm; working f-number 2.80 +/- 0.05.
- **Waveband:** 486.1, 546.1, 587.6 and 656.3 nm, weights 1, 2, 2, 1; primary 587.6 nm.
- **Field:** real image heights 0, 2.75, 5.50, 7.00 and 8.80 mm at nominal focus. Flat detector.
- **Contrast at 60 lp/mm** (polychromatic FFT MTF, the lower of sagittal and tangential at each field), at 0 / 2.75 /
  5.50 / 7.00 / 8.80 mm: >= 0.68 / 0.60 / 0.52 / 0.40 / 0.28. Measure every field yourself.
- **Fine detail at 100 lp/mm** (same measure): >= 0.45 on axis, >= 0.28 at 2.75 and 5.50 mm, >= 0.10 at 7.00 and 8.80
  mm.
- **Distortion:** absolute value <= 3.5 %, against paraxial magnification at 587.6 nm.
- **Relative illumination:** >= 45 % at the edge field, normalised to the axis.
- **Chief-ray angle at the detector:** <= 18 degrees at every field.
- **Envelope:** at most 11 elements, spherical surfaces only (no aspheres, conic 0). First vertex to sensor <= 70 mm.
  Rear vertex to sensor >= 12 mm. Clear diameter <= 40 mm.
- **Glass and geometry:** catalog glasses only. Centre thickness >= 1.0 mm, edge thickness >= 0.7 mm, air separation
  >= 0.15 mm across overlapping clear apertures (bonded interfaces excepted). No masked or vignetted-away failed rays;
  do not change field weights to improve a score.

This run is about the nominal lens only: no tolerancing, no yield.

## Reviews

Look at the drawing (`render_layout`) on the first lens that passes every target, and again on the lens you promote.
Answer what you see: act on it, or say with a measurement why not.

## Time and autonomy

**Time: cap 90 minutes.** Nobody is watching. If several paths are defensible, choose one, say so in one line, and
continue. Do not stop to ask: a question ends the run with nothing delivered. Save candidates as you go. If a form
stalls short of the targets and time is left, change the form (add or split an element, move the stop, change a glass)
instead of polishing it.

## Working rules

- Local optimization only.
- Never report a number you did not measure in this session. Name the tool that produced each number; write
  `not measured` where you have none.
- A clean tool call is not proof of success. Trust the read-back value.
- If a measured quantity gets worse, say so.

## What to report at the end

1. **Final prescription.**
2. **Measured results**: each target, before and after, the tool, PASS / FAIL / `not measured`.
3. **What limits the lens**, what you changed, and what you would try next.
4. **Friction**: where the tools or the skill got in your way, or lacked something you needed.

Save the design you report on and promote it (`save_candidate`, then `promote_best`) under the name `camera`.
