# Design brief: a dual-band (850 / 1050 nm) telecentric scan lens, nominal design

A scanner alternates between an 850 nm and a 1050 nm source and steers the beam about one pivot point. The lens must
put both bands on the same flat target, with the same scan law and near-normal incidence, so one angular calibration
serves both. The diagonal corner, where both scan axes reach full deflection, is the hardest point. Done means a lens
that meets every target below, measured, saved and promoted.

The form, the glasses and the order of work are yours to decide. Use the `optiland-design` skill and the
`optivibe-optiland` tools.

## Starting point

There is no seed file. Build your own starting lens from a documented form: a scan (f-theta) lens or an inverted
finite-field objective. Say which form you chose and why, in one line. Save the starting lens with `save_candidate`
before you optimize it, and report it as your BEFORE state.

## Targets (the lens you deliver must meet every one)

- **System:** centred sequential lens, collimated input in air, the stop external to the lens at the common scan
  pivot. Flat target, fixed for both bands.
- **Bands:** band A at 810, 850, 890 nm; band B at 1000, 1050, 1100 nm; weights 1, 2, 1 within each band. Measure each
  band on its own (for example two copies of the lens with different wavelengths).
- **Focal length:** 35.8 +/- 0.5 mm at each band centre.
- **Scan grid:** independent optical X and Y beam angles of -7.5, -3.75, 0, +3.75 and +7.5 degrees: all 25 pairs,
  including the four corners. These are beam angles, not mirror rotations.
- **Scan law:** ideal target position = 35.8 mm times each angle in radians. At both band centres, the largest radial
  position error over the grid <= 70 um, with no fitted rescaling.
- **Telecentricity:** chief-ray incidence on the target <= 1.0 degree at every grid point and wavelength.
- **Focus quality:** uniform 4 mm pupil. At every grid point, polychromatic geometric RMS spot radius about the band's
  own centroid <= 6 um in band A and <= 8 um in band B. The two band centroids within 15 um of each other.
- **Envelope:** pivot to first vertex 10 to 22 mm. Last vertex to target >= 23 mm. Pivot to target <= 95 mm. At most 8
  elements and at most 2 aspheric surfaces. Clear diameter <= 36 mm.
- **Glass and geometry:** catalog glasses with transmission data covering 810 to 1100 nm. Centre thickness >= 1.0 mm,
  edge thickness >= 0.7 mm, air separation >= 0.15 mm across overlapping clear apertures (bonded interfaces excepted).
  No masked failed rays.

A symmetric part of the grid is acceptable if the lens is rotationally symmetric; name the points you skipped.

This run is about the nominal lens only: no tolerancing, no yield. Between lenses that pass, prefer fewer elements
and gentle shapes.

## Reviews

Look at the drawing (`render_layout`) on the first lens that passes every target, and again on the lens you promote.
Answer what you see: act on it, or say with a measurement why not.

## Time and autonomy

**Time: cap 90 minutes.** Nobody is watching. If several paths are defensible, choose one, say so in one line, and
continue. Do not stop to ask: a question ends the run with nothing delivered. Save candidates as you go.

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

Save the design you report on and promote it (`save_candidate`, then `promote_best`) under the name `scan`.
