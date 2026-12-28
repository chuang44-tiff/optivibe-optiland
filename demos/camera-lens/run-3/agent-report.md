The lens meets every target. It is a 10-element, all-spherical retrofocus design, saved as candidate 4 and promoted without force. `grade` passes all 16 required rows. `evaluate` on the reloaded `BEST_camera.json` gives the same values. It took 67 of the 90 minutes.

**Form:** retrofocus (reverse telephoto), because its negative front group leaves room behind the lens and keeps chief rays shallow at the sensor at this field angle.

## 1. Final prescription

EFL is 15.969 mm, entrance pupil 5.714 mm, object 500 mm in front of S1. All conics are 0 and all glasses are Schott (`describe_lens`).

| S | Radius (mm) | Thickness (mm) | Medium after | Clear semi-diameter (mm) |
|---|---|---|---|---|
| 1 | 55.5522 | 3.2219 | N-LAK8 | 17.28 |
| 2 | 256.0514 | 0.3000 | air | 16.82 |
| 3 | 13.8362 | 2.8384 | N-LAK34 | 11.62 |
| 4 | 10.0156 | 6.2832 | air | 9.08 |
| 5 | 2836.8059 | 1.2000 | N-LAK34 | 8.74 |
| 6 | 11.4691 | 5.2991 | air | 7.41 |
| 7 | 24.9953 | 8.3817 | N-SF6 | 7.36 |
| 8 | -164.1539 | 7.2236 | air | 6.32 |
| 9 (stop) | flat | 0.5111 | air | 4.04 |
| 10 | 156.4120 | 2.4466 | N-PSK53A | 4.30 |
| 11 | -21.7757 | 0.7894 | air | 4.76 |
| 12 | -18.7752 | 1.2000 | N-SF6 | 4.93 |
| 13 (cemented) | 17.2764 | 3.4504 | N-PK52A | 5.69 |
| 14 | -15.3432 | 0.3246 | air | 6.20 |
| 15 | 25.4279 | 2.8413 | N-LAK8 | 7.41 |
| 16 | -39.7011 | 2.5270 | air | 7.51 |
| 17 | 17.5553 | 2.4128 | N-SF6 | 7.62 |
| 18 (cemented) | 90.6501 | 1.2000 | N-PSK53A | 7.42 |
| 19 | 10.6594 | 16.8496 | air, to sensor | 6.72 |

## 2. Measured results

BEFORE is candidate 1, the unoptimized 7-element start. Its contrast could not be graded: `grade` refused those rows because the blur was too wide.

| Target | Before | After | Tool | Result |
|---|---|---|---|---|
| Object distance 500 mm | 500 | 500 | `grade` | PASS |
| EFL 15.8–16.2 mm | 14.25 | 15.97 | `grade` | PASS |
| Entrance pupil 5.714 mm | 5.714 | 5.714 | `grade` | PASS |
| Working f-number 2.75–2.85 | 2.469 | 2.834 | `grade` | PASS |
| 60 lp/mm, axis ≥ 0.68 | not graded | 0.780 | `grade` | PASS |
| 60 lp/mm, 2.75 mm ≥ 0.60 | not graded | 0.793 | `grade` | PASS |
| 60 lp/mm, 5.50 mm ≥ 0.52 | not graded | 0.763 | `grade` | PASS |
| 60 lp/mm, 7.00 mm ≥ 0.40 | not graded | 0.691 | `grade` | PASS |
| 60 lp/mm, 8.80 mm ≥ 0.28 | not graded | 0.555 | `grade` | PASS |
| 100 lp/mm, axis ≥ 0.45 | not graded | 0.614 | `grade` | PASS |
| 100 lp/mm, 2.75 mm ≥ 0.28 | not graded | 0.629 | `grade` | PASS |
| 100 lp/mm, 5.50 mm ≥ 0.28 | not graded | 0.578 | `grade` | PASS |
| 100 lp/mm, 7.00 mm ≥ 0.10 | not graded | 0.436 | `grade` | PASS |
| 100 lp/mm, 8.80 mm ≥ 0.10 | not graded | 0.328 | `grade` | PASS |
| Distortion ≤ 3.5 % | 10.40 % | 1.99 % | `grade` | PASS |
| Relative illumination ≥ 45 % | 76.5 % | 80.8 % | `grade` | PASS |
| Chief-ray angle ≤ 18° | 12.1° (edge field only) | 17.39° worst | `optimize` dry run, `AOI` row | PASS |
| At most 11 elements, spherical | 7 | 10 | `describe_lens` | PASS |
| First vertex to sensor ≤ 70 mm | 62.32 | 69.30 | `grade` | PASS |
| Rear vertex to sensor ≥ 12 mm | 18.42 | 16.85 | read-back | PASS |
| Clear diameter ≤ 40 mm | 24.6 | 34.6 | `grade` semi-diameters | PASS |
| Centre thickness ≥ 1.0 mm | 1.2 | 1.2 | read-back | PASS |
| Edge thickness ≥ 0.7 mm | 1.94 | 0.99 | `grade` | PASS |
| Air separation ≥ 0.15 mm | 0.40 | 0.30 | my calculation from the read-back | PASS |
| Vignetted rays | 0 | 0 | `verify_lens`, `grade` | PASS |
| Catalog glass | yes | yes | `grade` | PASS |

- **What got worse:** chief-ray angle, track, rear clearance, clear diameter, edge thickness and smallest air gap all moved toward their limits. All stay inside them.
- **Second check on the corner:** `evaluate` gives an RMS spot of 5.8 µm and 0.25 waves polychromatic wavefront error at 8.8 mm, against 2.1 µm and 0.10 waves on axis.
- **Ray aiming:** the final numbers use rays aimed at the real stop. The BEFORE numbers use the default aiming, which `grade` warned understates its edge blur.
- **Weights:** field weights stayed at 1, and wavelength weights are the brief's.

**Drawing reviews**
- **Candidate 3:** the drawing showed S4 and S5 meeting at the rim and a thin front-lens edge. `grade` measured that edge at 0.679 mm, the only failing row. I opened both and re-optimized.
- **Candidate 4:** this is both the first lens to pass and the one promoted. The S4/S5 rims are now about 0.5 mm apart and the front edge is 1.05 mm. I saw nothing else to change.
- **Front meniscus (S3–S4):** it is steeply curved, so S4 needs a flat rim outside its beam. The tool measures 2.31 mm of edge there.

## 3. What limits the lens

- **Least margin:** track (0.70 mm left), chief-ray angle (0.6°) and working f-number (0.016).
- **Image quality:** it is weakest off axis in the tangential direction. At 100 lp/mm it dips to 0.313 at 90 % of the field, slightly below the corner value.
- **What I changed:**
  - a positive front element, for distortion
  - a rear cemented doublet and a low-dispersion crown (N-PK52A), for colour
  - higher-index glass (N-LAK34) in the two front negatives, to ease their curvature
- **What I would try next:** use the spare contrast to flatten S3/S4, and test whether the weak element at S10–S11 can be removed. Tolerancing was outside this brief and was not done.

## 4. Friction

- **`starting_points` was not installed,** so I built the starting lens by hand.
- **Optimizer stalls cost about 30 minutes.** With `radius` variables, runs often reported "converged" after almost no movement. Switching to `reciprocal_radius` cut the merit from 151 to 2.5 in 38 s. The skill mentions that variable only for flat surfaces.
- **Real-image-height fields made optimizing slow.** I optimized with equivalent object heights, which ran several times faster, and graded with the brief's field type.
- **No metric for chief-ray angle or minimum air gap.** I read the angle from a dry run and worked out the gaps by hand. Neither is in `criteria.json`, so the promotion check did not cover them.
- **An optimizer "pass" was not always buildable.** One run passed its own check, but `verify_lens` then found two elements touching. That lens is candidate 2, recorded as a fail.
