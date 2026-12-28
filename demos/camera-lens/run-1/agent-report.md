**The lens meets every target in the brief.** It has 10 elements, all spherical, and is saved and promoted as `BEST_camera.json` (candidate 5). It took about 29 of the 90 minutes (`status`). I graded the final lens after reloading it from the saved file.

**Form:** reverse-telephoto, because the lens has to cover about ±29° with at least 12 mm behind the last surface and moderate chief-ray angles at the sensor. The start was my own 8-element layout of that type.

## 1. Final prescription
All dimensions are in mm, all conics are 0 and all glasses are Schott. The object is 500 mm in front of S1 (`describe`-style read-back from the saved file).

| S | Radius | Thickness | Glass | Clear diameter |
|---|---|---|---|---|
| 1 | 116.3428 | 1.7986 | N-LASF44 | 23.17 |
| 2 | -1420.4707 | 0.3000 | air | 22.39 |
| 3 | 25.6165 | 1.6704 | N-LAK33B | 19.26 |
| 4 | 10.0770 | 7.2009 | air | 15.43 |
| 5 | 13.8608 | 1.2913 | N-PSK53A | 13.17 |
| 6 | 9.9975 | 4.6297 | air | 12.07 |
| 7 | 23.3043 | 7.3515 | N-SF57 | 11.38 |
| 8 | 90.7079 | 0.7998 | air | 9.08 |
| 9 (stop) | flat | 0.7991 | air | 8.70 |
| 10 | 42.7171 | 1.5348 | N-LAK33B | 9.56 |
| 11 | -47.2506 | 0.5501 | air | 9.89 |
| 12 | -22.0826 | 1.0000 | N-SF57 | 9.99 |
| 13 (cemented) | 28.8259 | 5.8064 | N-PSK53A | 10.92 |
| 14 | -16.9889 | 0.3000 | air | 13.16 |
| 15 | -222.0900 | 1.6592 | N-LAK33B | 13.78 |
| 16 | -31.9990 | 0.3000 | air | 14.04 |
| 17 | 98.6004 | 1.9243 | N-LAK33B | 14.19 |
| 18 | -61.9729 | 8.1576 | air | 14.20 |
| 19 | -11.7223 | 1.2000 | N-F2 | 13.09 |
| 20 | -24.7254 | 12.2000 | air | 13.96 |

## 2. Measured results
BEFORE is the starting lens (candidate 1).

| Target | Limit | Before | After | Tool | Result |
|---|---|---|---|---|---|
| Object distance | 500 | 500 | 500 | `grade` | PASS |
| Entrance pupil | 5.714 | 5.714 | 5.714 | `grade` | PASS |
| Focal length | 15.8–16.2 | 17.643 | 15.876 | `grade` | PASS |
| Working f-number | 2.75–2.85 | 3.201 | 2.817 | `grade` | PASS |
| MTF 60 lp/mm, 0 mm | ≥ 0.68 | unreliable | 0.695 | `grade` | PASS |
| MTF 60, 2.75 mm | ≥ 0.60 | unreliable | 0.709 | `grade` | PASS |
| MTF 60, 5.50 mm | ≥ 0.52 | unreliable | 0.728 | `grade` | PASS |
| MTF 60, 7.00 mm | ≥ 0.40 | unreliable | 0.657 | `grade` | PASS |
| MTF 60, 8.80 mm | ≥ 0.28 | unreliable | 0.407 | `grade` | PASS |
| MTF 100, 0 mm | ≥ 0.45 | unreliable | 0.496 | `grade` | PASS |
| MTF 100, 2.75 mm | ≥ 0.28 | unreliable | 0.525 | `grade` | PASS |
| MTF 100, 5.50 mm | ≥ 0.28 | unreliable | 0.544 | `grade` | PASS |
| MTF 100, 7.00 mm | ≥ 0.10 | unreliable | 0.440 | `grade` | PASS |
| MTF 100, 8.80 mm | ≥ 0.10 | unreliable | 0.182 | `grade` | PASS |
| Distortion, worst field | ≤ 3.5 % | 6.31 % | 2.90 % | `grade` | PASS |
| Relative illumination, edge | ≥ 45 % | 85.6 % | 86.9 % | `grade` | PASS |
| Chief-ray angle, worst field | ≤ 18° | 9.6° | 17.1° | `optimize` dry run | PASS |
| Track | ≤ 70 | 73.61 | 60.47 | `grade` | PASS |
| Rear vertex to sensor | ≥ 12 | 30.61 | 12.20 | read-back, `evaluate` | PASS |
| Largest clear diameter | ≤ 40 | 17.8 | 23.2 | `grade` | PASS |
| Elements | ≤ 11 | 8 | 10 | read-back | PASS |
| Smallest centre thickness | ≥ 1.0 | 1.0 | 1.0 | read-back | PASS |
| Smallest edge thickness | ≥ 0.7 | 1.66 | 0.99 | `grade` | PASS |
| Smallest air gap | ≥ 0.15 | 0.30 | 0.245 (edge, S11–S12) | read-back, `optimize` dry run | PASS |
| Lost or vignetted rays | none | 0 | 0 | `grade` | PASS |

- **BEFORE contrast:** the tool refused to grade it because the starting image was too blurred. Its raw readings were all below 0.05.
- **Final chief-ray angles:** 0 / 5.5 / 10.9 / 13.8 / 17.1° across the five fields. I converted these from the traced ray directions.
- **What got worse:** compared with the start, the chief-ray angle, back clearance, largest diameter and smallest edge and air gap all lost margin, but stay inside their limits.
- **Weights and aiming:** field and wavelength weights were never changed. The final numbers use rays aimed at the real stop.

## 3. What limits the lens
- **Tightest margins:** on-axis contrast at 60 lp/mm (0.695 against 0.68), chief-ray angle (0.9° spare) and back clearance (0.2 mm spare).
- **Remaining aberration:** ray fans on an earlier 9-element version showed zonal spherical aberration on axis and sagittal blur in the corner. The final corner spot is 8.5 µm RMS, against 3.7 µm on axis (`evaluate`).

**What I changed, in order:**
1. Added a negative lens near the sensor.
2. Reduced the idle cemented pair behind the stop to a single lens, and put a positive lens at the front. Together these cut distortion from 6.0 % to 2.3 %.
3. Split the rear positive lens in two, which raised on-axis contrast from 0.646 to 0.678.
4. Used higher-index glass just behind the stop, which got the axis over the line.

**Drawing reviews:**
- **First passing lens (candidate 4):** the gaps around the stop looked too tight. I widened them from 0.4 to 0.8 mm each, and corner contrast rose from 0.376 to 0.407.
- **Front element:** it looked almost flat, so I tested removing it. Contrast dropped to 0.54 on axis and 0.15 in the corner, so it stays.
- **Promoted lens:** nothing touches or crosses. The S11–S12 gap narrows towards the rim, so its mount needs care.

**Next I would try** the unused 11th element to split the thick N-SF57 lens, then a tolerance study. Tolerances were out of scope here, so nothing is known yet about how the lens performs once built.

## 4. Friction
- **`starting_points`** wasn't installed, so I built the start by hand.
- **Not gradable:** `grade` has no rows for chief-ray angle, air gaps, clear diameter, centre thickness or element count. I read the chief-ray angle and edge gaps from an `optimize` dry run, which is a workaround.
- **Slow with real image heights:** `optimize` managed 34 iterations in 92 s that way. I optimized with equivalent object heights and graded with the brief's image heights.
- **Early stops:** `optimize` often reported "converged" when a small glass or weight change still gave real gains.
- **Skill gaps:** the near-object and distortion advice was useful, but the variable format wasn't shown in what I could read, which cost one failed call.
