The lens meets every target in the brief and is promoted as `BEST_camera.json` (candidate 14). It took about 77 of the 90 minutes. The margins on on-axis contrast at 60 lp/mm (0.684 against 0.68) and distortion (3.46 % against 3.5 %) are very thin.

**Form:** a retrofocus, because an f/2.8 lens covering about ±29° needs negative power in front to leave more than 12 mm of back focus.

## 1. Final prescription
11 elements, all spherical, Schott catalog glasses. Object at 500 mm, entrance pupil 5.714 mm (read back with `describe_lens`).

| S | Radius (mm) | Thickness (mm) | Medium |
|---|---|---|---|
| 1 | 42.931 | 3.5 | N-LASF44 |
| 2 | 100.73 | 0.3 | air |
| 3 | 19.512 | 1.4 | N-PSK53A |
| 4 | 7.8941 | 3.7454 | air |
| 5 | 47.893 | 1.3 | N-BK7 |
| 6 | 25.4265 | 6.4551 | air |
| 7 (stop) | flat | 0.228 | air |
| 8 | 23.4854 | 3.8335 | N-SF6 |
| 9 | −50.9205 | 1.7565 | air |
| 10 | −17.5723 | 1.3 | N-SF6 (cemented) |
| 11 | 29.6078 | 4.8227 | N-LAK33B |
| 12 | −15.5926 | 0.25 | air |
| 13 | −410.5 | 5.5019 | N-LAK33B (cemented) |
| 14 | −12.1989 | 1.3 | N-SF6 |
| 15 | −34.3219 | 0.25 | air |
| 16 | 145.28 | 3.0 | N-LASF44 |
| 17 | −103.107 | 0.25 | air |
| 18 | 63.908 | 3.2 | N-LASF44 |
| 19 | −222.6 | 2.3125 | air |
| 20 | −13.1918 | 1.3 | N-BK7 |
| 21 | −78.024 | 12.306 | air, to sensor |

## 2. Measured results
BEFORE is candidate 1, my own 8-element start. Numbers come from `grade` unless noted.

| Target | Before | After | Result |
|---|---|---|---|
| Object at 500 mm | 500 | 500 | PASS |
| Focal length 15.8–16.2 mm | 16.00 | 15.98 | PASS |
| Entrance pupil 5.714 mm | 5.714 | 5.714 | PASS |
| Working f/# 2.75–2.85 | 2.821 | 2.828 | PASS |
| 60 lp/mm, axis ≥ 0.68 | 0.297 | **0.684** | PASS |
| 60 lp/mm, 2.75 mm ≥ 0.60 | 0.128* | 0.678 | PASS |
| 60 lp/mm, 5.50 mm ≥ 0.52 | 0.003* | 0.591 | PASS |
| 60 lp/mm, 7.00 mm ≥ 0.40 | 0.003* | 0.549 | PASS |
| 60 lp/mm, 8.80 mm ≥ 0.28 | 0.000* | 0.383 | PASS |
| 100 lp/mm, axis ≥ 0.45 | 0.211 | 0.504 | PASS |
| 100 lp/mm, 2.75 mm ≥ 0.28 | 0.084* | 0.512 | PASS |
| 100 lp/mm, 5.50 mm ≥ 0.28 | 0.004* | 0.339 | PASS |
| 100 lp/mm, 7.00 mm ≥ 0.10 | 0.002* | 0.285 | PASS |
| 100 lp/mm, 8.80 mm ≥ 0.10 | 0.000* | 0.256 | PASS |
| Distortion ≤ 3.5 % (worst field) | 10.36 % | **3.46 %** | PASS |
| Relative illumination ≥ 45 % | 83.5 % | 81.5 % | PASS |
| Chief-ray angle ≤ 18° at every field (`optimize` dry run) | 6.1° max | 14.1° max (14.2° in blue) | PASS |
| First vertex to sensor ≤ 70 mm | 80.79 | 58.31 | PASS |
| Rear vertex to sensor ≥ 12 mm | 21.42 | 12.31 | PASS |
| Clear diameter ≤ 40 mm | 26.9 | 20.4 | PASS |
| Elements ≤ 11, spherical | 8 | 11 | PASS |
| Smallest centre thickness ≥ 1.0 mm (`describe_lens`) | 1.66 | 1.30 | PASS |
| Smallest edge thickness ≥ 0.7 mm | 3.30 | 1.63 | PASS |
| Air separation ≥ 0.15 mm (`optimize` dry run) | not measured at the edges | 0.228 centre (stop to S8), 0.259 edge (S19 to S20) | PASS |
| Catalog glasses, no lost rays | pass | pass | PASS |

- **Starred values:** `grade` refused these as unreliable, because the starting lens had up to 76 µm of lateral color.
- **Ray aiming:** BEFORE was traced to the paraxial pupil and AFTER to the real stop, so the off-axis numbers are not strictly like for like.
- **What got worse:** relative illumination, chief-ray angle and back focus, all still inside their limits.
- **Field weights:** all left at 1.

**Drawing review:** I rendered candidate 14, which is both the first lens to pass everything and the one I promoted.
- **S19 and S20 nearly touch at the rim.** The gap measures 0.259 mm, so I left it, but a mount needs care there.
- **The stop sits 0.228 mm in front of S8.** That suits a fixed stop, but an adjustable iris would need more room.
- **S4 is steep.** Its radius (7.89 mm) is smaller than the clear half-height of S3 (7.93 mm), so that element needs a flat rim. Its edge is then 2.75 mm.

## 3. What limits the lens
On-axis spherical aberration trades directly against corner contrast. Distortion and lateral color (4.75 µm, against the tool's 5 µm reliability limit at 100 lp/mm) are close behind.

**What I changed, in order:**
1. Added a negative element near the sensor.
2. Split the rear positive element.
3. Added a positive element at the front, which cut distortion.
4. Used higher-index glass in the rear group.
5. Moved the stop ahead of the N-SF6 element. Together with more high-index glass, this brought on-axis contrast from 0.565 to 0.694.
6. Switched the first negative element to N-PSK53A, which reduced lateral color.

**Last step:** this was not an optimizer run. Candidate 12 missed on axis by about 0.01, and another run made it worse. I blended its dimensions 30 % toward candidate 9 and refocused, then graded the result.

**What I would try next:** use the 11.7 mm of unused length to relax S4 and S20, and try other flint glasses to lower the remaining color error. This is a nominal design only; with margins this thin, a built lens would probably miss some targets.

## 4. Friction
- `starting_points` was not installed, so I built the start by hand.
- The tools have no metric for chief-ray angle, air gaps or centre thickness. I used optimizer dry runs as a workaround.
- The `edge_thickness` operand gave negative air gaps (−0.33 mm at S19) where the edge floor check gave +0.259 mm.
- The default spot merit ignores lateral color, which rose from 76 to 112 µm in the first run.
- Optimizing with the real image-height field and real-stop aiming took 2 to 5 minutes per run, and runs often stopped early as "converged".
- Every small edit returns the whole surface table, which makes sessions long.
