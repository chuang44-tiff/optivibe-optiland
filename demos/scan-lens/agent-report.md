I've designed, saved and promoted the lens. It is a 4-element telecentric f-theta scan lens with no aspheres, and it meets every target in the brief as I measured it. It is in `BEST_scan.json` (candidate `scan` seq 4).

Two caveats come first:
- **No `grade` run.** I had no file-writing tool, so I couldn't create a criteria file. Every number below comes from `evaluate`, `analyze`, `first_order` or `verify_lens`, measured per band on copies of the lens set to 810/850/890 and 1000/1050/1100 nm with weights 1, 2, 1. The promotion was gated on `verify_lens` only.
- **Beam angles.** I took an X/Y beam angle pair to mean the ray direction (tan θx, tan θy, 1). Under that reading the corner is a 10.547° field.

**Form (one line):** a telecentric f-theta scan lens with the stop at the pivot: a thick N-SF11 meniscus concave to the stop flattens the field, followed by a crown singlet and a cemented N-PK52A/N-SF11 doublet that corrects color.

## 1. Final prescription
Surface 1 is a dummy flat plane 5 mm ahead of the stop, in collimated light, added so the stop is not on surface 1.

| Surf | Radius (mm) | Thickness (mm) | Glass |
|---|---|---|---|
| 2 STOP (pivot) | ∞ | 19.7516 | air |
| 3 | −11.0000 | 9.5002 | N-SF11 |
| 4 | −17.8930 | 0.3000 | air |
| 5 | −1243.289 | 4.0000 | N-PK52A |
| 6 | −22.8841 | 0.3000 | air |
| 7 | 31.1893 | 11.7378 | N-PK52A |
| 8 | −23.2852 | 1.5000 | N-SF11 (cemented) |
| 9 | 1215.468 | 37.8296 | air → flat target |

EPD is 4 mm. Both glasses are Schott, with catalog data from 0.37 (N-SF11) and 0.29 (N-PK52A) to 2.5 µm.

## 2. Results, before and after
BEFORE is candidate 2, the saved start of the reverse-telephoto form. The design I delivered actually came from a later start (a thick-meniscus build) that I didn't save before optimizing. So the "before" column is not this lens's own start, and the parent link recorded on candidates 3 and 4 is loose.

| Target | Before | After | Tool | Result |
|---|---|---|---|---|
| EFL, band A / band B | 35.09 / 35.30 mm | 35.909 / 35.921 mm | `evaluate`, `first_order` | PASS |
| RMS spot, band A (limit 6 µm) | 146–257 µm | 0.85–3.20 µm | `evaluate` | PASS |
| RMS spot, band B (limit 8 µm) | 149–260 µm | 0.88–2.53 µm | `evaluate` | PASS |
| Scan law, worst error (limit 70 µm) | not measured | 37.9 µm at the corner | `analyze` spot centroids at 850/1050 nm, plus a hand calculation of the azimuth error (8.9 µm at (7.5, 3.75)) | PASS |
| Band centroids within 15 µm | not measured | ≤ 5.8 µm | bound from the six-wavelength RMS spot (2.89 µm) and chief-ray color spread (2.86 µm), `evaluate` | PASS |
| Chief-ray angle (limit 1°) | not measured | ≤ 0.71° | centroid shift with the image moved 1 mm, `analyze` (band A/B and 810/1100 nm alone) | PASS |
| Envelope | — | pivot to first vertex 19.75, last vertex to target 37.83, pivot to target 84.9, clear diameter 18.4 mm; 4 elements, 0 aspheres | `describe_lens`, `verify_lens` | PASS |
| Thicknesses | — | thinnest centre 1.5 mm, thinnest glass edge 2.10 mm, air gaps 0.30 mm on axis | `verify_lens`, plus hand sag calculation for air edges (≥ 2.38 mm) | PASS |
| No vignetting or failed rays | — | 0 rays lost | `verify_lens`, `render_layout` | PASS |

Other measurement notes:
- **Grid coverage.** The lens is rotationally symmetric, so I measured the six distinct grid points: (0,0), (3.75,0), (3.75,3.75), (7.5,0), (7.5,3.75) and (7.5,7.5). I skipped the other 19 points, which are sign flips and X/Y swaps of these.
- **Spot centroids.** In a 3-wavelength spot analysis the "centers" are the primary wavelength's centroid, not the weighted band centroid. That is correct for the scan law, which is defined at the band centres, but it is why the band separation is given as a bound.
- **Telecentricity.** The angle is that of the centroid ray, not a traced chief-ray direction. I didn't find a tool that reports the chief-ray angle directly.
- **Cross-check.** At the corner, 850 nm, the `distortion` analysis gives a chief-ray height of 6.6133 mm and the spot centroid is 6.6136 mm.

## 3. What limits the lens, what I changed, what next
- **What limits it.** Telecentricity: 0.71° against the 1° limit, with corner spot and scan-law error trading against it. S3 also sits on the −11 mm limit I set for gentleness.
- **What I changed along the way:**
  - My first two forms, all-positive and reverse-telephoto, stalled at 17–140 µm spots because the Petzval sum was too large.
  - The default spot merit was swamped by my other rows until I weighted it ×1000; spot sizes enter in mm.
  - A thick front meniscus plus a rear cemented flint got the lens to 1–2 µm with 5 elements (seq 3).
  - Removing element 3 and tightening telecentricity to 0.7° gave the 4-element keeper. Its spots got worse, from at most 1.7 µm to at most 3.2 µm, but stay well under the limits.
- **What I'd try next:** a 3-element version, an asphere on S3 to relax its curvature, and a check of the chief ray with real-stop ray aiming.

## 4. Friction
- No Write tool, so no criteria file and no `grade`.
- No metric for chief-ray angle at the image, scan-law position, or per-band centroid, so each needed workarounds with copied lenses.
- Spot "centers" don't say which wavelength they belong to.
- Optimize operand rows are flat, not nested under `input_data` as the skill's Python examples suggest; I found that by trial.
- The default merit's scale isn't documented, and `optimize` doesn't report the value of each operand.
