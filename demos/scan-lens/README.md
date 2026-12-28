# Dual-band telecentric scan lens

[← All demos](../README.md)

![The delivered lens with its beams, from the pivot to the target](layout.png)

## Brief in

One lens for two lasers, 850 and 1050 nm. It scans a flat target from one pivot point, and both colors have to land
on the same spots, straight on. No starting lens was given; the form and the glasses were the agent's choice.
[The full brief](brief.md).

## Agent work

![Four saved lenses of the run, one below the other](steps.png)

- **First 10 minutes:** three starting lenses, all given up because their spots stayed too large. The picture shows
  the two that were saved.
- **Minute 10:** a new start with a thick, curved element (a meniscus) in front, which flattens the field.
- **Minute 13:** one more element of flint, a high-dispersion glass, at the rear. With 5 elements the lens met the targets.
- **Minute 18:** one element taken out again. The 4-element lens still met every target and was delivered.

133 tool calls, 23 minutes, 6.14 dollars of model use. [Every step](agent-log.md), [the agent's report](agent-report.md).

## Output

The lens is [result_scan.json](result_scan.json): 4 elements, all spherical, glasses N-SF11 and N-PK52A. The numbers
below are from [measure.py](../measure.py), at all 25 points of the scan grid:

| | 850 nm band | 1050 nm band | Target |
|---|---|---|---|
| Focal length | 35.909 mm | 35.921 mm | 35.8 ± 0.5 mm |
| Worst RMS spot radius | 3.19 µm | 2.52 µm | ≤ 6 / ≤ 8 µm |
| Worst scan-law error | 37.6 µm | 37.9 µm | ≤ 70 µm |
| Steepest central ray on the target | 0.71° | 0.70° | ≤ 1.0° |

| | Lens | Target |
|---|---|---|
| Distance between the two bands, worst | 0.77 µm | ≤ 15 µm |
| Pivot to first glass | 19.75 mm | 10 to 22 mm |
| Last glass to target | 37.83 mm | ≥ 23 mm |
| Pivot to target | 84.92 mm | ≤ 95 mm |
| Largest diameter used by light | 18.4 mm | ≤ 36 mm |
| Thinnest glass, center | 1.50 mm | ≥ 1.0 mm |
| Thinnest glass, axis to edge | 1.50 mm | ≥ 0.7 mm |
| Smallest air gap | 0.30 mm | ≥ 0.15 mm |
| Elements | 4 | ≤ 8 |

To measure it yourself, from the repository folder:

```sh
uv run python demos/measure.py scan
```

The script does not check that the glasses transmit from 810 to 1100 nm; the agent's report names their range.

## What it does not show

- One run. Another run gives another lens.
- Nominal only: no tolerances, no yield.
- The agent could not write files in this run, so it did not grade the lens with the `grade` tool; it measured each
  target itself.
- The lens it reports as "before" is one of the given-up starts, not the start of the lens it delivered; the report says so.
- Set up by hand on 24 December 2026, with an early version of this project and Claude Opus 5.5. Tools and skill have
  changed since.
