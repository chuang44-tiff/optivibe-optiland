# 16 mm f/2.8 machine-vision lens

[← All demos](../README.md)

**Three runs of the same task, all three shown. Two lenses meet every target of the brief. The third meets all but
one, where it is on the line.**

![The three delivered lenses, one below the other](lenses.png)

## Brief in

A lens for a camera that looks at circuit boards from 500 mm away: 16 mm focal length, f/2.8, a 1.1-inch sensor,
spherical surfaces only, at most 11 elements. The hard part is contrast in the corners of the picture. No starting
lens was given. [The full brief](brief.md).

## Agent work

All three runs came from a fresh clone of this repository, an empty folder with the brief in it, and
[one command](../README.md#run-one-yourself).

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Time | 30 min | 78 min | 67 min |
| Tool calls | 85 | 122 | 99 |
| Model use | 3.06 dollars | 4.54 dollars | 3.89 dollars |
| Every step | [log](run-1/agent-log.md) | [log](run-2/agent-log.md) | [log](run-3/agent-log.md) |
| The agent's own report | [report](run-1/agent-report.md) | [report](run-2/agent-report.md) | [report](run-3/agent-report.md) |

This is how the lens of run 1 grew, in the five versions the agent saved:

![Five saved versions of run 1, from the start to the delivered lens](steps.png)

## Output

Measured with [measure.py](../measure.py), which traces rays with Optiland alone:

| | Run 1 | Run 2 | Run 3 | Target |
|---|---|---|---|---|
| Contrast at 60 lp/mm, center | 0.687 | **0.679** | 0.775 | ≥ 0.68 |
| at 2.75 mm | 0.700 | 0.673 | 0.788 | ≥ 0.60 |
| at 5.50 mm | 0.718 | 0.592 | 0.758 | ≥ 0.52 |
| at 7.00 mm | 0.653 | 0.549 | 0.688 | ≥ 0.40 |
| at 8.80 mm, the corner | 0.415 | 0.369 | 0.549 | ≥ 0.28 |
| Contrast at 100 lp/mm, center | 0.490 | 0.501 | 0.610 | ≥ 0.45 |
| at 2.75 mm | 0.518 | 0.508 | 0.624 | ≥ 0.28 |
| at 5.50 mm | 0.535 | 0.340 | 0.575 | ≥ 0.28 |
| at 7.00 mm | 0.436 | 0.290 | 0.436 | ≥ 0.10 |
| at 8.80 mm, the corner | 0.183 | 0.255 | 0.325 | ≥ 0.10 |
| Focal length | 15.88 mm | 15.98 mm | 15.97 mm | 15.8 to 16.2 mm |
| Working f-number | 2.817 | 2.828 | 2.834 | 2.75 to 2.85 |
| Distortion, worst | 2.90 % | 3.46 % | 1.99 % | ≤ 3.5 % |
| Light in the corner, against the center | 86.9 % | 81.5 % | 80.8 % | ≥ 45 % |
| Steepest central ray at the sensor | 17.1° | 14.1° | 17.4° | ≤ 18° |
| Front glass to sensor | 60.47 mm | 58.31 mm | 69.30 mm | ≤ 70 mm |
| Last glass to sensor | 12.20 mm | 12.31 mm | 16.85 mm | ≥ 12 mm |
| Largest diameter used by light | 23.2 mm | 20.4 mm | 34.6 mm | ≤ 40 mm |
| Thinnest glass, center | 1.00 mm | 1.30 mm | 1.20 mm | ≥ 1.0 mm |
| Thinnest glass, axis to edge | 0.99 mm | 1.30 mm | 0.98 mm | ≥ 0.7 mm |
| Smallest air gap | 0.25 mm | 0.23 mm | 0.30 mm | ≥ 0.15 mm |
| Elements | 10 | 11 | 10 | ≤ 11 |
| Lens file | [run 1](run-1/result_camera.json) | [run 2](run-2/result_camera.json) | [run 3](run-3/result_camera.json) | |

All three lenses have only spherical surfaces, a flat sensor and glasses from a catalog.

**Run 2 is on the line in the center:** 0.679 here, just under the limit of 0.68. The agent's own tool read 0.684, so
it reported a pass. The two compute the contrast a little differently, and that alone makes up to about 0.01.

To measure a lens yourself, from the repository folder:

```sh
uv run python demos/measure.py camera demos/camera-lens/run-1/result_camera.json
```

## What it does not show

- **Some margins are thin.** The contrast in the center of run 1 passes by only 0.007, less than two ways to compute
  it can differ. The distortion of run 2 passes by 0.036 percentage points.
- **Nominal only.** No tolerances were asked for; with such margins a built lens would probably miss some targets.
- **Three runs are few.** They show that a similar result can come out again, not how often a run would fail.
- **It was not all smooth.** What got in the way of the agent is at the end of each report.

Made on 27 December 2026 with Claude Code 2.1.358, Claude Opus 5.6 at medium effort, and version `5d44c5a` of this
repository, three runs at the same time on one Windows PC. A first start was stopped after a minute, before any lens
was made, because the command did not let the agent read the design guide. The optional generator for starting lenses
was not installed.
