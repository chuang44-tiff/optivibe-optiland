# Changelog

All notable changes to **OptiVibe for Optiland** (`optivibe-optiland`).

Each version is a tag in this repository. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] — 2027-01-02

Repairs. Most of them concern numbers that were wrong without a warning: in the tolerance tools, in `verify_lens`, and
in lenses opened from a file. The tools and their arguments are those of 0.1.2. A lens that passed `verify_lens` only
because an aperture hid rays that fail does not pass any more, and `tolerance_monte_carlo` refuses a list that gives
one error twice.

**This is an unofficial project**, not made, endorsed or supported by Optiland.

### Changed

- **`tolerance_monte_carlo` and `tolerance_inverse` say when a limit is asked for on one side of the picture only.** A
  tilt or a decenter makes one side of the picture worse and the other better. Estimated for 10000 builds of a
  triplet, a limit that 80 % met at the lens's own fields was met by about a third on all four sides. On the same lens
  `tolerance_inverse` gave a decenter a limit 3.5 times too loose when asked at one side only. A `one_side` warning now
  says so and which fields to add: give every field off the axis on all four sides with the same limit. No number of an
  answer changed.
- The film in the README shows the new OptiVibe mascot.

### Fixed

- **`tolerance_monte_carlo` has all the errors in every build.** Your spread and yield were wrong if the list, rows and
  table together, had one of these:
  - index and Abbe errors on one glass: the index error was missing, or the Abbe error when it came first;
  - a move (decenter, tilt or roll) of an element or group given before a decenter or tilt of one of its surfaces, also
    as a row beside a table: the move could be missing on that surface, in whole or in part.

  Such a yield could be too good or too bad. Run such a list again. A list with surfaces before elements, as the
  tool's text has them, and without index and Abbe on one glass gives the same numbers as before. A list with an
  element move before a decenter or tilt of one of its surfaces gets other draws. `tolerance_sensitivity` and
  `tolerance_inverse` put in one error at a time, so this does not concern them.
- **`tolerance_monte_carlo` refuses one error given twice,** where only one of the two would be in a build: radius and
  fringes on one surface, or two rows of radius, fringes, conic, thickness, index, Abbe, surface decenter or surface
  tilt on one surface (and axis). The message names the two and says what to take out. Irregularity and element
  tolerances add up and may be given twice.
- **The window shows the lens that runs.** With two lenses loaded, it showed the one that was changed last while the
  assistant ran the other: until the first step of `optimize` and `ramp_aperture`, and during the whole of a tolerance
  run. Every run shows its own lens first now. If you have changed the lens on screen, yours stays, and the dock says
  that the run goes on without your changes; as before, the first step of `optimize` or `ramp_aperture` then takes its
  place, and your lens is kept.
- **A window opened while the assistant works no longer stays empty by chance.** On Windows the system can refuse to
  open the file by which the server finds the window, for the moment in which the window puts it there. The server took
  that for its one try, and the window stayed empty until the next run. It looks again now, a second later or at the
  next tool call.
- **`verify_lens` and the image numbers now notice rays that fail in front of an aperture.** Rays that were totally
  reflected or missed a surface counted as cut by the next aperture, however wide, and spot and wavefront came from
  the rays that were left. A lens that passed only because of that fails now, and these numbers are refused, as they
  are without the aperture.
- **`verify_lens` and the image numbers also notice a ray that misses a surface which has an aperture itself.** It
  counted as cut by that aperture, however wide. A ray that runs past a surface whose glass fills its aperture still
  counts as cut by the mount.
- **A wavefront at one color in the tolerance tools has no value when rays fail.** Before, it was taken from the rays
  that were left, so a build that lost its outer rays looked better than it was, and `tolerance_inverse` could give a
  limit at which rays are already lost. Such a build now counts in `nan_trials`, and as failed in the yield where that
  operand has a threshold, as it does with the wavelength "all". Results without lost rays stay as they were.
- **The refocus of the tolerance tools finds the best focus when the image lies in glass**, for example on the back of
  a cover glass. Before, part of the defocus stayed in every build of such a lens, so its numbers from
  `tolerance_sensitivity`, `tolerance_monte_carlo` and `tolerance_inverse` were wrong, too good or too bad. A lens with
  the same medium on both sides of its image, such as air, keeps its numbers.
- **An ideal lens keeps its focal length when its file is opened.** Optiland 0.7.1 does not save what kind a surface
  is, so a lens with an ideal (paraxial) lens came out of a file, or out of the window, with a wrong or an infinite
  focal length and no warning, and `verify_lens` could judge its beam wrongly.
- **A lens with a near object keeps its object distance.** When its first surface did not stand at z = 0, the first
  changed gap moved the lens and left the object behind.
- Made ready for Optiland's next version: it refused every zoom file saved until now, and a loaded lens could take the
  handle of another one. Neither happens with the version this package uses.
- The check for personal data in new commits also reads text that git takes as binary (`ci/personal.py`).

## [0.1.2] — 2027-01-01

`optimize` gets further in one call, the edges of a lens can be judged at its mounting rim, a window opened during a
run joins it by itself, and two ways to get a wrong lens from a file are closed. The tools and their arguments are
those of 0.1.1, with one new argument, `rim`.

**This is an unofficial project**, not made, endorsed or supported by Optiland.

### Added

- **`optimize` goes on once by itself.** When a run has converged and budget is left, the same call makes a second
  pass that works on curvatures instead of radii, and the better lens stands. `second_pass` in the answer says what it
  did. Of 88 starting lenses in our check none ended worse, and 50 ended better by more than 1 %. Such a call takes
  longer than before; `maxiter` and `max_seconds` still hold for all of it. On a lens with slow steps, the default of
  60 seconds leaves no time for the second pass: give 300. Not in `ramp_aperture`, and not on a zoom lens.
- **A mounting rim for the elements.** `set_system` takes `rim`: a margin in mm beyond the beam, the clear part of the
  diameter, or both. `verify_lens`, `evaluate` and `grade` then judge edges and air gaps at the rim, and a criteria
  file can name a rim of its own. The rim stays with the lens in copies, zooms and `.json` files; a warning says so
  when a format cannot hold it. Without a rim nothing changes.
  - `optimize` and `ramp_aperture` still hold edges at the beam. They check the lens they kept at the rim, and a `rim`
    warning says when it is not sound there and what to do.
  - A zoom file saved with a rim cannot be opened by 0.1.1 or older.
- **A window opened during a run joins it by itself,** within about a second, with the lens, the run's setup and a
  working STOP. Until now it stayed empty until the assistant's next call.
- `verify_lens` warns when an aperture stop that stands free in air reaches into the glass beside it
  (`stop_in_glass`).
- The window says when a file holds Optiland's own table of configurations, which it opens as one lens and would
  delete at saving, and why it cannot open a zoom file of `save_lens`.
- A guide for contributors and their agents ([AGENTS.md](AGENTS.md), [CONTRIBUTING.md](CONTRIBUTING.md)), and a way to
  report a security problem in private ([SECURITY.md](SECURITY.md)).

### Changed

- `scale_lens` scales image heights with the lens for an object at infinity too, so its field angles stay as they
  were, and says so (`field_scaled`).

### Fixed

- **`verify_lens` no longer passes a lens that lets less light through than its aperture asks for.** On a very strong
  lens with the stop behind it, the edge of the beam can fold back; the lens was then judged, graded and optimized
  with a narrower beam, and `optimize` could gain by closing it. A new check, `axial_beam`, fails such a lens and says
  how much of the beam is left. We saw this on no ordinary lens; 0.1.1 has it too.
- **A lens from an older Optiland file keeps its gaps.** Such a file does not store them, and the tools took them as
  0: a check or a tolerance of the lens was wrong, and the first changed gap closed all others without a warning. The
  lens is now read by its positions, in the tools and in the window. One case remains: a file with a pickup on a gap
  still loses its gaps when it is opened in the window itself; `load_lens` reads it right.
- **`save_lens` no longer writes a wrong Zemax file.** A lens with a fold mirror, or with one tilted surface in the
  middle, came out of a `.zmx` with its surfaces in other places, without a warning. The file is now read back and
  compared; when it does not hold the same lens, `save_lens` refuses, names the surface, leaves an older file
  untouched and says to save as `.json`.

## [0.1.1] — 2026-12-30

Lenses that are telecentric on the object side can be designed now, a near object works in more tools, and the tools
understand more of what an assistant sends. The tools and their arguments are those of 0.1.0.

**This is an unofficial project**, not made, endorsed or supported by Optiland.

### Added

- **Lenses telecentric on the object side can be designed**, as machine vision and measuring lenses often are. A lens
  that carries Optiland's telecentric setting is no longer refused, and `verify_lens` warns when its aperture stop does
  not make it telecentric. The design skill says where the stop goes and how `optimize` keeps the lens telecentric.
- **More for a near object:** `scale_lens` now also takes a lens whose fields are given by height, and scales the object
  distance and the heights with it. `lens_at_temperature` takes a near object too, and keeps its distance.
- `optimize` says how many evaluations a run used (`evaluations`), counted as `maxiter` counts them.
- When a lens carries vignetting factors, the tools now say so: a check or a grade is then of a narrower beam than the
  aperture says.

### Changed

- At the first start after an installation or an update, the server prepares Optiland's ray tracing in the background,
  once, at low priority. The first drawing and the first answer that needs real rays no longer wait half a minute for
  it, unless they come before that is done (about a minute, longer on a slower computer).
- `optimize` refuses a lens that `verify_lens` cannot check before the run, and says why. Until now the run took its
  whole time and its result was thrown away.
- A radius, a thickness or an object distance that an assistant sends as text, such as "300", counts as its number.
  With a unit or other words it is refused, and the refusal says what to send.
- More near misses of an assistant are understood: `surface_number` for `surface` in a variable of `optimize`, a
  material given as a list of one name, and the floors of `optimize` under the names that `evaluate` has for them. When
  an operand's inputs are missing or unknown, one refusal names them all.
- `starting_points` stores an iris that stands free in air as a flat surface, as a real iris is, and checks the lens that
  way. The generator behind it often bends such an iris like a glass surface.

### Fixed

- For a near object, the tilt of the first element can be toleranced. Until now `tolerance_sensitivity` and
  `tolerance_monte_carlo` refused it and said that the beam path is folded, which it is not, and `tolerance_inverse`
  left the rows of that element empty.

## [0.1.0] — 2026-12-29

The first version with a number: an AI agent designs a lens with [Optiland](https://github.com/optiland/optiland), from a
written brief to a graded, saved design, while you watch in Optiland's own window. It is now tested on a Mac too.

**This is an unofficial project**, not made, endorsed or supported by Optiland. Its MCP server is not Optiland's own.

### Added

- **The Mac is tested**, on an M4 Max with macOS 27.2: installing the plugin, the first question, opening the window
  through the assistant on a real screen, optimizing with it open, and a small design from a brief to a saved lens; the design,
  and the STOP button pressed by a test program, from a copy of the repository.
- **Installing on Linux is tested** on Ubuntu 24.04 (ARM, in Docker): the install command, and the installed server
  called by a script. [INSTALL.md](INSTALL.md#install) says which Linux systems are too old.
- **Continuous integration.** The whole test suite runs on Linux, Windows and macOS for every change, on macOS with
  real windows. `ci/mac_ci.py` is the check that runs on a Mac before a merge.
- **Four more values to measure and to grade**, in `evaluate` and `grade`: the smallest centre thickness of all
  glasses (`min_center_glass_mm`); the smallest air gap between two elements, on the axis (`min_center_air_mm`) and
  at the edge of the light (`min_edge_air_mm`, read at the smaller beam of the two surfaces, without a mounting rim);
  and the angle between the chief ray and the normal of the image surface (`chief_ray_angle_deg`).
- **This changelog, a contributing guide and a form for reports.**

### Changed

- **The server introduces itself as `optivibe-optiland`**, no longer as `optiland`, so that no program shows it as
  Optiland's own. No tool has another name.
- **The plugin has a version number.** A new version reaches you only with a new number, no longer with every
  commit; [INSTALL.md](INSTALL.md#update) says how to update.
- A field by real image height that lands at another height is now reported, and `load_lens` reads the zoom of a file
  that the window saved.
- `optimize` no longer calls a rise of the merit within rounding worse.

### Fixed

- Six tests of the window read the wrong pixels on a Retina screen.

### Known

- After an installation or an update, the first drawing in the window takes about half a minute, more on a slower
  computer. The same goes for the first answer that needs real rays, such as a spot size, if it comes before the
  drawing. Optiland prepares its ray tracing then and keeps it for later. If you or the assistant change the lens
  during that first drawing, the drawing starts over.

### Known on a Mac

- Six tests fail for known reasons, listed in `ci/mac-known-failures.txt`: three force a window mode in which VTK
  crashes on macOS, three differ in the last digits or in which optimizer stage is kept.
- Optiland's window has its close button at the right, as on Windows.
