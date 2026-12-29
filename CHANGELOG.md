# Changelog

All notable changes to **OptiVibe for Optiland** (`optivibe-optiland`).

Each version is a tag in this repository. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
