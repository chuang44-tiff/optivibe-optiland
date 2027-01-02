# OptiVibe for Optiland

**Agentic lens design with [Optiland](https://github.com/optiland/optiland).** Give an AI agent a written brief. It picks
a starting form, optimizes, checks, grades and saves the lens, and you watch it work in Optiland's own window.

OptiVibe began with Zemax OpticStudio, and that version goes on:
**[OptiVibe for Zemax OpticStudio](https://github.com/chuang44-tiff/optivibe-mcp)**.

> [!IMPORTANT]
> **This is an UNOFFICIAL project.** It is not made, endorsed or supported by the Optiland project, and its MCP server is
> **not** Optiland's official one. Optiland has its own MCP server, made by its maintainers
> ([#1312](https://github.com/optiland/optiland/issues/1312)). Please report problems with this project
> [here](https://github.com/chuang44-tiff/optivibe-optiland/issues), not to Optiland.

[![Release](https://img.shields.io/github/v/release/chuang44-tiff/optivibe-optiland)](https://github.com/chuang44-tiff/optivibe-optiland/releases)
[![Linux](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/linux.yml/badge.svg?branch=main&event=push)](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/linux.yml)
[![Windows](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/windows.yml/badge.svg?branch=main&event=push)](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/windows.yml)
[![macOS](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/macos.yml/badge.svg?branch=main&event=push)](https://github.com/chuang44-tiff/optivibe-optiland/actions/workflows/macos.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Unofficial](https://img.shields.io/badge/Optiland-UNOFFICIAL-orange)

**macOS badge red?** Usually that is GitHub running out of Macs, not a broken build: it cancels jobs that wait too long
for a machine. We run the tests on our own Mac (M4 Max) before every release. Yes, that is a bit of "trust me, bro", so
here is the command to check it yourself: `uv run python ci/mac_ci.py` (needs Docker).

<p align="center">
  <img src="images/optivibe-optiland.gif" width="480" alt="A 43-second film: one command installs the plugin; a written brief goes in; the agent's tool calls run by under Optiland's own window, where the lens takes shape; every target of the brief is met">
</p>

One unattended run on a Mac, sped up: a 25 mm f/2.8 machine-vision lens in 9.5 minutes, for $2.17 at API prices.

![Optiland's window with a Cooke triplet while the assistant optimizes it; the STOP button is red](images/window.png)

You can stop an optimizer run and edit the lens yourself; ask the agent to go on, and it carries on from your version.

| | |
|---|---|
| **From brief to lens** | the agent works through form, glass, optimizing, checks and grading; the design skill holds the method |
| **You watch and step in** | the lens changes live in Optiland's window, with a STOP button |
| **Checked, not claimed** | the design skill has the agent verify the lens and grade it row by row against the targets of your brief |
| **Tolerancing** | sensitivity, inverse and Monte Carlo |
| **Zoom lenses** | designed over all positions at once, with their table in the window |
| **Starting designs** | from samples, from a form of the agent's own, or generated with `protolens` (optional, [one more command](INSTALL.md#using-it)) |
| **Demos** | [each one](demos/README.md) has its brief, every step of the agent, the lens, and a script that measures it again |

It works with the released Optiland from PyPI: no fork, no patch. The agent uses it through a local MCP server.

## Install in Claude Code

You need [Claude Code](https://code.claude.com/docs/en/setup),
[`uv`](https://docs.astral.sh/uv/getting-started/installation/) and about 2.5 GB of free disk space; on a Mac,
Apple silicon and macOS 14 or newer; on Linux, glibc 2.34 or newer, on an ARM processor 2.39 (Ubuntu 24.04 has it). Then
open a new terminal (PowerShell on Windows, Terminal on a Mac):

```sh
claude plugin install optivibe-optiland --marketplace chuang44-tiff/optivibe-optiland
```

Make a folder for your lenses, go there with `cd`, start `claude`, say yes when it asks whether you trust the
folder, and try:

> Load the sample Cooke triplet and tell me its focal length and f-number. Then open the window.

The first start downloads about 2 GB, so the first answer can take several minutes. If Claude stops waiting, ask
again. At the first start after an installation or an update, the server also prepares Optiland's ray tracing in the
background, for about a minute, longer on a slower computer. The first drawing or spot size can take half a minute or
more if it comes before that is done.

Tested on Windows and on a Mac (M4 Max, macOS 27.2): installing it and finding its tools. On the Mac also the first
question, and the window opened by the assistant on a real screen. Whole designs ran from a copy of this repository
instead of the installed plugin: the demos on Windows, and a small three-element lens on the Mac. On Windows the
window was also used on a real screen during whole designs, with STOP pressed by hand and changes by hand that the
assistant picked up; on the Mac a test program pressed STOP. On Linux (Ubuntu 24.04, ARM, in Docker) the plugin was
installed, and its server loaded and measured a sample lens for a script. Not tested yet: a whole design with the
installed plugin; the plugin in Claude Code on Linux beyond installing it; the window on a Linux screen; the desktop
app.

[INSTALL.md](INSTALL.md) has the rest: the desktop app, Codex, OpenCode and other programs, help when the tools
are missing, what it puts on your computer, and how to remove it.

## Limits

- **No mirrors or folded beams.** Such a lens can be loaded and drawn, but not designed.
- **Near objects** (machine vision, macro) can be verified, graded, optimized, toleranced, scaled and taken to
  another temperature, and the working f-number is measured. A zoom has one object distance for all positions.
  A lens telecentric on the object side is designed with its stop behind the front group.
- **Aperture** as entrance pupil diameter, f-number or, for a near object, numerical aperture on the object side.
  With a stop size, a lens can only be drawn until it gets one of the three.
- **A lens for the axis alone**, such as a collimator, can be verified and optimized, but not evaluated or graded.

## About

- **OptiVibe** is the name of the author's tools for lens design with AI agents. This one is for Optiland;
  [optivibe-mcp](https://github.com/chuang44-tiff/optivibe-mcp) is the one for Zemax OpticStudio.
- **Unofficial:** not affiliated with, endorsed or supported by the Optiland project. It is not on PyPI or in the MCP
  Registry on purpose, so that nobody takes it for Optiland's own server.
- Builds on Optiland's own experimental MCP server
  ([#1312](https://github.com/optiland/optiland/issues/1312)); pieces may be offered upstream
  ([#1307](https://github.com/optiland/optiland/issues/1307)), and Optiland's maintainers decide.
- Written with AI assistants; a second AI agent reviews each change, and the tests run before each merge. The
  whole test suite runs on Linux and Windows for every change, and on the maintainer's Mac before every release.
  GitHub's own Mac run is a bonus when it gets a machine. On macOS six tests fail for
  [known reasons](ci/mac-known-failures.txt).
- What changed in each version: [CHANGELOG.md](CHANGELOG.md).
- Early development. Licence: [MIT](LICENSE).
- The OptiVibe mascot, the robot in the film, is not under MIT but under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): use it for anything, also to sell, with the credit
  "OptiVibe mascot by chuang44-tiff" and a link to https://github.com/chuang44-tiff/optivibe-optiland.

## Help wanted

Try it on a lens of yours and [tell us](https://github.com/chuang44-tiff/optivibe-optiland/issues/new/choose) what the
agent got right, where it went wrong, and which answer of a tool surprised you. A report that it works on another system
is useful too. Pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
