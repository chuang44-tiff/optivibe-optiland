# optivibe-optiland

![Optiland's window with a Cooke triplet while the assistant optimizes it; the STOP button is red](images/window.png)

You tell an AI assistant what lens you need, and it designs the lens with
[Optiland](https://github.com/optiland/optiland). You watch it live in Optiland's own window. You can stop a run
and edit the lens yourself; ask the assistant to go on, and it carries on from your version.

It also:

- optimizes, opens the aperture step by step, and finds glasses
- checks that a lens can be made, and grades it against your targets
- tolerances a lens: sensitivity, inverse and Monte Carlo
- designs zoom lenses, with a table of all configurations in the window
- generates starting designs with `protolens` (optional, [one more command](INSTALL.md#using-it))

The [demos](demos/README.md) show what an agent designs on its own from a written task: the task, its work, the
lens it delivered, and how to run one yourself.

It is an unofficial MCP server with a design skill. It works with the released Optiland from PyPI: no fork, no
patch.

## Install in Claude Code

You need [Claude Code](https://code.claude.com/docs/en/setup),
[`uv`](https://docs.astral.sh/uv/getting-started/installation/) and about 2.5 GB of free disk space; on a Mac,
Apple silicon and macOS 14 or newer. Then open a new terminal (PowerShell on Windows, Terminal on a Mac):

```sh
claude plugin install optivibe-optiland --marketplace chuang44-tiff/optivibe-optiland
```

Make a folder for your lenses, go there with `cd`, start `claude`, say yes when it asks whether you trust the
folder, and try:

> Load the sample Cooke triplet and tell me its focal length and f-number. Then open the window.

The first start downloads about 2 GB, so the first answer can take several minutes. If Claude stops waiting, ask
again.

Installing it and finding its tools is tested on Windows. The demos ran on Windows too, from a copy of this
repository instead of the installed plugin. Not tested yet: a whole design with the installed plugin, or in a
conversation with you; a Mac; the window opened by the assistant on a real screen (automatic tests on Windows
only); the desktop app.

[INSTALL.md](INSTALL.md) has the rest: the desktop app, Codex, OpenCode and other programs, help when the tools
are missing, what it puts on your computer, and how to remove it.

## Limits

- **No mirrors or folded beams.** Such a lens can be loaded and drawn, but not designed.
- **Near objects** (machine vision, macro) can be verified, graded and optimized, and the working f-number is
  measured. No change of temperature, and no scaling while the field is a height.
- **Aperture** as entrance pupil diameter, f-number or, for a near object, numerical aperture on the object side;
  lenses telecentric on the object side cannot be designed. With a stop size, a lens can only be drawn until it
  gets one of the three.
- **A lens for the axis alone**, such as a collimator, can be verified and optimized, but not evaluated or graded.

## About

- Unofficial: not affiliated with or endorsed by the Optiland project.
- Builds on Optiland's own experimental MCP server
  ([#1312](https://github.com/optiland/optiland/issues/1312)); pieces may be offered upstream
  ([#1307](https://github.com/optiland/optiland/issues/1307)), and Optiland's maintainers decide.
- Written with AI assistants; before each merge a second AI model reviewed the code and the tests passed. The
  tests pass on Windows and Linux.
- Early development. Licence: [MIT](LICENSE).
