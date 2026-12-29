# Contributing to OptiVibe for Optiland

Bug reports, questions and pull requests are welcome.

This is an unofficial project. Something wrong in Optiland itself, its window included, belongs to
[Optiland](https://github.com/optiland/optiland/issues). When you are not sure, report it here.

## Reporting a problem

Open an [issue](../../issues/new/choose) and include:

- your system (Windows, macOS or Linux, with its version) and the program you use (Claude Code, Codex, another);
- the version of the plugin (`claude plugin list`) or the commit;
- the tool call and what it answered, if a tool misbehaved;
- a small lens file that shows it, if you may share it. Do not attach a lens that is not yours to publish.

A report that it works on a system we have not tested is as useful as a bug report.

## Pull requests

- Keep a pull request to one change, with a test that fails without it.
- Build on Optiland's public functions. A fix that belongs in Optiland goes there.
- Run the checks:

  ```sh
  uv sync --frozen --extra gui --group dev
  uv run ruff check . && uv run ruff format --check .
  uv run pytest -q -n 8 tests
  ```

  On Linux and Windows set `QT_QPA_PLATFORM=offscreen` for the tests. On a Mac do not: VTK crashes under it. Run
  `uv run python ci/mac_ci.py` instead; it needs Docker and shows no window.
- CI runs the whole suite on Linux, Windows and macOS. Before a merge the maintainer also runs `ci/mac_ci.py` on a Mac.
- Green tests do not prove that a design is good. If your change touches optimizing or grading, say in the pull request
  which lens you ran it on and what you read back.
- Never loosen or skip a test to make it pass.
