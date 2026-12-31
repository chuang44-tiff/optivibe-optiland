# Contributing to OptiVibe for Optiland

Bug reports, questions and pull requests are welcome, whether you write code by hand or with an AI agent.

This is an unofficial project. Something wrong in Optiland itself, its window included, belongs to
[Optiland](https://github.com/optiland/optiland/issues). When you are not sure, report it here.

## Reporting a problem

Open an [issue](https://github.com/chuang44-tiff/optivibe-optiland/issues/new/choose) and include:

- your system (Windows, macOS or Linux, with its version) and the program you use (Claude Code, Codex, another);
- the version of the plugin (`claude plugin list`) or the commit;
- the tool call and what it answered, if a tool misbehaved;
- a small lens file that shows it, if you may share it. Do not attach a lens that is not yours to publish.

A report that it works on a system we have not tested is as useful as a bug report. A security problem does not belong
in a public issue: see [SECURITY.md](SECURITY.md).

## Working with an agent

Start your agent in a clone of the repository. Claude Code and Codex read [AGENTS.md](AGENTS.md) by themselves; tell any
other program to read it first. It holds the layout, the checks for each system, the rules for the code and the steps
for a change. Then for example:

> Read AGENTS.md and CONTRIBUTING.md. Fix issue #12. Show me the failing test before you change the code, and stop before
> you open a pull request.

You answer for what you send. Read the diff, and be ready to explain it in your own words. Say in the pull request which
agent and model you used; that is information, not a mark against it. Please do not send pull requests nobody has read.

## Pull requests

**Ask first, in an issue,** for a new tool, a changed tool name, argument, result or refusal code, or more than about
400 changed lines without tests. A small fix needs no issue.

For safety, a pull request changes only ordinary files: `.py`, `.md`, `.json` and `.png` in `src/`, `tests/`, `skills/`
and `demos/`, and the `.md` texts at the root. Dependencies, CI, `conftest.py`, the settings of tools and the files for
agents are changed by the maintainer. Propose it in an issue, and you are named in the changelog.

**One open pull request per person at a time,** drafts included; GitHub enforces it. Test machines and reading time are
short, and one finished change is worth more than five half-done ones.

A pull request can be merged when:

- it does one thing, and has a test that fails without the change (texts need no test);
- the checks in [AGENTS.md](AGENTS.md#set-up-and-check) pass on your system;
- a change to optimizing, measuring, grading or the window was tried on a real lens, and the pull request says which one
  and what you read back. One of its tests proves it; [AGENTS.md](AGENTS.md#how-to-work-on-a-change) says how for a
  number, an optimization or grade, and the window. If you cannot run the window tests, leave them to GitHub's CI;
- no test was loosened, skipped or removed to make it pass;
- its branch is rebased on `main`, without merge commits, and its commits are tidy: they are merged as they are.

You need not have all three systems, nor Docker. Say what you ran, and GitHub's CI runs the rest. Its machines are slow
to get and the run starts only after a review, so test what you can on your side first.

## What happens next

1. The change is read. An agent may help with the review; a person decides. You get questions or changes to make, if
   there are any.
2. The maintainer starts GitHub's CI. For a contributor from outside it does not start by itself, and "waiting for
   approval" is normal.
3. The tests have to pass on Linux and Windows; after that the maintainer tests on a Mac too. A Mac job that was
   cancelled while it waited for a machine is not your fault and does not block you.
4. Your commits are merged with your name on them. The change comes with the next release.

This is a small project, so an answer can take some days. A pull request may be declined although it is good work, for
example because it belongs in Optiland.

By sending a pull request you agree that your contribution is under the [MIT licence](LICENSE) of this project, and you
confirm that you may give it.
