<!-- One change per pull request. Rules: CONTRIBUTING.md; for agents also AGENTS.md. Delete lines that do not apply.
     "Not run", with the reason, is fine. -->

## What and why

<!-- The problem, and what is different now. Link the issue if there is one: Fixes #... -->

## Proof

- **The test that fails without this change:** <!-- its name, and the failure it gave before; or: text only -->
- **Checks run on the last commit:** <!-- system, commands, and the last line of each result -->
- **Real lens:** <!-- only if it can alter a lens, a number, a grade or the window: the lens, the value before and after,
  and the test that proves it with its reference -->

## How it was made

- **Agent and model:** <!-- or: by hand -->
- **Second review:** <!-- who or which model reviewed the final diff, what it found, what you did about it; asked for
  when the change can alter a lens, a number, a grade, or the window. A person counts too -->

## Before you send it

- [ ] A person has read the whole diff and can explain it.
- [ ] No test was loosened, skipped or removed, and `ci/`, `.github/`, dependencies and `conftest.py` are unchanged.
- [ ] No tool, argument, result or refusal code was renamed or removed, or an issue agreed to it.
- [ ] Everything in it may be published under the MIT licence; copied parts name their source.
