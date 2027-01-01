"""Find personal data in the files of this repository, and in its new commits.

``python ci/personal.py`` reads every text file. ``--commits BASE`` reads the commits
that are not on ``BASE`` instead: addresses, messages and added lines, because what
one commit adds and the next removes stays in the history.

It says where something is and what kind it is, never what it is: logs are public.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ADDRESS = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}", re.ASCII)
NOBODY = re.compile(
    r"(?i)no-?reply@.*|.*@users\.noreply\.github\.com|git@[\w.-]+"
    r"|.*@(?:[\w-]+\.)*example\.[a-z]+|.*\.example"
)
HOME = re.compile(
    r"(?i)(?:(?<![\w.])(?:/[a-z]|/(?:mnt|host_mnt|cygdrive)/[a-z]|/System/Volumes/Data)?"
    r"/(?:Users|home)/|(?<![a-z])[a-z]:[\\/]+Users[\\/]+)([a-z0-9][\w.-]*)"
)
NO_PERSON = re.compile(
    r"(?i)administrator|alice|app|bob|ci|codespace|default|example|me|name|public|root"
    r"|runner|runneradmin|shared|test|ubuntu|user|username|vscode|you"
)
BYTE = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
KINDS = {
    "a session link": re.compile(
        r"(?i)claude\.ai/(?:code|chat|share)/|session_01\w{8}"
    ),
    "a token or a key": re.compile(
        r"(?<![A-Za-z0-9])(?:gh[opsur]_\w{16}|github_pat_\w{16}|sk-[\w-]{16}"
        r"|hf_[A-Za-z0-9]{20}|AKIA[A-Z0-9]{16}|AIza[\w-]{30}|xox[abprs]-[\w-]{10})"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY",
        re.ASCII,
    ),
    "an address in a private network": re.compile(
        rf"(?<![\w.])(?:10\.{BYTE}|192\.168|172\.(?:1[6-9]|2\d|3[01])"
        rf"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.{BYTE}\.{BYTE}(?!\.?\d)"
    ),
}


def kinds(line: str) -> list[str]:
    """The kinds of personal data one line holds."""
    # a decorator after a line break in a string is no address
    line = line.replace("\\n@", " @")
    found = [kind for kind, form in KINDS.items() if form.search(line)]
    if not all(map(NOBODY.fullmatch, ADDRESS.findall(line))):
        found.append("a mail address")
    if not all(map(NO_PERSON.fullmatch, HOME.findall(line))):
        found.append("the home folder of a person")
    return found


def git(root: Path, *arguments: str) -> bytes:
    """The output of a git command, whatever is set on this machine."""
    fixed = ("i18n.logOutputEncoding=UTF-8", "log.showRoot=true")
    command = ["git", *(part for value in fixed for part in ("-c", value))]
    command += arguments
    return subprocess.run(command, cwd=root, stdout=subprocess.PIPE, check=True).stdout


def text_of(path: Path) -> str:
    """What a file says; nothing for a binary one, the target for a link."""
    if path.is_symlink():
        return os.readlink(path)
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    return "" if b"\0" in data else data.decode(errors="replace")


def in_files(root: Path) -> list[str]:
    """``file:line: kind`` for the files that are tracked or could be added."""
    listed = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    found = []
    for name in sorted(set(filter(None, os.fsdecode(listed).split("\0")))):
        in_name = kinds(f"/{name}")  # Users/<somebody>/x too
        found += [f"the name of a file: {kind}" for kind in in_name]
        shown = "a file with such a name" if in_name else name
        for number, line in enumerate(text_of(root / name).splitlines(), 1):
            found += [f"{shown}:{number}: {kind}" for kind in kinds(line)]
    return found


def in_commits(root: Path, base: str, contributor: bool = False) -> list[str]:
    """``commit, part: kind`` for the commits that are not on ``base``.

    With ``contributor`` the author's mail address passes: it is theirs to show.
    """
    git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    found = []
    listed = git(root, "rev-list", "--parents", f"{base}..HEAD").decode()
    for commit, *parents in map(str.split, listed.splitlines()):
        show = ("show", "--no-color", "--no-textconv")
        parts = {
            part: git(root, *show, "-s", f"--format={form}", commit)
            for part, form in (
                ("author", "%an <%ae>"),
                ("committer", "%cn <%ce>"),
                ("message", "%B"),
            )
        }
        # one mark for each parent: of a merge, only what no side had
        mark = b"+" * max(1, len(parents))
        patch = git(root, *show, "--format=", "--cc", "-U0", commit).split(b"\n")
        added, in_hunk = [], False
        for line in patch:
            # a file's header has a line with +++ too
            in_hunk = line.startswith(b"@@") or in_hunk and line[:5] != b"diff "
            if in_hunk and line.startswith(mark):
                added.append(line[len(mark) :])
        parts["added lines"] = b"\n".join(added)
        # a renamed file is a new name
        new = ("--root", "-r", "--cc", "-z", "--no-commit-id", "--name-only")
        names = git(root, "diff-tree", *new, "--diff-filter=A", commit)
        parts["file names"] = b"\n".join(b"/" + n for n in names.split(b"\0"))
        for part, text in parts.items():
            lines = text.decode(errors="replace").splitlines()
            all_kinds = {kind for line in lines for kind in kinds(line)}
            if contributor and part == "author":
                all_kinds.discard("a mail address")
            found += [f"{commit[:7]}, {part}: {kind}" for kind in sorted(all_kinds)]
    return found


def main() -> None:
    """Print what is found; the exit status is 1 when there is something."""
    parser = argparse.ArgumentParser(description="Find personal data.")
    parser.add_argument("--commits", metavar="BASE", help="the commits not on BASE")
    parser.add_argument(
        "--contributor", action="store_true", help="the commits' author may be anyone"
    )
    given = parser.parse_args()
    if given.contributor and given.commits is None:
        parser.error("--contributor goes with --commits")
    try:
        if given.commits is None:
            found = in_files(ROOT)
        else:
            found = in_commits(ROOT, given.commits, given.contributor)
    except subprocess.CalledProcessError as error:
        parser.error(f"nothing was checked: git {error.cmd[5]} failed")
    print(*(found or ["no personal data found"]), sep="\n")
    sys.exit(bool(found))


if __name__ == "__main__":
    main()
