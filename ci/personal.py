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


def readings_of(path: Path) -> list[str]:
    """What a file says, as ``readings``; the target for a link."""
    if path.is_symlink():
        return [os.readlink(path)]
    return readings(path.read_bytes()) if path.is_file() else []


def readings(data: bytes) -> list[str]:
    """The ways to read the bytes of a file; none for a binary one.

    As git does, only a NUL in the first 8000 bytes makes a file binary. One that
    begins like UTF-16 is read both ways: other lines may stand in it as well.
    """
    wide = data.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not wide and b"\0" in data[:8000]:
        return []
    narrow = data.decode(errors="replace")
    return [data.decode("utf-16", errors="replace"), narrow] if wide else [narrow]


def in_files(root: Path) -> list[str]:
    """``file:line: kind`` for the files that are tracked or could be added."""
    listed = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    found = []
    for name in sorted(set(filter(None, os.fsdecode(listed).split("\0")))):
        in_name = kinds(f"/{name}")  # Users/<somebody>/x too
        found += [f"the name of a file: {kind}" for kind in in_name]
        shown = "a file with such a name" if in_name else name
        for text in readings_of(root / name):
            for number, line in enumerate(text.splitlines(), 1):
                found += [f"{shown}:{number}: {kind}" for kind in kinds(line)]
    return found


def added_lines(root: Path, commit: str) -> list[str]:
    """The lines of a commit's files that no parent's version of the file has.

    The files are read whole, not as a patch: git shows no lines of a file it takes
    as binary, which is any text in UTF-16 or with ``-diff`` in ``.gitattributes``.
    """
    # of a merge, only the files that differ from every side
    changed = ("--root", "-r", "-c", "-z", "--no-commit-id", "--no-renames", "--raw")
    fields = os.fsdecode(git(root, "diff-tree", *changed, commit)).split("\0")
    added = []
    for entry in fields[::2]:  # each is followed by the file's name
        if not entry:
            continue
        sides = entry.count(":")  # one for each parent
        modes, blobs = (entry.split()[i : i + sides + 1] for i in (0, sides + 1))
        *old, new = (
            # a file that is not there has mode 0, a submodule is no blob
            readings(git(root, "cat-file", "blob", blob))
            if mode.lstrip(":") not in ("000000", "160000")
            else []
            for mode, blob in zip(modes, blobs, strict=True)
        )
        known = {line for texts in old for text in texts for line in text.splitlines()}
        added += [
            line for text in new for line in text.splitlines() if line not in known
        ]
    return added


def in_commits(root: Path, base: str, contributor: bool = False) -> list[str]:
    """``commit, part: kind`` for the commits that are not on ``base``.

    With ``contributor`` the author's mail address passes: it is theirs to show.
    """
    git(root, "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}")
    found = []
    listed = git(root, "rev-list", f"{base}..HEAD").decode()
    for commit in listed.splitlines():
        parts = {
            part: git(root, "show", "--no-color", "-s", f"--format={form}", commit)
            for part, form in (
                ("author", "%an <%ae>"),
                ("committer", "%cn <%ce>"),
                ("message", "%B"),
            )
        }
        parts["added lines"] = "\n".join(added_lines(root, commit)).encode()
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
