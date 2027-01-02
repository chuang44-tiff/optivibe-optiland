"""No personal data in a file of this repository, nor in a new commit."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "personal.py"
_spec = importlib.util.spec_from_file_location("personal", SCRIPT)
personal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(personal)

needs_git = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="not a git checkout",
)

MAIL, LINK = "a mail address", "a session link"
KEY, NET = "a token or a key", "an address in a private network"
HOME = "the home folder of a person"
# split, so that this file does not match its own check
AT = "@"
PRIVATE = "some.body" + AT + "mail.test"
NOREPLY = "1+x" + AT + "users.noreply.github.com"
PLANTED = [
    (PRIVATE, MAIL),
    (f"Name <{PRIVATE}>, noreply{AT}anthropic.com", MAIL),
    (f"x{AT}example.com.mail.test", MAIL),
    (f"mygit{AT}github.com", MAIL),
    (f"some.body{AT}mail.io", MAIL),
    ("https://claude.ai/" + "code/session_x", LINK),
    ("https://Claude.ai/" + "share/x", LINK),
    ("https://claude.ai/" + "chat/x", LINK),
    ("session" + "_01AbCdEfGh", LINK),
    ("gh" + "p_" + "a" * 36, KEY),
    ("gh" + "s_" + "a" * 36, KEY),
    ("github" + "_pat_" + "b" * 30, KEY),
    ("key=s" + "k-" + "c" * 30, KEY),
    ("h" + "f_" + "d" * 30, KEY),
    ("AK" + "IA" + "A1" * 8, KEY),
    ("AI" + "za" + "e" * 35, KEY),
    ("xo" + "xb-" + "1" * 12, KEY),
    ("-----BEGIN RSA " + "PRIVATE KEY-----", KEY),
    ("-----BEGIN " + "PRIVATE KEY-----", KEY),
    ("host 192." + "168.1.20:80", NET),
    ("100." + "64.0.1", NET),
    ("100." + "80.0.1.node", NET),
    ("100." + "110.0.1", NET),
    ("172." + "16.0.2", NET),
    ("172." + "24.0.2", NET),
    ("http://172." + "31.0.2/", NET),
    ("100." + "127.9.1", NET),
    ("10." + "0.0.7", NET),
    ("/Use" + "rs/jane/x", HOME),
    ("file:///ho" + "me/jane", HOME),
    ("C:/Use" + "rs/jane", HOME),
    ("C:\\\\Use" + "rs\\\\jane.doe\\\\x", HOME),
    ("c:\\use" + "rs\\jane", HOME),
    ("/c/Use" + "rs/jane", HOME),
    ("/ho" + "me/cindy", HOME),
    ("/mnt/c/Use" + "rs/jane", HOME),
    ("/host_mnt/c/Use" + "rs/jane", HOME),
    ("/System/Volumes/Data/Use" + "rs/jane", HOME),
    ("/Use" + "rs/me/x and /Use" + "rs/jane", HOME),
]
PLAIN = [
    f"noreply{AT}anthropic.com no-reply{AT}github.com NoReply{AT}x.org {NOREPLY}",
    f"git{AT}github.com:o/n.git, git{AT}gitlab.com:o/n.git",
    f"you{AT}example.com, x{AT}docs.example.org, x{AT}example.edu, x{AT}site.example",
    "'x\\n" + AT + "pytest.mark.skip', 'x\\n" + AT + "mcp.tool()'",
    "/Users/<name>/x, C:/Users/<name>, /home/ci/venv, /Users/Shared, /home/Ubuntu",
    "/home/runner C:\\\\Users\\\\runneradmin\\\\x /Users/alice/secret",
    "https://site.test/home/page",
    "a risk-free task-management-of-everything",
    "version 10.1.2, 1.10.0.0.1, 10.0.0.1.2, 10.300.0.1, 10.0.0.256",
    "100.63.0.1, 100.128.0.1, 192.167.0.1, 172.15.0.1, 172.32.0.1",
    "x[10.5, 192.168]",
    "claude.ai, claude.com/claude-code",
]


@needs_git
def test_no_file_holds_personal_data():
    assert (ROOT / "README.md").is_file()
    assert personal.in_files(ROOT) == []


@pytest.mark.parametrize(("line", "kind"), PLANTED)
def test_what_is_personal_is_found(line, kind):
    assert personal.kinds(line) == [kind]


@pytest.mark.parametrize("line", PLAIN)
def test_what_is_nobodys_passes(line):
    assert personal.kinds(line) == []


class Repository:
    """A repository with one commit, which the branch ``base`` keeps."""

    def __init__(self, root: Path):
        self.root = root
        self.git("init", "-q")
        self.commit("start", "a.txt", "one\n")
        self.git("branch", "base")

    def git(self, *arguments: str, mail: str = NOREPLY, committer: str = NOREPLY):
        who = ["-c", "user.name=X", "-c", "commit.gpgsign=false"]
        who += ["-c", f"user.email={committer}", "-c", "core.autocrlf=false"]
        env = {"GIT_AUTHOR_EMAIL": mail, "GIT_COMMITTER_EMAIL": committer}
        subprocess.run(
            ["git", *who, *arguments],
            cwd=self.root,
            env={**clean_environment(), **env},
            check=True,
            capture_output=True,
            timeout=60,
        )

    def commit(self, message: str, name: str, text: str, **who: str) -> None:
        (self.root / name).write_text(text, encoding="utf-8")
        self.git("add", "--", name)
        self.git("commit", "-q", "-m", message, **who)

    def said(self) -> list[str]:
        """What is found, without the commits' numbers."""
        found = personal.in_commits(self.root, "base")
        return [line.partition(", ")[2] for line in found]


def clean_environment() -> dict[str, str]:
    """The environment without what a calling git left there."""
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


@pytest.fixture
def repository(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("no git")
    return Repository(tmp_path)


def test_a_file_is_read_and_its_value_never_shown(repository):
    root = repository.root
    (root / "b.md").write_text(f"x\n{PRIVATE}\n", encoding="utf-8")
    (root / "ä b.txt").write_bytes(b"\xff " + PRIVATE.encode())
    (root / "picture.png").write_bytes(b"\0 " + PRIVATE.encode())
    (root / ".gitignore").write_text("own/\n", encoding="utf-8")
    (root / "own").mkdir()
    (root / "own" / "c.txt").write_text(PRIVATE, encoding="utf-8")
    (root / "wide.txt").write_text(f"x\n{PRIVATE}\n", encoding="utf-16")
    (root / f"{PRIVATE}.txt").write_text(f"x\n{PRIVATE}\n", encoding="utf-8")
    assert sorted(personal.in_files(root)) == sorted(
        [
            f"b.md:2: {MAIL}",
            f"ä b.txt:1: {MAIL}",
            f"wide.txt:2: {MAIL}",
            f"the name of a file: {MAIL}",
            f"a file with such a name:2: {MAIL}",
        ]
    )


def test_where_a_link_points_is_read(repository):
    try:
        (repository.root / "link").symlink_to("/Use" + "rs/jane/lens.zmx")
    except OSError:
        pytest.skip("this account may not make links")
    assert personal.in_files(repository.root) == [f"link:1: {HOME}"]


def test_a_home_folder_inside_the_repository_is_found(repository):
    folder = repository.root / "Users" / "jane"
    folder.mkdir(parents=True)
    (folder / "x.txt").write_text(PRIVATE, encoding="utf-8")
    said = [f"the name of a file: {HOME}", f"a file with such a name:1: {MAIL}"]
    assert personal.in_files(repository.root) == said
    repository.commit("more", "Users/jane/x.txt", "x\n")
    assert repository.said() == [f"file names: {HOME}"]


def test_a_deleted_file_is_no_error(repository):
    (repository.root / "a.txt").unlink()
    assert personal.in_files(repository.root) == []


def test_clean_commits_pass(repository):
    repository.commit("more", "a.txt", "two\n")
    assert repository.said() == []


def test_a_commit_on_the_base_is_not_read(repository):
    repository.commit(PRIVATE, "a.txt", "two\n", mail=PRIVATE)
    repository.git("branch", "-f", "base")
    assert repository.said() == []


def test_each_part_of_a_commit_is_read(repository):
    repository.commit("more", "a.txt", "two\n", mail=PRIVATE)
    assert repository.said() == [f"author: {MAIL}"]
    repository.git("branch", "-f", "base")
    repository.commit("more", "a.txt", "three\n", committer=PRIVATE)
    assert repository.said() == [f"committer: {MAIL}"]
    repository.git("branch", "-f", "base")
    link = "https://claude.ai/" + "code/session_x"
    repository.commit(f"more\n\ntext\n\nX: {link}", "a.txt", "four\n")
    assert repository.said() == [f"message: {LINK}"]


def test_what_a_later_commit_removes_is_still_found(repository):
    repository.commit("more", "a.txt", f"{PRIVATE}\n")
    repository.commit("less", "a.txt", "one\n")
    assert personal.in_files(repository.root) == []
    assert repository.said() == [f"added lines: {MAIL}"]
    # taking away what is on the base is good
    repository.git("branch", "-f", "base", "HEAD~1")
    assert repository.said() == []


@pytest.mark.parametrize("way", ["utf-16-le", "utf-16-be", "-diff", "binary"])
def test_a_text_that_git_takes_as_binary_is_read(repository, way):
    """Caught: the added lines taken from a patch, which has none of such a file."""
    wide = way.startswith("utf")
    if not wide:
        repository.commit("more", ".gitattributes", f"*.txt {way}\n")
    file = repository.root / "w.txt"

    def commit(text: str) -> None:
        file.write_bytes(f"\ufeff{text}".encode(way) if wide else text.encode())
        repository.git("add", "w.txt")
        repository.git("commit", "-q", "-m", "more")

    commit(f"one\n{PRIVATE}\n")
    assert repository.said() == [f"added lines: {MAIL}"]
    repository.git("rm", "-q", "w.txt")
    repository.git("commit", "-q", "-m", "less")
    assert personal.in_files(repository.root) == []
    assert repository.said() == [f"added lines: {MAIL}"]
    # what the base has already is not said again
    repository.git("reset", "-q", "--hard", "HEAD~1")
    repository.git("branch", "-f", "base")
    commit(f"two\n{PRIVATE}\n")
    assert repository.said() == []


@pytest.mark.parametrize(
    "data",
    [
        # caught: a NUL anywhere taken as a picture
        b"line\n" * 2000 + PRIVATE.encode() + b"\nx\0y\n",
        # caught: a file that begins like UTF-16 read in that way only
        b"\xff\xfe " + PRIVATE.encode() + b"\n",
        "\ufeffone\n".encode("utf-16-le") + PRIVATE.encode() + b"\n",
    ],
    ids=["late_nul", "not_utf_16", "two_kinds"],
)
def test_a_text_with_odd_bytes_is_read(repository, data):
    (repository.root / "log.txt").write_bytes(data)
    found = personal.in_files(repository.root)
    assert [line.rpartition(": ")[2] for line in found] == [MAIL]
    repository.git("add", "log.txt")
    repository.git("commit", "-q", "-m", "more")
    assert repository.said() == [f"added lines: {MAIL}"]


def test_a_renamed_file_is_read_as_a_new_one(repository):
    repository.commit("more", "b.txt", f"{PRIVATE}\n")
    repository.git("branch", "-f", "base")
    repository.git("mv", "b.txt", "c.txt")
    repository.git("commit", "-q", "-m", "rename")
    assert repository.said() == [f"added lines: {MAIL}"]


def test_a_picture_in_a_commit_is_not_read(repository):
    (repository.root / "p.png").write_bytes(b"\0 " + PRIVATE.encode() + b"\n")
    repository.git("add", "p.png")
    repository.git("commit", "-q", "-m", "more")
    assert repository.said() == []


def test_the_name_of_a_file_is_read_in_each_commit(repository):
    repository.git("mv", "a.txt", f"{PRIVATE}.txt")
    repository.git("commit", "-q", "-m", "rename")
    repository.git("mv", f"{PRIVATE}.txt", "a.txt")
    repository.git("commit", "-q", "-m", "back")
    assert personal.in_files(repository.root) == []
    assert repository.said() == [f"file names: {MAIL}"]


def test_a_merge_says_only_what_neither_side_had(repository):
    repository.git("checkout", "-q", "-b", "side")
    repository.commit("side", "a.txt", "side\n")
    repository.git("checkout", "-q", "base")
    repository.commit(PRIVATE, "a.txt", f"{PRIVATE}\nbase\n")
    repository.git("checkout", "-q", "side")
    repository.git("merge", "-q", "-s", "ours", "--no-commit", "base")
    repository.commit("merge", "a.txt", f"{PRIVATE}\nside\n")
    assert repository.said() == []
    repository.git("reset", "-q", "--hard", "HEAD~1")
    repository.git("merge", "-q", "-s", "ours", "--no-commit", "base")
    repository.commit("merge", "a.txt", f"new {PRIVATE}\n")
    assert repository.said() == [f"added lines: {MAIL}"]
    repository.git("reset", "-q", "--hard", "HEAD~1")
    repository.git("merge", "-q", "-s", "ours", "--no-commit", "base")
    repository.commit("merge", f"{PRIVATE}.txt", f"+ {PRIVATE}\n")
    assert repository.said() == [f"added lines: {MAIL}", f"file names: {MAIL}"]


def test_a_header_is_not_an_added_line(repository):
    (repository.root / "a.txt").write_text("two\n", encoding="utf-8")
    repository.git("add", "a.txt")
    repository.commit("more", f"{PRIVATE}.txt", "x\n")
    assert repository.said() == [f"file names: {MAIL}"]


def test_a_line_that_looks_like_a_header_is_read(repository):
    repository.commit("more", "a.txt", f"++ {PRIVATE}\n")
    assert repository.said() == [f"added lines: {MAIL}"]


def test_a_contributor_may_show_their_own_address(repository, monkeypatch):
    repository.commit("more", "a.txt", "two\n", mail=PRIVATE)
    assert personal.in_commits(repository.root, "base", contributor=True) == []
    monkeypatch.setattr(personal, "ROOT", repository.root)
    for more, code in (["--contributor"], 0), ([], 1):
        monkeypatch.setattr(sys, "argv", ["personal.py", "--commits", "base", *more])
        with pytest.raises(SystemExit) as ended:
            personal.main()
        assert ended.value.code == code
    monkeypatch.setattr(sys, "argv", ["personal.py", "--contributor"])
    with pytest.raises(SystemExit) as ended:
        personal.main()
    assert ended.value.code == 2
    repository.commit(PRIVATE, "a.txt", f"{PRIVATE}\n", mail=PRIVATE, committer=PRIVATE)
    found = personal.in_commits(repository.root, "base", contributor=True)
    parts = [line.partition(", ")[2].partition(":")[0] for line in found]
    assert parts == ["committer", "message", "added lines"]
    repository.git("branch", "-f", "base")
    repository.commit("more", "a.txt", "x\n", mail="session" + "_01AbCdEfGh")
    found = personal.in_commits(repository.root, "base", contributor=True)
    assert [line.partition(", ")[2] for line in found] == [f"author: {LINK}"]


def test_the_settings_of_a_machine_change_nothing(repository):
    repository.git("config", "color.ui", "always")
    repository.git("config", "diff.external", "false")
    repository.git("config", "diff.none.textconv", "true")
    repository.commit("more", ".gitattributes", "*.txt diff=none\n")
    repository.commit("more", "a.txt", f"noreply{AT}anthropic.com\n{PRIVATE}\n")
    assert repository.said() == [f"added lines: {MAIL}"]
    repository.commit("less", "a.txt", "one\n")
    repository.git("branch", "-f", "base")
    repository.commit("more", "a.txt", f"noreply{AT}anthropic.com\n")
    assert repository.said() == []


@pytest.mark.parametrize("base", ["", "nobody", "refs/remotes/origin/main"])
def test_a_base_that_is_not_there_is_no_pass(repository, monkeypatch, capsys, base):
    monkeypatch.setattr(personal, "ROOT", repository.root)
    monkeypatch.setattr(sys, "argv", ["personal.py", "--commits", base])
    with pytest.raises(SystemExit) as ended:
        personal.main()
    assert ended.value.code == 2
    assert "nothing was checked: git rev-parse failed" in capsys.readouterr().err


@pytest.mark.parametrize("bad", [True, False])
def test_the_command_line(repository, monkeypatch, capsys, bad):
    monkeypatch.setattr(personal, "ROOT", repository.root)
    for arguments in ([], ["--commits", "base"]):
        if bad:
            repository.commit("more", "a.txt", f"{PRIVATE}{arguments}\n")
        monkeypatch.setattr(sys, "argv", ["personal.py", *arguments])
        with pytest.raises(SystemExit) as ended:
            personal.main()
        said = capsys.readouterr().out
        assert bool(ended.value.code) == bad and (MAIL in said) == bad
        assert PRIVATE not in said
