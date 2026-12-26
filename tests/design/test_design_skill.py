"""Run the code in the ``optiland-design`` skill so it cannot drift from the API.

Every ```` ```python ```` block in the skill's Markdown files is executed, in order,
one namespace per file. Names the
text relies on (dotted names, operands, analyses) are checked against the code. Each
check has a known-positive control, and a check that finds nothing fails as soon as
its file has content, so an empty list cannot pass silently.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import re
import sys
import time
from pathlib import Path

import matplotlib
import pytest

import optiland.backend as be
from optiland import operand_registry

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "optiland-design"
SNIPPET_BUDGET_S = 90.0

_FENCE = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)
_ANY_FENCE = re.compile(r"^```.*?^```", re.DOTALL | re.MULTILINE)
_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_DOTTED = re.compile(r"`((?:optivibe_)?optiland(?:\.\w+)+)(?:\([^`]*\))?`")
_HELPER_IMPORT = re.compile(r"^\s*(?:from|import)\s+optivibe_optiland\.design\b", re.MULTILINE)
_PATH_HACK = re.compile(r"sys\.path|optiland_design")
_FORBIDDEN_CALLS = (".optimize(", "minimize(", "LeastSquares(", "OptimizerGeneric(")

# (file, marker, what the names after the marker must be)
_MARKED = [
    ("references/merit-and-optimization.md", "Operands used:", "operand"),
    ("references/reading-results.md", "Analyses used:", "analysis"),
    ("references/grading-and-acceptance.md", "Analyses used:", "analysis"),
]


def _skill_files() -> list[Path]:
    return sorted(SKILL_DIR.rglob("*.md"))


def _rel(path: Path) -> str:
    try:
        return path.relative_to(SKILL_DIR).as_posix()
    except ValueError:
        return path.name


def _snippets(text: str) -> list[str]:
    return _FENCE.findall(text)


def _prose(text: str) -> str:
    """Return the text outside the frontmatter and outside code fences."""
    return _ANY_FENCE.sub("", _FRONTMATTER.sub("", text, count=1))


def _has_content(text: str) -> bool:
    """True if any non-heading line is left outside the frontmatter."""
    body = _FRONTMATTER.sub("", text, count=1)
    in_fence = False
    for line in body.splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
            return True
        if line.strip() and not line.lstrip().startswith("#"):
            return True
    return in_fence


def _backticked_after(text: str, marker: str) -> list[str]:
    """Return the backticked texts in the paragraph that starts at ``marker``."""
    start = text.find(marker)
    if start < 0:
        return []
    end = text.find("\n\n", start)
    return re.findall(r'`"?([^`]+?)"?`', text[start : end if end > 0 else None])


# --- the snippet runner ------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_vtk_windows(monkeypatch):
    """Fail instead of opening an interactive 3D window."""
    from optiland.optic import Optic

    def _refuse(*args, **kwargs):
        raise AssertionError("skill snippets must not call draw3D()")

    monkeypatch.setattr(Optic, "draw3D", _refuse)


@pytest.fixture(autouse=True)
def _isolated_state():
    """Start on NumPy; give back the entry backend, ``sys.path``, helper modules and
    the operands they register."""
    operands = dict(operand_registry._registry)
    entry = be.get_backend()
    saved_path = list(sys.path)
    saved_modules = {
        k: v for k, v in sys.modules.items() if k.split(".")[0] == "optivibe_optiland"
    }
    be.set_backend("numpy")
    try:
        yield
    finally:
        for key in [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]:
            del sys.modules[key]
        sys.modules.update(saved_modules)
        operand_registry._registry.clear()
        operand_registry._registry.update(operands)
        sys.path[:] = saved_path
        be.set_backend(entry)
        plt.close("all")


def _run_text(text: str, name: str, monkeypatch, tmp_path: Path) -> None:
    """Run every python block of ``text`` in one namespace, in a clean import state."""
    saved_path = list(sys.path)
    saved_modules = {
        k: v for k, v in sys.modules.items() if k.split(".")[0] == "optivibe_optiland"
    }
    previous_backend = be.get_backend()
    monkeypatch.chdir(tmp_path)
    try:
        for key in saved_modules:
            del sys.modules[key]
        be.set_backend("numpy")
        namespace: dict = {"__name__": "__skill__"}
        for i, code in enumerate(_snippets(text)):
            try:
                exec(compile(code, f"{name}[{i}]", "exec"), namespace)
            finally:
                plt.close("all")
    finally:
        for key in [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]:
            del sys.modules[key]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        be.set_backend(previous_backend)


def _run_file(path: Path, monkeypatch, tmp_path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if _has_content(text):
        assert _snippets(text), f"{_rel(path)} has text but no python snippet"
    started = time.perf_counter()
    _run_text(text, _rel(path), monkeypatch, tmp_path)
    elapsed = time.perf_counter() - started
    assert elapsed <= SNIPPET_BUDGET_S, f"{_rel(path)} took {elapsed:.0f} s"


@pytest.mark.parametrize("path", _skill_files(), ids=_rel)
def test_snippets_run(path, monkeypatch, tmp_path):
    _run_file(path, monkeypatch, tmp_path)


def _md(*snippets: str) -> str:
    return "# t\n\ntext\n\n" + "\n".join(f"```python\n{c}```\n" for c in snippets)


def _drop_helper_modules() -> None:
    for key in [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]:
        del sys.modules[key]


def test_runner_catches_a_failing_snippet(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError):
        _run_text(_md("raise RuntimeError('x')\n"), "bad.md", monkeypatch, tmp_path)


def test_runner_fails_prose_without_a_snippet(monkeypatch, tmp_path):
    prose = tmp_path / "prose.md"
    prose.write_text("# Title\n\nSome prose and no snippet.\n")
    with pytest.raises(AssertionError, match="no python snippet"):
        _run_file(prose, monkeypatch, tmp_path)
    headings = tmp_path / "headings.md"
    headings.write_text("---\nname: x\n---\n# Title\n\n## Next\n")
    _run_file(headings, monkeypatch, tmp_path)


def test_runner_forgets_the_helper_modules(monkeypatch, tmp_path):
    """A snippet cannot lean on helper modules the test session had already loaded."""
    import optivibe_optiland.design  # loaded before the run

    with pytest.raises(NameError):  # no ambient module, the namespace starts empty
        _run_text(_md("optivibe_optiland.design.grade\n"), "forgot.md", monkeypatch, tmp_path)
    _run_text(_md("import optivibe_optiland.design\n"), "fresh.md", monkeypatch, tmp_path)
    assert "optivibe_optiland.design" in sys.modules  # the runner put its state back


def test_runner_imports_helpers_from_the_installed_package(monkeypatch, tmp_path):
    """The helpers are the installed package; nothing leaks out afterwards."""
    _drop_helper_modules()
    text = _md(
        "import optivibe_optiland.design\nassert optivibe_optiland.design.grade\n"
    )
    _run_text(text, "pkg.md", monkeypatch, tmp_path)
    assert not [k for k in sys.modules if k.split(".")[0] == "optivibe_optiland"]


def test_runner_keeps_other_sys_path_entries(monkeypatch, tmp_path):
    """The runner leaves ``sys.path`` intact for the snippets."""
    marker = tmp_path / "marker"
    marker.mkdir()
    monkeypatch.syspath_prepend(str(marker))
    text = _md(
        "import sys\n"
        f"assert {str(marker)!r} in sys.path\n"
    )
    _run_text(text, "path.md", monkeypatch, tmp_path)
    assert str(marker) in sys.path


def test_runner_refuses_draw3d(monkeypatch, tmp_path):
    with pytest.raises(AssertionError, match="draw3D"):
        text = _md(
            "from optiland.samples.objectives import CookeTriplet\n"
            "CookeTriplet().draw3D()\n"
        )
        _run_text(text, "draw.md", monkeypatch, tmp_path)


def test_runner_shares_one_namespace_per_file(monkeypatch, tmp_path):
    _run_text(
        _md("shared = 3\n", "assert shared == 3\n"), "ns.md", monkeypatch, tmp_path
    )
    with pytest.raises(NameError):  # but not across files
        _run_text(_md("assert shared == 3\n"), "ns2.md", monkeypatch, tmp_path)


def test_runner_isolates_cwd_and_figures(monkeypatch, tmp_path):
    elsewhere = Path.cwd()
    work = tmp_path / "work"
    work.mkdir()
    text = _md(
        "open('out.txt', 'w').write('x')\n",
        "import matplotlib.pyplot as plt\nplt.figure()\nassert plt.get_fignums()\n",
    )
    _run_text(text, "cwd.md", monkeypatch, work)
    assert (work / "out.txt").exists()
    assert not (elsewhere / "out.txt").exists()
    assert plt.get_fignums() == []


def test_runner_restores_the_backend(monkeypatch, tmp_path):
    if "torch" not in be.list_available_backends():
        pytest.skip("PyTorch is not installed")
    snippet = "import optiland.backend as be\nassert be.get_backend() == 'numpy'\n"
    be.set_backend("torch")
    _run_text(_md(snippet), "backend.md", monkeypatch, tmp_path)
    assert be.get_backend() == "torch"
    # a raising snippet must not leave the runner's NumPy behind
    with pytest.raises(RuntimeError):
        _run_text(_md("raise RuntimeError('x')\n"), "raise.md", monkeypatch, tmp_path)
    assert be.get_backend() == "torch"


# --- frontmatter and links ---------------------------------------------------------


def _check_frontmatter(text: str) -> list[str]:
    match = _FRONTMATTER.match(text)
    if not match:
        return ["no YAML frontmatter"]
    fields = dict(
        line.split(":", 1) for line in match.group(1).splitlines() if ":" in line
    )
    problems = []
    if fields.get("name", "").strip() != "optiland-design":
        problems.append("name must be optiland-design")
    description = fields.get("description", "").strip()
    if not 0 < len(description) <= 1024:
        problems.append("description must be 1-1024 characters")
    if "lens" not in description.lower():
        problems.append("description must mention a lens")
    return problems


def test_frontmatter():
    assert _check_frontmatter((SKILL_DIR / "SKILL.md").read_text("utf-8")) == []
    ok = "---\nname: optiland-design\ndescription: Design a lens.\n---\n# T\n"
    assert _check_frontmatter(ok) == []
    assert _check_frontmatter("# no frontmatter\n")
    assert _check_frontmatter(ok.replace("optiland-design", "other"))
    assert _check_frontmatter(ok.replace("Design a lens.", "x" * 1025 + " lens"))
    assert _check_frontmatter(ok.replace("a lens", "a thing"))
    assert _check_frontmatter(ok.replace("description: Design a lens.\n", ""))


def _check_references(skill_dir: Path) -> list[str]:
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    referenced = set(re.findall(r"`(references/[\w\-]+\.md)`", text))
    if not referenced:
        return ["SKILL.md points to no reference file"]
    referenced |= set(re.findall(r"`(examples/[\w\-]+\.py)`", text))
    problems = [
        f"missing {rel}"
        for rel in sorted(referenced)
        if not (skill_dir / rel).is_file()
    ]
    on_disk = {f"references/{p.name}" for p in (skill_dir / "references").glob("*.md")}
    problems += [f"not linked: {rel}" for rel in sorted(on_disk - referenced)]
    return problems


def test_references_linked(tmp_path):
    assert _check_references(SKILL_DIR) == []
    assert len(list((SKILL_DIR / "references").glob("*.md"))) == 4
    skill = tmp_path / "skill"
    (skill / "references").mkdir(parents=True)
    (skill / "references" / "a.md").write_text("# a\n")
    (skill / "SKILL.md").write_text("## `references/a.md`\n")
    assert _check_references(skill) == []
    (skill / "references" / "b.md").write_text("# b\n")
    assert _check_references(skill) == ["not linked: references/b.md"]
    (skill / "SKILL.md").write_text("## `references/a.md`\n## `references/c.md`\n")
    assert "missing references/c.md" in _check_references(skill)
    (skill / "SKILL.md").write_text("no links\n")
    assert _check_references(skill) == ["SKILL.md points to no reference file"]
    (skill / "SKILL.md").write_text("`references/a.md` `examples/gone.py`\n")
    (skill / "references" / "b.md").unlink()
    assert _check_references(skill) == ["missing examples/gone.py"]


def test_skill_md_points_to_the_example():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert "`examples/design_run.py`" in text
    assert (SKILL_DIR / "examples" / "design_run.py").is_file()


def _table_metrics(text: str) -> set[str]:
    return set(re.findall(r"^\| `(\w+)` \|", text, re.MULTILINE))


def test_every_metric_is_in_the_vocabulary_table():
    from optivibe_optiland.design.criteria import METRICS

    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert _table_metrics(text) - {"metric"} == set(METRICS)
    assert "radius (not diameter)" in text
    assert "bfd_mm" not in _table_metrics(text.replace("| `bfd_mm` |", "| `x` |"))
    for word in (
        "ge",
        "le",
        "within",
        "required",
        "target",
        "not_graded",
        "FNO",
        "EPD",
    ):
        assert f'`"{word}"`' in text, word


# --- names the text relies on ------------------------------------------------------


def _resolve(name: str) -> object:
    """Import the longest importable module prefix of ``name``, then ``getattr``."""
    parts = name.split(".")
    obj: object = None
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(name)


def _check_dotted(text: str) -> list[str]:
    """Return unresolved dotted names, or a problem if a file with text has none."""
    names = _DOTTED.findall(_prose(text))
    if _has_content(text) and not names:
        return ["the file has text but names no `optiland.` or `optivibe_optiland.` API"]
    return [f"unresolved {n}" for n in names if not _resolves(n)]


def _resolves(name: str) -> bool:
    try:
        _resolve(name)
    except (ImportError, AttributeError):
        return False
    return True


@pytest.mark.parametrize("path", _skill_files(), ids=_rel)
def test_dotted_names_resolve(path):
    assert _check_dotted(path.read_text(encoding="utf-8")) == []


def test_dotted_name_controls():
    heading = "# T\n\n"
    good = (
        heading
        + "Use `optiland.fileio.save_optiland_file` and `optivibe_optiland.design.grade()`."
    )
    assert _check_dotted(good) == []
    with_args = (
        heading
        + "Call `optivibe_optiland.design.grade(lens, criteria)` then `optiland.fileio.nope(x)`."
    )
    assert _check_dotted(with_args) == ["unresolved optiland.fileio.nope"]
    bad = heading + "Use `optiland.fileio.no_such_function` and `optiland.nomodule.x`."
    assert _check_dotted(bad) == [
        "unresolved optiland.fileio.no_such_function",
        "unresolved optiland.nomodule.x",
    ]
    assert _check_dotted(heading + "Prose with no dotted name.\n")  # empty list fails
    assert _check_dotted("# Only a heading\n") == []
    fenced = heading + "```python\nx = '`optiland.nope.nope`'\n```\n`optiland.fileio`\n"
    assert _check_dotted(fenced) == []  # names inside code fences are not prose


def _bad_marked(text: str, marker: str, kind: str) -> list[str]:
    """Return problems with the names listed after ``marker`` in ``text``."""
    if not _has_content(text):
        return []
    names = _backticked_after(_prose(text), marker)
    if not names:
        return [f"no names after {marker!r}"]
    if kind == "operand":
        return [n for n in names if n not in operand_registry]
    import optiland.analysis as analysis

    return [n for n in names if not hasattr(analysis, n)]


@pytest.mark.parametrize(
    ("rel", "marker", "kind"), _MARKED, ids=[m[0] for m in _MARKED]
)
def test_named_items_exist(rel, marker, kind):
    text = (SKILL_DIR / rel).read_text(encoding="utf-8")
    assert _bad_marked(text, marker, kind) == []


def test_named_operands_exist():
    rel, marker, kind = _MARKED[0]
    text = (SKILL_DIR / rel).read_text(encoding="utf-8")
    assert _bad_marked(text, marker, kind) == []


def test_named_analyses_exist():
    for rel, marker, kind in _MARKED[1:]:
        text = (SKILL_DIR / rel).read_text(encoding="utf-8")
        assert _bad_marked(text, marker, kind) == []


def test_name_checks_have_controls():
    with_content = "# T\n\nSome text.\n\n"
    ok_operand = with_content + "Operands used: `rms_spot_size`, `real_y_intercept`.\n"
    assert _bad_marked(ok_operand, "Operands used:", "operand") == []
    bad_operand = with_content + "Operands used: `rms_spot_size`, `no_such_operand`.\n"
    assert _bad_marked(bad_operand, "Operands used:", "operand") == ["no_such_operand"]
    ok_analysis = with_content + "Analyses used: `SpotDiagram`.\n"
    assert _bad_marked(ok_analysis, "Analyses used:", "analysis") == []
    bad_analysis = with_content + "Analyses used: `SpotDiagram`, `NoSuchAnalysis`.\n"
    assert _bad_marked(bad_analysis, "Analyses used:", "analysis") == ["NoSuchAnalysis"]
    # an empty list fails as soon as the file has content; headings alone may be empty
    assert _bad_marked(with_content, "Operands used:", "operand")
    assert _bad_marked(with_content + "Analyses used:\n", "Analyses used:", "analysis")
    assert _bad_marked("# Only a heading\n", "Operands used:", "operand") == []


def test_marked_files_exist():
    for rel, _, _ in _MARKED:
        assert (SKILL_DIR / rel).is_file()


# --- rules about the snippets ------------------------------------------------------


def _optimizer_calls(text: str) -> list[str]:
    return [c for code in _snippets(text) for c in _FORBIDDEN_CALLS if c in code]


def test_snippets_never_call_optimizer_directly():
    for path in _skill_files():
        assert _optimizer_calls(path.read_text(encoding="utf-8")) == [], _rel(path)
    for call in _FORBIDDEN_CALLS:
        control = f"```python\nresult = thing{call}problem)\n```\n"
        assert _optimizer_calls(control) == [call]
    assert (
        _optimizer_calls("```python\noptimize_and_verify(problem, lens)\n```\n") == []
    )


def _path_hacks(text: str) -> list[int]:
    """Indices of snippets that edit ``sys.path`` or import the old helper package."""
    return [i for i, code in enumerate(_snippets(text)) if _PATH_HACK.search(code)]


def test_snippets_import_helpers_from_the_installed_package():
    for path in _skill_files():
        assert _path_hacks(path.read_text(encoding="utf-8")) == [], _rel(path)
    imp = "from optivibe_optiland.design import grade\n"
    assert _path_hacks(f"```python\n{imp}```\n") == []
    # controls, spelled so no constant (source or compiled) holds an old-layout
    # literal: the old name is assembled at run time, never in a folded constant
    control = "import sys\nsys.path = [p for p in sys.path if p]\n"
    assert _path_hacks(f"```python\n{control}```\n") == [0]
    old = "import optiland~design\n".replace("~", "_")
    assert _path_hacks(f"```python\n{old}```\n") == [0]
    assert not _HELPER_IMPORT.search("x = 1\n")
    assert _HELPER_IMPORT.search(imp)


_STOP_CHECK = """
for stage in (1, 2):
    probe = make_problem(lens, 100.0, stage=stage)
    stop = lens.surfaces.stop_index
    gaps = {
        v.kwargs["surface_number"] for v in probe.variables if v.type == "thickness"
    }
    assert {stop - 1, stop} <= gaps, (stage, gaps)
    for v in probe.variables:
        if v.type == "thickness" and v.kwargs["surface_number"] in (stop - 1, stop):
            assert v.max_val > v.min_val > 0
assert len(make_problem(lens, 100.0, stage=2).variables) > len(
    make_problem(lens, 100.0, stage=1).variables
)
"""


def test_reference_make_problem_never_freezes_the_stop(monkeypatch, tmp_path):
    text = (SKILL_DIR / "references" / "merit-and-optimization.md").read_text(
        encoding="utf-8"
    )
    blocks = _snippets(text)
    upto = next(i for i, b in enumerate(blocks) if "def make_problem" in b)
    fenced = "".join(f"```python\n{b}\n```\n" for b in blocks[: upto + 1])
    fenced += f"```python\n{_STOP_CHECK}\n```\n"
    _run_text(fenced, "stop-check", monkeypatch, tmp_path)
    # control: a builder that skips the stop gaps is caught
    broken = fenced.replace("k not in (stop - 1, stop)", "k in (stop - 1, stop)")
    assert broken != fenced
    with pytest.raises(AssertionError):
        _run_text(broken, "stop-check-broken", monkeypatch, tmp_path)


# --- the MCP tools the skill names, and its criteria block ---------------------------

_TOOLS_USED_MARKER = "Tools used:"
_TOOLS_HEADING = "## The tools"
_RECIPE_HEADING = "## The recipe, in order"
_LOOKING_HEADING = "## Looking at the lens"
_TOOLS_NOT_NAMED = {"remove_surface", "first_order"}
_EXTRA_PROSE_CALLS = {"run"}  # the example's run(fast=True) pointer
_LOOKING_TOOLS = ("render_layout", "describe_lens", "promote_best")
_CALL = re.compile(r"`([a-z][a-z0-9_]*)\(")
_JSON_FENCE = re.compile(r"^[ \t]*```json[ \t]*\r?\n(.*?)\r?\n^[ \t]*```", re.M | re.S)
_TABLE_TOOL = re.compile(r"^\|[^|]+\|\s*`([^`]+)`\s*\|", re.MULTILINE)


def _skill_text() -> str:
    return (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")


def _server_tool_names(root: Path) -> set[str]:
    """The tool names ``create_server(root)`` registers, from its own listing."""
    from optivibe_optiland.server import create_server

    return {tool.name for tool in asyncio.run(create_server(root).list_tools())}


def _section(text: str, heading: str) -> str:
    """The body of the ``heading`` section, up to the next ``## `` heading."""
    _, _, rest = text.partition(heading + "\n")
    return rest.split("\n## ")[0]


def _check_tools_used(text: str, allowed: set[str]) -> list[str]:
    if _TOOLS_USED_MARKER not in text:
        return ["no `Tools used:` line"]
    names = _backticked_after(text, _TOOLS_USED_MARKER)
    if not names:
        return ["no tool names after `Tools used:`"]
    return [
        f"not a registered tool: {name}"
        for name in sorted(set(names) - allowed)
    ]


def _check_tools_coverage(text: str, required: set[str]) -> list[str]:
    names = set(_backticked_after(text, _TOOLS_USED_MARKER))
    if not names:
        return ["no tool names after `Tools used:`"]
    return [
        f"missing from `Tools used:`: {name}"
        for name in sorted(required - names)
    ]


def _check_prose_calls(text: str, allowed: set[str]) -> list[str]:
    body = _ANY_FENCE.sub("", text)  # fences removed, frontmatter kept
    return sorted({n for n in _CALL.findall(body) if n not in allowed})


def _check_criteria_block(text: str) -> list[str]:
    # parse_criteria loads unknown metrics on purpose (criteria.py), so the
    # misspelled-metric control needs this checker's own METRICS test
    from optivibe_optiland.design.criteria import METRICS, parse_criteria

    blocks = _JSON_FENCE.findall(text)
    if len(blocks) != 1:
        return [f"```json blocks: {len(blocks)}, want exactly 1"]
    try:
        parsed = parse_criteria(blocks[0], "SKILL.md")
    except ValueError as exc:
        return [f"```json block does not parse: {exc}"]
    problems = []
    if not 2 <= len(parsed.criteria) <= 4:
        problems.append(f"```json block: {len(parsed.criteria)} rows, want 2 to 4")
    problems += [
        f"```json block: unknown metric {row.metric}"
        for row in parsed.criteria
        if row.metric not in METRICS
    ]
    return problems


def _check_looking(text: str) -> list[str]:
    problems = []
    looking = _section(text, _LOOKING_HEADING)
    if not looking.strip():
        problems.append(f"no {_LOOKING_HEADING} section")
    else:
        problems += [
            f"{_LOOKING_HEADING} does not name `{name}`"
            for name in _LOOKING_TOOLS
            if f"`{name}`" not in looking
        ]
    recipe = _section(text, _RECIPE_HEADING)
    if not recipe.strip():
        problems.append(f"no {_RECIPE_HEADING} section")
    elif "`render_layout`" not in recipe:
        problems.append(f"{_RECIPE_HEADING} does not name `render_layout`")
    return problems


def _check_tools_table(text: str) -> list[str]:
    tabled = set(_TABLE_TOOL.findall(_section(text, _TOOLS_HEADING)))
    if not tabled:
        return [f"no tool rows in the {_TOOLS_HEADING} table"]  # empty list never passes
    listed = set(_backticked_after(text, _TOOLS_USED_MARKER))
    return [
        f"in the table but not in `Tools used:`: {name}"
        for name in sorted(tabled - listed)
    ]


def test_tools_used_names_are_registered_tools(tmp_path):
    """Every name after ``Tools used:`` is a tool the server registers."""
    text = _skill_text()
    allowed = _server_tool_names(tmp_path)
    assert _check_tools_used(text, allowed) == []
    planted = text.replace(_TOOLS_USED_MARKER, f"{_TOOLS_USED_MARKER} `no_such_tool`,")
    assert _check_tools_used(planted, allowed) == ["not a registered tool: no_such_tool"]
    gone = text.replace(_TOOLS_USED_MARKER, "Tools listed:")
    assert _check_tools_used(gone, allowed) == ["no `Tools used:` line"]
    cut = text[: text.index(_TOOLS_USED_MARKER) + len(_TOOLS_USED_MARKER)] + "\n\n"
    assert _check_tools_used(cut, allowed) == ["no tool names after `Tools used:`"]
    # the checker must answer to the set it is given, never to one of its own
    assert _check_tools_used(text, allowed - {"grade"}) == [
        "not a registered tool: grade"]
    # a name that is no identifier is still read, and reported
    spaced = text.replace(_TOOLS_USED_MARKER, f"{_TOOLS_USED_MARKER} `bad tool`,")
    assert _check_tools_used(spaced, allowed) == ["not a registered tool: bad tool"]


def test_tools_used_covers_the_server_tools(tmp_path):
    """The line names every server tool bar ``_TOOLS_NOT_NAMED``."""
    text = _skill_text()
    names = _server_tool_names(tmp_path)
    assert _TOOLS_NOT_NAMED < names and {"copy_lens", "analyze"} <= names
    required = names - _TOOLS_NOT_NAMED
    assert _check_tools_coverage(text, required) == []
    start = text.index(_TOOLS_USED_MARKER)
    para = text[start : text.index("\n\n", start)]
    dropped = text.replace(para, para.replace("`analyze`, ", ""))
    assert dropped != text
    assert _check_tools_coverage(dropped, required) == [
        "missing from `Tools used:`: analyze"]


def test_prose_calls_are_tools_or_helpers(tmp_path):
    """Every backticked ``snake_case(`` call is a tool or a design name."""
    import optivibe_optiland.design as design_pkg

    text = _skill_text()
    allowed = _server_tool_names(tmp_path) | set(
        design_pkg.__all__
    ) | _EXTRA_PROSE_CALLS
    assert _check_prose_calls(text, allowed) == []
    assert _CALL.findall(_ANY_FENCE.sub("", text)), "no backticked call in prose"
    bad = text + "\nCall `optimise(problem)` or `optimise_lens(lens)`.\n"
    assert _check_prose_calls(bad, allowed) == ["optimise", "optimise_lens"]
    # the call is backticked inside the fence, so dropping the fence
    # stripping makes this control report `optimise`
    fenced = '# t\n\nprose\n\n```python\nx = "`optimise(1)`"\n```\n'
    assert _CALL.findall(fenced), "the fence control must hold a backticked call"
    assert _check_prose_calls(fenced, allowed) == []  # fences are not prose
    for info in ("json", ""):  # nor are fences of another kind
        other = f'# t\n\nprose\n\n```{info}\n"`optimise(1)`"\n```\n'
        assert _check_prose_calls(other, allowed) == [], info


def test_json_criteria_block():
    """The one ```json block parses and holds 2 to 4 real-metric rows."""
    text = _skill_text()
    assert _check_criteria_block(text) == []
    assert _check_criteria_block(_JSON_FENCE.sub("", text, count=1)) == [
        "```json blocks: 0, want exactly 1"]
    block = _JSON_FENCE.findall(text)[0]
    assert _check_criteria_block(text + f"\n```json\n{block}\n```\n") == [
        "```json blocks: 2, want exactly 1"]
    data = json.loads(block)

    def doc(rows: list[dict]) -> str:
        payload = json.dumps(dict(data, criteria=rows), indent=1)
        return f"# t\n\nx\n\n```json\n{payload}\n```\n"

    assert _check_criteria_block(doc(data["criteria"][:1])) == [
        "```json block: 1 rows, want 2 to 4"]
    five = data["criteria"] + [
        dict(data["criteria"][1], id="extra-a"),
        dict(data["criteria"][2], id="extra-b")]
    assert _check_criteria_block(doc(five)) == ["```json block: 5 rows, want 2 to 4"]
    misspelled = [
        dict(row, metric="mtf_poly2") if row["metric"] == "mtf_poly" else row
        for row in data["criteria"]]
    assert _check_criteria_block(doc(misspelled)) == [
        "```json block: unknown metric mtf_poly2"]
    # the except ValueError path — a bad comparator and non-JSON text,
    # each reported with the raised message
    from optivibe_optiland.design.criteria import parse_criteria

    bad_comparator = json.dumps(dict(
        data,
        criteria=[
            dict(row, comparator="near") if row["metric"] == "mtf_poly" else row
            for row in data["criteria"]]), indent=1)
    for body in (bad_comparator, "{this is not json, at all}"):
        with pytest.raises(ValueError) as exc:
            parse_criteria(body, "SKILL.md")
        assert _check_criteria_block(f"# t\n\nx\n\n```json\n{body}\n```\n") == [
            f"```json block does not parse: {exc.value}"]


def test_looking_at_the_lens_and_the_tools_table():
    """Looking and recipe name their tools; table names are listed."""
    text = _skill_text()
    assert _check_looking(text) == []
    assert _check_tools_table(text) == []
    # controls mutate the real text inside one section only, so a whole-file
    # search would still find the deleted name
    look = _section(text, _LOOKING_HEADING)
    no_promote = text.replace(look, look.replace("`promote_best`", "the keeper"))
    assert "`promote_best`" in no_promote  # the recipe still names it
    assert _check_looking(no_promote) == [
        f"{_LOOKING_HEADING} does not name `promote_best`"]
    no_describe = text.replace(
        look, look.replace("`describe_lens`", "the prescription"))
    assert "`describe_lens`" in no_describe  # the table still names it
    assert _check_looking(no_describe) == [
        f"{_LOOKING_HEADING} does not name `describe_lens`"]
    no_look_layout = text.replace(
        look, look.replace("`render_layout`", "the picture"))
    assert "`render_layout`" in no_look_layout  # the recipe still names it
    assert _check_looking(no_look_layout) == [
        f"{_LOOKING_HEADING} does not name `render_layout`"]
    recipe = _section(text, _RECIPE_HEADING)
    no_layout = text.replace(recipe, recipe.replace("`render_layout`", "the picture"))
    assert "`render_layout`" in no_layout  # the Looking section still names it
    assert _check_looking(no_layout) == [
        f"{_RECIPE_HEADING} does not name `render_layout`"]
    assert _check_looking("# t\n\nProse with no sections at all.\n") == [
        f"no {_LOOKING_HEADING} section", f"no {_RECIPE_HEADING} section"]
    extra = text.replace(
        "| Improve | `ramp_aperture` |",
        "| Improve | `optimise` | not a tool |\n| Improve | `ramp_aperture` |")
    assert extra != text
    assert _check_tools_table(extra) == [
        "in the table but not in `Tools used:`: optimise"]
    # any backticked column-2 entry is matched, whatever the spacing or case
    tight = text.replace(
        "| Improve | `ramp_aperture` |", "| Improve |`optimise`| not a tool |")
    assert tight != text
    assert _check_tools_table(tight) == [
        "in the table but not in `Tools used:`: optimise"]
    caps = text.replace(
        "| Improve | `ramp_aperture` |", "| Improve | `Optimise` | not a tool |")
    assert caps != text
    assert _check_tools_table(caps) == [
        "in the table but not in `Tools used:`: Optimise"]
    # a tools section whose table holds no tool rows is reported
    tools_body = _section(text, _TOOLS_HEADING)
    bare = text.replace(tools_body, "The table is gone.\n")
    assert bare != text
    assert _check_tools_table(bare) == [f"no tool rows in the {_TOOLS_HEADING} table"]
    # ... same with the prose and the `Tools used:` list still in place
    rows = "\n".join(ln for ln in tools_body.splitlines() if ln.startswith("|")) + "\n"
    no_rows = text.replace(rows, "")
    assert no_rows != text and _backticked_after(no_rows, _TOOLS_USED_MARKER)
    assert _check_tools_table(no_rows) == [
        f"no tool rows in the {_TOOLS_HEADING} table"]
    # an entry that is no identifier is read too
    called = text.replace(
        "| Improve | `ramp_aperture` |",
        "| Improve | `optimise()` | not a tool |\n| Improve | `ramp_aperture` |",
    )
    assert called != text
    assert _check_tools_table(called) == [
        "in the table but not in `Tools used:`: optimise()"
    ]
    # a header with no tool row under it is an empty table
    header = "| Group | Tool | When to use it |\n|---|---|---|\n"
    header_only = text.replace(rows, header)
    assert header in header_only and header_only != text
    assert _check_tools_table(header_only) == [
        f"no tool rows in the {_TOOLS_HEADING} table"
    ]
    # a table of another section is not the tools table
    elsewhere = text + "\n## Other\n\n| a | `optimise` | x |\n"
    assert _check_tools_table(elsewhere) == []
