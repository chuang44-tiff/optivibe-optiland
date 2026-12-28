# Demos

In each demo an AI agent designs a lens with this project's tools, from the task to the lens file. Nobody helped
during a run. Every demo folder has the same parts:

| Part | File | What it is |
|---|---|---|
| Brief in | `brief.md` | the task, word for word as the agent got it |
| Agent work | `agent-log.md` | what the agent said and which tools it called, minute by minute; one per run |
| Agent work | `agent-report.md` | the agent's own report at the end, unedited |
| Output | `result_*.json` | the lens; open it in Optiland's own window (GUI) or load it with the tools |

The script [measure.py](measure.py) checks a lens against its brief with Optiland alone, without this project's tools.

| Demo | Result | Time |
|---|---|---|
| [16 mm f/2.8 machine-vision lens](camera-lens/README.md) | three runs: two meet every target, one misses one of them by 0.001; 10 or 11 elements, all spherical | 30 to 78 minutes |
| [Dual-band telecentric scan lens](scan-lens/README.md), 850 and 1050 nm | meets every target; 4 elements, all spherical | 23 minutes |

## Run one yourself

You need git, [Claude Code](https://code.claude.com/docs/en/setup), signed in, and
[`uv`](https://docs.astral.sh/uv/getting-started/installation/). Get this repository and make an empty folder with
the brief in it:

```sh
git clone https://github.com/chuang44-tiff/optivibe-optiland
mkdir my-lens
cp optivibe-optiland/demos/camera-lens/brief.md my-lens/
cd my-lens
```

**To watch and take part,** start Claude Code with the tools of the repository:

```sh
claude --plugin-dir ../optivibe-optiland --add-dir ../optivibe-optiland/skills --model claude-opus-5-6 --effort medium
```

Then type: *Read brief.md in this folder and carry it out to the end. Open the window so that I can watch.* A window of
Optiland opens and shows the lens as it changes. Claude
asks before it uses a tool for the first time.

**Without anybody watching,** as the camera lens was made. This one line lets the agent use the lens tools, read the
design guide, and read and write files in this folder. It stops at 8 dollars:

```sh
claude -p "Read brief.md in this folder and carry it out to the end. Nobody is watching: decide and proceed." --plugin-dir ../optivibe-optiland --add-dir ../optivibe-optiland/skills --model claude-opus-5-6 --effort medium --tools "Read,Write,Skill" --allowedTools "mcp__plugin_optivibe-optiland_optivibe-optiland" "Skill" "Read(./**)" "Edit(./**)" --max-budget-usd 8
```

`Edit(./**)` is Claude Code's name for the right to write files here. Your own Claude Code settings and instructions
apply too; add `--setting-sources project` to leave them out, as the demo runs did.

The first start downloads about 2 GB. The lens ends up in `my-lens` as `BEST_<name>.json`. To measure it, close
Claude Code and run:

```sh
cd ../optivibe-optiland
uv run python demos/measure.py camera ../my-lens/BEST_camera.json
```

Good to know:

- **Same recipe, another lens each time.** The recipe is this repository, the brief, Claude Code, and
  Claude Opus 5.6 at medium effort; the agent still takes other steps each time. Success is a lens that meets the
  targets or comes close. A run can also fail and need another try. Each page says how many runs it rests on.
- **These are nominal designs.** Tolerances were not part of the task, so nothing here says how well a built lens
  would do.
- The scan lens task is adapted from a [demo of OptiVibe](https://github.com/chuang44-tiff/optivibe-mcp/tree/main/demos),
  the author's MCP server for OpticStudio. That run had a different task, which included the yield of built lenses,
  so the two results do not compare the programs.
