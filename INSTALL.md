# Installing and using OptiVibe for Optiland

**Unofficial:** this is not Optiland's own MCP server, and the Optiland project does not support it.

The short version is in the [README](README.md). This file has the rest: each way to install, what was tested,
the window, the optional lens generator, what is put on your computer, how to remove it, and other programs.

## Install

Each way below says what has been tested. On Windows and on a Mac, Claude Code installs the plugin and finds its
tools; the desktop app, and a whole design with the installed plugin, are not tested yet. The
[demos](demos/README.md) ran without anybody helping, from a copy of the repository.

What you need: [Claude Code](https://code.claude.com/docs/en/setup), or the
[Claude desktop app](https://claude.com/download) with its Code tab;
[`uv`](https://docs.astral.sh/uv/getting-started/installation/) (then open a new terminal, and quit and
reopen the app, so that they find it); about 2.5 GB of free disk space. You need not install Python: `uv`
fetches one (3.11 or newer) if there is none that fits. If that alone takes longer than Claude waits,
Reconnect helps (see below).

On a Mac: Apple silicon and macOS 14 or newer. Tested on one Mac, an M4 Max with macOS 27.2.

On Linux: glibc 2.34 or newer, on an ARM processor 2.39 or newer, because PySide6, which Optiland needs, has no package
for older ones. On an older system the plugin installs, but the lens tools cannot start; so it was on Debian 12 (ARM).
Tested on Ubuntu 24.04 (ARM, in Docker): the install command, and the installed server, which loaded and measured a
sample lens for a script. Not tested: Claude Code using the tools on Linux, and installing on x86_64. The test suite
runs on Ubuntu 24.04 (x86_64) for every change.

**Claude Code**, in a terminal (PowerShell on Windows, Terminal on a Mac; tested on both):

```sh
claude plugin install optivibe-optiland --marketplace chuang44-tiff/optivibe-optiland
```

Or, if you have this repository as a folder ([Other programs](#other-programs) says how to get it; tested on
Windows):

```sh
claude plugin marketplace add "<folder>"
claude plugin install optivibe-optiland@optivibe-optiland
```

**Desktop app** (not tested). A plugin installed as above is there too. Without a terminal, in the Code tab:
+ next to the prompt box, Plugins, Manage plugins, Marketplaces; add `chuang44-tiff/optivibe-optiland` and
install the plugin it lists. The app's plain chat does not start the server.

## First start

Make a folder for your lenses and open Claude in it (terminal: `cd` there, `claude`; app: Code tab, choose
that folder). Say yes when it asks whether you trust the folder. The lens tools are there at once. Behind
them, the first start downloads about 2 GB; the first question that needs a lens waits until that is done, a
minute or several, depending on your connection. If Claude stops waiting before that, ask again. Later starts
have the tools at once too; the first question then waits 10 to 30 seconds while Optiland loads.

When the lens tools are missing (Claude then writes Python instead of using them): `/mcp`, choose
`optivibe-optiland`, Reconnect. (Claude does not try a server again by itself for a while after a failed
start.)

On a Mac, the app started from the Dock may not find `uv`. Then quit it and start it from the Terminal:
`open -a Claude --env PATH="$PATH"` (not tested).

First sentence to try: "Load the sample Cooke triplet and tell me its focal length and f-number." Then: "Open the
window." At the first start after an installation or an update, the server prepares Optiland's ray tracing in the
background, for about a minute, longer on a slower computer, and keeps it for later. The first drawing in the window,
or the first answer that needs real rays, such as a spot size, can take half a minute or more if it comes before that
is done. In that case wait for the drawing before you or the assistant change the lens, or it starts over.

## The window

The window is Optiland's own window as a watch window: it shows the lens the assistant works on, and has a
STOP button. Ask for it. It can close together with the program that started the server, so save in the
window, or ask the assistant to save, what you want to keep. Opening it through the assistant works on
a Mac's real screen. STOP was tested there from a copy of this repository, pressed by a test program. On Windows the
window was used on a real screen from a copy of this repository: whole designs, STOP pressed by hand, and changes by
hand that the assistant picked up. On a real screen of Linux it was not tried at all.
On a Mac it may open behind the others; look for its icon in the Dock.

By hand (tested on Windows): `<folder>` is this repository as a folder ([Other programs](#other-programs) says
how to get it) or, with the Claude plugin, the plugin's own folder ([Using it](#using-it) says how to find it).

```sh
uv run --project "<folder>" --frozen --no-dev --extra gui --compile-bytecode python -P -m optivibe_optiland.viewer --root "<lens folder>"
```

For a zoom lens, the arrows and the list at the top right of the window put one configuration on screen.
The Multi-Configuration panel shows the table; a double-click on a column's name does the same there.
A double-click on a cell there opens a small dialog that changes that gap, as one undo step.
The 2D drawing shows every glass of a zoom at one size, that of its largest beam over all configurations; the
lens and its file do not change.

## Using it

Say what the lens has to do: focal length, f-number, field, wavelengths and image quality. Then ask for a
lens that is designed, checked and graded.

Asked to prepare the optimizer for you, the assistant fills the watch window's Optimization panel; you press
Run, and Apply when the run did not converge.

Every optimizer run and aperture ramp whose lens is kept and changed is saved as `trail/<NNN>.json` in your
lens folder: the lens with what was run and its result. To use it again, open it in the window (File > Open)
or ask the assistant to load it. Nothing deletes these files.

The assistant can also generate lenses to start from, with the generator `protolens`. It is optional: run
this, then close Claude and open it again (another program: restart it).

```sh
uv sync --project "<folder>" --frozen --no-dev --inexact --extra gui --extra design --compile-bytecode
```

With the Claude plugin, `<folder>` is the plugin's own folder: `claude plugin list --json` shows it as
`installPath`. Write it in full, and on Windows with `/` in place of each `\` or `\\`:

- Windows: `C:/Users/<name>/.claude/plugins/cache/optivibe-optiland/optivibe-optiland/<version>`
- Mac: `/Users/<name>/.claude/plugins/cache/optivibe-optiland/optivibe-optiland/<version>`

If you added the plugin from a folder on disk, or use another program, `<folder>` is the folder of this
repository. After an update of the plugin, run the command again; later starts leave what it installed in
place.

Then `uv run --project "<folder>" --no-sync protolens download` fetches the model files (about 35 MB, from
Hugging Face) and compiles the CPU kernels; without it the first call does both and takes longer. The
generator runs on the CPU and takes about 0.8 GB of memory. Three environment variables are optional:
`HF_HUB_OFFLINE`, set to `1`, uses only the files already there; `PROTOLENS_HOME` names another folder to keep
them in; `PROTOLENS_BUNDLE` a folder that already holds them.

An OpticStudio file (`.zmx`) gives most glasses by name only; when Optiland does not have one, the assistant
tells you which. Then set the environment variable `OPTILAND_AGF_PATH` to a folder with the glass catalogs,
each named as in the file, such as `SCHOTT.AGF` (OpticStudio keeps them in `Documents/Zemax/Glasscat`, glass
makers offer theirs for download), and close and reopen the program you use.

## What it puts on your computer

The plugin starts `uv` each time Claude starts. The first time it downloads the Python packages the server
needs (Optiland, PySide6, VTK, SciPy and others, versions fixed in `uv.lock`) from the Python Package Index,
pypi.org, and Python itself if you have none that fits: about 2 GB, together with the installed copy. The
environment is the folder `.venv` in the plugin's own folder,
`~/.claude/plugins/cache/optivibe-optiland/optivibe-optiland/<version>` (`~` is your home folder, on Windows
`C:\Users\<name>`, on a Mac `/Users/<name>`); an update makes a new one. Nothing is installed into another
Python. After you remove the plugin, Claude deletes the plugin's folder by itself, not at once but after about
two weeks; you can delete it earlier. `uv` keeps the downloaded packages in its own cache, which other
programs share; `uv cache clean` empties it for all of them. A plugin added from a folder on disk is used in
place, and its `.venv` is in that folder.

At the first start after an installation or an update, the server also prepares Optiland's ray tracing and keeps the
result in `.venv`, or in the folder that `NUMBA_CACHE_DIR` names if you set it. A small text file in Optiland's own
folder in `.venv`, `optiland/__pycache__/optivibe-compiled.txt`, says whether that is done. It holds version numbers,
the kind of processor and the value of `NUMBA_CACHE_DIR`, nothing of your lenses.

## Update

A new version comes with a new number; [CHANGELOG.md](CHANGELOG.md) lists them. Claude Code does not fetch it by itself
unless you turn on auto-update for this marketplace (`/plugin`, Marketplaces). By hand, then start Claude again:

```sh
claude plugin marketplace update optivibe-optiland
claude plugin update optivibe-optiland@optivibe-optiland
```

## Remove

Tested on Windows. Close the window first; your lens folder stays.

```sh
claude plugin uninstall optivibe-optiland@optivibe-optiland
claude plugin marketplace remove optivibe-optiland
```

In the app: +, Plugins, Manage plugins, Installed (not tested).

## Other programs

| Program | Where the entry goes | Where the skill goes | Tested |
|---|---|---|---|
| Claude Code | the plugin | comes with the plugin | tested on Windows and a Mac: the tools are there at the first start |
| Claude app, Code tab | the plugin | comes with the plugin | not tested |
| Codex | `~/.codex/config.toml` | `~/.agents/skills/` | tested on Windows: lists the tools |
| OpenCode | `opencode.json` in the lens folder, or `~/.config/opencode/opencode.json` | `~/.config/opencode/skills/` | tested on Windows: connects |
| Antigravity | `~/.gemini/config/mcp_config.json`, or `.agents/mcp_config.json` in the lens folder | `~/.gemini/config/skills/` | not tested |
| any other MCP client | command and arguments as below, stdio | as that program says | not tested |

For all but Claude, get this repository as a folder: on GitHub, Code, Download ZIP, and unzip it; or
`git clone`. The folder meant is the one that holds `pyproject.toml`. Make a folder for your lenses too. In
the entries below, replace `<folder>` and `<lens folder>` with these two, written in full, without `~` and
with `/` also on Windows: `C:/Users/<name>/lenses`, on a Mac `/Users/<name>/lenses`. The skill is the folder
`skills/optiland-design`: copy it as a whole into the place in the table.

**Codex.** Its own limits are 10 s to start and 60 s per call, too short for an optimizer run.

```toml
[mcp_servers.optivibe-optiland]
command = "uv"
args = ["run", "--no-project", "--python", ">=3.11", "python", "-I", "<folder>/src/optivibe_optiland/launch.py", "--root", "<lens folder>"]
startup_timeout_sec = 60
tool_timeout_sec = 900
```

**OpenCode.** Its own limit per call is long enough.

```json
{
  "mcp": {
    "servers": {
      "optivibe-optiland": {
        "type": "local",
        "command": ["uv", "run", "--no-project", "--python", ">=3.11", "python", "-I", "<folder>/src/optivibe_optiland/launch.py", "--root", "<lens folder>"],
        "timeout": {"startup": 60000}
      }
    }
  }
}
```

**Antigravity.**

```json
{
  "mcpServers": {
    "optivibe-optiland": {
      "command": "uv",
      "args": ["run", "--no-project", "--python", ">=3.11", "python", "-I", "<folder>/src/optivibe_optiland/launch.py", "--root", "<lens folder>"],
      "timeoutSeconds": 900
    }
  }
}
```

**Any other:** the same command and arguments, over stdio; give the server 60 s to start and 900 s per call.
