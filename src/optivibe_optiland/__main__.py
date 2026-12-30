"""Run the design MCP server over stdio: ``python -m optivibe_optiland``.

``mcp`` is a hard dependency of this package, so there is no extra to
install and no branch for a missing one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Start the server and serve until the client disconnects.

    Args:
        argv: Arguments without the program name. Defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="python -m optivibe_optiland",
        description="Design MCP server for Optiland (stdio).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="directory lens files may be loaded from and saved to (default: current)",
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f"--root is not a directory: {args.root}")

    from optivibe_optiland import compile_ahead
    from optivibe_optiland.server import create_server

    server = create_server(args.root)
    compile_ahead.start()  # after it: the server's own imports come first
    server.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
