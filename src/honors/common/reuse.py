"""Access to the main project's `soccer` package (C:/Users/tsega/Soccer), read-only.

CLAUDE.md asks to reuse the existing loaders and extractors instead of duplicating them. The
package is imported from its folder (configs/default.yaml: reuse.soccer_repo); nothing in that
folder is changed. Only pure helpers are imported from it, so the honors code stays testable
without it where possible.
"""

from __future__ import annotations

import importlib
import pathlib
import sys

from honors.common.config import load_config


def soccer(module: str, cfg: dict | None = None):
    """Import soccer.<module> from the main project's repository."""
    cfg = cfg or load_config()
    repo = pathlib.Path(cfg["reuse"]["soccer_repo"])
    if not (repo / "soccer" / "__init__.py").is_file():
        raise ImportError(f"The main project's soccer package is not at {repo} "
                          "(set reuse.soccer_repo in configs/default.yaml)")
    if str(repo) not in sys.path:
        sys.path.append(str(repo))  # appended, so this repo's own modules always win
    sys.dont_write_bytecode = True  # do not leave __pycache__ folders in the other repository
    return importlib.import_module(f"soccer.{module}")
