"""Loading configs/default.yaml and resolving its paths."""

from __future__ import annotations

import csv
import os
import pathlib

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict:
    """The config at `path`, else $HONORS_CONFIG, else configs/default.yaml."""
    path = pathlib.Path(path or os.environ.get("HONORS_CONFIG") or DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def repo_path(p: str | os.PathLike) -> pathlib.Path:
    """A config path, resolved against the repository root unless absolute."""
    p = pathlib.Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def results_dir(cfg: dict, component: str) -> pathlib.Path:
    out = repo_path(cfg["output"]["results_root"]) / component
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_excluded(cfg: dict) -> set[tuple[str, str]]:
    """(league, match_id) pairs that must never be used (docs/DATA.md)."""
    path = repo_path(cfg["data"]["excluded_matches"])
    if not path.is_file():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["league"], r["match_id"]) for r in csv.DictReader(f)}


def load_match_list(cfg: dict, n: int | None = None) -> list[tuple[str, str]]:
    """(league, match_id) from the benchmark match list, in order; the first n if given."""
    rows = []
    for line in repo_path(cfg["data"]["match_list"]).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            league, match_id = line.split("/", 1)
            rows.append((league, match_id))
    return rows[:n] if n else rows
