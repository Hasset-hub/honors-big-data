"""Zip the repository for hand-in: code, configs, tests, docs (with the compiled PDFs) and the small
result tables and charts. Leaves out the dataset, embeddings (Parquet), logs and caches.

    python scripts/package_code.py            # -> dist/honors-big-data-<date>.zip
"""
from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {"data", "dist", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                "spark-warehouse", "metastore_db", ".git"}
EXCLUDE_FILES = ["*.parquet", "*.npy", "*.log", "*.pyc", "*.aux", "*.out", "*.xdv",
                 "derby.log", "*.egg-info", "docs/video_walkthrough.md",
                 "docs/video_script.md"]


def included(rel: pathlib.PurePosixPath) -> bool:
    if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts[:-1]):
        return False
    return not any(fnmatch.fnmatch(rel.as_posix(), pat) or fnmatch.fnmatch(rel.name, pat)
                   for pat in EXCLUDE_FILES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=pathlib.Path,
                    default=ROOT / "dist" / f"honors-big-data-{dt.date.today():%Y-%m-%d}.zip")
    args = ap.parse_args()

    files = sorted(p for p in ROOT.rglob("*")
                   if p.is_file() and included(pathlib.PurePosixPath(p.relative_to(ROOT).as_posix())))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, pathlib.Path("honors-big-data") / p.relative_to(ROOT))
    size = args.out.stat().st_size / 1e6
    print(f"{len(files)} files, {size:.1f} MB -> {args.out}")
    for must in ["README.md", "docs/report/report.pdf", "docs/slides/slides.pdf",
                 "docs/architecture/architecture.pdf"]:
        if not (ROOT / must).exists():
            print(f"warning: {must} is missing; compile it first (see README)")


if __name__ == "__main__":
    main()
