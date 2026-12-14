"""
Download the benchmark matches' videos from the SoccerReplay-1988 Dropbox link.

Reuses the main project's Dropbox client (Soccer/soccer/dropbox.py) and its saved refresh token
(Soccer/tmp_dbx/oauth.json). The shared link and its password are read from ~/.soccer_dropbox
(KEY=value lines, outside the repository) or the environment, never from code or config:

    DROPBOX_SHARED_URL       the dataset's shared folder link
    DROPBOX_LINK_PASSWORD    its password

Resumable: a file already on disk at the right size is skipped, and a download goes through a
.part file, so an interrupted run can simply be started again.

Usage:
    python scripts/download_videos.py                # all matches in configs/benchmark_matches.txt
    python scripts/download_videos.py --max-matches 10
"""

import argparse
import os
import pathlib
import shutil
import sys
import time

from honors.common.config import load_config, load_match_list, repo_path
from honors.common.reuse import soccer

VIDEO_EXTS = (".mkv", ".mp4")
SETTINGS_FILE = pathlib.Path.home() / ".soccer_dropbox"
PLACEHOLDER = "paste-"


def load_settings_file(path: pathlib.Path) -> None:
    """Put the Dropbox settings in `path` into the environment, unless already set there.

    Lines are either DROPBOX_<NAME>=value, or bare values: the first bare line is the shared link,
    the second its password. Values are never printed; template placeholders are ignored.
    """
    if not path.is_file():
        return
    bare = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if sep and key.strip().startswith("DROPBOX_"):
            key, value = key.strip(), value.strip().strip('"').strip("'")
        else:
            key, value = None, line.strip('"').strip("'")
            bare.append(value)
        if key and value and not value.startswith(PLACEHOLDER):
            os.environ.setdefault(key, value)
    for key, value in zip(("DROPBOX_SHARED_URL", "DROPBOX_LINK_PASSWORD"), bare):
        if not value.startswith(PLACEHOLDER):
            os.environ.setdefault(key, value)


def main(argv=None):
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    p.add_argument("--max-matches", type=int, default=None)
    p.add_argument("--min-free-gb", type=float, default=50, help="stop before the disk gets this full")
    args = p.parse_args(argv)

    load_settings_file(SETTINGS_FILE)
    soccer_repo = pathlib.Path(cfg["reuse"]["soccer_repo"])
    # The client looks for tmp_dbx/oauth.json relative to the working directory by default.
    os.environ.setdefault("DROPBOX_OAUTH_FILE", str(soccer_repo / "tmp_dbx" / "oauth.json"))
    dropbox = soccer("dropbox", cfg)
    try:
        client = dropbox.DropboxSharedLink.from_env()
    except RuntimeError as e:
        sys.exit(f"{e}\nFill in DROPBOX_SHARED_URL and DROPBOX_LINK_PASSWORD in {SETTINGS_FILE} "
                 "(or set them as environment variables).")

    video_root = repo_path(cfg["data"]["video_root"])
    matches = load_match_list(cfg, args.max_matches)
    t_start, total = time.time(), 0
    for i, (league, match_id) in enumerate(matches, 1):
        free_gb = shutil.disk_usage(video_root.anchor or ".").free / 1e9
        if free_gb < args.min_free_gb:
            sys.exit(f"Stopping: only {free_gb:.0f} GB free (limit {args.min_free_gb} GB)")
        print(f"[{i}/{len(matches)}] {match_id}", flush=True)
        try:
            entries = client.list_folder(f"/{league}/{match_id}")
        except dropbox.TokenExpired as e:
            sys.exit(f"Dropbox rejected the credentials: {e}")
        videos = [e for e in entries if e[".tag"] == "file" and e["name"].lower().endswith(VIDEO_EXTS)]
        if not videos:
            print("    no video files in this folder; skipped", flush=True)
            continue
        for e in videos:
            n = client.download(f"/{league}/{match_id}/{e['name']}", video_root / match_id / e["name"], e["size"])
            total += n
            print(f"    {e['name']}  {'already present' if n == 0 else f'{n / 1e9:.2f} GB'}", flush=True)
    mins = (time.time() - t_start) / 60
    print(f"Done: {total / 1e9:.1f} GB downloaded in {mins:.0f} min", flush=True)


if __name__ == "__main__":
    main()
