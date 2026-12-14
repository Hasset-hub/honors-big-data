"""Which clips to extract: one per labelled event, with the frame times inside it.

A clip is the window [event - before_sec, event + after_sec) around a commentary timestamp, as in
the main project. `frames_per_clip` frames are taken at the centres of equal slices of that
window, so they are evenly spaced and never sit on the window's edge.

Events are read with the main project's parser (soccer.annotations.events_for_half), so the same
timestamps, half handling and de-duplication apply. The label rules come from
configs/default.yaml and are the same as in the annotation analysis.
"""

from __future__ import annotations

import pathlib
from dataclasses import asdict, dataclass

from honors.common.config import repo_path
from honors.common.reuse import soccer


@dataclass(frozen=True)
class Clip:
    clip_id: str            # <match_id>/h<half>/<second>/<label>
    league: str
    match_id: str
    half: int
    second: int             # event time in seconds into the half
    label: str
    frame_times: tuple      # seconds into the half

    def as_row(self) -> dict:
        row = asdict(self)
        row["frame_times"] = list(self.frame_times)
        return row


def frame_times(second: float, before: float, after: float, n: int) -> tuple:
    start = max(0.0, second - before)
    width = (second + after) - start
    return tuple(round(start + (k + 0.5) * width / n, 3) for k in range(n))


def apply_label_rules(label: str, cfg: dict) -> str | None:
    """The label after merging, or None if the label is dropped (junk or non-visual)."""
    rules = cfg["labels"]
    label = rules.get("merge", {}).get(label, label)
    if label in rules.get("junk", []) or label in rules.get("non_visual", []):
        return None
    return label


def annotation_path(cfg: dict, league: str, match_id: str) -> pathlib.Path:
    root = repo_path(cfg["data"]["annotations"])
    for split in ("train", "valid", "test"):
        files = sorted(p for p in (root / split / league / match_id).glob("*.json") if not p.name.startswith("."))
        if files:
            return files[0]
    raise FileNotFoundError(f"No annotation JSON for {league}/{match_id} under {root}")


def clips_for_match(cfg: dict, league: str, match_id: str) -> list[Clip]:
    ann = soccer("annotations", cfg)
    comments = ann.load_comments(annotation_path(cfg, league, match_id))
    p = cfg["pipeline"]
    clips = []
    for half in (1, 2):
        for e in ann.events_for_half(comments, half):
            label = apply_label_rules(e.label, cfg)
            if label is None:
                continue
            clips.append(Clip(f"{match_id}/h{half}/{e.seconds}/{label}", league, match_id, half, e.seconds, label,
                              frame_times(e.seconds, p["before_sec"], p["after_sec"], p["frames_per_clip"])))
    return clips


def video_path(cfg: dict, match_id: str, half: int) -> pathlib.Path:
    folder = repo_path(cfg["data"]["video_root"]) / match_id
    videos = sorted(v for v in folder.glob(f"*_{half}.*") if v.suffix.lower() in (".mkv", ".mp4"))
    if len(videos) != 1:
        raise FileNotFoundError(f"Expected one *_{half} video in {folder}, found {[v.name for v in videos]}")
    return videos[0]


def chunk(clips: list[Clip], size: int) -> list[list[Clip]]:
    """Split one half's clips into tasks of at most `size` clips (clips of one task share a video)."""
    by_video: dict[tuple, list[Clip]] = {}
    for c in clips:
        by_video.setdefault((c.match_id, c.half), []).append(c)
    tasks = []
    for group in by_video.values():
        group = sorted(group, key=lambda c: c.second)
        tasks += [group[i:i + size] for i in range(0, len(group), size)]
    return tasks
