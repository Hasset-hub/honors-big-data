"""Decode the sampled frames of a list of clips from one half's video, with PyAV.

Frames are chosen by the decoder's timestamps, never by counting frames, because some of these
videos have a variable frame rate (Soccer/docs/leak_audit.md, B19). For each target time the
decoder seeks to the keyframe at or before it (every 10 s in these files) and decodes forward to
the frame nearest the target.

Each frame is resized to frame_size x frame_size over the whole picture (no crop), the same
"full frame" choice the main project offers, so the encoder sees the full pitch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

END_TOLERANCE_SEC = 1.0


@dataclass
class DecodedClip:
    clip_id: str
    frames: np.ndarray          # (n, size, size, 3) uint8
    times: np.ndarray           # decoder timestamp of each saved frame
    max_time_error: float       # largest |saved frame time - target time|


def _nearest_frame(container, stream, target: float, size: int):
    """(rgb array, timestamp) of the frame nearest `target` seconds, or (None, None) past the end."""
    tb = float(stream.time_base)
    container.seek(int(max(0.0, target) / tb), stream=stream, backward=True, any_frame=False)
    prev = None
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        t = frame.pts * tb
        if t >= target:
            best = frame if prev is None or t - target <= target - prev.pts * tb else prev
            return best.to_ndarray(format="rgb24", width=size, height=size), best.pts * tb
        prev = frame
    # The video ended before the target: accept its last frame only if it is within a second.
    if prev is not None and target - prev.pts * tb <= END_TOLERANCE_SEC:
        return prev.to_ndarray(format="rgb24", width=size, height=size), prev.pts * tb
    return None, None


def decode_clips(video: str, clips, size: int, threads: int = 1) -> tuple[list[DecodedClip], dict]:
    """Decode every clip's frames from `video`; returns the clips and timing stats for this task."""
    import av

    t0 = time.perf_counter()
    out = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = threads
        stream.thread_type = "AUTO" if threads != 1 else "SLICE"
        for clip in clips:
            frames, times = [], []
            for target in clip.frame_times:
                img, t = _nearest_frame(container, stream, target, size)
                if img is None:
                    break
                frames.append(img)
                times.append(t)
            if len(frames) != len(clip.frame_times):
                continue  # the clip runs past the end of the video: skipped, and counted
            times = np.array(times)
            out.append(DecodedClip(clip.clip_id, np.stack(frames), times,
                                   float(np.abs(times - np.array(clip.frame_times)).max())))
    stats = {"clips_in": len(clips), "clips_out": len(out), "frames": sum(len(c.frames) for c in out),
             "decode_s": time.perf_counter() - t0}
    return out, stats
