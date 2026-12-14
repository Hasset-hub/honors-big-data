"""The extraction pipeline, run single-process (baseline), on a Dask cluster, or on Spark.

All modes run the same two functions:

    decode_task(video, clips)   CPU: seek and decode each clip's frames         (parallel in Dask/Spark)
    encoder.encode(frames)      GPU: frames -> embeddings, one batch per task   (in the driver)

so the benchmark compares how the work is scheduled, not two implementations. Each task holds
up to `clips_per_task` clips of one half's video. Output rows are sorted by clip_id, and the
encoder sees the same batches in both modes, so the two outputs can be compared value for value.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import psutil

from honors.pipeline.clips import Clip, chunk, clips_for_match, video_path
from honors.pipeline.decode import decode_clips


@dataclass
class Task:
    video: str
    clips: list[Clip]


def build_tasks(cfg: dict, matches: list[tuple[str, str]]) -> list[Task]:
    size = cfg["pipeline"].get("clips_per_task", 8)
    tasks = []
    for league, match_id in matches:
        for group in chunk(clips_for_match(cfg, league, match_id), size):
            tasks.append(Task(str(video_path(cfg, match_id, group[0].half)), group))
    return tasks


def decode_task(task: Task, size: int, threads: int):
    """Runs on a worker: decode, and report where and how long."""
    decoded, stats = decode_clips(task.video, task.clips, size, threads)
    stats["pid"] = os.getpid()
    stats["worker_rss_mb"] = psutil.Process().memory_info().rss / 2**20
    return decoded, stats


class PeakMemory:
    """Peak total RSS of this process and all its descendants (Dask nannies and workers).

    Also records the longest gap between samples (wall clock). A gap far above `interval` means
    the machine was suspended (sleep or Modern Standby) during the run, so its timing is invalid.
    """

    def __init__(self, interval: float = 0.25):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self.max_gap_s = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int:
        me = psutil.Process()
        total = me.memory_info().rss
        for child in me.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total

    def _run(self):
        last = time.time()
        while not self._stop.is_set():
            self.peak = max(self.peak, self._sample())
            self._stop.wait(self.interval)
            now = time.time()
            self.max_gap_s, last = max(self.max_gap_s, now - last), now

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._sample())

    @property
    def peak_mb(self) -> float:
        return self.peak / 2**20


@dataclass
class RunResult:
    rows: list = field(default_factory=list)
    decode_s: float = 0.0          # summed over tasks (CPU-side work)
    encode_s: float = 0.0          # in the driver
    clips_in: int = 0
    frames: int = 0
    worker_pids: set = field(default_factory=set)
    max_worker_rss_mb: float = 0.0

    def add(self, decoded, stats, encoder):
        t0 = time.perf_counter()
        if decoded:
            frames = np.concatenate([d.frames for d in decoded])
            emb = encoder.encode(frames)
            i = 0
            for d in decoded:
                n = len(d.frames)
                self.rows.append({"clip_id": d.clip_id, "n_frames": n, "max_time_error": d.max_time_error,
                                  "frame_times": d.times.astype(np.float32),
                                  "embedding": emb[i:i + n].mean(axis=0).astype(np.float32),
                                  "frame_embeddings": emb[i:i + n].astype(np.float32).ravel()})
                i += n
        self.encode_s += time.perf_counter() - t0
        self.decode_s += stats["decode_s"]
        self.clips_in += stats["clips_in"]
        self.frames += stats["frames"]
        self.worker_pids.add(stats["pid"])
        self.max_worker_rss_mb = max(self.max_worker_rss_mb, stats["worker_rss_mb"])


def run_single(tasks: list[Task], encoder, size: int, threads: int = 1) -> RunResult:
    res = RunResult()
    for task in tasks:
        decoded, stats = decode_task(task, size, threads)
        res.add(decoded, stats, encoder)
    return res


def run_dask(client, tasks: list[Task], encoder, size: int, threads: int = 1) -> RunResult:
    from dask.distributed import as_completed

    res = RunResult()
    futures = client.map(decode_task, tasks, size=size, threads=threads, pure=False)
    for fut, (decoded, stats) in as_completed(futures, with_results=True):
        res.add(decoded, stats, encoder)
        fut.release()
    return res


def run_spark(sc, tasks: list[Task], encoder, size: int, threads: int = 1, groups: int = 8) -> RunResult:
    """Decode on Spark (local[N]: N concurrent tasks, one Python worker each); encode in the driver.

    A single Spark job returns nothing until all its tasks finish, so the tasks are split into
    `groups` contiguous jobs submitted at once from driver threads. Spark runs them on the same
    cores, and the driver encodes each job's frames as soon as that job finishes, so GPU encoding
    overlaps decoding as it does with Dask. One Spark partition = one Task.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    res = RunResult()
    parts = [b for b in np.array_split(np.arange(len(tasks)), min(groups, len(tasks))) if len(b)]

    def job(idx):
        sub = [tasks[i] for i in idx]
        return sc.parallelize(sub, numSlices=len(sub)).map(lambda t: decode_task(t, size, threads)).collect()

    with ThreadPoolExecutor(len(parts)) as ex:
        for fut in as_completed([ex.submit(job, idx) for idx in parts]):
            for decoded, stats in fut.result():
                res.add(decoded, stats, encoder)
    return res


def start_spark(cfg: dict, cores: int):
    """A SparkSession with `cores` task slots for extraction (results of all tasks come back to the driver)."""
    from honors.common.spark import get_spark

    spark = get_spark(cfg, f"extract-{cores}", master=f"local[{cores}]",
                      extra={"spark.driver.maxResultSize": "0", "spark.python.worker.reuse": "true",
                             "spark.ui.enabled": "false", "spark.scheduler.mode": "FIFO"})
    return spark


def to_frame(res: RunResult, tasks: list[Task]) -> pd.DataFrame:
    meta = pd.DataFrame([c.as_row() for t in tasks for c in t.clips]).drop(columns="frame_times")
    out = meta.merge(pd.DataFrame(res.rows), on="clip_id", how="inner")
    return out.sort_values("clip_id").reset_index(drop=True)


def start_cluster(workers: int, memory_limit: str = "auto"):
    from dask.distributed import Client, LocalCluster

    cluster = LocalCluster(n_workers=workers, threads_per_worker=1, processes=True,
                           dashboard_address=None, memory_limit=memory_limit)
    return cluster, Client(cluster)
