"""
Component 1: benchmark the extraction pipeline, single machine vs. Dask vs. Spark, at several data sizes.

Modes
    single     one process, a plain loop, decoder on 1 thread         (the baseline)
    single_mt  one process, decoder on all threads (FFmpeg threading) (a stronger single-machine reference)
    dask       Dask LocalCluster with W worker processes, 1 decoder thread each
    spark      PySpark local[W]: W concurrent tasks, each in a Python worker, 1 decoder thread each

A run is repeated (up to MAX_ATTEMPTS) if the machine was suspended during it or was on battery;
before each timed run the script waits for mains power. Such rows stay in runs.csv, flagged.

Every mode decodes on the CPU and encodes on the GPU in the driver process, with the same code
(honors/pipeline/run.py). Each configuration gets a warm-up, then `repeats` timed runs. One row
per timed run is appended to results/benchmarks/runs.csv as soon as it finishes; rows already
there are skipped, so an interrupted benchmark resumes where it stopped.

The first run of each data size (the baseline, when it is in the grid) also writes its embeddings
to results/benchmarks/embeddings_n<N>.parquet (input of the representation analysis); every later
run is compared against them (max_abs_diff_vs_baseline).

Usage:
    python scripts/run_benchmark.py                                  # the grid in configs/default.yaml
    python scripts/run_benchmark.py --match-counts 1 --worker-counts 2 4 --repeats 1
"""

import argparse
import datetime as dt
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from honors.common.config import load_config, load_match_list, repo_path, results_dir
from honors.common.hardware import hardware_info
from honors.pipeline.clips import video_path
from honors.pipeline.encode import FrameEncoder
from honors.pipeline.run import (PeakMemory, build_tasks, run_dask, run_single, run_spark, start_cluster,
                                 start_spark, to_frame)


SUSPEND_GAP_S = 30  # a sampling gap this long means the machine was suspended mid-run
MAX_ATTEMPTS = 3    # timed attempts per run before moving on (each one is recorded)


def keep_awake():
    """Ask Windows not to sleep (or enter Modern Standby on idle) while this process runs.

    Closing the lid can still suspend the machine; suspended runs are flagged and re-run.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)


def on_ac_power() -> bool | None:
    """True when plugged in, False on battery, None when there is no battery (a desktop or server)."""
    import psutil
    batt = psutil.sensors_battery()
    return None if batt is None else bool(batt.power_plugged)


def available_matches(cfg):
    out = []
    for league, match_id in load_match_list(cfg):
        try:
            video_path(cfg, match_id, 1), video_path(cfg, match_id, 2)
        except FileNotFoundError:
            continue
        out.append((league, match_id))
    return out


def compare(df: pd.DataFrame, ref: pd.DataFrame | None) -> float:
    if ref is None:
        return float("nan")
    if list(df.clip_id) != list(ref.clip_id):
        return float("inf")
    return float(np.abs(np.stack(df.embedding) - np.stack(ref.embedding)).max())


def main(argv=None):
    cfg = load_config()
    b, p = cfg["benchmark"], cfg["pipeline"]
    ap = argparse.ArgumentParser(description="Benchmark single-machine vs Dask vs Spark extraction.")
    ap.add_argument("--match-counts", type=int, nargs="+", default=b["match_counts"])
    ap.add_argument("--worker-counts", type=int, nargs="+", default=b["worker_counts"])
    ap.add_argument("--modes", nargs="+", default=["single", "single_mt", "dask", "spark"],
                    choices=["single", "single_mt", "dask", "spark"])
    ap.add_argument("--repeats", type=int, default=b["repeats"])
    ap.add_argument("--tag", default="laptop", help="label for this machine/run set")
    ap.add_argument("--allow-battery", action="store_true", help="run even on battery (timings will be throttled)")
    ap.add_argument("--wait-for-power", action="store_true", help="on battery, wait for mains power instead of exiting")
    args = ap.parse_args(argv)
    if on_ac_power() is False and not args.allow_battery:
        if not args.wait_for_power:
            sys.exit("On battery: Windows throttles the CPU, so timings would be wrong. Plug in and run again.")
        print("On battery: waiting for mains power before starting", flush=True)
        while on_ac_power() is False:
            time.sleep(30)

    keep_awake()
    out = results_dir(cfg, "benchmarks")
    runs_csv = out / "runs.csv"
    done = pd.read_csv(runs_csv) if runs_csv.is_file() else pd.DataFrame()
    hw = hardware_info()
    cfg_hash = hashlib.sha1(json.dumps({k: cfg[k] for k in ("pipeline", "labels")}, sort_keys=True).encode()).hexdigest()[:10]
    (out / f"config_{cfg_hash}.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    matches = available_matches(cfg)
    print(f"{len(matches)} benchmark matches have both video halves on disk", flush=True)

    t_load = time.perf_counter()
    encoder = FrameEncoder(p["feature_model"], p.get("device", "auto"), p["batch_size"])
    load_s = time.perf_counter() - t_load
    print(f"encoder {p['feature_model']} on {encoder.device}, loaded in {load_s:.1f}s, warm-up {encoder.warmup(p['frame_size']):.1f}s",
          flush=True)
    size, threads = p["frame_size"], p["decoder_threads"]

    def valid_rows(d: pd.DataFrame) -> pd.Series:
        """Rows whose timing counts: not suspended mid-run and not on battery (older rows lack the columns)."""
        ok = pd.Series(True, index=d.index)
        if "suspended" in d:
            ok &= ~d["suspended"].fillna(False).astype(bool)
        if "on_ac_power" in d:
            ok &= d["on_ac_power"].astype(str) != "False"
        return ok

    def is_done(n, mode, w, r):
        if done.empty:
            return False
        return bool((valid_rows(done) & (done.tag == args.tag) & (done.config_hash == cfg_hash) & (done.n_matches == n)
                     & (done["mode"] == mode) & (done.workers == w) & (done.repeat == r)).any())

    def wait_for_power():
        if on_ac_power() is False and not args.allow_battery:
            print("  on battery: waiting for mains power before the next timed run", flush=True)
            while on_ac_power() is False:
                time.sleep(60)

    def record(n, mode, w, r, wall, res, pm, df, ref, cluster_s):
        """Append one row to runs.csv; returns True if the run is invalid and should be repeated."""
        hours = wall / 3600
        ac = on_ac_power()
        row = {
            "tag": args.tag, "config_hash": cfg_hash, "time": dt.datetime.now().isoformat(timespec="seconds"),
            "n_matches": n, "mode": mode, "workers": w, "repeat": r,
            "wall_s": round(wall, 3), "clips": len(df), "clips_in": res.clips_in, "frames": res.frames,
            "clips_per_hour": len(df) / hours, "frames_per_s": res.frames / wall,
            "decode_s_sum": round(res.decode_s, 2), "encode_s": round(res.encode_s, 2),
            "peak_mem_mb": round(pm.peak_mb, 1),
            "on_ac_power": ac, "max_sample_gap_s": round(pm.max_gap_s, 2), "suspended": pm.max_gap_s > SUSPEND_GAP_S,
            "max_worker_rss_mb": round(res.max_worker_rss_mb, 1),
            "distinct_worker_pids": len(res.worker_pids), "cluster_start_s": round(cluster_s, 2),
            "usd_per_hour": b["usd_per_hour"], "cost_per_match_usd": hours * b["usd_per_hour"] / n,
            "max_abs_diff_vs_baseline": compare(df, ref), "max_time_error_s": float(df.max_time_error.max()),
            "encoder_device": encoder.device, "model": p["feature_model"], "model_load_s": round(load_s, 1),
            **{f"hw_{k}": v for k, v in hw.items() if k != "pid"},
        }
        new = pd.DataFrame([row])
        if runs_csv.is_file() and list(pd.read_csv(runs_csv, nrows=0).columns) != list(new.columns):
            # columns added since the file was started: rewrite it with the union of columns
            pd.concat([pd.read_csv(runs_csv), new], ignore_index=True).to_csv(runs_csv, index=False)
        else:
            new.to_csv(runs_csv, mode="a", header=not runs_csv.is_file(), index=False)
        invalid = row["suspended"] or (ac is False and not args.allow_battery)
        print(f"  n={n} {mode:9s} W={w} r={r}: {wall:7.1f}s  {row['clips_per_hour']:8.0f} clips/h  "
              f"peak {row['peak_mem_mb']:.0f} MB  diff {row['max_abs_diff_vs_baseline']:.2g}"
              + ("  INVALID (suspended or on battery): repeating" if invalid else ""), flush=True)
        return invalid

    def timed(n, mode, w, r, run, tasks, ref_path, ref, cluster_s):
        """Time `run(tasks)` until a valid run is recorded (at most MAX_ATTEMPTS); returns the reference."""
        for _attempt in range(MAX_ATTEMPTS):
            wait_for_power()
            with PeakMemory() as pm:
                t0 = time.perf_counter()
                res = run(tasks)
                wall = time.perf_counter() - t0
            df = to_frame(res, tasks)
            if ref is None:  # first run at this size: its (identical) embeddings become the reference
                df.to_parquet(ref_path, index=False)
                ref = df
            if not record(n, mode, w, r, wall, res, pm, df, ref, cluster_s):
                break
        return ref

    for n in args.match_counts:
        if n > len(matches):
            print(f"skip n={n}: only {len(matches)} matches downloaded", flush=True)
            continue
        tasks = build_tasks(cfg, matches[:n])
        print(f"n={n} matches: {sum(len(t.clips) for t in tasks)} clips in {len(tasks)} tasks", flush=True)
        ref_path = out / f"embeddings_n{n}.parquet"
        ref = pd.read_parquet(ref_path) if ref_path.is_file() else None

        for mode in [m for m in args.modes if m in ("single", "single_mt")]:
            todo = [r for r in range(1, args.repeats + 1) if not is_done(n, mode, 1, r)]
            if not todo:
                continue
            t = 0 if mode == "single_mt" else threads
            run = lambda ts, t=t: run_single(ts, encoder, size, t)  # noqa: E731
            if b.get("warmup", True):
                run(tasks[:1])
            for r in todo:
                ref = timed(n, mode, 1, r, run, tasks, ref_path, ref, 0.0)

        for mode in [m for m in args.modes if m in ("dask", "spark")]:
            for w in args.worker_counts:
                todo = [r for r in range(1, args.repeats + 1) if not is_done(n, mode, w, r)]
                if not todo:
                    continue
                t0 = time.perf_counter()
                if mode == "dask":
                    cluster, client = start_cluster(w)
                    run = lambda ts: run_dask(client, ts, encoder, size, threads)  # noqa: E731
                    close = lambda: (client.close(), cluster.close())  # noqa: E731
                else:
                    spark = start_spark(cfg, w)
                    run = lambda ts: run_spark(spark.sparkContext, ts, encoder, size, threads)  # noqa: E731
                    close = spark.stop
                cluster_s = time.perf_counter() - t0
                try:
                    if b.get("warmup", True):
                        run(tasks[:w])
                    for r in todo:
                        ref = timed(n, mode, w, r, run, tasks, ref_path, ref, cluster_s)
                finally:
                    close()
    print(f"Results: {runs_csv}", flush=True)


if __name__ == "__main__":
    main()
