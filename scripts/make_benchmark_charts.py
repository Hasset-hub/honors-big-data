"""
Component 1: summarise the scaling benchmark and draw its charts.

Reads results/benchmarks/runs.csv (rows of one --tag, default "laptop"; only valid runs: not
suspended mid-run and not on battery) and writes to results/benchmarks/:

    summary_table.csv      per data size, mode and worker count: median and min/max over repeats of
                           wall time, throughput, peak memory and cost per match; speedup and
                           parallel efficiency against the 1-process baseline at the same size
    fig_runtime.png        wall time vs workers, one panel per data size
    fig_throughput.png     clips per hour vs workers
    fig_peak_memory.png    peak memory (driver + all workers) vs workers
    fig_speedup.png        speedup over the baseline vs workers, with the ideal line
    fig_cost_per_match.png cost per match vs workers
    summary.md             where adding workers stops helping, Spark vs Dask, the recommended configuration

"Workers" means Dask worker processes or Spark task slots (local[N]); each decodes on one thread.

Usage:
    python scripts/make_benchmark_charts.py
"""

import argparse

import numpy as np
import pandas as pd

from honors.common.config import load_config, results_dir
from honors.common.plotting import INK_2, SERIES, plt, style

MODE_STYLE = {"dask": (SERIES[0], "o", "Dask"), "spark": (SERIES[1], "s", "PySpark")}
REF_STYLE = {"single": ("#666666", "--", "baseline: 1 process, 1 thread"),
             "single_mt": ("#666666", ":", "1 process, FFmpeg multithreading")}
DIMINISHING = 1.2  # doubling the workers must give at least this much more throughput to "help"


def valid(runs: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=runs.index)
    if "suspended" in runs:
        ok &= ~runs["suspended"].fillna(False).astype(bool)
    if "on_ac_power" in runs:
        ok &= runs["on_ac_power"].astype(str) != "False"
    return ok


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["n_matches", "mode", "workers"])
    s = g.agg(repeats=("wall_s", "size"),
              wall_s=("wall_s", "median"), wall_s_min=("wall_s", "min"), wall_s_max=("wall_s", "max"),
              clips=("clips", "median"),
              clips_per_hour=("clips_per_hour", "median"), clips_per_hour_min=("clips_per_hour", "min"),
              clips_per_hour_max=("clips_per_hour", "max"),
              peak_mem_mb=("peak_mem_mb", "median"), peak_mem_mb_max=("peak_mem_mb", "max"),
              cost_per_match_usd=("cost_per_match_usd", "median"),
              cluster_start_s=("cluster_start_s", "median"),
              max_abs_diff_vs_baseline=("max_abs_diff_vs_baseline", "max")).reset_index()
    base = s[s["mode"] == "single"].set_index("n_matches")["wall_s"]
    s["speedup"] = s.n_matches.map(base) / s.wall_s
    s["efficiency"] = s.speedup / s.workers
    s["seconds_per_match"] = s.wall_s / s.n_matches
    return s.sort_values(["n_matches", "mode", "workers"]).reset_index(drop=True)


def _panels(s: pd.DataFrame, value: str, ylabel: str, title: str, out, lo=None, hi=None,
            refs=True, ideal=False, logy=False, fmt=None):
    style()
    sizes = sorted(s[s["mode"].isin(MODE_STYLE)].n_matches.unique())  # sizes with distributed runs
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.1 * len(sizes), 3.7), sharey=not logy, squeeze=False)
    for ax, n in zip(axes[0], sizes):
        d = s[s.n_matches == n]
        for mode, (color, marker, name) in MODE_STYLE.items():
            m = d[d["mode"] == mode]
            if m.empty:
                continue
            ax.plot(m.workers, m[value], color=color, marker=marker, markersize=6, label=name, zorder=3,
                    markeredgecolor="white", markeredgewidth=1.2)
            if lo and hi:
                ax.vlines(m.workers, m[lo], m[hi], color=color, linewidth=1.2, zorder=2)
        if refs:
            for mode, (color, ls, name) in REF_STYLE.items():
                r = d[d["mode"] == mode]
                if not r.empty:
                    ax.axhline(r[value].iloc[0], color=color, linestyle=ls, linewidth=1.2, label=name)
        if ideal:
            w = np.array(sorted(d[d["mode"].isin(MODE_STYLE)].workers.unique()))
            ax.plot(w, w, color="#c2c2c2", linewidth=1.2, linestyle="-", label="ideal (speedup = workers)", zorder=1)
        ax.set_xscale("log", base=2)
        ws = sorted(d[d["mode"].isin(MODE_STYLE)].workers.unique())
        ax.set_xticks(ws, [str(w) for w in ws])
        ax.minorticks_off()
        if logy:
            ax.set_yscale("log")
            from matplotlib.ticker import FuncFormatter, LogLocator
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        if fmt:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(fmt))
        ax.set_xlabel("workers (Dask processes / Spark cores)")
        ax.set_title(f"{n} matches ({int(d.clips.iloc[0]):,} clips)", fontsize=10)
    axes[0][0].set_ylabel(ylabel)
    # collect from every panel: not every data size has every mode (e.g. no PySpark runs at 5 matches)
    seen = {}
    for ax in axes[0]:
        for h, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, h)
    order = [name for _, _, name in MODE_STYLE.values()]
    labels = sorted(seen, key=lambda x: order.index(x) if x in order else len(order))
    handles = [seen[x] for x in labels]
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def knee(d: pd.DataFrame) -> int | None:
    """The first worker count after which doubling the workers adds less than DIMINISHING x throughput."""
    d = d.sort_values("workers")
    w, tp = d.workers.to_numpy(), d.clips_per_hour.to_numpy()
    for i in range(len(w) - 1):
        if tp[i + 1] / tp[i] < DIMINISHING:
            return int(w[i])
    return None


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Summarise the scaling benchmark.")
    ap.add_argument("--tag", default="laptop")
    args = ap.parse_args(argv)
    out = results_dir(cfg, "benchmarks")
    runs = pd.read_csv(out / "runs.csv")
    runs = runs[(runs.tag == args.tag) & valid(runs)]
    s = summarise(runs)
    s.to_csv(out / "summary_table.csv", index=False)

    usd = cfg["benchmark"]["usd_per_hour"]
    _panels(s, "wall_s", "wall-clock time (s, log scale)", "Runtime: median of 3 runs (bars: min to max)",
            out / "fig_runtime.png", "wall_s_min", "wall_s_max", logy=True)
    _panels(s, "clips_per_hour", "clips per hour", "Throughput: event clips extracted per hour",
            out / "fig_throughput.png", "clips_per_hour_min", "clips_per_hour_max",
            fmt=lambda v, _: f"{v / 1000:.0f}k")
    _panels(s, "peak_mem_mb", "peak memory (GB)", "Peak memory: driver plus all workers",
            out / "fig_peak_memory.png", fmt=lambda v, _: f"{v / 1024:.1f}")
    _panels(s, "speedup", "speedup over the baseline", "Speedup over the 1-process baseline",
            out / "fig_speedup.png", refs=False, ideal=True)
    _panels(s, "cost_per_match_usd", f"USD per match (at ${usd}/h)", "Cost per match",
            out / "fig_cost_per_match.png", fmt=lambda v, _: f"{v * 100:.1f}¢")

    write_summary(out, s, cfg)


def write_summary(out, s: pd.DataFrame, cfg):
    usd, inst = cfg["benchmark"]["usd_per_hour"], cfg["benchmark"]["reference_instance"]
    lines = ["# Scaling benchmark: key numbers", "",
             f"Median of the valid repeats per configuration; speedup = baseline time / time at the same data size; "
             f"efficiency = speedup / workers. Cost priced at {inst} on-demand, USD {usd}/h. "
             f"Doubling the workers 'helps' if it adds at least {DIMINISHING:.1f}x throughput.", ""]
    for n in sorted(s.n_matches.unique()):
        d = s[s.n_matches == n]
        base = d[d["mode"] == "single"]
        mt = d[d["mode"] == "single_mt"]
        lines.append(f"## {n} matches ({int(d.clips.iloc[0]):,} clips)")
        if not base.empty:
            b = base.iloc[0]
            lines.append(f"- Baseline (1 process, 1 thread): {b.wall_s:.0f} s ({b.seconds_per_match:.0f} s per match), "
                         f"{b.clips_per_hour:,.0f} clips/h, peak {b.peak_mem_mb / 1024:.1f} GB, "
                         f"USD {b.cost_per_match_usd:.4f} per match.")
        if not mt.empty:
            m = mt.iloc[0]
            lines.append(f"- 1 process with FFmpeg multithreading: {m.wall_s:.0f} s, speedup {m.speedup:.2f}x.")
        for mode, (_, _, name) in MODE_STYLE.items():
            dm = d[d["mode"] == mode].sort_values("workers")
            if dm.empty:
                continue
            best = dm.loc[dm.clips_per_hour.idxmax()]
            k = knee(dm)
            pts = ", ".join(f"{int(r.workers)}: {r.speedup:.1f}x ({r.efficiency:.0%})" for _, r in dm.iterrows())
            lines.append(f"- {name}, speedup (efficiency) by workers: {pts}. Best: {int(best.workers)} workers, "
                         f"{best.wall_s:.0f} s, {best.clips_per_hour:,.0f} clips/h, peak {best.peak_mem_mb / 1024:.1f} GB, "
                         f"USD {best.cost_per_match_usd:.4f} per match."
                         + ("" if len(dm) < 2 else
                            f" Doubling beyond {k} workers adds less than {DIMINISHING:.1f}x." if k else
                            " Every doubling tested still added at least that much."))
        both = d[d["mode"].isin(["dask", "spark"])].pivot_table(index="workers", columns="mode", values="wall_s")
        if {"dask", "spark"} <= set(both.columns):
            r = (both.spark / both.dask).dropna()
            lines.append("- PySpark time / Dask time by workers: " + ", ".join(f"{int(w)}: {v:.2f}" for w, v in r.items()) + ".")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
