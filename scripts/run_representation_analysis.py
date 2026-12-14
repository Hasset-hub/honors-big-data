"""
Component 3: do the clip embeddings group by event type or by match?

Reads the embeddings written by the baseline run of the benchmark
(results/benchmarks/embeddings_n<N>.parquet; the largest N by default) and writes to
results/representations/:

    clustering.csv        Spark MLlib KMeans and BisectingKMeans (k = events) and KMeans (k = matches):
                          purity, ARI, NMI vs event and vs match
    fig_clustering.png    NMI and ARI vs event and vs match, per clustering, raw and match-centred
    knn.csv               nearest-neighbour shares and chance-corrected agreement (kappa)
    knn_per_label.csv     the same per event label
    fig_knn.png           event vs match agreement, raw and match-centred
    summary.md, run_info.json

Usage:
    python scripts/run_representation_analysis.py
    python scripts/run_representation_analysis.py --embeddings results/benchmarks/embeddings_n10.parquet
"""

import argparse
import json
import pathlib
import re
import time

import pandas as pd

from honors.common.config import load_config, results_dir
from honors.common.hardware import hardware_info
from honors.common.spark import get_spark
from honors.common.plotting import INK_2, SERIES, plt, style
from honors.representations.analysis import analyse


def largest_embeddings(cfg) -> pathlib.Path:
    files = sorted(results_dir(cfg, "benchmarks").glob("embeddings_n*.parquet"),
                   key=lambda p: int(re.search(r"n(\d+)", p.stem).group(1)))
    if not files:
        raise FileNotFoundError("No embeddings yet: run scripts/run_benchmark.py first")
    return files[-1]


def chart(nn: pd.DataFrame, out: pathlib.Path) -> None:
    style()
    measures = [("event_kappa", "same event"), ("event_other_matches_kappa", "same event,\nother matches only"),
                ("match_kappa", "same match")]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    width = 0.38
    for i, (_, row) in enumerate(nn.iterrows()):
        xs = [j + (i - 0.5) * width for j in range(len(measures))]
        vals = [row[m] for m, _ in measures]
        ax.bar(xs, vals, width=width * 0.94, color=SERIES[i], label=row["embedding"].replace("_", "-"))
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.set_xticks(range(len(measures)), [lab for _, lab in measures])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("chance-corrected agreement\n(0 = random, 1 = all neighbours)")
    r = nn.iloc[0]
    ax.set_title(f"Who are a clip's {int(r.k)} nearest neighbours? ({int(r.clips)} clips, {int(r.matches)} matches)")
    ax.legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def clustering_chart(cl: pd.DataFrame, out: pathlib.Path) -> None:
    """Small multiples: NMI and ARI against event (blue) and against match (orange), per clustering."""
    style()
    names = {"raw": "raw embeddings", "match_centred": "match-centred"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric in zip(axes, ["NMI", "ARI"]):
        rows = cl.assign(label=cl.embedding.map(names) + ": " + cl.clustering.str.replace("_", " "))
        y = range(len(rows))
        h = 0.38
        ev, ma = rows[f"event_{metric}"].to_numpy(), rows[f"match_{metric}"].to_numpy()
        ax.barh([i + h / 2 for i in y], ev, height=h * 0.94, color=SERIES[0], label="vs event label")
        ax.barh([i - h / 2 for i in y], ma, height=h * 0.94, color=SERIES[1], label="vs match ID")
        for i in y:
            ax.text(ev[i], i + h / 2, f" {ev[i]:.2f}", va="center", fontsize=7.5, color=INK_2)
            ax.text(ma[i], i - h / 2, f" {ma[i]:.2f}", va="center", fontsize=7.5, color=INK_2)
        ax.set_yticks(list(y), rows.label, fontsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(0.05, float(max(ev.max(), ma.max()))) * 1.25)
        ax.set_title(metric)
    axes[0].invert_yaxis()  # shared y: flip once, so the first row is at the top
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Spark MLlib clusters: agreement with event labels vs match IDs", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Event vs match structure of clip embeddings.")
    ap.add_argument("--embeddings", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)
    path = args.embeddings or largest_embeddings(cfg)
    emb = pd.read_parquet(path)
    r = cfg["representations"]
    print(f"{path.name}: {len(emb)} clips, {emb.match_id.nunique()} matches, {emb.label.nunique()} labels", flush=True)
    if emb.match_id.nunique() < 2:
        raise SystemExit("Need clips from at least 2 matches to compare event vs match structure.")

    t0 = time.time()
    spark = get_spark(cfg, "representation-analysis")
    try:
        cl, nn, per_label = analyse(emb, k=r["k_neighbors"], seed=r["random_seed"], spark=spark)
    finally:
        spark.stop()
    out = results_dir(cfg, "representations")
    cl.to_csv(out / "clustering.csv", index=False)
    nn.to_csv(out / "knn.csv", index=False)
    per_label.to_csv(out / "knn_per_label.csv", index=False)
    chart(nn, out / "fig_knn.png")
    clustering_chart(cl, out / "fig_clustering.png")

    raw = nn.set_index("embedding").loc["raw"]
    lines = [f"# Representation analysis ({path.name})", "",
             f"{int(raw.clips)} clips from {int(raw.matches)} matches, {int(raw.labels)} event labels, "
             f"{cfg['pipeline']['feature_model']} mean-pooled over {cfg['pipeline']['frames_per_clip']} frames.", "",
             "## Nearest neighbours (k = %d)" % raw.k]
    for name, row in nn.set_index("embedding").iterrows():
        lines.append(f"- {name}: same event {row.same_event:.1%} (random {row.same_event_random:.1%}), "
                     f"same match {row.same_match:.1%} (random {row.same_match_random:.1%}); "
                     f"among other-match neighbours, same event {row.same_event_other_matches:.1%} "
                     f"(random {row.same_event_other_matches_random:.1%}; defined for "
                     f"{row.clips_with_other_match_neighbours:.0%} of clips). "
                     f"Kappa event {row.event_kappa:.2f}, match {row.match_kappa:.2f}.")
    lines += ["", "## Clustering (Spark MLlib)"]
    for _, row in cl.iterrows():
        if "event_NMI" in row and pd.notna(row.get("event_NMI")):
            lines.append(f"- {row.embedding} / {row.clustering}: NMI event {row.event_NMI:.3f} vs match {row.match_NMI:.3f}; "
                         f"ARI event {row.event_ARI:.3f} vs match {row.match_ARI:.3f}; purity event {row.event_purity:.2f} "
                         f"(shuffled {row.event_purity_random:.2f}), match {row.match_purity:.2f} "
                         f"(shuffled {row.match_purity_random:.2f}); {row.n_clusters} clusters")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({"embeddings": str(path), "config": cfg,
                                                   "seconds": round(time.time() - t0, 1), "hardware": hardware_info()},
                                                  indent=2, default=str), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
