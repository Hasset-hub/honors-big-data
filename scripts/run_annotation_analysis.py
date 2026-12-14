"""
Component 2: annotation analytics in PySpark.

Writes to results/annotations/:
    events.parquet                 the events table (schema in honors/annotations/load.py)
    class_distribution.csv         per label: status, count, share, count per split
    imbalance_metrics.csv          skew of the visual classes: all splits, train only, per competition
    by_competition.csv, by_season.csv, by_league.csv
                                   events per match and label share per group
    association.csv                chi-square and Cramer's V of label vs each grouping
    by_window.csv, by_half.csv     match-phase breakdowns
    class_weights.csv, sqrt_resampling.csv
                                   imbalance recommendations, from the train split
    fig_*.png                      charts
    summary.md                     the key numbers in words
    run_info.json                  config, input counts, timing

Usage:
    python scripts/run_annotation_analysis.py
"""

import json
import time

import pandas as pd
from pyspark.sql import functions as F

from honors.annotations import analysis, charts
from honors.annotations.load import annotation_files, load_events
from honors.common.config import load_config, results_dir
from honors.common.hardware import hardware_info
from honors.common.spark import get_spark, to_parquet_and_csv


def main():
    t0 = time.time()
    cfg = load_config()
    out = results_dir(cfg, "annotations")
    spark = get_spark(cfg, "annotation-analysis")
    files = annotation_files(cfg)
    events = load_events(spark, cfg).cache()
    n_events, n_matches = events.count(), events.select("match_id").distinct().count()
    print(f"{len(files)} files, {n_matches} matches, {n_events} events", flush=True)
    events.toPandas().to_parquet(out / "events.parquet", index=False)

    dist = analysis.class_distribution(events)
    to_parquet_and_csv(dist, out / "class_distribution")
    kept = events.filter(F.col("label_status") == "kept").cache()
    kept_counts = dist[dist.label_status == "kept"].set_index("label")["count"]
    train_counts = (kept.filter(F.col("split") == "train").groupBy("label").count().toPandas()
                    .set_index("label")["count"].sort_values(ascending=False))

    metrics = [{"scope": "all splits", **analysis.imbalance_metrics(kept_counts)},
               {"scope": "train", **analysis.imbalance_metrics(train_counts)}]
    by_comp = analysis.rate_per_match(kept, "competition")
    for comp, g in by_comp.groupby("competition"):
        metrics.append({"scope": comp, **analysis.imbalance_metrics(g["count"])})
    metrics = pd.DataFrame(metrics)
    to_parquet_and_csv(metrics, out / "imbalance_metrics")

    by_season = analysis.rate_per_match(kept, "season")
    by_league = analysis.rate_per_match(kept, "league")
    for name, t in [("by_competition", by_comp), ("by_season", by_season), ("by_league", by_league)]:
        to_parquet_and_csv(t, out / name)
    assoc = pd.DataFrame([analysis.association(by_comp, "competition"),
                          analysis.association(by_season, "season"),
                          analysis.association(by_league, "league")])
    to_parquet_and_csv(assoc, out / "association")

    phase = analysis.phase_table(kept)
    halves = analysis.half_table(kept)
    to_parquet_and_csv(phase.assign(window=phase.window.astype(str)), out / "by_window")
    to_parquet_and_csv(halves, out / "by_half")

    weights = analysis.class_weights(train_counts)
    resampling = analysis.sqrt_resampling(train_counts)
    to_parquet_and_csv(weights, out / "class_weights")
    to_parquet_and_csv(resampling, out / "sqrt_resampling")

    order = list(kept_counts.sort_values(ascending=False).index)
    charts.class_distribution(dist, metrics.iloc[0].to_dict(), out / "fig_class_distribution.png")
    charts.share_ratio_heatmap(by_comp, "competition", out / "fig_share_by_competition.png", order)
    charts.share_ratio_heatmap(by_season, "season", out / "fig_share_by_season.png", order)
    charts.per_match_heatmap(by_comp, "competition", out / "fig_per_match_by_competition.png", order)
    charts.phase_chart(phase, out / "fig_phase.png", order[:6])

    write_summary(out, n_matches, n_events, dist, metrics, by_comp, by_season, assoc, phase, halves, weights)
    info = {"config": cfg, "files": len(files), "matches": n_matches, "events": n_events,
            "splits": events.groupBy("split").agg(F.countDistinct("match_id").alias("m")).toPandas()
            .set_index("split")["m"].to_dict(),
            "seconds": round(time.time() - t0, 1), "hardware": hardware_info()}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    spark.stop()
    print(f"Done in {info['seconds']} s; results in {out}", flush=True)


def write_summary(out, n_matches, n_events, dist, metrics, by_comp, by_season, assoc, phase, halves, weights):
    m_all = metrics.iloc[0]
    kept = dist[dist.label_status == "kept"]
    dropped = dist[dist.label_status != "kept"]
    comp_m = metrics[~metrics.scope.isin(["all splits", "train"])].set_index("scope")
    tot = by_comp.groupby("competition").apply(lambda g: g["count"].sum() / g["matches"].iloc[0], include_groups=False)
    extremes = by_comp[by_comp["count"] >= 30].sort_values("share_ratio")
    lo, hi = extremes.iloc[:3], extremes.iloc[::-1].iloc[:3]
    win = phase.groupby("window", observed=True)["per_match"].sum()
    rare = kept.sort_values("count").head(5)
    w = weights.set_index("label")
    lines = [
        "# Annotation analysis: key numbers",
        "",
        f"{n_matches:,} matches, {n_events:,} timestamped events (duplicates and pre-match comments removed).",
        f"{len(kept)} visual classes kept ({kept['count'].sum():,} events); "
        f"{len(dropped)} labels dropped ({dropped['count'].sum():,} events): "
        + ", ".join(f"{r.label} ({r.label_status}, {r['count']:,})" for _, r in dropped.iterrows()) + ".",
        "",
        "## Imbalance",
        f"- Largest/smallest class: {m_all.imbalance_ratio:.0f}x ({kept.iloc[0].label} vs {kept.iloc[-1].label}); "
        f"largest/median: {m_all.max_to_median:.1f}x.",
        f"- The top 3 classes hold {m_all.top3_share:.0%} of events. Normalised entropy {m_all.normalized_entropy:.2f}; "
        f"the distribution is as spread as {m_all.effective_classes:.1f} equally common classes (of {m_all.n_classes:.0f}). "
        f"Gini {m_all.gini:.2f}.",
        "- Rarest classes: " + ", ".join(f"{r.label} {r['count']:,}" for _, r in rare.iterrows()) + ".",
        "- Per competition, largest/smallest: " + ", ".join(f"{c} {r.imbalance_ratio:.0f}x" for c, r in comp_m.iterrows()) + ".",
        "",
        "## Variation across competitions and seasons",
        "- Visual events per match: " + ", ".join(f"{c} {v:.1f}" for c, v in tot.sort_values().items()) + ".",
        "- Association of label mix with grouping (Cramer's V; 0 = identical mix): "
        + ", ".join(f"{r.grouping} {r.cramers_v:.3f} (p={r.p_value:.1g})" for _, r in assoc.iterrows()) + ".",
        "- Most over-represented (label, competition, share vs overall): "
        + "; ".join(f"{r.label} in {r.competition} {r.share_ratio:.2f}x" for _, r in hi.iterrows()) + ".",
        "- Most under-represented: " + "; ".join(f"{r.label} in {r.competition} {r.share_ratio:.2f}x" for _, r in lo.iterrows()) + ".",
        "",
        "## Match phase",
        "- Visual events per match by window: " + ", ".join(f"{k} {v:.1f}" for k, v in win.items()) + ".",
        "- Labels most concentrated in the 2nd half: "
        + ", ".join(f"{r.label} {r.second_half_share:.0%}" for _, r in halves.head(4).iterrows()) + "; least: "
        + ", ".join(f"{r.label} {r.second_half_share:.0%}" for _, r in halves.tail(3).iterrows()) + ".",
        "",
        "## Weighting (train split; mean weight per training event = 1)",
        f"- Inverse frequency gives the rarest class {w.inverse.max():.1f} and the commonest {w.inverse.min():.2f} "
        f"(ratio {w.inverse.max() / w.inverse.min():.0f}x); inverse sqrt narrows that to "
        f"{w.inverse_sqrt.max() / w.inverse_sqrt.min():.1f}x; effective-number (beta=0.999) to "
        f"{w['effective_0.999'].max() / w['effective_0.999'].min():.1f}x.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
