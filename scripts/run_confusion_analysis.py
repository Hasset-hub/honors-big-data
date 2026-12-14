"""
Component 2, last part: which event types the main project's classifiers confuse.

Reads the main project's cross-validated test predictions (configs/default.yaml, `confusion`)
with PySpark and writes to results/annotations/confusion/:
    cells.csv            confusion counts per run (model, fold, seed, label, pred, count)
    runs.csv             accuracy and macro-F1 per run
    per_class.csv        per model and class: support, shares, recall (+ spread over runs), precision, F1
    top_confusions.csv   the most frequent true -> predicted errors per model, with consistency over runs
    confused_pairs.csv   the most confused unordered pairs per model
    imbalance_link.csv   recall vs class frequency, and whether errors go to more common classes
    fig_*.png, summary.md, run_info.json

Usage:
    python scripts/run_confusion_analysis.py
"""

import json
import time

import pandas as pd

from honors.annotations import charts
from honors.annotations import confusion as C
from honors.common.config import load_config, results_dir
from honors.common.hardware import hardware_info
from honors.common.spark import get_spark, to_parquet_and_csv


def main():
    t0 = time.time()
    cfg = load_config()
    cc = cfg["confusion"]
    out = results_dir(cfg, "annotations/confusion")
    files = C.prediction_files(cc["predictions_root"])
    if not files:
        raise SystemExit(f"No *test_predictions.csv under {cc['predictions_root']}")
    spark = get_spark(cfg, "confusion-analysis")
    preds = C.load_predictions(spark, files).cache()
    n_rows = preds.count()
    n_matches = preds.select("game").distinct().count()
    cells = C.cell_counts(preds)
    spark.stop()

    models = [m for m in cc["models"] if m in set(cells.model)]
    runs = C.runs_table(cells)
    classes = C.per_class(cells)
    top = C.top_confusions(cells, cc["top_k"], cc["min_support"])
    pairs = C.confused_pairs(cells, cc["top_k"], cc["min_support"])
    link = C.imbalance_link(cells, classes)
    for name, df in [("cells", cells), ("runs", runs), ("per_class", classes), ("top_confusions", top),
                     ("confused_pairs", pairs), ("imbalance_link", link)]:
        to_parquet_and_csv(df, out / name)

    summary = runs.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    best = summary[("macro_f1", "mean")].idxmax()
    order = list(classes[classes.model == best].sort_values("support_events", ascending=False).label)
    for m in models:
        charts.confusion_heatmap(
            C.confusion_matrix(cells, m, order), out / f"fig_confusion_{m}.png",
            f"{cc['models'][m]}: confusion matrix, rows sum to 100% (5 folds x 2 seeds)")
    # all ordered pairs' rates, so every model has a dot for each charted pair
    all_rates = C.top_confusions(cells, top_k=10_000, min_support=cc["min_support"])
    charts.top_confusions_chart(all_rates, models, cc["models"], out / "fig_top_confusions.png")
    rho = link.set_index("model").recall_vs_share_spearman
    charts.recall_vs_share(classes, best, f"{cc['models'][best]}: recall by class frequency "
                           f"(Spearman {rho[best]:.2f})", out / "fig_recall_vs_share.png")

    write_summary(out, cc, models, best, n_rows, n_matches, runs, summary, classes, top, pairs, link, all_rates)
    info = {"config": cfg, "files": files, "prediction_rows": n_rows, "test_matches": n_matches,
            "seconds": round(time.time() - t0, 1), "hardware": hardware_info()}
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"Done in {info['seconds']} s; results in {out}", flush=True)


def write_summary(out, cc, models, best, n_rows, n_matches, runs, summary, classes, top, pairs, link, all_rates):
    names = cc["models"]
    n_runs = runs.groupby("model").size().iloc[0]
    b = classes[classes.model == best].set_index("label")
    tb = top[top.model == best]
    # pairs in every model's top k
    sets = [set(zip(g.label, g.pred)) for _, g in top.groupby("model")]
    shared = set.intersection(*sets) if sets else set()
    wide = all_rates.pivot_table(index=["label", "pred"], columns="model", values="rate")
    never = b[(b.support_events >= cc["min_support"]) & (b.recall < 0.05)].index.tolist()
    over = b[b.support_events >= cc["min_support"]].sort_values("over_prediction", ascending=False).head(3)
    lb = link.set_index("model")
    lines = [
        "# Confusion analysis: key numbers",
        "",
        f"The main project's test predictions: {n_rows:,} predictions = {len(models)} models x "
        f"{n_runs} runs (5 cross-validation folds x 2 seeds) over {n_matches} EPL 2021-22 test matches "
        f"({n_rows // (len(models) * runs.seed.nunique()):,} test events; the folds' test matches do not overlap).",
        "",
        "## Models (mean +/- sd over runs)",
        *[f"- {names[m]} (`{m}`): accuracy {summary.loc[m, ('accuracy', 'mean')]:.3f} +/- "
          f"{summary.loc[m, ('accuracy', 'std')]:.3f}, macro-F1 {summary.loc[m, ('macro_f1', 'mean')]:.3f} +/- "
          f"{summary.loc[m, ('macro_f1', 'std')]:.3f}" for m in models],
        "",
        f"## Most confused (true -> predicted), {names[best]}",
        f"Share of the true class's events; classes with at least {cc['min_support']} test events; "
        f"'runs' = in how many of the {n_runs} runs the pair is in that run's top {cc['top_k']}.",
        *[f"{int(r['rank'])}. {r.label} -> {r.pred}: {r.rate:.0%} ({r.share_of_errors:.1%} of all errors; "
          f"{r.runs_in_top_k}/{r.runs} runs)" for _, r in tb.iterrows()],
        "",
        f"In the top {cc['top_k']} of all {len(models)} models: "
        + ("; ".join(f"{a} -> {p} ({', '.join(f'{wide.loc[(a, p), m]:.0%}' for m in models)})"
                     for a, p in sorted(shared, key=lambda k: -wide.loc[k].mean())) or "none") + ".",
        "",
        "Most confused unordered pairs (both directions, share of the two classes' events): "
        + "; ".join(f"{r.class_a} / {r.class_b} {r.pair_rate:.0%}"
                    for _, r in pairs[pairs.model == best].head(5).iterrows()) + ".",
        "",
        "## Link to class imbalance",
        *[f"- {names[m]}: Spearman(recall, class share) = {lb.loc[m, 'recall_vs_share_spearman']:.2f} "
          f"(p={lb.loc[m, 'p_value']:.2g}); {lb.loc[m, 'errors_to_more_common']:.0%} of errors predict a more "
          f"common class than the true one (uniform-guess baseline {lb.loc[m, 'uniform_baseline']:.0%})."
          for m in models],
        f"- {names[best]}: most over-predicted classes (predicted share / true share): "
        + ", ".join(f"{k} {r.over_prediction:.2f}x" for k, r in over.iterrows()) + ".",
        f"- Classes with at least {cc['min_support']} test events that it almost never gets right "
        f"(recall < 5%): " + (", ".join(f"{k} ({b.loc[k, 'support_events']:.0f} events)" for k in never) or "none") + ".",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
