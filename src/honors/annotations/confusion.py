"""Which event types the main project's classifiers confuse.

Input: the main project's cross-validated test predictions (read-only), one CSV per fold and
model variant, with columns seed, game, half, event_tag, label, pred:

    <predictions_root>/cv<k>/<variant>/*test_predictions.csv
        variant = <model>_s<seed> (one seed per file) or <model> (all seeds in one file)

Spark reads the files and counts (model, fold, seed, label, pred) cells. The result is at most
models x folds x seeds x classes^2 rows, so the metrics are computed in pandas from those cells.

A "run" is one (model, fold, seed). Pooled numbers sum the cells over runs; spreads are taken
over runs.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from scipy.stats import spearmanr

PATH_RE = r"/(cv\d+)/([^/]+)/[^/]*test_predictions\.csv$"
RUN = ["model", "fold", "seed"]


def prediction_files(root: str | pathlib.Path) -> list[str]:
    return [str(p) for p in sorted(pathlib.Path(root).glob("cv*/*/*test_predictions.csv"))]


def load_predictions(spark: SparkSession, files: list[str]) -> DataFrame:
    """One row per (run, event): model, fold, seed, game, half, event_tag, label, pred."""
    raw = (spark.read.option("header", True).csv(files)
           .withColumn("_file", F.regexp_replace(F.input_file_name(), r"\\", "/")))
    variant = F.regexp_extract("_file", PATH_RE, 2)
    return (raw
            .withColumn("fold", F.regexp_extract("_file", PATH_RE, 1))
            .withColumn("model", F.regexp_replace(variant, r"_s\d+$", ""))
            .withColumn("seed", F.col("seed").cast("int"))
            .select("model", "fold", "seed", "game", "half", "event_tag",
                    F.trim("label").alias("label"), F.trim("pred").alias("pred")))


def cell_counts(preds: DataFrame) -> pd.DataFrame:
    """Confusion cells per run: model, fold, seed, label, pred, count."""
    return (preds.groupBy(*RUN, "label", "pred").count().toPandas()
            .sort_values([*RUN, "label", "pred"]).reset_index(drop=True))


def runs_table(cells: pd.DataFrame) -> pd.DataFrame:
    """Per run: events, accuracy and macro-F1 (over classes present in that run's labels)."""
    rows = []
    for key, g in cells.groupby(RUN):
        pc = _class_metrics(g)
        rows.append({**dict(zip(RUN, key)), "events": int(g["count"].sum()),
                     "accuracy": g.loc[g.label == g.pred, "count"].sum() / g["count"].sum(),
                     "macro_f1": pc.loc[pc.support > 0, "f1"].mean()})
    return pd.DataFrame(rows)


def _class_metrics(cells: pd.DataFrame) -> pd.DataFrame:
    """support, predicted, correct, recall, precision, f1 per class, from cells summed as given."""
    true_n = cells.groupby("label")["count"].sum()
    pred_n = cells.groupby("pred")["count"].sum()
    tp = cells[cells.label == cells.pred].groupby("label")["count"].sum()
    classes = sorted(set(true_n.index) | set(pred_n.index))
    df = pd.DataFrame({"support": true_n, "predicted": pred_n, "correct": tp}).reindex(classes).fillna(0)
    df["recall"] = df.correct / df.support.replace(0, np.nan)
    df["precision"] = df.correct / df.predicted.replace(0, np.nan)
    df["f1"] = (2 * df.precision * df.recall / (df.precision + df.recall)).where(df.correct > 0, 0.0)
    df.loc[df.support == 0, "f1"] = np.nan
    return df.rename_axis("label")


def per_class(cells: pd.DataFrame) -> pd.DataFrame:
    """Per model and class, pooled over runs, with the spread of recall over runs.

    support_events counts each test event once (cells are summed over seeds, so divided by the
    number of seeds). over_prediction = predicted share / true share.
    """
    out = []
    for model, g in cells.groupby("model"):
        n_seeds = g.seed.nunique()
        pc = _class_metrics(g)
        total = g["count"].sum()
        pc["support_events"] = pc.support / n_seeds
        pc["true_share"] = pc.support / total
        pc["pred_share"] = pc.predicted / total
        pc["over_prediction"] = pc.pred_share / pc.true_share.replace(0, np.nan)
        by_run = pd.concat({k: _class_metrics(r)["recall"] for k, r in g.groupby(["fold", "seed"])}, axis=1)
        pc["recall_sd_runs"] = by_run.std(axis=1, ddof=1)
        pc["runs_with_support"] = by_run.notna().sum(axis=1)
        out.append(pc.reset_index().assign(model=model))
    cols = ["model", "label", "support_events", "true_share", "pred_share", "over_prediction",
            "recall", "recall_sd_runs", "precision", "f1", "runs_with_support"]
    return pd.concat(out)[cols].sort_values(["model", "support_events"], ascending=[True, False]).reset_index(drop=True)


def confusion_matrix(cells: pd.DataFrame, model: str, order: list[str] | None = None,
                     normalize: bool = True) -> pd.DataFrame:
    """Rows = true label, columns = predicted label, summed over runs; row-normalised if asked."""
    g = cells[cells.model == model]
    m = g.pivot_table(index="label", columns="pred", values="count", aggfunc="sum", fill_value=0)
    order = order or sorted(set(m.index) | set(m.columns))
    m = m.reindex(index=order, columns=order, fill_value=0)
    return m.div(m.sum(axis=1).replace(0, np.nan), axis=0) if normalize else m


def top_confusions(cells: pd.DataFrame, top_k: int = 10, min_support: int = 30) -> pd.DataFrame:
    """Off-diagonal (true -> predicted) pairs per model, ranked by rate.

    rate             share of the true class's events predicted as `pred` (pooled over runs)
    share_of_errors  share of all of the model's errors that this pair accounts for
    runs_in_top_k    in how many runs the pair is among that run's top_k by rate
    Only true classes with at least `min_support` test events are ranked, so a class with a
    handful of events cannot top the list by chance.
    """
    out = []
    for model, g in cells.groupby("model"):
        n_seeds = g.seed.nunique()
        tot = g.groupby(["label", "pred"])["count"].sum().reset_index()
        row = tot.groupby("label")["count"].transform("sum")
        tot["rate"] = tot["count"] / row
        tot["true_events"] = row / n_seeds
        err = tot[tot.label != tot.pred].copy()
        err["share_of_errors"] = err["count"] / err["count"].sum()
        err = err[err.true_events >= min_support]

        in_top = {}
        for _, r in g.groupby(["fold", "seed"]):
            rr = r.copy()
            rr["rate"] = rr["count"] / rr.groupby("label")["count"].transform("sum")
            rr = rr[(rr.label != rr.pred) & rr.label.isin(err.label)].nlargest(top_k, "rate")
            for pair in zip(rr.label, rr.pred):
                in_top[pair] = in_top.get(pair, 0) + 1
        err["runs_in_top_k"] = [in_top.get(p, 0) for p in zip(err.label, err.pred)]
        err["runs"] = g.groupby(["fold", "seed"]).ngroups
        out.append(err.nlargest(top_k, "rate").assign(model=model, rank=range(1, min(top_k, len(err)) + 1)))
    cols = ["model", "rank", "label", "pred", "rate", "count", "share_of_errors", "true_events",
            "runs_in_top_k", "runs"]
    return pd.concat(out)[cols].reset_index(drop=True)


def confused_pairs(cells: pd.DataFrame, top_k: int = 10, min_support: int = 30) -> pd.DataFrame:
    """Unordered pairs {a, b}: (a->b + b->a) / (events of a + events of b), per model."""
    out = []
    for model, g in cells.groupby("model"):
        n_seeds = g.seed.nunique()
        tot = g.groupby(["label", "pred"])["count"].sum()
        support = g.groupby("label")["count"].sum()
        classes = [c for c in support.index if support[c] / n_seeds >= min_support]
        rows = []
        for i, a in enumerate(classes):
            for b in classes[i + 1:]:
                ab, ba = tot.get((a, b), 0), tot.get((b, a), 0)
                rows.append({"model": model, "class_a": a, "class_b": b, "a_as_b": ab, "b_as_a": ba,
                             "pair_rate": (ab + ba) / (support[a] + support[b])})
        out.append(pd.DataFrame(rows).nlargest(top_k, "pair_rate"))
    return pd.concat(out).reset_index(drop=True)


def imbalance_link(cells: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """How errors relate to class frequency, per model.

    recall_vs_share_spearman  rank correlation of a class's recall with its share of test events
    errors_to_more_common     share of errors whose predicted class is more common than the true one
    uniform_baseline          the same share if each error picked one of the other classes at random
    """
    rows = []
    for model, g in cells.groupby("model"):
        pc = classes[classes.model == model].set_index("label")
        share = pc.true_share
        present = pc[pc.support_events > 0]
        rho, p = spearmanr(present.true_share, present.recall)
        err = g[g.label != g.pred].groupby(["label", "pred"])["count"].sum().reset_index()
        more = err.apply(lambda r: share.get(r.pred, 0) > share.get(r.label, 0), axis=1)
        n_more = {c: (share > share[c]).sum() for c in share.index}
        n_other = len(share) - 1
        base = (err.label.map(n_more) / n_other * err["count"]).sum() / err["count"].sum()
        rows.append({"model": model, "classes": len(present), "recall_vs_share_spearman": rho, "p_value": p,
                     "errors_to_more_common": err.loc[more, "count"].sum() / err["count"].sum(),
                     "uniform_baseline": base})
    return pd.DataFrame(rows)
