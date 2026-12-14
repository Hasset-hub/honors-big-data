"""Annotation analytics: class distribution, imbalance, and variation by league, season and phase.

Aggregations run in Spark on the events DataFrame (honors.annotations.load); the resulting
tables are small and are finished in pandas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from honors.annotations.load import WINDOWS


# ---------------------------------------------------------------- distribution and imbalance

def class_distribution(events: DataFrame) -> pd.DataFrame:
    """One row per label: status, total count, share among kept labels, count per split."""
    pdf = (events.groupBy("label", "label_status").pivot("split").count().fillna(0).toPandas())
    split_cols = [c for c in ("train", "valid", "test") if c in pdf.columns]
    pdf["count"] = pdf[split_cols].sum(axis=1)
    kept = pdf["label_status"] == "kept"
    pdf["share_of_kept"] = np.where(kept, pdf["count"] / pdf.loc[kept, "count"].sum(), np.nan)
    pdf = pdf.sort_values(["label_status", "count"], ascending=[True, False])
    return pdf[["label", "label_status", "count", "share_of_kept", *split_cols]].reset_index(drop=True)


def imbalance_metrics(counts) -> dict:
    """How skewed a class distribution is.

    imbalance_ratio     largest / smallest class
    max_to_median       largest / median class (less sensitive to one tiny class)
    normalized_entropy  Shannon entropy / log(K); 1 = perfectly balanced
    effective_classes   exp(entropy): the number of equally common classes with the same entropy
    gini                Gini coefficient of the class counts; 0 = balanced
    top3_share          share of events in the three largest classes
    """
    c = np.sort(np.asarray(counts, dtype=float))[::-1]
    c = c[c > 0]
    p = c / c.sum()
    k = len(c)
    entropy = float(-(p * np.log(p)).sum())
    asc = np.sort(c)
    gini = float((2 * np.arange(1, k + 1) - k - 1).dot(asc) / (k * asc.sum()))
    return {
        "n_classes": k,
        "n_events": int(c.sum()),
        "imbalance_ratio": float(c[0] / c[-1]),
        "max_to_median": float(c[0] / np.median(c)),
        "normalized_entropy": entropy / np.log(k) if k > 1 else 1.0,
        "effective_classes": float(np.exp(entropy)),
        "gini": gini,
        "top3_share": float(p[:3].sum()),
    }


# ---------------------------------------------------------------- variation across groups

def rate_per_match(events: DataFrame, by: str) -> pd.DataFrame:
    """Events per match for each (group, label), and the label's share within the group.

    Normalising by the number of matches in the group matters here: the competitions and
    seasons have very different match counts (docs/DATA.md).
    """
    n_matches = events.groupBy(by).agg(F.countDistinct("match_id").alias("matches"))
    counts = events.groupBy(by, "label").count()
    pdf = counts.join(n_matches, by).toPandas()
    pdf["per_match"] = pdf["count"] / pdf["matches"]
    pdf["share_in_group"] = pdf["count"] / pdf.groupby(by)["count"].transform("sum")
    overall = pdf.groupby("label")["count"].sum() / pdf["count"].sum()
    pdf["share_overall"] = pdf["label"].map(overall)
    pdf["share_ratio"] = pdf["share_in_group"] / pdf["share_overall"]
    return pdf.sort_values([by, "count"], ascending=[True, False]).reset_index(drop=True)


def association(table: pd.DataFrame, by: str) -> dict:
    """Chi-square test of label vs group, and Cramér's V (0 = same label mix in every group)."""
    from scipy.stats import chi2_contingency

    ct = table.pivot_table(index=by, columns="label", values="count", aggfunc="sum", fill_value=0)
    chi2, p, dof, _ = chi2_contingency(ct.values)
    n = ct.values.sum()
    v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
    return {"grouping": by, "groups": ct.shape[0], "labels": ct.shape[1], "chi2": float(chi2),
            "dof": int(dof), "p_value": float(p), "cramers_v": v}


def phase_table(events: DataFrame) -> pd.DataFrame:
    """Events per match in each 15-minute window (stoppage time apart), per label and overall."""
    n_matches = events.select("match_id").distinct().count()
    pdf = events.groupBy("window", "label").count().toPandas()
    pdf["per_match"] = pdf["count"] / n_matches
    pdf["share_in_window"] = pdf["count"] / pdf.groupby("window")["count"].transform("sum")
    pdf["window"] = pd.Categorical(pdf["window"], WINDOWS, ordered=True)
    return pdf.sort_values(["window", "count"], ascending=[True, False]).reset_index(drop=True)


def half_table(events: DataFrame) -> pd.DataFrame:
    """Per label: events in the 1st and 2nd half, and the 2nd-half share."""
    pdf = events.groupBy("label").pivot("half", [1, 2]).count().fillna(0).toPandas()
    pdf.columns = ["label", "first_half", "second_half"]
    pdf["second_half_share"] = pdf["second_half"] / (pdf["first_half"] + pdf["second_half"])
    return pdf.sort_values("second_half_share", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- recommendations

def class_weights(train_counts: pd.Series, betas=(0.99, 0.999, 0.9999)) -> pd.DataFrame:
    """Candidate per-class loss weights from training counts.

    Every scheme is scaled so that sum_c n_c * w_c = N: the average weight per training event is
    1, and the loss stays on the same scale as unweighted training.

    inverse         1 / n_c                     (sklearn's class_weight="balanced")
    inverse_sqrt    1 / sqrt(n_c)               (a milder version)
    effective_<b>   (1 - b) / (1 - b**n_c)      (Cui et al., CVPR 2019, "class-balanced loss")
    """
    n = train_counts.astype(float)
    schemes = {"inverse": 1.0 / n, "inverse_sqrt": 1.0 / np.sqrt(n)}
    for b in betas:
        schemes[f"effective_{b}"] = (1.0 - b) / (1.0 - np.power(b, n))
    out = pd.DataFrame({"label": n.index, "train_count": n.values})
    for name, w in schemes.items():
        out[name] = (w * n.sum() / (w * n).sum()).values
    return out.sort_values("train_count", ascending=False).reset_index(drop=True)


def sqrt_resampling(train_counts: pd.Series) -> pd.DataFrame:
    """Square-root resampling: sample class c with probability proportional to sqrt(n_c).

    Keeps the epoch size, so common classes are undersampled and rare ones oversampled; the
    'repeat_factor' says how many times each event of a class is seen per epoch on average.
    """
    n = train_counts.astype(float)
    target = np.sqrt(n) / np.sqrt(n).sum() * n.sum()
    return pd.DataFrame({"label": n.index, "train_count": n.values, "sqrt_target": target.round().values,
                         "repeat_factor": (target / n).values}).sort_values("train_count", ascending=False)
