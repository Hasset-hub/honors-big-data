"""Do clip embeddings group by event type or by match?

Two tests, each scored against both groupings, each with its chance baseline:

1. Clustering with Spark MLlib: KMeans with k = number of event classes, BisectingKMeans (divisive,
   hierarchical) with the same k, and KMeans with k = number of matches. Agreement with the event
   labels and with the match IDs: purity (next to the purity of shuffled clusters of the same
   sizes), ARI and NMI. Embeddings are unit length, so Euclidean k-means ranks like cosine.
2. Nearest neighbours (cosine, k from the config). For each clip: the share of its k nearest
   other clips with the same event, and with the same match, against the share expected if
   neighbours were drawn at random. Also: the same-event share among neighbours from *other*
   matches only, the number that matters for generalising to unseen matches.

Each test runs on the raw embeddings and after subtracting each match's mean embedding
("match-centred"), a cheap fix that needs no labels.

Purity and its shuffled baseline are the main project's functions (soccer.metrics), so the two
projects' numbers are computed the same way.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from honors.common.reuse import soccer


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def center_per_match(x: np.ndarray, matches: np.ndarray) -> np.ndarray:
    """Subtract each match's mean embedding, then re-normalise (soccer.features.center_per_group)."""
    out = x.astype(np.float32).copy()
    for m in np.unique(matches):
        sel = matches == m
        out[sel] -= out[sel].mean(axis=0)
    return l2_normalize(out)


def agreement(cluster_ids: np.ndarray, events: np.ndarray, matches: np.ndarray, seed: int) -> dict:
    """Purity, shuffled purity, ARI and NMI against events and against matches.

    Points with a negative cluster id (noise, for density-based methods) are left out of the
    scores; their share is reported.
    """
    metrics = soccer("metrics")
    keep = cluster_ids >= 0
    c, e, m = cluster_ids[keep], events[keep], matches[keep]
    out = {"n_clusters": int(len(np.unique(c))), "noise_share": float(1 - keep.mean())}
    if len(np.unique(c)) < 2:
        return out
    for name, y in (("event", e), ("match", m)):
        out[f"{name}_purity"] = metrics.cluster_purity(y, c)
        out[f"{name}_purity_random"] = metrics.random_purity(y, c, seed=seed)
        out[f"{name}_ARI"] = adjusted_rand_score(y, c)
        out[f"{name}_NMI"] = normalized_mutual_info_score(y, c)
    return out


def clusterings(spark, x: np.ndarray, n_events: int, n_matches: int, seed: int,
                partitions: int = 8) -> dict[str, np.ndarray]:
    """Cluster ids per row of x from Spark MLlib (KMeans and BisectingKMeans)."""
    from pyspark.ml.clustering import BisectingKMeans, KMeans
    from pyspark.ml.linalg import Vectors

    df = (spark.createDataFrame([(i, Vectors.dense(v.astype(float))) for i, v in enumerate(x)], ["id", "features"])
          .repartition(partitions).cache())
    df.count()  # materialise once, so the iterations run in the JVM, not in Python workers
    models = {
        f"kmeans_k{n_events}_events": KMeans(k=n_events, seed=seed, maxIter=50),
        f"bisecting_kmeans_k{n_events}_events": BisectingKMeans(k=n_events, seed=seed, maxIter=50),
        f"kmeans_k{n_matches}_matches": KMeans(k=n_matches, seed=seed, maxIter=50),
    }
    out = {}
    for name, est in models.items():
        pred = est.fit(df).transform(df).select("id", "prediction").toPandas().sort_values("id")
        out[name] = pred["prediction"].to_numpy()
    df.unpersist()
    return out


def neighbour_shares(x: np.ndarray, events: np.ndarray, matches: np.ndarray, k: int) -> pd.DataFrame:
    """Per clip: share of its k nearest neighbours (cosine) with the same event / match."""
    k = min(k, len(x) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(x)
    idx = nn.kneighbors(x, return_distance=False)[:, 1:]  # drop the clip itself
    same_event = events[idx] == events[:, None]
    same_match = matches[idx] == matches[:, None]
    other = ~same_match
    with np.errstate(invalid="ignore"):
        event_other = np.where(other.any(axis=1), (same_event & other).sum(axis=1) / other.sum(axis=1), np.nan)
    n = len(x)
    ev_counts = pd.Series(events).map(pd.Series(events).value_counts()).values
    m_counts = pd.Series(matches).map(pd.Series(matches).value_counts()).values
    # Expected shares for random neighbours. For other-match neighbours: same-event clips in
    # other matches / clips in other matches.
    ev_in_match = pd.DataFrame({"e": events, "m": matches}).groupby(["m", "e"])["e"].transform("size").values
    return pd.DataFrame({
        "event": events, "match": matches,
        "same_event": same_event.mean(axis=1), "same_match": same_match.mean(axis=1),
        "same_event_other_matches": event_other,
        "same_event_random": (ev_counts - 1) / (n - 1),
        "same_match_random": (m_counts - 1) / (n - 1),
        "same_event_other_matches_random": (ev_counts - ev_in_match) / np.clip(n - m_counts, 1, None),
    })


def summarize_neighbours(df: pd.DataFrame) -> dict:
    cols = ["same_event", "same_match", "same_event_other_matches", "same_event_random",
            "same_match_random", "same_event_other_matches_random"]
    out = {c: float(df[c].mean()) for c in cols}
    # same_event_other_matches is defined only for clips with at least one other-match neighbour.
    out["clips_with_other_match_neighbours"] = float(df["same_event_other_matches"].notna().mean())
    # Chance-corrected agreement, (observed - random) / (1 - random): 0 = chance, 1 = every
    # neighbour shares it. Unlike a lift (observed / random) it is comparable between event and
    # match, whose random shares differ a lot.
    for name, obs, rnd in (("event", "same_event", "same_event_random"), ("match", "same_match", "same_match_random"),
                           ("event_other_matches", "same_event_other_matches", "same_event_other_matches_random")):
        out[f"{name}_kappa"] = (out[obs] - out[rnd]) / (1 - out[rnd]) if out[rnd] < 1 else float("nan")
    return out


def analyse(emb: pd.DataFrame, k: int, seed: int, spark=None, min_clips_per_label: int = 5):
    """All tests on raw and match-centred embeddings. Returns (clustering table, kNN table, per-label kNN).

    Clustering runs only when a SparkSession is given; the nearest-neighbour check always runs.
    """
    counts = emb.label.value_counts()
    emb = emb[emb.label.isin(counts[counts >= min_clips_per_label].index)].reset_index(drop=True)
    events, matches = emb.label.to_numpy(), emb.match_id.to_numpy()
    raw = l2_normalize(np.stack(emb.embedding).astype(np.float32))
    variants = {"raw": raw}
    if len(np.unique(matches)) > 1:
        variants["match_centred"] = center_per_match(raw, matches)
    cl_rows, nn_rows, per_label = [], [], []
    for vname, x in variants.items():
        groups = clusterings(spark, x, len(np.unique(events)), len(np.unique(matches)), seed) if spark else {}
        for cname, ids in groups.items():
            cl_rows.append({"embedding": vname, "clustering": cname, "clips": len(x), **agreement(ids, events, matches, seed)})
        shares = neighbour_shares(x, events, matches, k)
        nn_rows.append({"embedding": vname, "k": k, "clips": len(x), "matches": len(np.unique(matches)),
                        "labels": len(np.unique(events)), **summarize_neighbours(shares)})
        per_label.append(shares.groupby("event")[["same_event", "same_match", "same_event_other_matches",
                                                  "same_event_random"]].mean().assign(embedding=vname).reset_index())
    return pd.DataFrame(cl_rows), pd.DataFrame(nn_rows), pd.concat(per_label, ignore_index=True)
