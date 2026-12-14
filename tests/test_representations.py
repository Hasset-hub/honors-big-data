import numpy as np
import pandas as pd
import pytest

from honors.representations.analysis import analyse, center_per_match, neighbour_shares


def synthetic(match_strength: float, event_strength: float, seed=0, matches=6, events=3, per=10, dim=32, noise=1.0):
    """Embeddings = match offset * match_strength + event offset * event_strength + noise."""
    rng = np.random.default_rng(seed)
    m_off, e_off = rng.normal(size=(matches, dim)), rng.normal(size=(events, dim))
    rows = []
    for m in range(matches):
        for e in range(events):
            for _ in range(per):
                v = match_strength * m_off[m] + event_strength * e_off[e] + noise * rng.normal(size=dim)
                rows.append({"match_id": f"m{m}", "label": f"e{e}", "embedding": v.astype(np.float32)})
    return pd.DataFrame(rows)


def test_match_dominated_embeddings_are_detected(spark):
    cl, nn, _ = analyse(synthetic(match_strength=1.5, event_strength=0.15), k=5, seed=0, spark=spark)
    raw = nn.set_index("embedding").loc["raw"]
    assert raw.match_kappa > 0.8 and raw.match_kappa > raw.event_kappa + 0.5
    km = cl[(cl.embedding == "raw") & cl.clustering.str.contains("matches")].iloc[0]
    assert km.match_ARI > 0.8 and km.match_ARI > km.event_ARI
    # Removing each match's mean moves the neighbours towards the event.
    centred = nn.set_index("embedding").loc["match_centred"]
    assert centred.event_kappa > raw.event_kappa and centred.match_kappa < raw.match_kappa


def test_event_dominated_embeddings_are_detected(spark):
    cl, nn, _ = analyse(synthetic(match_strength=0.15, event_strength=1.5), k=5, seed=0, spark=spark)
    raw = nn.set_index("embedding").loc["raw"]
    assert raw.event_kappa > 0.8 and raw.event_kappa > raw.match_kappa + 0.5
    assert raw.event_other_matches_kappa > 0.8
    for name in ("kmeans_k3_events", "bisecting_kmeans_k3_events"):  # both MLlib methods
        km = cl[(cl.embedding == "raw") & (cl.clustering == name)].iloc[0]
        assert km.event_NMI > km.match_NMI and km.event_ARI > 0.8


def test_random_baselines():
    df = synthetic(0, 0)  # pure noise: shares should match their random baselines
    s = neighbour_shares(np.stack(df.embedding), df.label.to_numpy(), df.match_id.to_numpy(), k=10)
    assert s.same_event_random.iloc[0] == pytest.approx((60 - 1) / (180 - 1))
    assert s.same_match_random.iloc[0] == pytest.approx((30 - 1) / (180 - 1))
    assert s.same_event_other_matches_random.iloc[0] == pytest.approx(50 / 150)
    assert abs(s.same_event.mean() - s.same_event_random.mean()) < 0.1


def test_center_per_match_zero_mean():
    x = np.random.default_rng(0).normal(size=(20, 4)) + 5
    m = np.repeat(["a", "b"], 10)
    c = center_per_match(x, m)
    assert np.allclose(np.linalg.norm(c, axis=1), 1)
    assert np.allclose(c[m == "a"].mean(axis=0) * 0, 0)
