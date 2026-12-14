import numpy as np
import pandas as pd
import pytest

from honors.annotations import analysis
from honors.annotations.load import annotation_files, load_events, sanitize_label_col


def test_files_skip_excluded_and_hidden(tiny_annotations):
    names = sorted(p.split("/")[-1].split("\\")[-1] for p in annotation_files(tiny_annotations))
    assert names == ["m1.json", "m2.json", "m3.json"]


def test_events_table(spark, tiny_annotations):
    ev = load_events(spark, tiny_annotations).toPandas().set_index(["match_id", "half", "second"])
    assert len(ev) == 10  # 11 timestamped comments, one duplicate
    m1 = ev.loc["m1"]
    assert m1.loc[(1, 600), "label"] == "corner"
    assert m1.loc[(1, 46 * 60 + 30), "window"] == "45+"
    assert m1.loc[(2, 300), "label"] == "red_card"                # merged
    assert m1.loc[(2, 47 * 60 + 10), "window"] == "90+"
    assert m1.loc[(2, 47 * 60 + 10), "match_minute"] == pytest.approx(92.17, abs=0.01)
    assert m1.loc[(2, 1200), "label_status"] == "junk"
    m2 = ev.loc["m2"]
    assert m2.loc[(1, 899), "window"] == "0-15" and m2.loc[(1, 900), "window"] == "15-30"
    assert m2.loc[(2, 47 * 60 + 30), "label_status"] == "non_visual"  # "45+2:30" parsed
    assert set(ev["competition"]) == {"england_epl", "spain_laliga"}
    assert set(ev.loc["m3", "split"]) == {"valid"}
    assert set(ev.loc["m1", "season"]) == {"2021-2022"}


def test_sanitize_matches_main_project(spark):
    sanitize_label = pytest.importorskip("honors.common.reuse").soccer("annotations").sanitize_label
    raw = ["Lead to corner", "  saved by goal-keeper ", "Foul & card", "wcl-icon-settings-info-rounded",
           "", "Ball  out of play", "VAR!"]
    got = [r[0] for r in spark.createDataFrame([(x,) for x in raw], "l string")
           .select(sanitize_label_col(__import__("pyspark.sql.functions", fromlist=["col"]).col("l"))).collect()]
    assert got == [sanitize_label(x) for x in raw]


def test_imbalance_metrics():
    balanced = analysis.imbalance_metrics([10, 10, 10, 10])
    assert balanced["imbalance_ratio"] == 1 and balanced["normalized_entropy"] == pytest.approx(1)
    assert balanced["gini"] == pytest.approx(0) and balanced["effective_classes"] == pytest.approx(4)
    skewed = analysis.imbalance_metrics([100, 10, 1])
    assert skewed["imbalance_ratio"] == 100 and skewed["max_to_median"] == 10
    assert 0 < skewed["normalized_entropy"] < 1 and skewed["gini"] > 0.5


def test_class_weights_keep_loss_scale():
    counts = pd.Series({"a": 1000, "b": 100, "c": 10})
    w = analysis.class_weights(counts).set_index("label")
    for col in w.columns.drop("train_count"):
        assert (w[col] * w["train_count"]).sum() == pytest.approx(counts.sum())
        assert w.loc["c", col] >= w.loc["b", col] >= w.loc["a", col]
    assert w.loc["c", "inverse"] / w.loc["a", "inverse"] == pytest.approx(100)


def test_sqrt_resampling_keeps_epoch_size():
    counts = pd.Series({"a": 900, "b": 100})
    r = analysis.sqrt_resampling(counts).set_index("label")
    assert r["sqrt_target"].sum() == pytest.approx(1000, abs=1)
    assert r.loc["a", "sqrt_target"] == pytest.approx(750) and r.loc["b", "repeat_factor"] == pytest.approx(2.5)


def test_rate_per_match_and_association(spark, tiny_annotations):
    ev = load_events(spark, tiny_annotations)
    t = analysis.rate_per_match(ev, "competition")
    epl = t[t.competition == "england_epl"].set_index("label")
    assert epl.loc["corner", "per_match"] == 1.0 and epl.loc["corner", "matches"] == 1
    assert np.isclose(t.groupby("competition")["share_in_group"].sum(), 1).all()
    a = analysis.association(t, "competition")
    assert 0 <= a["cramers_v"] <= 1 and a["groups"] == 2
