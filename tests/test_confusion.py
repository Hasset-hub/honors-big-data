import numpy as np
import pandas as pd
import pytest

from honors.annotations import confusion as C


def write_preds(root, fold, variant, rows, name="test_predictions.csv"):
    d = root / fold / variant
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["seed", "game", "half", "event_tag", "label", "pred"]).to_csv(d / name, index=False)


def events(seed, pairs):
    return [(seed, 1, 1, f"{i}-00.000", t, p) for i, (t, p) in enumerate(pairs)]


@pytest.fixture
def tiny_preds(tmp_path):
    """Two folds; model 'pooled' with one seed per file, model 'sequence' with both seeds in one file.

    In every run: 4 corner (3 right, 1 -> goal), 2 goal (1 right, 1 -> corner), 2 lead (both -> corner).
    """
    pairs = [("corner", "corner")] * 3 + [("corner", "goal"), ("goal", "goal"), ("goal", "corner"),
                                          ("lead", "corner"), ("lead", "corner")]
    for fold in ("cv1", "cv2"):
        write_preds(tmp_path, fold, "pooled_s42", events(42, pairs))
        write_preds(tmp_path, fold, "pooled_s43", events(43, pairs))
        write_preds(tmp_path, fold, "sequence", events(42, pairs) + events(43, pairs), "sequence_test_predictions.csv")
    (tmp_path / "cv1" / "pooled_s42" / "notes.txt").write_text("ignored")
    return tmp_path


@pytest.fixture
def cells(spark, tiny_preds):
    files = C.prediction_files(tiny_preds)
    assert len(files) == 6
    return C.cell_counts(C.load_predictions(spark, files))


def test_load_parses_fold_model_seed(cells):
    assert set(cells.model) == {"pooled", "sequence"}
    assert set(cells.fold) == {"cv1", "cv2"}
    assert set(cells.seed) == {42, 43}
    assert cells.groupby("model")["count"].sum().to_dict() == {"pooled": 32, "sequence": 32}
    c = cells[(cells.model == "pooled") & (cells.fold == "cv1") & (cells.seed == 42)].set_index(["label", "pred"])["count"]
    assert c[("lead", "corner")] == 2 and c[("corner", "corner")] == 3


def test_runs_and_per_class(cells):
    runs = C.runs_table(cells)
    assert len(runs) == 8
    assert np.allclose(runs.accuracy, 4 / 8)
    pc = C.per_class(cells).set_index(["model", "label"])
    r = pc.loc[("pooled", "corner")]
    assert r.support_events == 8           # 4 per run x 2 folds, counted once over the 2 seeds
    assert r.recall == pytest.approx(3 / 4)
    assert r.precision == pytest.approx(3 / 6)
    assert r.recall_sd_runs == pytest.approx(0)
    assert pc.loc[("pooled", "lead"), "recall"] == 0
    assert pc.loc[("pooled", "corner"), "over_prediction"] == pytest.approx((6 / 8) / (4 / 8))


def test_top_confusions_and_pairs(cells):
    top = C.top_confusions(cells, top_k=2, min_support=1)
    t = top[top.model == "pooled"]
    assert list(zip(t.label, t.pred)) == [("lead", "corner"), ("goal", "corner")]
    assert t.rate.tolist() == pytest.approx([1.0, 0.5])
    assert t.runs_in_top_k.tolist() == [4, 4]
    assert t.share_of_errors.iloc[0] == pytest.approx(2 / 4)
    # min_support drops classes with too few events
    assert "lead" not in set(C.top_confusions(cells, top_k=5, min_support=5).label)
    pairs = C.confused_pairs(cells, top_k=3, min_support=1)
    p = {frozenset((r.class_a, r.class_b)): r.pair_rate for _, r in pairs[pairs.model == "pooled"].iterrows()}
    assert p[frozenset(("corner", "lead"))] == pytest.approx((0 + 2) / (4 + 2))
    assert p[frozenset(("corner", "goal"))] == pytest.approx((1 + 1) / (4 + 2))
    assert p[frozenset(("goal", "lead"))] == 0


def test_confusion_matrix_rows_sum_to_one(cells):
    m = C.confusion_matrix(cells, "pooled", order=["corner", "goal", "lead"])
    assert np.allclose(m.sum(axis=1), 1)
    assert m.loc["lead", "corner"] == 1


def test_imbalance_link(cells):
    link = C.imbalance_link(cells, C.per_class(cells)).set_index("model")
    # errors: corner->goal (to a rarer class), goal->corner and lead->corner x2 (to a more common one)
    assert link.loc["pooled", "errors_to_more_common"] == pytest.approx(3 / 4)
