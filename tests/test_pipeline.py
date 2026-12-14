import fractions

import numpy as np
import pytest

from honors.pipeline.clips import Clip, apply_label_rules, chunk, frame_times
from honors.pipeline.decode import decode_clips
from honors.pipeline.encode import MeanColorEncoder
from honors.pipeline.run import Task, run_dask, run_single, run_spark, start_cluster, to_frame

FPS, SECONDS, LEVELS_PER_SEC = 10, 40, 6  # brightness = 6 * t, so a frame's time can be read back


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    av = pytest.importorskip("av")
    path = tmp_path_factory.mktemp("video") / "match_1.mkv"
    with av.open(str(path), "w") as out:
        s = out.add_stream("mpeg4", rate=FPS)
        s.width = s.height = 64
        s.pix_fmt = "yuv420p"
        s.time_base = fractions.Fraction(1, 1000)
        s.codec_context.gop_size = 25
        s.options = {"qscale": "1"}
        for i in range(FPS * SECONDS):
            img = np.full((64, 64, 3), int(LEVELS_PER_SEC * i / FPS), np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = i * 1000 // FPS
            frame.time_base = s.time_base
            for packet in s.encode(frame):
                out.mux(packet)
        for packet in s.encode():
            out.mux(packet)
    return str(path)


def clip(second, label="goal", n=4, before=5, after=5, match="m1"):
    return Clip(f"{match}/h1/{second}/{label}", "lg", match, 1, second, label, frame_times(second, before, after, n))


def test_frame_times_evenly_spaced_inside_window():
    assert frame_times(100, 30, 30, 4) == (77.5, 92.5, 107.5, 122.5)
    assert frame_times(10, 30, 30, 2) == (10.0, 30.0)   # window clipped at the start of the half


def test_label_rules():
    cfg = {"labels": {"junk": ["unknown"], "non_visual": ["show_added_time"], "merge": {"second_yellow_card": "red_card"}}}
    assert apply_label_rules("second_yellow_card", cfg) == "red_card"
    assert apply_label_rules("unknown", cfg) is None and apply_label_rules("show_added_time", cfg) is None
    assert apply_label_rules("goal", cfg) == "goal"


def test_chunk_keeps_one_video_per_task():
    clips = [clip(s) for s in (50, 10, 30, 20)] + [clip(5, match="m2")]
    tasks = chunk(clips, 3)
    assert [len(t) for t in tasks] == [3, 1, 1]
    assert [c.second for c in tasks[0]] == [10, 20, 30]
    assert all(len({(c.match_id, c.half) for c in t}) == 1 for t in tasks)


def reference_brightness(video):
    """Mean brightness of every frame, by decoding the whole file in order (no seeking)."""
    import av

    with av.open(video) as c:
        s = c.streams.video[0]
        return {round(float(f.pts * s.time_base), 3): f.to_ndarray(format="rgb24", width=32, height=32).mean()
                for f in c.decode(s)}


def test_decode_picks_frames_by_time(video):
    ref = reference_brightness(video)
    decoded, stats = decode_clips(video, [clip(12), clip(30)], size=32)
    assert stats["clips_out"] == 2
    for d, c in zip(decoded, [clip(12), clip(30)]):
        assert d.frames.shape == (4, 32, 32, 3) and d.frames.dtype == np.uint8
        assert d.max_time_error <= 0.5 / FPS + 1e-6
        # Each picture is the frame its timestamp says it is (a seek that lands on the wrong
        # frame would pass the timestamp check but fail this one) ...
        for img, t in zip(d.frames, d.times):
            assert img.mean() == pytest.approx(ref[round(float(t), 3)], abs=0.5)
        # ... and brightness grows 6 levels per second, as written.
        assert np.allclose(np.diff(d.frames.reshape(4, -1).mean(axis=1)), np.diff(c.frame_times) * LEVELS_PER_SEC, atol=1.5)


def test_clip_past_the_end_is_skipped(video):
    decoded, stats = decode_clips(video, [clip(SECONDS + 60)], size=32)
    assert decoded == [] and stats["clips_in"] == 1 and stats["clips_out"] == 0


def test_single_and_dask_give_identical_output(video):
    tasks = [Task(video, [clip(s) for s in (8, 14, 20)]), Task(video, [clip(s) for s in (26, 32)])]
    enc = MeanColorEncoder()
    single = to_frame(run_single(tasks, enc, size=32), tasks)
    cluster, client = start_cluster(2)
    try:
        res = run_dask(client, tasks, enc, size=32)
    finally:
        client.close()
        cluster.close()
    dist = to_frame(res, tasks)
    assert len(single) == len(dist) == 5
    assert list(single.clip_id) == list(dist.clip_id)
    assert np.array_equal(np.stack(single.embedding), np.stack(dist.embedding))
    assert len(res.worker_pids) >= 1


def test_single_and_spark_give_identical_output(video, spark):
    tasks = [Task(video, [clip(s) for s in (8, 14, 20)]), Task(video, [clip(s) for s in (26, 32)]),
             Task(video, [clip(2)])]
    enc = MeanColorEncoder()
    single = to_frame(run_single(tasks, enc, size=32), tasks)
    res = run_spark(spark.sparkContext, tasks, enc, size=32, groups=2)
    dist = to_frame(res, tasks)
    assert len(single) == len(dist) == 6
    assert list(single.clip_id) == list(dist.clip_id)
    assert np.array_equal(np.stack(single.embedding), np.stack(dist.embedding))
    assert res.clips_in == 6
