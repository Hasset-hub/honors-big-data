import json
import pathlib

import pytest

from honors.common.config import load_config


@pytest.fixture(scope="session")
def spark():
    from honors.common.spark import get_spark

    cfg = load_config()
    cfg["spark"] = {"master": "local[2]", "driver_memory": "1g"}
    s = get_spark(cfg, "honors-tests")
    yield s
    s.stop()


def write_match(root: pathlib.Path, split: str, league: str, match_id: str, comments: list[dict]) -> pathlib.Path:
    folder = root / split / league / match_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{match_id}.json"
    path.write_text(json.dumps({"match_info": {"venue": f"{match_id} Stadium", "home_team": "A", "away_team": "B",
                                               "timestamp": "2021-08-22 15:00:00", "score": "1 - 0"},
                                "referee_data": {}, "players_data": {}, "comments": comments}), encoding="utf-8")
    return path


def c(half, ts, label):
    return {"half": half, "time_stamp": ts, "comments_type": label, "comments_text": "x",
            "comments_text_anonymized": "x"}


@pytest.fixture
def tiny_annotations(tmp_path):
    """Three small matches in two leagues, with the awkward cases the real data has."""
    root = tmp_path / "annotations"
    write_match(root, "train", "england_epl_2021-2022", "m1", [
        c(0, "", "statistics and summary"),          # pre-match: dropped
        c(1, "00:01", "start of half game"),
        c(1, "10:00", "Corner"),
        c(1, "10:00", "corner"),                     # duplicate of the line above: dropped
        c(1, "46:30", "lead to corner"),             # first-half stoppage -> 45+
        c("2", "05:00", "second yellow card"),       # half stored as text; merged into red_card
        c(2, "47:10", "goal"),                       # 92nd minute -> 90+
        c(2, "20:00", ""),                           # empty label -> unknown (junk)
    ])
    write_match(root, "train", "spain_laliga_2020-2021", "m2", [
        c(1, "14:59", "corner"), c(1, "15:00", "clearance"), c(2, "45+2:30", "show added time"),
    ])
    write_match(root, "valid", "spain_laliga_2020-2021", "m3", [c(1, "30:00", "goal")])
    write_match(root, "train", "spain_laliga_2020-2021", "bad", [c(1, "01:00", "goal")])
    (root / "train" / "spain_laliga_2020-2021" / "bad" / "._bad.json").write_text("junk")
    cfg = load_config()
    cfg["data"]["annotations"] = str(root)
    excluded = tmp_path / "excluded.csv"
    excluded.write_text("league,match_id,reason\nspain_laliga_2020-2021,bad,test\n", encoding="utf-8")
    cfg["data"]["excluded_matches"] = str(excluded)
    return cfg
