"""Load SoccerReplay-1988 annotations into a Spark DataFrame of events.

Schema of the events DataFrame (one row per timestamped commentary event):

    split          string   official split: train | valid | test
    league         string   folder name, e.g. england_epl_2021-2022
    competition    string   e.g. england_epl
    season         string   e.g. 2021-2022
    match_id       string   match folder name
    venue          string   from match_info
    half           int      1 or 2 (pre-match comments, half 0, are dropped)
    time_stamp     string   "MM:SS", restarting at 00:00 each half
    second         int      seconds into the half, stoppage time included
    match_minute   double   minute in the match; the 2nd half is offset by 45
    window         string   15-minute window; stoppage time kept apart as "45+" and "90+"
    label_raw      string   comments_type as written
    label          string   sanitised and merged label (e.g. lead_to_corner; second_yellow_card -> red_card)
    label_status   string   kept | non_visual | junk

Label rules come from configs/default.yaml (`labels:`), identical to the main project's, and
sanitising matches Soccer/soccer/annotations.py (tests/test_annotations.py checks this).
Duplicate events (same match, half, second and label) are dropped, as in the main project's
extraction (soccer.annotations.events_for_half).
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from honors.common.config import load_excluded, repo_path

JSON_SCHEMA = T.StructType([
    T.StructField("match_info", T.StructType([
        T.StructField(n, T.StringType()) for n in ("timestamp", "score", "home_team", "away_team", "venue")
    ])),
    T.StructField("comments", T.ArrayType(T.StructType([
        T.StructField("half", T.StringType()),          # an int in most files, a string in some
        T.StructField("time_stamp", T.StringType()),
        T.StructField("comments_type", T.StringType()),
    ]))),
])

PATH_RE = r"/(train|valid|test)/([^/]+)/([^/]+)/[^/]+\.json$"
WINDOWS = ["0-15", "15-30", "30-45", "45+", "45-60", "60-75", "75-90", "90+"]


def annotation_files(cfg: dict, splits=("train", "valid", "test")) -> list[str]:
    """Annotation JSON paths, without excluded matches and macOS '._' stubs."""
    root = repo_path(cfg["data"]["annotations"])
    excluded = load_excluded(cfg)
    files = []
    for split in splits:
        for p in sorted((root / split).glob("*/*/*.json")):
            if p.name.startswith(".") or (p.parts[-3], p.parts[-2]) in excluded:
                continue
            files.append(str(p))
    return files


def sanitize_label_col(col):
    """Spark version of soccer.annotations.sanitize_label: "Lead to corner" -> "lead_to_corner"."""
    s = F.lower(F.trim(F.coalesce(col, F.lit(""))))
    s = F.regexp_replace(s, "&", "and")
    s = F.regexp_replace(s, r"\s+", "_")
    s = F.regexp_replace(s, r"[^a-z0-9_\-]+", "")
    return F.when(s == "", F.lit("unknown")).otherwise(s)


def window_col(half, minute):
    first = (F.when(minute < 15, "0-15").when(minute < 30, "15-30").when(minute < 45, "30-45").otherwise("45+"))
    second = (F.when(minute < 60, "45-60").when(minute < 75, "60-75").when(minute < 90, "75-90").otherwise("90+"))
    return F.when(half == 1, first).otherwise(second)


def events_from_json(spark: SparkSession, files: list[str], cfg: dict) -> DataFrame:
    labels = cfg["labels"]
    merge = labels.get("merge", {})
    junk = list(labels.get("junk", []))
    non_visual = list(labels.get("non_visual", []))

    raw = (spark.read.schema(JSON_SCHEMA).option("multiLine", True).option("mode", "FAILFAST")
           .option("encoding", "UTF-8").json(files)
           .withColumn("_file", F.regexp_replace(F.input_file_name(), r"\\", "/")))
    df = (raw
          .withColumn("split", F.regexp_extract("_file", PATH_RE, 1))
          .withColumn("league", F.regexp_extract("_file", PATH_RE, 2))
          .withColumn("match_id", F.regexp_extract("_file", PATH_RE, 3))
          .withColumn("venue", F.col("match_info.venue"))
          .select("split", "league", "match_id", "venue", F.explode("comments").alias("c")))

    ts = F.trim(F.col("c.time_stamp"))
    parts = F.regexp_extract(ts, r"^(\d+)(?:\+(\d+))?:(\d{2})$", 0)
    mm = F.regexp_extract(ts, r"^(\d+)", 1).cast("int")
    added = F.coalesce(F.regexp_extract(ts, r"\+(\d+):", 1).cast("int"), F.lit(0))
    ss = F.regexp_extract(ts, r":(\d{2})$", 1).cast("int")

    ev = (df
          .withColumn("half", F.col("c.half").cast("int"))
          .withColumn("time_stamp", ts)
          .withColumn("label_raw", F.col("c.comments_type"))
          .filter(F.col("half").isin(1, 2) & (parts != ""))
          .withColumn("second", (mm + added) * 60 + ss)
          .withColumn("competition", F.regexp_extract("league", r"^(.*)_(\d{4}-\d{4})$", 1))
          .withColumn("season", F.regexp_extract("league", r"^(.*)_(\d{4}-\d{4})$", 2))
          .withColumn("match_minute", F.round(F.col("second") / 60.0 + F.when(F.col("half") == 2, 45.0).otherwise(0.0), 2)))

    label = sanitize_label_col(F.col("label_raw"))
    for old, new in merge.items():
        label = F.when(label == old, F.lit(new)).otherwise(label)
    ev = (ev.withColumn("label", label)
          .withColumn("label_status", F.when(F.col("label").isin(junk), "junk")
                      .when(F.col("label").isin(non_visual), "non_visual").otherwise("kept"))
          .withColumn("window", window_col(F.col("half"), F.col("match_minute"))))
    cols = ["split", "league", "competition", "season", "match_id", "venue", "half", "time_stamp",
            "second", "match_minute", "window", "label_raw", "label", "label_status"]
    return ev.select(*cols).dropDuplicates(["match_id", "half", "second", "label"])


def load_events(spark: SparkSession, cfg: dict, splits=("train", "valid", "test")) -> DataFrame:
    files = annotation_files(cfg, splits)
    if not files:
        raise FileNotFoundError(f"No annotation JSONs under {repo_path(cfg['data']['annotations'])} (docs/DATA.md)")
    return events_from_json(spark, files, cfg)


def matches_table(events: DataFrame) -> DataFrame:
    """One row per match with at least one event: split, league, competition, season, venue."""
    return events.select("split", "league", "competition", "season", "match_id", "venue").dropDuplicates(["match_id"])
