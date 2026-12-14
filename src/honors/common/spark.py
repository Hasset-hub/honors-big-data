"""A local SparkSession that works on Windows without winutils.

Spark on Windows needs winutils.exe and HADOOP_HOME to *write* files (docs/DECISIONS.md, start-up
check). Reading and computing work without them, so this project reads with Spark and writes its
(small) result tables with pandas/pyarrow via `to_parquet_and_csv`.
"""

from __future__ import annotations

import os
import pathlib
import sys


def get_spark(cfg: dict, app_name: str = "honors", master: str | None = None, extra: dict | None = None):
    """A local SparkSession. `master` overrides cfg['spark']['master']; `extra` adds Spark settings."""
    from pyspark.sql import SparkSession

    # Spark starts Python workers with `python` from PATH unless told otherwise; on a machine
    # with several Pythons that is often the wrong one.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    scfg = cfg.get("spark", {})
    builder = (SparkSession.builder
               .master(master or scfg.get("master", "local[*]"))
               .appName(app_name)
               .config("spark.driver.memory", scfg.get("driver_memory", "4g"))
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false")
               # Local mode only: bind to loopback. Spark otherwise binds to the machine's network
               # address, and large task results (fetched through the block manager) fail with
               # "Connection refused" if that address changes mid-run, e.g. after Wi-Fi drops or
               # the laptop wakes from sleep (benchmark crash, 2026-12-09).
               .config("spark.driver.host", "127.0.0.1")
               .config("spark.driver.bindAddress", "127.0.0.1"))
    for k, v in (extra or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def to_parquet_and_csv(df, out_base: str | pathlib.Path) -> pathlib.Path:
    """Write a Spark or pandas DataFrame to <out_base>.csv and <out_base>.parquet."""
    pdf = df.toPandas() if hasattr(df, "toPandas") else df
    out_base = pathlib.Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    pdf.to_csv(out_base.with_suffix(".csv"), index=False)
    pdf.to_parquet(out_base.with_suffix(".parquet"), index=False)
    return out_base.with_suffix(".csv")
