# CLAUDE.md

Context for Claude Code working in this repository.

## What this project is

An honors contract project for a Big Data Analytics course. It adds a big data layer to a
team research project on soccer event identification and audience-adaptive commentary,
built on the **SoccerReplay-1988** dataset.

The honors work is **data engineering and analytics only**. Event classification models and
commentary generation belong to the main team project and are out of scope here, except
where this repo consumes their outputs (for example, baseline predictions for the confusion
analysis).

The full proposal is in `docs/honors_proposal.pdf` (source: `docs/honors_proposal.tex`).

## The three components

1. **Scalable video feature extraction** (`src/honors/pipeline/`)
   Sample frames and extract features from match video in parallel with a distributed
   framework (Spark, Dask, or Ray; not chosen yet, so pick based on what runs reliably on the
   available hardware and record why in `docs/DECISIONS.md`). Benchmark against a
   single-machine baseline at several data sizes and worker counts. Record wall-clock time,
   throughput (clips/hour), peak memory, and cost per match.

2. **Large-scale annotation analytics** (`src/honors/annotations/`)
   Load event annotations into PySpark. Produce: event class distribution and skew; event
   frequency by league, season, and match phase; and, once baseline predictions exist, which
   event types are most often confused. Output summary tables and charts plus resampling or
   weighting recommendations.

3. **Representation analysis** (`src/honors/representations/`)
   Test whether visual embeddings group clips by event label or by match identity. Cluster
   embeddings and compare agreement with event labels vs. match IDs (purity, ARI, NMI). Run a
   nearest-neighbor check: for each clip, what share of its k nearest neighbors share its
   event vs. share its match.

## Milestones

- **Milestone 1 (week of Nov 23, 2026):** distributed pipeline running on a subset; first
  benchmark at 2+ data sizes vs. single machine; class distribution and league/season/phase
  breakdowns; embeddings extracted for the subset.
- **Milestone 2 (week of Dec 7, 2026):** full scaling benchmark with curves; finished
  annotation analysis with imbalance recommendations; representation analysis result; short
  written report; final presentation with a reproducible repo.

Track progress in `docs/PLAN.md`. Tick items off there as they are done.

## Environment

- The author's machine is **Windows** with Anaconda. Prefer commands that work in PowerShell
  or an Anaconda prompt, and use `pathlib` for paths.
- PySpark on Windows needs Java 17 and, for some operations, `winutils.exe` with
  `HADOOP_HOME` set. If Spark fails to start, check these first before changing code.
- Video decoding: prefer `decord` or `PyAV`; fall back to OpenCV.
- The dataset is large. Never commit data, frames, or embeddings. Everything under `data/`
  and large files under `results/` are git-ignored.

## Related code on this machine

Earlier work may already exist in sibling folders such as `soccer-event-baseline`, `Soccer`,
`Soccer_span`, and `spark_lab`. Before writing a data loader, feature extractor, or Spark
session setup, check those folders and reuse what is there instead of duplicating it. Ask
before modifying anything outside this repository.

## Conventions

- Python 3.10+, code in `src/honors/`, runnable entry points in `scripts/`.
- All paths, sizes, and worker counts come from `configs/default.yaml`, not hard-coded values.
- Every experiment writes a CSV or Parquet file to `results/<component>/` with the config
  that produced it, so results are reproducible and can be charted later.
- Benchmarks: run each configuration at least 3 times and report the median and spread.
  Warm up once before timing. Record hardware details with each run.
- Tests in `tests/` with pytest, using tiny synthetic inputs (a few fake clips, a small
  annotation table) so they run in seconds without the real dataset.
- Keep notebooks for exploration and charts only; logic lives in `src/`.
- Record design choices and their reasons in `docs/DECISIONS.md`.

## What good looks like

The final report must answer the three research questions with numbers. Favor a smaller
experiment that runs end to end and produces a real chart over a larger one that is half
built.
