# Scalable Analytics for Soccer Event Recognition

Honors contract project for Big Data Analytics. It adds data-scale engineering and analysis
to a team project on soccer event identification and commentary generation, using the
SoccerReplay-1988 dataset.

- **Pipeline:** distributed video feature extraction, benchmarked against a single machine
- **Annotations:** PySpark analysis of event frequency, class imbalance, and variation by
  league, season, and match phase
- **Representations:** do visual embeddings cluster by event or by match?

See `docs/honors_proposal.pdf` for the full proposal, `docs/report/report.pdf` for the results,
`docs/architecture/architecture.pdf` for how the parts connect, and `docs/PLAN.md` for progress.

## Setup

```powershell
conda env create -f environment.yml
conda activate honors-big-data
pip install -e .
pytest
```

PySpark needs Java 17 (the environment includes it). Spark only reads here; results are written
with pandas, so `winutils.exe` is not needed. The code reuses the main project's `soccer` package
read-only from `C:/Users/tsega/Soccer` (`reuse.soccer_repo` in `configs/default.yaml`).

## Data

- **Annotations:** unpack `train.zip` and `valid.zip` into `data/annotations/{train,valid}/<league>/<match>/`
  (layout and fields: `docs/DATA.md`).
- **Videos:** downloaded from the dataset's password-protected Dropbox link with the main project's
  client and saved refresh token. Put the link and password once in `%USERPROFILE%\.soccer_dropbox`
  (outside the repository; environment variables of the same names also work):

  ```
  DROPBOX_SHARED_URL=<link>
  DROPBOX_LINK_PASSWORD=<password>
  ```

  Then `python scripts/download_videos.py` (resumable; about 1.2 GB per match,
  50 matches in `configs/benchmark_matches.txt`).

## Reproduce the results

Each script writes CSV/Parquet tables, PNG charts, a `summary.md` and the config it ran with.
Run them from the repository root in the `honors-big-data` environment.

**Component 2: annotations** (needs `data/annotations/`)

```powershell
python scripts/run_annotation_analysis.py   # about 5 min -> results/annotations/
#   fig_class_distribution, fig_share_by_competition, fig_share_by_season,
#   fig_per_match_by_competition, fig_phase; class_weights.csv, sqrt_resampling.csv
python scripts/run_confusion_analysis.py    # 15 s -> results/annotations/confusion/
#   fig_confusion_{sequence,multimodal,pooled}, fig_top_confusions, fig_recall_vs_share
```

The confusion analysis reads the main project's cross-validated test predictions from
`confusion.predictions_root` in `configs/default.yaml` (read-only).

**Component 1: scaling benchmark** (needs the downloaded videos; plug the laptop in and keep the lid
open, because runs on battery or interrupted by sleep are rejected and repeated)

```powershell
# the grid as run (trimmed; see docs/DECISIONS.md), 3 repeats each:
# 5 matches: baseline, FFmpeg threads, Dask at 1/2/4/8/16 workers
python scripts/run_benchmark.py --wait-for-power --match-counts 5 --modes single single_mt dask
# 10 matches: the same plus PySpark at 1/2/4/8/16 cores
python scripts/run_benchmark.py --wait-for-power --match-counts 10
# 25 matches: baseline and Dask at 4/8/16 workers, PySpark at 16 cores
python scripts/run_benchmark.py --wait-for-power --match-counts 25 --modes single dask --worker-counts 4 8 16
python scripts/run_benchmark.py --wait-for-power --match-counts 25 --modes spark --worker-counts 16
python scripts/make_benchmark_charts.py     # -> results/benchmarks/
#   fig_runtime, fig_throughput, fig_peak_memory, fig_speedup, fig_cost_per_match, summary_table.csv
```

`run_benchmark.py` skips configurations that already have enough valid repeats in
`results/benchmarks/runs.csv`, so it can be stopped and restarted.

**Component 3: representations** (needs the videos and a GPU, or a lot of patience on CPU)

```powershell
# embeddings for all 50 matches from one 16-worker run (about 15 min) -> results/benchmarks/embeddings_n50.parquet
python scripts/run_benchmark.py --match-counts 50 --modes dask --worker-counts 16 --repeats 1 --tag embeddings
python scripts/run_representation_analysis.py   # Spark MLlib, about 75 s -> results/representations/
#   fig_knn, fig_clustering, knn.csv, clustering.csv
```

**Report and slides** (Tectonic is in the conda environment; it downloads LaTeX packages on first use)

```powershell
cd docs/architecture; tectonic architecture.tex; cd ../..   # pipeline diagram, used by both
cd docs/report; tectonic report.tex; cd ../..
cd docs/slides; tectonic slides.tex; cd ../..
```

The report and slides read their charts from `results/`, so run the scripts above first.

**Package for hand-in:** `python scripts/package_code.py` writes `dist/honors-big-data-<date>.zip`
(code, docs and PDFs, result tables and charts; no data, embeddings or logs).

## Layout

```
configs/      experiment settings (paths, sizes, worker counts)
src/honors/   pipeline/, annotations/, representations/, common/
scripts/      entry points that run each experiment
results/      CSV/Parquet outputs and charts, one folder per component
notebooks/    exploration and charts only
docs/         proposal, plan, data notes, decisions
tests/        fast tests on synthetic data
```
