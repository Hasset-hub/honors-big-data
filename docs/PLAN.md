# Plan

Research questions:

1. How much does distributing match-video feature extraction reduce runtime and cost
   compared with a single machine?
2. What do the SoccerReplay-1988 annotations show about event frequency, class imbalance,
   and variation across leagues, seasons, and match phases?
3. Do learned visual embeddings cluster clips by event type, or by the match they came from?

## Setup

- [x] Create the environment from `environment.yml` and confirm PySpark starts on this machine
      (2026-11-27; Spark results are written with pandas, so winutils is not needed)
- [x] Locate the SoccerReplay-1988 data on disk and document its layout in `docs/DATA.md`
      (video files, annotation format, fields available: league, season, timestamps, labels)
- [x] Check sibling folders for existing loaders or extractors to reuse
- [x] Choose the distributed framework and record the reason in `docs/DECISIONS.md` (Dask, 2026-11-27)
- [x] Download the benchmark videos (`scripts/download_videos.py`; link and password in
      `~/.soccer_dropbox`). All 50 matches, 60 GB, 83 min (2026-11-30)
- [ ] Test-split annotations (250 matches): not on disk; Google Drive copy refused the download
- [x] Pick a fixed benchmark subset (for example 10, 25, 50 matches) and save the match list

## Milestone 1 — week of Nov 23, 2026

Component 1: pipeline
- [x] Single-machine baseline extractor: sample frames per clip, run a feature model, save
      embeddings to Parquet
- [x] Distributed version of the same extractor with identical output (max diff 0 on 1 match)
- [x] Benchmark harness: time, throughput, peak memory per run, written to
      `results/benchmarks/`
- [x] First benchmark at 2+ data sizes vs. baseline (5 and 10 matches, Dask 1-16 workers, 3 repeats;
      2026-11-30/12-01). The n=5 `single` repeat 1 that overlapped another job was deleted on 2026-12-07
      and is re-timed with the rest of the grid.

Component 2: annotations
- [x] Load annotations into a Spark DataFrame with a documented schema
- [x] Event class distribution and imbalance metrics (counts, share, imbalance ratio)
- [x] Breakdowns by league, season, and match phase (first half, second half, by 15-minute
      window)

Component 3: representations
- [x] Embeddings for the benchmark subset joined to event labels and match IDs
      (`results/benchmarks/embeddings_n50.parquet`: 3,289 clips, 50 matches, one 16-worker run)

Check-in
- [x] Short summary of results so far for the professor (`docs/PROGRESS.md`)

## Milestone 2 — week of Dec 7, 2026

Component 1
- [x] Scaling runs across data sizes and worker counts (3+ repeats each, trimmed grid, see DECISIONS.md).
      Finished 2026-12-13 with the last configuration, PySpark at 10 matches x 16 cores.
- [x] Charts: runtime, throughput, memory, and cost per match; identify where adding
      workers stops helping (regenerated 2026-12-13 from the full grid: 16 workers beat 8 at 5 and 10
      matches, 8 beat 16 at 25 matches)
- [x] Recommended configuration for the full dataset (Dask, 16 workers, 10+ matches per job; 8 if
      memory is short. About 7.6 to 11 h for 1,735 matches)

Component 2
- [x] Confusion analysis from the main project's baseline predictions
      (`scripts/run_confusion_analysis.py` -> `results/annotations/confusion/`; 3 models x 5 folds x 2 seeds)
- [x] Resampling or weighting recommendations with the numbers behind them

Component 3
- [x] Clustering: Spark MLlib KMeans (k = number of event classes) and BisectingKMeans, plus KMeans
      with k = number of matches (2026-12-07; replaced the earlier scikit-learn KMeans/HDBSCAN)
- [x] Agreement scores vs. event labels and vs. match IDs (purity, ARI, NMI)
- [x] k-NN check: share of neighbors with the same event vs. the same match
      (`results/representations/`, 50 matches, 2026-11-30)
- [x] Finding and recommendation: embeddings group by match; subtract each match's mean

Wrap-up
- [x] Written report (methods, findings, limitations, next steps): `docs/report/report.pdf` (2026-12-10)
- [x] Presentation slides: `docs/slides/slides.pdf`, 13 slides (updated 2026-12-13)
- [x] README instructions that reproduce every chart from a clean checkout (2026-12-10; pytest 24 passed)
