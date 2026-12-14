# Progress report: Scalable Analytics for Soccer Event Recognition

Honors contract, Big Data Analytics. Status on 2026-12-13 (first written 2026-11-30). The full write-up is `docs/report/report.pdf`;
the slides are `docs/slides/slides.pdf`.

The project adds a big-data layer to the team's soccer event recognition project, using the
SoccerReplay-1988 dataset (1,988 broadcast matches with timestamped event annotations). It asks
three questions:

1. How much does distributing video feature extraction reduce runtime and cost, compared with one
   machine?
2. What do the annotations show about event frequency, class imbalance, and variation by league,
   season and match phase?
3. Do visual embeddings of event clips group by event type, or by the match they came from?

## Where it stands

| | Status |
|---|---|
| Milestone 1 | Done |
| Milestone 2 | Done: full (trimmed) scaling grid for Dask and PySpark, recommended configuration, annotation and confusion analysis with weighting recommendations, Spark MLlib representation analysis, report, slides, reproducible README. Not done: AWS Learner Lab run |

Everything runs from scripts with one config file (`configs/default.yaml`). Each script writes its
tables, charts and a `summary.md` to `results/`, and 24 automated tests run on small synthetic data.

## 1. Distributed feature extraction (Component 1)

**What was built.** For every annotated event, the pipeline takes the 60 seconds of video around it,
samples 8 frames, and turns them into one 768-number embedding with DINOv2, the same frozen image
model the team project uses. Decoding the compressed (HEVC) video on the CPU is the slow part:
about 2 s per clip, while the GPU encodes a whole match's frames in about a second. So the
decoding is spread over **Dask** worker processes, and the GPU encodes their output as it arrives.

**Why Dask.** Spark, Dask and Ray were each installed and started on the laptop (Windows, 16-core
Ryzen 9, RTX 5060 GPU):
- Spark cannot write files on Windows without extra Hadoop binaries.
- Ray's Windows support is still labelled beta, and it took 14 s to start against Dask's 2.6 s.
- Dask runs one real process per worker, so the worker count in the benchmark means what it says.

Spark is used for the annotation tables and the clustering (MLlib). On 2026-12-07 I also added a
PySpark version of the extractor (`--modes spark`), so the two frameworks can be compared on the
same job. It returns results to the driver, so the Windows file-writing problem does not apply.

**Correctness.** The baseline (one process) and the Dask version call the same code. Their
embeddings are identical: the maximum difference is 0.

**First measurements.**

| Run | Data | Time | Throughput |
|---|---|---:|---:|
| Baseline: 1 process, 1 decoding thread | 1 match | 136 s | 1,585 clips/h |
| 1 process, FFmpeg's own multithreading | 1 match | 68 s | 3,194 clips/h |
| Dask, 4 workers | 1 match | 45 s | 4,845 clips/h |
| Dask, 16 workers | 50 matches (3,289 clips) | 14.6 min | 13,481 clips/h |

**Scaling benchmark (3 repeats each, medians).**

| Dask workers | 10 matches | 25 matches |
|---|---:|---:|
| Baseline (1 process) | 1,130 s | 3,098 s |
| 4 | 345 s | 1,032 s |
| 8 | 216 s | 505 s |
| 16 | 158 s | 569 s |

At 10 matches 16 workers are **7.2 times faster** than the baseline. At 25 matches 8 workers did
better than 16 (6.1 vs. 5.5 times faster); I do not know why yet. PySpark running the same job
produced identical embeddings but took 9% to 33% longer. Priced at an AWS g6.xlarge on-demand rate
($0.8048/h), the cost per match falls from $0.025 to $0.0035. Recommended configuration: Dask,
16 workers, 10 or more matches per job (8 if memory is short), about 7.6 to 11 h for all 1,735
annotated matches. Charts are in `results/benchmarks/`.

**Cloud cost.** The AWS run uses the author's AWS Academy Learner Lab account (USD 45 credit).
That account allows no GPU instances and at most 32 vCPUs, so it will be a CPU-only Dask cluster
of up to 9 small instances, a real multi-machine run. The estimated spend is under USD 5.

## 2. Annotation analytics (Component 2)

PySpark over all 1,735 usable train and validation matches: 123,130 timestamped events, of which
118,405 fall in 21 visual event classes.

**Imbalance.**
- The largest class (corner, 17,574) has 65 times as many events as the smallest (throw-in, 271).
- The top 3 classes hold 39% of events.
- The distribution is as spread as 14 equally common classes out of 21.

**Leagues and seasons barely change the mix of events.** Cramér's V is 0.04, where 0 means an
identical mix. The exception is VAR, which is almost absent from the annotations before 2019-20,
so the label vocabulary changes over time.

**Match phase.**
- About 10 events per match in each 15-minute window.
- 96% of substitutions happen in the second half.
- Stoppage time is reported separately: 2.3 events at 45+, 4.0 at 90+.

**Which events the team's models confuse.** The models are the team project's 3 classifiers, each
trained 10 times (5 cross-validation folds × 2 seeds), on 65 test matches and 4,336 events. The
recalculated accuracy matches the team's reports.
- **Corner absorbs related set pieces.** 44-61% of "lead to corner" and 33-45% of "free kick"
  events are predicted as corner.
- **Clearance is a catch-all.** About a third of "ball possession", "saved by goalkeeper",
  "offside" and "ball out of play" events are predicted as clearance.
- **The pattern is the same across models.** Six of these pairs are in all three models' top 10,
  and the top pairs recur across most of the 10 runs. They come from the labels themselves rather
  than from one model.
- **Errors follow the imbalance.** A class's recall rises with its frequency (Spearman 0.73-0.75,
  p < 0.001). 64% of errors predict a more common class, against 29% if wrong guesses were spread
  at random. The best model never gets throw-in, penalty or red card (the three rarest classes)
  right, nor ball out of play.

**Recommendation.** Weight classes by 1/√(count) or by the "effective number" scheme of Cui et
al.:
- These limit the gap between class weights to 8× and 5×, against 65× for plain inverse
  frequency, which overweights rare classes with few examples to learn from.
- Treat corner / lead-to-corner and foul / yellow card as related labels, for example with a
  two-level label hierarchy.

## 3. Representation analysis (Component 3)

All 3,289 clips from the 50 benchmark matches (EPL 2021-22), DINOv2 embeddings averaged over each
clip's 8 frames.

**Result: the embeddings group by match, not by event.**

| | Same event among 10 nearest neighbours | Same match among 10 nearest neighbours |
|---|---:|---:|
| Expected by chance | 8.8% | 2.0% |
| Raw embeddings | 17.4% | **62.1%** |
| After subtracting each match's mean embedding | **19.3%** | 12.9% |

- Raw embeddings are dominated by the match: 62% of a clip's neighbours come from the same match,
  most likely because of how the match looks (broadcast style, kits, stadium, lighting).
- The event signal is weak but real, at about twice chance.
- Spark MLlib clustering agrees: KMeans with k = 20 has NMI 0.246 with the match and 0.106 with
  the event, and BisectingKMeans 0.176 vs. 0.112. After match-centering, KMeans has NMI 0.120 with
  the event and 0.054 with the match.
- Subtracting each match's mean embedding, a cheap fix, removes most of the match signal (62% to
  13%) and slightly raises the event signal (17% to 19%).

**Recommendation.** Normalise embeddings per match before training classifiers or clustering. The
strong match signal is also a likely reason the team's classifiers do worse on matches they have
not seen.

## Problems solved along the way

- **Crash in every matrix multiplication.** Conda paired numpy with an incompatible Intel MKL
  build. Fixed by pinning OpenBLAS.
- **GPU not supported.** The RTX 5060 needs a newer PyTorch (CUDA 12.8) than the team project
  uses.
- **Spark on Windows cannot write files.** Spark does the reading and computing, and pandas writes
  the small result tables.
- **Laptop sleep and battery throttling.** A test run showed both slow the benchmark badly. The
  benchmark now refuses to start on battery, keeps the laptop awake, and detects and repeats any
  timed run interrupted by a sleep.

## Still open

1. Find out why 8 workers beat 16 at 25 matches: rerun both in alternating order and record CPU
   temperature and clock speed.
2. AWS Learner Lab run: CPU-only Dask cluster, measured cost per match.

Known gaps: the dataset's test-split annotations are not available locally, so all analyses use
the official train and validation splits.
