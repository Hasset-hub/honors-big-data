# Decisions

Record each design choice with the date, the options considered, and why.

## Distributed framework for feature extraction

**Date:** 2026-11-27
**Status:** accepted by the author on 2026-11-27. Everything runs on the laptop; the AWS student
account (USD 45 credit) is reserved for a measured cloud cost run.
**Choice:** **Dask distributed** (`LocalCluster` of worker processes) for video feature extraction.
PySpark stays for the annotation analysis (Component 2), as the proposal says.

### The hardware

One Windows 11 laptop: AMD Ryzen 9 8940HX (16 cores, 32 threads), 31 GB RAM, NVIDIA RTX 5060
Laptop GPU (8 GB), 723 GB free disk. The main project also has the professor's Linux GPU server,
reached over SSH.

### What the job looks like

For each event: seek in an HEVC video, decode about 60 s, keep 1 frame/s (or `frames_per_clip`),
resize, then encode the frames with a frozen image model. Decoding is CPU-bound and runs
independently per clip or per half, so it parallelises with no shared state. Encoding is fastest
on the single GPU, which all workers would have to share.

### Options

| | Spark (PySpark, local mode) | Dask distributed | Ray |
|---|---|---|---|
| Runs on Windows | Yes, but Python workers on Windows are the fragile part: `winutils.exe`/`HADOOP_HOME` for file output, and no fork for Python workers | Yes. Pure Python, process workers | Windows support is still labelled beta. Raylet and dashboard start-up failures are common on laptops |
| "Worker count" for the benchmark | `local[N]` sets task slots in one JVM, not separate workers with their own memory | `n_workers=N, threads_per_worker=1`: real separate processes, one per worker | `num_cpus=N`, tasks or actors |
| Per-worker peak memory | Hard to separate from JVM memory | Reported per worker by the scheduler, plus a `memory_limit` per worker | Available through the dashboard |
| Passing NumPy frames around | Serialised through Arrow/pickle between JVM and Python | Native NumPy, little overhead | Shared-memory object store, the best of the three |
| Sharing one GPU | Awkward | One GPU-pinned worker via worker `resources={"GPU": 1}` | Best fit (`num_gpus=0.25`, actor pools) |
| Same code on a multi-machine cluster | Yes | Yes (`dask-ssh`, `SSHCluster`) | Yes |

### Why Dask

1. It runs reliably on this machine, which the proposal names as the deciding factor. Ray on
   Windows is the most likely to cost days on set-up problems, two weeks before the final deadline.
2. Its worker processes map one-to-one onto the benchmark's `worker_counts: [1, 2, 4, 8]`, and the
   scheduler reports per-worker memory, so peak memory comes straight from the framework.
3. Frames are NumPy arrays, and Dask passes them without a JVM boundary.
4. The single-machine baseline is the same function called in a plain loop, so the comparison
   measures the framework and the parallelism, not two different implementations.
5. It can move to the professor's server, or several machines, with `SSHCluster` and no code change.

Spark was the strongest alternative because the course is Spark-based. It is still used for the
annotation analytics, where tabular DataFrames fit it best. Ray is the fallback if Dask's GPU
sharing turns out to limit throughput.

### Open points for the pipeline design

- **GPU.** With one GPU, adding CPU workers only helps until decoding outpaces encoding. Plan:
  benchmark decode + sample (CPU, scales with workers) and encode (GPU, batched) as separate
  stages, then end to end, so the curves show where the bottleneck moves.
- **Torch for the RTX 5060.** The 5060 is a Blackwell GPU (sm_120) and needs a PyTorch build for
  CUDA 12.8 or later. The main project pins torch 2.4.1, which does not support it. Its venv here
  has the CPU build only.
- **Cost per match.** Needs an hourly price. Proposal: price the laptop run at a comparable cloud
  instance (for example an AWS g6.xlarge with an L4 GPU at its on-demand rate) and state the rate
  used next to every cost number.

### Start-up check (2026-11-27)

Environment `honors-big-data` built from `environment.yml` with no changes: Python 3.11.18, PySpark
3.5.5, Dask 2026.11.0, Ray 2.60.1, PyAV 18.1.0, OpenCV 5.1.0, pyarrow 25.0.1. Each framework was
started with 4 workers and decoded four 10-second windows (1 frame/s, resized to 224) from the
local HEVC match video:

| Check | Result |
|---|---|
| Single process, PyAV decode of 10 s | OK, 0.35 s |
| PySpark `local[4]`: read 50 match JSONs, explode comments, group by, Python UDF | OK, 13.9 s including JVM start |
| PySpark: write Parquet | **Fails**: `HADOOP_HOME and hadoop.home.dir are unset`. Needs `winutils.exe` (see README) |
| Dask `LocalCluster(n_workers=4)` | OK, 2.6 s including cluster start; 0.29-0.37 s per window; 69 MB per worker reported |
| Ray `num_cpus=4` | OK, 14.1 s including start; 0.43-0.52 s per window |

All three run. Dask starts in a fifth of the time Ray takes, and its per-window time was lower,
which supports the choice. Spark's file-output problem does not affect Dask.

## Pipeline design (2026-11-27)

**Decode on Dask workers, encode on the GPU in the driver.** Measured on the local match: HEVC
decoding costs 1.5-2 s per clip on one thread (8 frames, seeking to each), while DINOv2-base on
the RTX 5060 encodes a match's ~500 frames in about a second. Decoding is the bottleneck by two
orders of magnitude, so it is what gets distributed. The driver encodes each task's frames as soon
as the task finishes (`as_completed`), so the GPU work overlaps with decoding.

**One code path for baseline and Dask.** Both call `decode_task` and `encoder.encode` on the same
task batches (`src/honors/pipeline/run.py`). The baseline is a plain loop; Dask maps the tasks
over worker processes. On the local match all modes gave identical embeddings (max difference 0).

**Frame selection by timestamp, seek per frame.** Keyframes are every 10 s and the 8 frames of a
60 s clip are 7.5 s apart, so seeking to each target is as cheap as decoding through the window.
Skipping non-reference frames (`skip_frame`) gave no speed-up for HEVC, so it is not used. Clips
running past the end of the video are skipped and counted, never padded with the last frame.

**Whole frame, no crop.** Frames are resized to 224 x 224 over the full picture. The default
DINOv2 processor centre-crops and keeps about 43% of a 16:9 frame; the main project offers the
same full-frame option.

**Task size: 8 clips of one half's video.** Big enough that opening the file is amortised, small
enough that 10 matches (~80 tasks) still balance over 16 workers.

**Baselines.** `single` (one process, one decoder thread) is the baseline. `single_mt` (FFmpeg's
own multi-threaded decoding) is reported too, because it is the obvious single-machine
alternative, and distributing only matters if it beats it.

**Peak memory.** Sampled every 0.25 s as the summed RSS of the driver and all its child processes
(Dask nannies and workers), the same way for every mode.

## Writing Spark results without winutils (2026-11-27)

Spark on Windows cannot write files without `winutils.exe` and `HADOOP_HOME`. The annotation
results are small tables, so Spark does the reading and aggregation, and the results are written
with pandas/pyarrow (`honors.common.spark.to_parquet_and_csv`). This avoids installing third-party
Hadoop binaries. If larger outputs are ever needed, install winutils for Hadoop 3.3.x.

## BLAS in the conda environment (2026-11-27)

conda paired numpy 1.26.4 with MKL 2026, and every matrix product crashed the process
(`0xc06d007f`, a missing DLL entry point), including inside matplotlib and scikit-learn.
`environment.yml` now pins `libblas=*=*openblas`.

## Benchmark subset (2026-11-27)

`configs/benchmark_matches.txt`: 50 EPL 2021-22 matches. The scaling benchmark uses the first 5,
10 and 25 (nested) with 1, 2, 4, 8 and 16 workers; the representation analysis uses all 50. At the
measured ~136 s per match for the baseline, 10/25/50 with 3 repeats would need about 32 h of
compute against about 16 h for 5/10/25. Extra matches mainly lengthen the slow 1-worker runs, while
16 workers (the CPU's physical cores) shows where scaling stops. The first 30 are
the main project's `configs/games.csv` in its order, so its earlier results overlap ours; the rest
are from its `games_epl2122.csv`, official train/valid only (no test annotations on disk). One
league and season keeps the representation analysis comparable with the main project's
(match identity vs event within the EPL).

## Cost per match (2026-11-27)

Laptop runs are priced at an on-demand cloud GPU rate (`benchmark.usd_per_hour`, set to the
g6.xlarge price; check the current price before reporting). A short run of the same benchmark on
an EC2 instance from the author's AWS student account (USD 45 credit) will give a measured cost
per match to compare against.

## AWS run in the Academy Learner Lab (2026-11-28)

The author's AWS account is an **AWS Academy Learner Lab**. Its EC2 restrictions, as documented
(re-check the lab's own readme, they change):

- instance sizes nano to **large** only (a `.large` has 2 vCPU), so **no GPU instances**;
- at most **32 vCPU** running at once per region (9 instances);
- Amazon-provided AMIs only; no IAM users (instances use the lab's `LabInstanceProfile`);
- temporary credentials that expire when the lab session ends; resources are stopped, not
  deleted, between sessions.

**Consequence.** The cloud run cannot copy the laptop set-up (CPU decode + GPU encode). It becomes
a **CPU-only, multi-machine Dask run**, which is a real distributed cluster rather than one box,
and so a useful second data point for the scaling question.

Measured on the laptop, DINOv2-base on the CPU encodes about **2.4 frames/s on one thread** (2.8 on
two). A match has about 480 frames, so CPU encoding costs about 200 core-seconds per match, on top
of about 136 s of decoding. Encoding therefore has to run on the workers too (a worker decodes and
encodes its own task); a single CPU driver encoding everything would be the bottleneck.

**Plan.**

1. Add an `encode_on: worker` option to the pipeline (the laptop default stays `driver`, GPU).
   The baseline-vs-Dask comparison stays one code path.
2. Upload the first 5 benchmark matches (about 6 GB) from the laptop to an S3 bucket in the lab
   account. Uploading to S3 is free and storage costs cents. Dropbox credentials never go to AWS.
3. One `.large` instance runs the scheduler and driver, and up to 8 `c7i.large` instances run the
   workers (2 vCPU each, 18 vCPU in total, under the 32 cap). Each instance copies the videos from
   S3 to local disk before timing starts, so S3 throughput is not part of the measurement.
4. Grid: 5 matches with 1, 2, 4 and 8 worker instances, 3 repeats; 1 instance is the cloud
   baseline. At about 340 core-seconds per match, the 1-instance runs take about 20 min each and
   the whole grid about 2 h, which fits in one lab session (10 matches would need about 4 h).
5. Cost per match = (instance count × on-demand hourly price × wall time) / matches. The lab's
   spend counter is the check on that number.

Nine `.large` instances cost about USD 0.80/h together, so the total spend should be under
USD 5 of the 45, leaving room for a second session if the first one fails. GPU-free cloud numbers are reported as such,
next to the laptop's GPU numbers, not mixed into the same curve.

## Confusion analysis (2026-11-30)

**Input.** The main project's cross-validated test predictions (`Soccer/results/cv_epl2122/robustness`):
5 folds whose test matches do not overlap (65 EPL 2021-22 matches, 4,336 events), 2 seeds, and
3 models (BiLSTM over frame embeddings, a multimodal MLP, and an MLP on mean-pooled DINOv2). A run
is one model, fold and seed, so 10 runs per model. The recomputed accuracy and macro-F1 match the
main project's own reports (for example fold 1, pooled, seed 42: 0.335 and 0.209).

**Rate, not count.** A confused pair is ranked by the share of the true class's events predicted as
the other class, because raw counts mostly rank the commonest classes. The share of all errors is
reported next to it. Only true classes with at least 30 test events are ranked
(`confusion.min_support`), so a class with a handful of events cannot top the list by chance.
Consistency is reported as the number of runs in which the pair is in that run's top 10.

**Spark here is for consistency, not scale.** The predictions are 26k rows. Spark reads and counts
them, like the rest of Component 2, and the metrics are computed in pandas from the counted cells.

## PySpark extractor next to Dask (2026-12-07)

The Milestone 2 brief asks for a PySpark extractor benchmarked across Spark core counts. Dask stays
(all the 5- and 10-match runs used it), and a PySpark mode was added beside it, so the benchmark
compares baseline, Dask and Spark. Both run the same `decode_task` and the same GPU encoder in the
driver, and the Spark output is identical to the baseline (maximum difference 0 on a real match and
in `tests/test_pipeline.py`).

- **Spark mode.** `local[N]`, one Spark partition per task (8 clips of one video half), a Python
  worker per task slot, decoding on one thread. A single Spark job returns nothing until all its
  tasks finish, so the tasks are split into 8 contiguous jobs submitted at once from driver threads.
  The driver encodes each job's frames as soon as that job finishes, so GPU encoding overlaps
  decoding, as it does with Dask's `as_completed`.
- **Grid trimmed at 25 matches.** The full grid would need about 15 h more. At 25 matches,
  Dask and Spark run with 4, 8 and 16 workers only, and the baselines keep 3 repeats. The 1- and
  2-worker points exist at 5 and 10 matches, where each takes 10-30 min. Leaving them out at 25
  matches saves about 4 h (each 1-worker run there takes about 45 min).
- **Trimmed again on 2026-12-10.** The 12-07 launch lost two days to a Spark networking crash
  (fixed by binding Spark to 127.0.0.1) and to the laptop sleeping. To fit the rest into about
  5.3 h of plugged-in time, the PySpark scaling curve is measured at 10 matches only (1, 2, 4, 8
  and 16 cores), and at 25 matches Spark runs only at 16 cores, for a direct comparison with
  Dask's best setting. Dask keeps 4/8/16 at 25 matches. There are no Spark runs at 5 matches.
- **Validity rules.** A timed run is repeated if the laptop was suspended during it or was on
  battery (Windows throttles the CPU on battery). Before each timed run the script waits for mains
  power. On 2026-11-30 three n=10 `single_mt` runs ran unplugged; they are kept in `runs.csv`,
  flagged, and re-timed.

## Spark MLlib for the clustering (2026-12-07)

The clustering in the representation analysis now uses Spark MLlib: KMeans with k = number of
event classes, BisectingKMeans (divisive, hierarchical) with the same k, and KMeans with k = number
of matches as a contrast. They replace scikit-learn KMeans and HDBSCAN. MLlib has no density-based
method, and on these embeddings HDBSCAN had labelled 84% of the clips as noise anyway. The
embeddings are cached in Spark before fitting, so the iterations run in the JVM (uncached, every
iteration re-ran the Python data source). The nearest-neighbour check stays in numpy/scikit-learn
(exact cosine neighbours of 3,285 clips; MLlib has no exact k-NN). On the 50 matches the MLlib
KMeans numbers are close to the earlier scikit-learn ones (NMI with match 0.25 vs 0.24, with event
0.11 vs 0.11).

## Benchmark grid completed (2026-12-13)

- **One Spark configuration was rerun.** On 12-11, PySpark at 10 matches x 16 cores failed with
  "Python worker failed to connect back" (`Accept timed out`). Spark 3.5.5 hardcodes a 10 s wait for
  a new Python worker, and local mode allows one attempt per task. On Windows a new worker starts for
  almost every task. The likely cause is one slow start under load. It was rerun on 12-13 with the code
  unchanged, so it stays comparable with the other Spark runs, and all 3 repeats passed.
  If it happens again, `local[W,4]` would allow task retries.
- **Recommendation stays at 16 Dask workers.** At 25 matches 8 workers were faster (505 s vs. 569 s),
  unexplained. 16 never took more than 13% longer than 8, while 8 took up to 37% longer than 16.
- **Chart script.** The legend now collects entries from every panel (PySpark was missing from it),
  and `summary.md` no longer comments on doubling when only one worker count was run.
