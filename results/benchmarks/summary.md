# Scaling benchmark: key numbers

Median of the valid repeats per configuration; speedup = baseline time / time at the same data size; efficiency = speedup / workers. Cost priced at g6.xlarge on-demand, USD 0.8048/h. Doubling the workers 'helps' if it adds at least 1.2x throughput.

## 5 matches (309 clips)
- Baseline (1 process, 1 thread): 613 s (123 s per match), 1,816 clips/h, peak 1.3 GB, USD 0.0274 per match.
- 1 process with FFmpeg multithreading: 282 s, speedup 2.17x.
- Dask, speedup (efficiency) by workers: 1: 1.2x (116%), 2: 1.8x (92%), 4: 2.9x (73%), 8: 5.4x (68%), 16: 6.3x (39%). Best: 16 workers, 97 s, 11,475 clips/h, peak 3.2 GB, USD 0.0043 per match. Doubling beyond 8 workers adds less than 1.2x.

## 10 matches (595 clips)
- Baseline (1 process, 1 thread): 1130 s (113 s per match), 1,895 clips/h, peak 0.6 GB, USD 0.0253 per match.
- 1 process with FFmpeg multithreading: 688 s, speedup 1.64x.
- Dask, speedup (efficiency) by workers: 1: 1.1x (113%), 2: 1.8x (90%), 4: 3.3x (82%), 8: 5.2x (65%), 16: 7.2x (45%). Best: 16 workers, 158 s, 13,574 clips/h, peak 3.3 GB, USD 0.0035 per match. Every doubling tested still added at least that much.
- PySpark, speedup (efficiency) by workers: 1: 0.9x (90%), 2: 1.7x (83%), 4: 3.0x (75%), 8: 4.5x (56%), 16: 5.5x (35%). Best: 16 workers, 204 s, 10,491 clips/h, peak 5.0 GB, USD 0.0046 per match. Every doubling tested still added at least that much.
- PySpark time / Dask time by workers: 1: 1.25, 2: 1.09, 4: 1.09, 8: 1.17, 16: 1.29.

## 25 matches (1,585 clips)
- Baseline (1 process, 1 thread): 3098 s (124 s per match), 1,842 clips/h, peak 1.3 GB, USD 0.0277 per match.
- Dask, speedup (efficiency) by workers: 4: 3.0x (75%), 8: 6.1x (77%), 16: 5.4x (34%). Best: 8 workers, 505 s, 11,307 clips/h, peak 2.9 GB, USD 0.0045 per match. Doubling beyond 8 workers adds less than 1.2x.
- PySpark, speedup (efficiency) by workers: 16: 4.1x (26%). Best: 16 workers, 758 s, 7,523 clips/h, peak 7.0 GB, USD 0.0068 per match.
- PySpark time / Dask time by workers: 16: 1.33.

