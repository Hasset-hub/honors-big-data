# Representation analysis (embeddings_n50.parquet)

3285 clips from 50 matches, 20 event labels, facebook/dinov2-base mean-pooled over 8 frames.

## Nearest neighbours (k = 10)
- raw: same event 17.4% (random 8.8%), same match 62.1% (random 2.0%); among other-match neighbours, same event 17.5% (random 8.8%; defined for 80% of clips). Kappa event 0.09, match 0.61.
- match_centred: same event 19.3% (random 8.8%), same match 12.9% (random 2.0%); among other-match neighbours, same event 19.1% (random 8.8%; defined for 100% of clips). Kappa event 0.11, match 0.11.

## Clustering (Spark MLlib)
- raw / kmeans_k20_events: NMI event 0.106 vs match 0.246; ARI event 0.034 vs match 0.061; purity event 0.24 (shuffled 0.17), match 0.13 (shuffled 0.05); 20 clusters
- raw / bisecting_kmeans_k20_events: NMI event 0.112 vs match 0.176; ARI event 0.028 vs match 0.031; purity event 0.24 (shuffled 0.17), match 0.10 (shuffled 0.05); 20 clusters
- raw / kmeans_k50_matches: NMI event 0.128 vs match 0.386; ARI event 0.019 vs match 0.118; purity event 0.26 (shuffled 0.18), match 0.25 (shuffled 0.07); 50 clusters
- match_centred / kmeans_k20_events: NMI event 0.120 vs match 0.054; ARI event 0.038 vs match 0.001; purity event 0.26 (shuffled 0.17), match 0.05 (shuffled 0.05); 20 clusters
- match_centred / bisecting_kmeans_k20_events: NMI event 0.118 vs match 0.052; ARI event 0.032 vs match 0.002; purity event 0.26 (shuffled 0.17), match 0.05 (shuffled 0.05); 20 clusters
- match_centred / kmeans_k50_matches: NMI event 0.151 vs match 0.125; ARI event 0.030 vs match 0.004; purity event 0.28 (shuffled 0.18), match 0.08 (shuffled 0.07); 50 clusters
