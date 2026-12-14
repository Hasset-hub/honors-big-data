# Confusion analysis: key numbers

The main project's test predictions: 26,016 predictions = 3 models x 10 runs (5 cross-validation folds x 2 seeds) over 65 EPL 2021-22 test matches (4,336 test events; the folds' test matches do not overlap).

## Models (mean +/- sd over runs)
- BiLSTM over frame embeddings (`sequence`): accuracy 0.463 +/- 0.015, macro-F1 0.318 +/- 0.018
- visual + annotation features, MLP (`multimodal`): accuracy 0.382 +/- 0.012, macro-F1 0.269 +/- 0.021
- mean-pooled DINOv2, MLP (`pooled`): accuracy 0.371 +/- 0.021, macro-F1 0.239 +/- 0.017

## Most confused (true -> predicted), BiLSTM over frame embeddings
Share of the true class's events; classes with at least 30 test events; 'runs' = in how many of the 10 runs the pair is in that run's top 10.
1. lead_to_corner -> corner: 44% (5.0% of all errors; 10/10 runs)
2. ball_possession -> clearance: 43% (2.8% of all errors; 9/10 runs)
3. saved_by_goal-keeper -> clearance: 36% (3.0% of all errors; 10/10 runs)
4. free_kick -> corner: 33% (0.9% of all errors; 6/10 runs)
5. ball_out_of_play -> shot_off_target: 33% (0.8% of all errors; 6/10 runs)
6. off_side -> clearance: 31% (1.6% of all errors; 6/10 runs)
7. ball_out_of_play -> clearance: 25% (0.6% of all errors; 4/10 runs)
8. var -> yellow_card: 24% (0.7% of all errors; 4/10 runs)
9. yellow_card -> foul_with_no_card: 24% (2.3% of all errors; 5/10 runs)
10. saved_by_goal-keeper -> shot_off_target: 23% (1.9% of all errors; 4/10 runs)

In the top 10 of all 3 models: lead_to_corner -> corner (44%, 51%, 61%); free_kick -> corner (33%, 43%, 45%); ball_possession -> clearance (43%, 32%, 31%); saved_by_goal-keeper -> clearance (36%, 35%, 36%); off_side -> clearance (31%, 36%, 33%); ball_out_of_play -> clearance (25%, 33%, 30%).

Most confused unordered pairs (both directions, share of the two classes' events): corner / lead_to_corner 18%; foul_with_no_card / yellow_card 15%; clearance / foul_with_no_card 14%; clearance / shot_off_target 14%; corner / shot_off_target 11%.

## Link to class imbalance
- BiLSTM over frame embeddings: Spearman(recall, class share) = 0.73 (p=0.00016); 65% of errors predict a more common class than the true one (uniform-guess baseline 29%).
- visual + annotation features, MLP: Spearman(recall, class share) = 0.75 (p=9.7e-05); 63% of errors predict a more common class than the true one (uniform-guess baseline 28%).
- mean-pooled DINOv2, MLP: Spearman(recall, class share) = 0.74 (p=0.00014); 66% of errors predict a more common class than the true one (uniform-guess baseline 29%).
- BiLSTM over frame embeddings: most over-predicted classes (predicted share / true share): clearance 1.31x, corner 1.26x, shot_off_target 1.25x.
- Classes with at least 30 test events that it almost never gets right (recall < 5%): ball_out_of_play (53 events).
