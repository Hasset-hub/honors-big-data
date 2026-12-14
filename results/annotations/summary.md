# Annotation analysis: key numbers

1,735 matches, 123,130 timestamped events (duplicates and pre-match comments removed).
21 visual classes kept (118,405 events); 4 labels dropped (4,725 events): unknown (junk, 158), wcl-icon-settings-info-rounded (junk, 92), show_added_time (non_visual, 3,007), statistics_and_summary (non_visual, 1,468).

## Imbalance
- Largest/smallest class: 65x (corner vs throw_in); largest/median: 4.5x.
- The top 3 classes hold 39% of events. Normalised entropy 0.87; the distribution is as spread as 14.2 equally common classes (of 21). Gini 0.49.
- Rarest classes: throw_in 271, penalty 410, red_card 490, foul_lead_to_penalty 883, var 1,281.
- Per competition, largest/smallest: england_epl 58x, europe_champions-league 72x, france_league-1 82x, germany_bundesliga 94x, italy_serie-a 61x, spain_laliga 74x.

## Variation across competitions and seasons
- Visual events per match: france_league-1 65.3, germany_bundesliga 66.2, italy_serie-a 66.4, spain_laliga 66.8, england_epl 67.0, europe_champions-league 73.8.
- Association of label mix with grouping (Cramer's V; 0 = identical mix): competition 0.043 (p=4e-167), season 0.044 (p=6e-217), league 0.039 (p=0).
- Most over-represented (label, competition, share vs overall): ball_possession in france_league-1 1.43x; red_card in france_league-1 1.35x; red_card in italy_serie-a 1.34x.
- Most under-represented: red_card in england_epl 0.65x; ball_out_of_play in italy_serie-a 0.71x; red_card in germany_bundesliga 0.76x.

## Match phase
- Visual events per match by window: 0-15 10.5, 15-30 9.4, 30-45 9.3, 45+ 2.3, 45-60 11.1, 60-75 10.9, 75-90 10.7, 90+ 4.0.
- Labels most concentrated in the 2nd half: substitution 96%, red_card 68%, yellow_card 65%, penalty 58%; least: ball_out_of_play 41%, ball_possession 40%, throw_in 39%.

## Weighting (train split; mean weight per training event = 1)
- Inverse frequency gives the rarest class 20.9 and the commonest 0.32 (ratio 65x); inverse sqrt narrows that to 8.1x; effective-number (beta=0.999) to 4.9x.
