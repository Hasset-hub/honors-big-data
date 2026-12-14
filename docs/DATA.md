# Data: SoccerReplay-1988

SoccerReplay-1988 has 1,988 matches from six competitions, 2017-18 to 2023-24, shared under an NDA.
Its official split is 1,488 train, 250 valid and 250 test matches. Nothing from it is committed here;
`data/` is git-ignored.

Profiled on 2026-11-27 from the copies on this machine.

## What is on this machine

| What | Where | Status |
|---|---|---|
| Annotation JSONs, train (1,488) and valid (250) | `data/annotations/{train,valid}/<league>/<match>/*.json` | Copied from `C:\Users\tsega\Downloads\train.zip` and `valid.zip` (94 MB unpacked) |
| Annotation JSONs, test (250) | none | Not on disk. The public Google Drive copy refused downloads on 2026-11-27 (permission change or quota). The Hugging Face repo `Homie0609/SoccerReplay-1988` is gated and needs `HF_TOKEN`. |
| Match videos | `C:\Users\tsega\Soccer\data\videos\<match>\<slug>_{1,2}.mkv` | **One match only** (Arsenal 0-2 Chelsea, 2021-08-22, 1.2 GB). The rest are on the dataset's password-protected Dropbox link. `Soccer/` already has a working downloader and a refresh token (`Soccer/tmp_dbx/`). |
| DINOv2 embeddings, 1 match | `C:\Users\tsega\Soccer\features\temporal_dinov2-base\` | 65 events × 60 frames × 768, from the one local match. The 30- and 65-match feature sets were made on the professor's GPU server and are not on this machine. |
| Extracted frames, 1 match | `C:\Users\tsega\Soccer\results_by_label_epl_2021_2022\` | 3,831 JPEGs. Old layout (pre leak-fix), do not reuse for results. |

## Layout

```
data/annotations/
  train/<league>_<season>/<match_id>/<date>_<Home>_<score>_<Away>_<hash>.json
  valid/...
```

- `<league>_<season>`, for example `england_epl_2021-2022`. Competitions: `england_epl`,
  `europe_champions-league`, `france_league-1`, `germany_bundesliga`, `italy_serie-a`, `spain_laliga`.
- `<match_id>`, for example `2021-08-22_arsenal-fc-chelsea-fc-premier-league-2021-2022`. Exactly one JSON per match folder.
- Videos (`Soccer` layout): `<videos>/<match_id>/<slug>_1.mkv` and `_2.mkv`, one file per half.

### Matches that must be dropped

These folders are in the train zip but are wrong (from `Soccer/configs/excluded_matches.csv`):

| League | Match folder | Reason |
|---|---|---|
| europe_champions-league_2018-2019 | 2018-11-27_aek-fc-afc-ajax-champions-league | Duplicate of the `-2018-2019` folder |
| europe_champions-league_2022-2023 | 2023-03-08_bayern-munchen-paris-saint-germain-champions-league-2022-2023 | JSON belongs to Bayern v Barcelona, 2022-09-13 |
| italy_serie-a_2022-2023 | 2023-05-22_empoli-fc-juventus-fc-serie-a-2022-2023 | JSON belongs to Napoli v Inter, 2023-05-21 |

That leaves 1,735 usable matches (train 1,485, valid 250).

## Matches by competition and season (train + valid)

| Competition | 17-18 | 18-19 | 19-20 | 20-21 | 21-22 | 22-23 | 23-24 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| england_epl | 53 | 87 | 77 | 81 | 57 | 102 | 24 | 481 |
| europe_champions-league | 31 | 74 | 56 | 63 | 73 | 81 | 31 | 409 |
| italy_serie-a | 30 | 52 | 60 | 42 | 55 | 62 | 15 | 316 |
| germany_bundesliga | 15 | 38 | 35 | 43 | 33 | 40 | 13 | 217 |
| spain_laliga | 21 | 6 | 20 | 40 | 53 | 48 | 17 | 205 |
| france_league-1 | 6 | 18 | 15 | 10 | 20 | 32 | 9 | 110 |
| **All** | 156 | 275 | 263 | 279 | 291 | 365 | 109 | 1,738 |

The match counts are themselves skewed: the EPL has 4.4× as many matches as Ligue 1, and La Liga 2018-19 has only 6.
Per-league event rates should be normalised per match.

## JSON schema

Every file has the same four top-level keys.

### `match_info` (one object)

| Field | Example | Notes |
|---|---|---|
| `timestamp` | `"2021-08-22 23:30:00"` | Kick-off date and time |
| `score` | `"0 - 2"` | Final score, home first |
| `home_team`, `away_team` | `"Arsenal"`, `"Chelsea"` | |
| `home_formation`, `away_formation` | `"4 - 2 - 3 - 1"` | |
| `venue` | `"Emirates Stadium (London)"` | Useful as a confound for the representation analysis |
| `capacity` | `"60 704"` | String with a space as thousands separator |
| `attendance` | `"58 729"` | Empty in 18.8% of matches (COVID seasons) |

### `referee_data`, `players_data`

Referee name and country; line-ups, substitutes, missing players and coaches for both teams, with
player ratings, roles and market values. Not needed for this project.

### `comments` (list, 41 to 138 per match, median 74)

Each comment is one commentary line with an event label. There are 131,281 comments across 1,738 matches.

| Field | Values | Notes |
|---|---|---|
| `half` | `0`, `1`, `2` (int; some exports store a string) | `0` = pre-match text with no timestamp (7,015 comments) |
| `time_stamp` | `"MM:SS"`, or `""` for `half = 0` | **Restarts at 00:00 in each half.** Values past 45:00 are stoppage time (max 59:xx in the 1st half, 60:xx in the 2nd). No `"45+2:30"` form appears in these files, though the `Soccer` parser accepts it. |
| `comments_type` | 26 values, below | The event label. 158 are empty. |
| `comments_text` | free text | Commentary with player and team names |
| `comments_text_anonymized` | free text | Names replaced by placeholders |

Match minute for phase analysis = `MM + SS/60` in the 1st half and `45 + MM + SS/60` in the 2nd. A
15-minute window must keep stoppage time separate (for example 45+ and 90+), or the last window of
each half absorbs it.

### Event labels (`comments_type`, all halves, train + valid)

| Label | Count | | Label | Count |
|---|---:|---|---|---:|
| corner | 17,690 | | injury | 3,373 |
| clearance | 16,732 | | show added time ⁿ | 3,107 |
| substitution | 12,641 | | free kick | 1,769 |
| foul with no card | 12,354 | | ball out of play | 1,472 |
| shot off target | 9,692 | | var | 1,309 |
| yellow card | 7,028 | | foul lead to penalty | 893 |
| lead to corner | 6,890 | | penalty | 411 |
| goal | 6,390 | | red card | 349 |
| start of half game | 6,329 | | throw in | 272 |
| statistics and summary ⁿ | 5,651 | | *(empty)* ʲ | 158 |
| saved by goal-keeper | 5,194 | | second yellow card ᵐ | 146 |
| ball possession | 3,941 | | wcl-icon-settings-info-rounded ʲ | 92 |
| off side | 3,882 | | | |
| end of half game | 3,516 | | | |

ⁿ non-visual (broadcast graphics), ʲ junk (scraper artefacts), ᵐ merged into `red card`. This
follows the main project's frozen label rules in `Soccer/configs/pipeline.yaml`. Use the same rules
so the two projects' numbers are comparable.

The largest-to-smallest ratio among the visual labels kept is corner : throw in = 65:1, which
already shows the class imbalance.

## Videos

Measured on the one local match:

| Property | Value |
|---|---|
| Container / codec | MKV, HEVC (H.265) |
| Resolution | 1024 × 576 |
| Frame rate | 25 fps nominal; some files have a variable frame rate, so select frames by timestamp, not by index (`Soccer/docs/leak_audit.md`, B19) |
| Length | 47-49 min per half (about 71,000-73,000 frames) |
| Size | about 600 MB per half, 1.2 GB per match |

HEVC decoding is CPU-heavy, which is what makes the extraction worth distributing.

## Main-project manifests worth reusing

`C:\Users\tsega\Soccer\configs\` has match lists with league and split:
`games.csv` (30 EPL 2021-22), `games_epl2122.csv` (65), `games_all1722.csv` (1,449 matches, 2017-22,
all six competitions). The benchmark subset should be drawn from these so the embeddings can be
compared with the main project's.
