# Alt window test, floor + football logic: preregistration V1 (2026-12-02)

Written and committed **before any result was looked at.**

## The question (the operator's rule 25 caveat)

When the model has a player under his main line, the card may not take his alt OVER (rule 25).
The operator's caveat: a rung well below the main line can still be a good bet, because the
player can land between the rung and the line.

The window exception stays closed until a measure is shown to find the window bets that pay. His
standard for that measure: "Geting a floor is important but we cant just rely on the floor, we
have to use fotball logic when evelauating plahs like we have been doing too. Its the layer of
importance that validates what our math says too."

## Data

- Every graded FanDuel alt OVER from 2026 weeks 9-12
  (`data/market_track_record/graded/wk09_12_2026_alt_over_vs_model_side_v1.csv`), joined to the
  model's side on the same player's main line, the game and the team.
- Each week's FanDuel spread comes from `data/market_track_record/game_odds/`.
- **Floor and role use only weeks before the bet's week** (nflverse 2026 weekly stats and snap
  counts).

## The layers, fixed now

| layer | kind | definition |
|---|---|---|
| **FLOOR** | math | This season, strictly prior: at least 5 games, cleared the rung in at least 80% of them, and in at least 4 of the last 5. A game counts if he took an offensive snap; a snapped game with no stat row counts as 0. |
| **ROLE** | football | Average offensive snap share in his last 3 games is at least 50% (QBs exempt), and his most recent game is at least 85% of the 3 games before it (no fresh drop: the Brown and Hall lesson). |
| **SCRIPT** | football | RB rushing: his team favored or within 1.5. Receptions and receiving yards: his team not favored by more than 3 (catches come when a team throws). Passing yards: not favored by more than 6.5. QB rushing and rush+rec yards: no condition (the Nov 22 study found the spread does not predict QB rushing). |
| **MODEL** | rule 25 | Model projection at or above the main line (agreeing). Its absence is the conflict, the window being tested. |

## Combinations scored (all fixed now)

| id | combination |
|---|---|
| A | every alt over (baseline) |
| B | FLOOR |
| C | FLOOR + ROLE |
| D | FLOOR + ROLE + SCRIPT ("floor + football logic") |
| **E** | **D, conflict only (model under the main line): the window candidate** |
| F | D, agreeing only |
| G | FLOOR alone, conflict only (the operator's "can't just rely on the floor") |

Each is reported pooled, by week, by position and market, and in the shortlist price band
(-150 to -400).

## What would open the window exception

**E must meet all of these:**
- positive ROI pooled;
- positive in at least 3 of the 4 weeks;
- at least 40 bets.

Even then it opens only after it **also holds forward on weeks 13 and later**, graded the same
way and tracked in `data/research/alt_window_forward/`. If E fails here, the exception stays
closed, and the layers are not re-tuned on these same weeks.

**Script:** `scripts/research/alt_window_floor_football_v1.py`.
