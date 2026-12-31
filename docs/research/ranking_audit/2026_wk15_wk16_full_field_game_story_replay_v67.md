# V67 — Weeks 15–16 full-field game-story replay (2026-12-27)

## Scope and cutoff
Operator-directed retrospective research: understand how every game unfolded and every named offensive player was affected, including previously excluded/unpriced players; derive testable pregame evidence without hindsight leakage. Preserve existing production PRISM and frozen rules. Source schedule snapshot ~4:47 PM ET Dec 27: all 16 Week 15 games and 12 final Week 16 games; TEN–LV and SF–KC live then, JAX–DAL and NYG–DET later. Those four are **not graded** here. No future information, picks, assumed sportsbook settlements, or production score changes. This is the first full-field statistical replay, not complete film, coverage or individual health adjudication.

## Durable data and methods
Source: NFL game results/play-by-play, reported team statistics and named leaders through the NFL games data source; game IDs retained in the data. Pregame archive `data/market_track_record/boards/2026_wk15.csv`, `2026_wk16.csv`; game odds archive `data/market_track_record/game_odds/2026_wk15.csv`, `2026_wk16.csv`; alternate quote archives under `data/market_track_record/alt_props/` (including split portions, duplicate refreshes). Exact duplicate quote key event/book/market/player/side/line/fetched_at; strictly pre-kickoff prices only; no implication these were closing prices or identical to individual operator snapshot. For example TB–ATL weekly archive spread -3 vs V66 -3.5. Secondary snap sources: [Week 15 FantasyIQ](https://thefantasyiq.com/nfl/snap-counts/week/15/) (PFR/nflverse-based; team/opponent checked), [Week 16 FootballStatLab](https://footballstatlab.com/snap-counts) (only first six games available at capture). [Tre Harris inactive](https://www.chargers.com/news/49ers-week-15-inactives); [Zonovan/Bam Knight identity](https://www.azcardinals.com/news/zonovan-knight-having-a-bam-good-time-in-cardinals-backfield). W16 Chase Brown and Colbie Young inactive from earlier archived evidence. Replay parser `scripts/research/prism_game_story_replay_v67.js` is research-only, not production; parser/builder executed during analysis, standalone CLI not separately validated.

All data paths below relative to `data/research/ranking_audit/`.
- `2026_wk15_wk16_all_completed_team_stat_reconciliation_v67.csv` — 56 teams; actual team play counts, reconciliations and source IDs.
- `2026_wk15_wk16_named_player_opportunity_ledger_v67.csv` — 634 player-game records (357 W15, 277 W16).
- `2026_wk15_wk16_archived_fd_main_projection_grade_v67.csv` — 1,026 distinct archived FanDuel main-market means, 1,001 actuals known (562/571 W15, 439/455 W16).
- `2026_wk15_wk16_game_state_play_mix_replay_v67.csv` — 56 team rows, observed lead/tie/trail play mix.
- `2026_wk15_wk16_individual_opportunity_change_attribution_v67.csv` — 201 matched positive-opportunity same-player/same-team cases (24 pass, 64 rush, 113 receive).
- `2026_wk15_wk16_zero_opportunity_transitions_v67.csv` — 47 separately handled transitions.
- `2026_wk15_wk16_qb_projection_component_attribution_v67.csv` — 56 QB game rows with archived component inputs.
- `2026_wk16_prism_vs_previous_game_baseline_v67.csv` — 412 same-team player/market comparisons.
- `2026_wk15_wk16_secondary_snap_facts_v67.csv` — 495 facts (349 W15 all teams, 146 W16 first six games).
- `2026_wk16_prior_week_pregame_team_rush_mix_benchmark_v67.csv` — 24 W16 team holdout comparisons.
- `2026_wk15_wk16_archived_alt_player_market_coverage_v67.csv` — 1,046 grouped player-market cases; 25,296 unique archived quotes across books, 24,702 matched actual, 594 unresolved; FanDuel 8,609 quotes, 8,422 known. Repeated lines/prices are not independent observations.
- `2026_wk15_wk16_unresolved_pbp_alias_collision_v67.csv` — retained ATL B.Robinson collision W15; official leader split carries/yards, target attribution unresolved.

## Reconciliation and inclusion
634 named skill-player/game union records = 450 historically priced plus 184 not priced. All 91 V65 early named players included. 540 observed offensive opportunity; 69 positive snaps without recorded opportunity; 3 verified inactive; 10 explicit zero snaps but inactive status unconfirmed; 10 no observed opportunity and snaps unavailable; 2 alias collision. Nine abbreviated observed tokens remain unexpanded. Offensive participants without a touch/target are represented when snap data available; full special-teams/defensive roster is outside this offensive opportunity scope. W16 Sunday snap/route completeness not yet established; never conflate absence of a named play with inactivity or a sportsbook void. Do not fill the 25 missing main-market actuals with zero.

56/56 team gross passing yards and receiving yards/receptions reconcile after official named leader overrides; 54/56 rush total matches, GB and NYG W15 retained kneel/yard discrepancies (-3,+11). 55/56 team play-type description counts match team rush+pass attempts. Twelve team target totals have attribution residuals; named targets treated as lower bounds where necessary unless independently reported. V66 correction: McBride's 7 named targets are a minimum (ARI two unassigned attributions), not verified exact; 2 catches/22 yards reconciled. Hollins absence of opportunity recorded, participation still unresolved. Exact individual stats not all independently official merely because team totals reconcile.

## Measured finding 1: score state and play mix are related, but favorite is not script
Observed described rushing share (not causal, postgame only):
| Weekly cohort | Leading | Tied | Trailing | Leading 8+ | Trailing 8+ |
|---|---:|---:|---:|---:|---:|
| W15 | 54.3% | 47.3% | 37.1% | 55.2% | 32.3% |
| W16 completed | 53.5% | 49.1% | 37.8% | 61.6% | 32.6% |
21/25 team-games with >=5 described plays each while ahead and behind had higher rush mix ahead (12/14 W15, 9/11 W16). However favorites led at halftime in only 7/16 W15 (1 tie, 8 trail), vs 10/12 W16 (1 tie, 1 trail). W15 favorites won 8, tied 1, lost 7; W16 11/12 won. Sign of spread is not observed state.

Strict time-ordered benchmark: W15 neutral 44.98%, favorite 45.32%, underdog 44.63%; use these fixed rates to estimate W16 teams' realized total rush share, without using W16 state. 24 teams: neutral absolute error 8.88 percentage points; favorite/underdog history 8.70pp (18/24 closer, improvement only 0.17pp); same team's prior-game rush mix 13.51pp (7/24 closer than neutral). This is an exploratory chronological test, not a preregistered independent replication. Pregame reconstruction rule: no deterministic spread-to-volume allocation or previous-game rush mix extrapolation; record and preserve distinct neutral/lead/trail scenarios conditional on named-player allocation and conversion. Do not input actual score state. Test calibrated scenario weights on strictly earlier weeks before any production promotion. The observed scenario rates are research benchmarks, not fitted player projections.

## Measured finding 2: player share and team opportunities must be separated
Exact symmetric Shapley identity on matched positive-opportunity pairs: yards = team opportunity pool × individual share × conversion. Each factor's contribution to week-to-week change is its average marginal effect over all six factor order permutations. Actual inputs are retrospective; exact arithmetic attribution is not proof of cause and cannot serve as pregame inputs. Largest absolute term in 201 cases: team pool 38, player share 52, efficiency 111. On 112 changes of at least 20 yards: pool 25, share 28, efficiency 59. Zero transitions tracked separately; playing state must be resolved first.

Named examples (yard changes; rounded contributions):
| Player | Prior→current | Team pool | Individual share | Conversion |
|---|---:|---:|---:|---:|
| Brian Robinson rush | 36→29 | -49.9 | +38.8 | +4.1 |
| Sean Tucker rush | 93→125 | +33.1 | +5.6 | -6.7 |
| Hunter Henry receive | 40→17 | -27.2 | +8.9 | -4.7 |
| Derrick Henry rush | 40→24 | +18.5 | +0.4 | -34.9 |
| Bryce Young pass | 340→172 | +15.7 | +8.2 | -192.0 |
| Caleb Douglas receive | 26→180 | +86.3 | +140.1 | -72.3 |
| Samaje Perine rush | 5→137 | +21.5 | +55.7 | +54.8 |
| Emanuel Wilson rush | 49→113 | +24.7 | +51.0 | -11.8 |
| Chuba Hubbard rush | 100→124 | +18.7 | +20.6 | -15.3 |

Robinson: 11/36 carries (30.6%) to 8/10 (80%); share INCREASED as team pool collapsed. Do not label this role decline. Perine: 3→20 rushes, 19→44 snaps, Chase Brown inactive before kickoff: a real pregame-known opportunity mechanism to test, not an implied exact 137-yard prediction. Douglas: previous 1 target for 26 yards; lower YPT despite large yardage increase; volume/share expansion explains why prior efficiency should not be extrapolated. Derrick Henry: neither pool nor share drove largest decline.

69 positive-snap players with no recorded opportunity. Demario Vele in W15 62 snaps (91%) and 0 named targets, 0 receiving yards (team targets reconciled), despite participation; Shavers 16, Cuevas 12 and Gipson 5 snaps also without recorded opportunity. Snaps establish presence, not target entitlement. Require sources for route participation and actual role before drawing target-demand conclusions. Preserve existing mandatory anomaly gate (injury, early exit, role/state, quarterback change, health uncertain).

## Measured finding 3: retain PRISM as baseline; isolate QB component gaps
On 412 comparable named-player markets with W15 observed actual and W16 archived PRISM mean, PRISM closer to realized W16 than previous-game value in 252 cases; last-game actual closer in 160. Breakdown PRISM/prior: rush yards 35/28, receptions 92/54, receiving yards 94/52, pass yards 13/9, rush+rec 18/17. QB rush included diagnostically only where present, not a change in allowed markets. This isn't proof of an edge: a paired error comparison, not probabilistic calibration, and not powered for each player.

QB archive attribution: using A0 projected attempts, E0 projected yards/attempt, A1 actual attempts, E1 actual YPA, and P archived mean, the exact decomposition of A1E1−P is volume (A1−A0)(E0+E1)/2 + efficiency (E1−E0)(A0+A1)/2 + synthesis gap A0E0−P. 53 of 56 rows have >=80% team attempt share (a participation proxy, not health); largest absolute component volume 22, conversion 25, synthesis gap 6. Young: A0 31, A1 34; E0 7.10, E1 5.06; +18.1 volume, −66.2 conversion, −25.7 synthesis gap = −73.8. DeVito: 27.5→13 attempts, 6.82→3.77 YPA; −76.7 volume, −61.7 conversion, −40.1 synthesis gap = −178.5. A synthesis gap may be intentional adjustments and is not by itself a bug; trace provenance before attributing all error to game environment.

## Measured finding 4: excluded names matter
97 known-actual early-week16 unranked pass/receiving/rushing projection comparisons. Examples, mean→actual (yards): DeVito 227.5→49, Douglas 38.9→180, Tucker 33.2→125, Spencer Rattler 216.3→293, Justice Hill 27.4→102, Garrett Wilson 51.5→126, Will Howard 182.3→116, Braelon Allen 42.4→105, Chuba Hubbard 62.4→124, Jordyn Tyson 25.7→86. Both directions retained. These are diagnostic cases, not claims that retrospective outcomes were knowable or that omitted thresholds had value. For each, replay prior role and market-specific opportunity, game timeline, and contemporaneous teammate/QB availability to establish knowability. Don't mine only the largest underprojections; include all negative errors and no-opportunity cases.

## Actionable research process changes NOW (no production promotion)
1. Preserve every priced and observed offensive player in the postgame ledger; keep excluded and unpriced alongside selected. Mark inactive, active/no opportunity, unresolved, alias collision separately. Quarantine unresolved counts rather than force zero or infer DNP.
2. Split every named player yardage anomaly into team opportunity, individual share, conversion. For zero transitions label role/participation first; evidence from snaps alone is insufficient. Don't call a shrinking pool a role loss.
3. Pregame reconstruction records plausible score-state scenarios separately, team pool ranges and player entitlement separately, and conversion independently. Favorite or prior-game volume alone is insufficient. Actual outcome state and actual future role cannot enter predictors.
4. Preserve PRISM baseline and explicit independent football evidence; isolate attempt/efficiency/synthesis adjustment disagreement for QB. Test whether candidate corrections improve named-player projections with earlier weeks held out; don't overwrite production on two-week exploration.
5. Make missing-source flags (routes, matchup/coverage, injuries/partial game, weather, play attribution) explicit per player, not generic "verified." Check full official gamebooks and sources for all remaining anomalous players. Early original board ranking remains separate from complete field; no ranking change without frozen pregame evidence and a chronological withheld validation.
6. Next: complete 4 remaining W16 games after final; refresh W16 snap facts and individual health/route/coverage evidence. Then build same per-game/player tables W12–14, train scenario features with only data available before each kickoff; test role/pool/efficiency explanations on subsequent games versus unchanged baseline. Log each named case's documented pregame signal vs postgame-only evidence and whether it could reasonably resolve the uncertainty. No claim that results can be made certain.

## Boundary
This is a substantive data and diagnostic research milestone. No wagering outcome prediction or production sizing/ranking change. Full coverage of final games as of cutoff, not yet all W16; no claim complete individual film review; secondary sources and ambiguous tokens flagged. No profit or guaranteed outcome claims.
