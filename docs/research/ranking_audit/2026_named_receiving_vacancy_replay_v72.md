# V72 — Official full-field receiving targets and named teammate vacancy replay (2026-12-28)
Research only. No production model/selection/ranking changes. Parent V71. User wants actionable pregame identification of player opportunity, not hindsight narratives or a preset number of selected players.

## Data and reconciliation
Scope: 89 completed W11–16 games (13,16,14,15,16,15), 178 team-games; exclude still-unfinished NYG–DET. Independently locate official NFL gamebooks and extract final individual PASS RECEIVING rows plus Not Active, Substitutions and Did Not Play where extractable. 178/178 receiving target totals and gross receiving/pass yard totals equal frozen team totals (5,400 targets, 40,631 gross receiving yards). Retain 1,419 table rows (1,418 positive targets; Goff DET W12 one zero-target receiving-yards row from official table). All 89 inactive lists present, 1,103 all-position inactive tokens; 4,379 substitution and 229 DNP tokens extracted; substitution/DNP completeness not independently audited. Exact source URLs per record. Separate raw tokens from full-name ledger. Join to archived roster and historical names by team/week and normalized abbreviation with collision abstention; 3,192 records, 3,126 unique-full-name records, 56 token-only and 10 collision rows. States: 1,419 recorded receiving-table, 369 inactive, 899 participant (offense vs special teams unresolved), 148 active DNP, 357 roster-only unknown. No inactive-target conflict. Starter-token recognition is heuristic, can misclassify when fragmented lineup snippet includes prose; not a verified starter, route, snap or health fact. Verified receiving-zero assigned only to identified participant/DNP; roster-only remains unknown. Pregame archived roster flag is required for primary grade. Official inactive classification recorded in gamebook is pregame administrative designation, but retrospective book itself is not timestamped as a pregame snapshot; NFL Sunday/club inactive reports corroborate major examples below. Missing IR status, unannounced late changes, role/health and route tracking remain unresolved. In particular ATL Bijan vs Brian Robinson tokens collide; Bijan's W16 absence is independently known, but historical mass is not assigned to him in primary replay. ATL 25.2% identified vacancy is lower-bound identifiable named mass, not full missing role.

## Fixed replay, time firewall
Evaluate W14–16 only, using immediate preceding three completed team-games from W11–16; current official inactive list only for availability, never current outcomes to estimate share/pool. Historical mass = player recorded targets / sum prior team targets; own expected team pool = mean of same three games. Primary material trigger = matched named current gamebook-inactive mass >=10% of prior team targets AND at least one absent player recorded targets in >=2 prior games. Three alternatives: unchanged prior target share; proportional redistribution of inactive mass over remaining historical share (including unknown residual); same-position allocation of vacated WR/TE/RB/FB mass (FB grouped with RB). Current inactive zero in both alternatives at trigger; nontrigger retains unchanged historical baseline. Each of 19 triggers conserves complete observed historical share mass to floating tolerance. Neither assumes that new players have positive historical share. Primary grade: matched full name, >=2 positive prior games, current exact target or participant/DNP zero, WR/TE/RB/FB, archived current roster indication. Current observed participation used only for grade eligibility; this is a selected retrospective subset, not a fully prospective test. Sensitivity: actual pool diagnostic uses outcomes solely after grade. 92 team cases, 10 insufficient history, 63 no material trigger, 19 triggered; 53/82 adequate-history teams with some known vacancy (60/92 across all cases including insufficient history). 1,708 player rows, 118 trigger graded, 456 nontrigger graded; 69 unresolved identity, 174 current inactive, 161 one prior positive only, 501 no prior targets, 192 insufficient prior, 20 unresolved current participation, 17 current roster unconfirmed. Zero-target current players with heuristic participant states may be misclassified; do not equate observed participation with offensive snaps. No mapping to prop lines, profitability, or production PRISM error.

## Measured result
Mean absolute target-count error (lower better):
| Cohort | N | Unchanged | Proportional | Same position |
|---|---:|---:|---:|---:|
| All trigger | 118 | 1.8418 | 2.0069 | 2.1148 |
| W14 | 49 | 1.6735 | 1.9076 | 2.0518 |
| W15 | 19 | 2.1404 | 2.3516 | 2.4577 |
| W16 | 50 | 1.8933 | 1.9732 | 2.0463 |
| WR | 56 | 2.2679 | 2.3548 | 2.6248 |
| TE | 33 | 1.6970 | 2.0566 | 1.7809 |
| RB | 28 | 1.1905 | 1.2834 | 1.5281 |
| FB | 1 | 1.0000 | 1.1463 | 1.0000 |

Proportional 54/118 closer, same-position 18/118 closer (strict tolerance 1e-10). Absolute share error 6.0240 -> 6.0114 -> 6.5093 percentage points. Actual-pool-only diagnostic 1.7269 -> 1.7202 -> 1.8689 target error (not predictor). Trigger teams actual pool expanded 8, contracted 10, unchanged 1; historical pool error 6.4737 targets. Mean unknown surviving current participation mass 3.12%, unresolved historical identity 1.06% across trigger teams. Reject automatic proportional and position vacancy boosts; no positive evidence for generic availability-induced mass expansion. A target vacancy is a constraint, not a beneficiary forecast.

| Wk | Team | Identified current inactive names | Prior target mass | Prior team pool | Actual pool |
|---|---|---|---:|---:|---:|
| 14 | TB | Chris Godwin Jr. | 15.8% | 33.7 | 43 |
| 14 | WAS | Antonio Williams | 16.9% | 29.7 | 17 |
| 14 | CHI | Colston Loveland; D'Andre Swift | 16.0% | 31.3 | 23 |
| 14 | MIA | Ollie Gordon II | 12.5% | 32.0 | 39 |
| 14 | DET | Jahmyr Gibbs | 16.5% | 30.3 | 33 |
| 14 | LAC | Tre Harris; Kimani Vidal | 24.4% | 26.0 | 25 |
| 14 | JAX | Parker Washington; Chris Rodriguez Jr.; CJ Williams | 19.5% | 37.7 | 26 |
| 15 | LAC | Tre Harris; Kimani Vidal | 18.3% | 27.3 | 42 |
| 15 | PHI | Darius Cooper; Dallas Goedert | 14.6% | 27.3 | 26 |
| 15 | LV | Jack Bech | 12.8% | 31.3 | 22 |
| 16 | HOU | Tank Dell; Marlin Klein | 15.7% | 42.3 | 25 |
| 16 | PHI | Darius Cooper; Will Shipley; Grant Calcaterra | 15.4% | 26.0 | 24 |
| 16 | SEA | Zach Charbonnet | 10.0% | 20.0 | 23 |
| 16 | WAS | Treylon Burks | 11.8% | 22.7 | 18 |
| 16 | ATL | Drake London; Austin Hooper | 25.2% | 38.3 | 30 |
| 16 | TEN | Carnell Tate | 23.5% | 32.7 | 34 |
| 16 | LV | Michael Mayer | 20.3% | 26.3 | 32 |
| 16 | SF | Mike Evans; Deebo Samuel Sr. | 31.2% | 31.0 | 31 |
| 16 | PIT | Pat Freiermuth | 16.5% | 30.3 | 33 |

## Named examples and pregame evidence
- SF W16, Mike Evans and Deebo Samuel ruled out: 29/93 identifiable targets missing, actual team pool 31 exactly prior mean. Demarcus Robinson 0.67 historical target baseline -> 0.97 proportional / 1.68 position vs 9/74; Keenan Allen 4.33 -> 6.30 / 10.95 vs 8/79; Kittle 5.00 -> 7.27 / 5.00 vs 4/27. McCaffrey 6.33 -> 9.20 / 6.33 vs 7. Opportunity moved unevenly, route substitution needs validation.
- TEN W16, Carnell Tate inactive 23/98 (23.5%). Ridley 1.00 -> 1.31 / 1.62 vs 9/101; Restrepo 7.33 -> 9.58 / 11.89 vs 9/30; Helm 6.00 -> 7.84 / 6.00 vs 4/7. Conversion and route/role separate. No pregame proof here of Ridley target count.
- LV W16, Michael Mayer inactive 16/79 (20.3%); Bowers 5.67 -> 7.11 / 10.20 vs 9/99; Jeanty 5.67 -> 7.11 / 5.67 vs 7/56; Tucker 3.67 -> 4.60 / 3.67 vs 2/8. Ian Thomas 8/65, prior 3 targets in one positive game, archive roster missing; outside strict sample, retained as an especially important missed new-role case. Had 1.00 historical mean but same-position only 1.80. Direct replacement cannot be assumed from previous volume.
- ATL W16 London/Hooper inactive; additionally Bijan Robinson independently listed inactive, unresolved prior B.Robinson collisions; known mass 29/115 lower bound. Team pool fell 38.33 to 30. Pitts 7.00 -> 9.36 / 8.46 vs 6; Dotson 3.67 -> 4.90 / 6.25 vs 7. Need named personnel ID and same-QB context. Not valid to attribute to London alone.
- TB W14 Chris Godwin inactive 16/101; team pool rose 33.67 ->43. Ted Hurst 5.33 ->6.34/7.23 vs9; Egbuka 7 ->8.32/9.49 vs6; Otton 5 ->5.94/5 vs9. Same position cannot explain cross-position reallocation.
Official books source per row; examples: https://static.www.nfl.com/image/upload/v1798446328/gamecenter/ac9e442c-4feb-11f1-abca-2c54536568a9.pdf (TEN–LV); https://static.www.nfl.com/gamecenter/ac9e473f-4feb-11f1-abca-2c54536568a9.pdf (SF–KC); https://static.www.nfl.com/image/upload/v1798405991/gamecenter/ac7f7b15-4feb-11f1-abca-2c54536568a9.pdf (TB–ATL); official NFL W16 inactive report https://www.nfl.com/news/nfl-week-16-inactives-players-ruled-out-sunday-2026-season (Tate, Mayer, Evans, Samuel, London, Bijan, Hooper); official W14 inactive report https://www.nfl.com/news/nfl-week-14-inactives-players-ruled-out-sunday-2026-season (Godwin). Article is corroboration; not independently preserved exact publication time. NFL injury policy (historical 2017) https://operations.nfl.com/media/2683/2017-nfl-injury-report-policy.pdf describes pregame inactive list.

## Conditional-history attempt and next action
For each of 118 primary trigger cases take largest identified inactive target source as focal. Only earlier games with named recipient participating and focal explicitly inactive or participating count. Require >=2 prior focal-absent AND >=2 prior focal-present games, target shares use corresponding prior team totals. 0/118 qualified. All 118 rows retained with explicit prior absent/present weeks, no imputation. 94 have no absent example; 17 have one; 7 have two but only one present example. W7–10 expansion has NOT been executed for this availability test. Next: extend official target and ID-matched inactive history to W7–10 then earlier if needed; use all same-team earlier games for fixed W14–16 group, not cherry-picked beneficiaries. Resolve collisions using actual GSIS player ID/jersey; separately source same-day depth, route and personnel availability, same-QB, alignment, and directly substituted snap/route opportunities. Retain game script vs player-share vs conversion separation and V69 RB and V70/V71 QB diagnostics. Use chronological held-out later games; never use postgame route or final share as pregame input. 0 qualifying conditional cases is not proof of absence of effects, only evidence against automatic extrapolation and inadequate sample for this identity-specific test.

## Artifacts and reproducibility
- `data/research/ranking_audit/2026_wk11_wk16_official_receiving_team_reconciliation_v72.csv`
- `data/research/ranking_audit/2026_wk11_wk16_named_vacancy_team_replay_v72.csv`
- `data/research/ranking_audit/2026_wk11_wk16_named_vacancy_player_replay_v72.csv`
- `data/research/ranking_audit/2026_wk11_wk16_matched_absence_cohort_v72.csv`
- `scripts/research/prism_named_vacancy_replay_v72.js`
- `data/research/ranking_audit/2026_wk11_wk13_official_named_target_availability_ledger_v72.csv`
- `data/research/ranking_audit/2026_wk14_wk16_official_named_target_availability_ledger_v72.csv`
- `data/research/ranking_audit/2026_wk11_wk16_gamebook_participation_tokens_v72.csv`
All eight files and displaced V71 handoff retrieved after commit and byte-identical. Numeric inputs (two split player ledgers) decoded and exported evaluate() reproduces three outputs byte-for-byte; CLI wrapper not separately executed. Script reconstructs replay from archived numeric input, not web extraction. No active-model changes or claims of profitability. Threshold is research choice, not frozen production rule.