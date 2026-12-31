# V69 — Carry mass: earlier-week replay, exceptions, and impact on named rushing yard means
2026-12-27. Postgame research. No changes to production weights, rules, or live deployment.

## Scope and data integrity
Expanded full-field historical game ledger to Weeks 7–9: 43 completed games (14/14/15), 86 team-games, 1,036 observed/priced player-game records (including unranked and unpriced observed players), 1,965 archived FanDuel main means. All 86 team gross passing attempts/completions/yards reconcile; 77/86 team rush attempts and yards reconcile. Unresolved records explicitly marked. Combined with V68: 143 games and 3,169 player-game records. These are not exhaustive participation rosters: earlier weeks lack complete snap-only unpriced coverage. Four Week 16 games were still not final at the new schedule capture (TEN–LV, SF–KC, JAX–DAL, NYG–DET); ingest once official final only. Do not claim completed Week 16.

The earlier carry replay uses exact pregame trace/source commits, only teams with four prior games, and 100 earlier eligible team-games of 114 exact trace matches. W13 DAL/SEA lacked the applicable pregame board; 14 W11 team-games lack four prior games in that history. 75/100 four-game budgets reconcile exactly. 96/100 top-five rush-share sums exceeded 0.95; with V68 42/44, 138/144. Total 15 exact source runs (including six V68 runs); 30/30 archived form and injury CSV hashes matched manifest. W11 form-recency status unavailable prior to V2, not evidence of bad health. No injury match does not establish health.

Earlier runs and source commits:
- W11 44580190319 / 86a3e36d0146f13deef1456c9eeb518b4e51f7a4; 45024058278 / 8fcc0c5b465baf9a01e971dffd4a47c0d957795b
- W12 45687281991 / 8a179753b4067337f550d87e58fa87474a04f0dc; 45849141423 / cd9ab5d32dceb2489a633a63115aebc90cf10643; 46266674189 / 0086467860092a1bfdc2764a990c0b5b5dda5170
- W13 47199416095 / 5b64a0dfe21b940e9a4a44214ca9c4e55ed60d98; 47587456987 / e43e9d0bc73b8e3242e367d4c563a3b3233567fb
- W14 48620139184 / 1ff94afa4968a3b3d86c773e6912e21094f5c07e; 49117896197 / 754c7a71c0e6bf5703715f9e25dad58bb6d5d1d2
- W15–16 source lineage in V68 and team ledger.

## A. Unchanged V68 carry correction repeated
Preserve the archived analytic team rush pool P. Replace the raw/capped incompatible share estimates with coherent player share: all observed player carries from the same four completed prior team games / total team carries in those games. Explicit unassigned prior carries retained as residual rather than normalized into named players. Only named RB/FB cases with ≥3 positive prior games, four exact prior team pools, actually observed carries are eligible for the paired test. This is a retrospective chronological test, not a preregistered independent experiment or production rerun.

| Week | Named cases | Existing analytic mean absolute carry error | Same pool, reconciled share error | Closer |
|---|---:|---:|---:|---:|
| 11 | 16 | 4.99 | 3.95 | 7 |
| 12 | 40 | 6.11 | 4.24 | 28 |
| 13 | 25 | 4.95 | 5.04 | 15 |
| 14 | 33 | 5.78 | 4.21 | 25 |
| 15 | 36 | 4.95 | 3.78 | 26 |
| 16 | 13 | 6.38 | 4.32 | 9 |
| All | 163 | 5.52 | 4.23 | 110 |

Earlier 114 names: 5.60→4.37 (75 closer), volume-only 5.38, both 4.53. Overall 23.3% reduction in paired individual absolute carry error. Team volume alone is not fixed by replacing with prior four-game average (W11–14 5.99 original vs 6.86 historical; W15–16 6.97 vs 7.11). Keep team-pool forecasting separate. Week 13 deteriorated in magnitude even though 15/25 got closer. Do not disregard.

## B. Why cases worsen: opportunity volume versus allocation
For common-share projection P*s vs actual A*a, symmetric additive decomposition:
pool term (P-A)*(s+a)/2; share term (s-a)*(P+A)/2. Sum equals signed carry residual; diagnostic, not causal identification. Across 163, 60 pool-dominant and 103 share-dominant. Among 53 not improved, 14 pool/39 share. W15–16 14 worse: 4 pool/10 share. The attached named file identifies actual carries, scores at opportunity time, snap share where captured, teammates, prior windows, archived injury/form status, known pregame evidence, postgame facts and sources.

Examples:
- Hampton W15: 12/16 team carries vs projected team 24.05. Share actually rose from 61.3% to 75%; 80% snaps. Team volume contraction, not role decline. Woody Marks likewise 4/12 vs projected pool 25.23, prior share 27.5% vs actual 33.3%.
- Taylor: 82% snaps, 11 carries all trailing, Richardson eight; role retention does not guarantee a running game. Script severity unknowable pregame; QB competition was observable. https://www.colts.com/team/players-roster/jonathan-taylor/logs/2026/
- Barkley: left with stinger, 11 carries, 32% snaps. Archived form anomaly is not knowledge of that in-game injury. https://www.cbssports.com/fantasy/football/news/eagles-saquon-barkley-wont-return-saturday/
- Estime: Etienne 13, Kamara 4, Estime 5; prior 19-carry game not stable sole-lead evidence. Perine questionable hip, active, Chase Brown 13, Perine 3; no proof hip alone caused result. https://www.bengals.com/news/week-15-2026-injury-report-panthers-bengals
- Johnson W15: 23,17 carries when Walker absent, 1,1 after return, then 4 while Walker had 25. Sanders W16: 24,11 while Judkins absent, then 1 when Judkins returned (9; Sampson 8); pregame availability and depth were observable. https://www.clevelandbrowns.com/news/browns-announce-unofficial-depth-chart-for-week-16-vs-the-ravens and https://www.clevelandbrowns.com/news/browns-announce-inactives-for-week-16-vs-the-ravens
- Wright W16: Gordon led with 16, Allen 7, Wright 1; prior 9/11 in Gordon absence and own shoulder limited. Coleman, Kiner, Henry, Brooks, Mitchell also individually investigated; see 14-case file. Uncertain drivers retained as unresolved rather than fabricated.

## C. Tested blanket corrections; rejected
Archived injury/recency form flags as generic team or player gate (team reverts to original share if top-two RB/FB uncertain; player locks uncertain archived cap shares, removes exact known outs, distributes remaining coherent share/residual). 163 named cases: common share 4.23 vs team gate 5.12 vs player gate 5.24. Early 114: 4.37 vs 5.14 vs 5.35; late 49: 3.92 vs 5.08 vs 5.00. Stable 117 common 4.37 vs original 6.14; uncertain 46 common 3.89 vs original 3.96. W11 form status not available. No negative residual beyond floating point tolerance. Do not infer blanket gates from incomplete injury fields.

Generic recent-regime override: RB1/RB2 had positive carries each of last two prior games and none in oldest two; entire team switches to coherent most recent two shares. Zero observed carries is NOT confirmed absence. 13 teams flagged, 12 paired cases; 8/12 closer but absolute errors 4.20→4.33 on those cases; overall 4.233→4.243. Earlier 4.367→4.430; later 3.921→3.807. Reject generic override.

Selected returning-teammate matched-state diagnostic (posthoc, not independent test): match prior games with teammate positive observed carries and player observed. Same rule-team pool; retain denominator. Johnson 10.86→1.04 vs actual 4 (two games); Sanders 8.32→3.25 vs 1 (one, W12 absence NOT treated as an active zero); Wright 6.94→3.69 vs 1 (two); Coleman 15.19→13.58 vs 10 (two); Kiner 6.41→5.19 vs 5 (three). All closer than unconditional in selected cases, but existing model closer than matched for Johnson, Wright, Coleman. No claim of general improvement. Need full-field dated availability and opportunity roles, adequate matching sample, prospective freeze and chronological evaluation.

## D. Does the carry fix materially correct yardage?
147 out of 163 named cases had same-run FanDuel main rushing-yard model means, actual yards, no RB synthesis applied and verified ensemble weight sum. For these cases, use archived rule YPC and original archived MC weight; keep ML and State components unchanged:
shadow_ensemble = archived_model_mean + archived_MC_weight * ((common_carries - analytic_original_carries) * archived_rule_YPC).
Analytic original carry*YPC versus archived MC mean mean absolute gap 0.080 yards. Not a stochastic rerun or new predictive distribution. 16 cases lack matched qualifying archive; excluded explicitly. Actual observations used to grade only.

| Week | Named matched | Existing individual mean absolute yards error | Shadow error | Closer |
|---|---:|---:|---:|---:|
| 11 | 16 | 24.94 | 22.91 | 9 |
| 12 | 38 | 27.83 | 23.70 | 27 |
| 13 | 22 | 22.66 | 26.47 | 9 |
| 14 | 30 | 22.34 | 22.83 | 17 |
| 15 | 32 | 23.05 | 22.85 | 19 |
| 16 | 9 | 27.25 | 26.07 | 4 |
| All | 147 | 24.55 | 23.81 | 85 |

Only 3% mean reduction; opportunity improved much more than yardage. Player examples: Hubbard W14 54.9→81.8 actual 174, W16 62.4→85.2 actual 124; Johnson W13 52.8→80.0 actual –2 after Walker returned; Hubbard W13 72.3→99.6 actual 51. A good carry correction is not sufficient for correct yards. Need role-conditioned opportunity, projected opponent/game script volume and efficiency calibration, and archival evidence on lineup changes rather than assuming static YPC.

Re-read committed CSVs and recomputed weekly summary. Signed decomposition identity maximum residual 3.55e-15 carries; analytic ensemble identity 0; minimum assigned probability residual -2.22e-16 numerical roundoff. This validates arithmetic and persisted values, not full production behavior.

## E. Delivery and next decision
Research only. No production changes, no proof of positive returns, no future selections. Keep V68 common-denominator allocation as a candidate, not a promoted model. Reject blanket status gate and automatic recent-two override. Next: build historically timestamped teammate-health/role states for ALL named players, including W13–14 worsening cases, missing and excluded rows; define state matching before testing and adequate data requirements; explicitly identify backup stints versus sustainable trend, then rerun full simulation held-out chronologically. For game environments, evaluate team volume independently of share, use pregame scenarios with uncertainty, then individual conditional efficiency; do not retrospectively label actual outcome as forecast. Extend full-field receiving opportunity/route and QB opportunities and all earlier complete games; reconcile remaining W16 once final. Produce named player traces and pregame-only evidence before any promotion.

Artifact index (all under data/research/ranking_audit):
- 2026_wk07_wk09_team_game_reconciliation_v69.csv (86)
- 2026_wk07_wk09_observed_priced_player_ledger_v69.csv (1036)
- 2026_wk07_wk09_archived_fd_main_projection_grade_v69.csv (1965)
- 2026_wk11_wk14_exact_archived_rush_universe_v69.csv (1721)
- 2026_wk11_wk16_team_carry_mass_and_regime_v69.csv (144)
- 2026_wk11_wk16_named_carry_shadow_and_state_gate_v69.csv (2511)
- 2026_wk11_wk16_named_carry_error_decomposition_v69.csv (163)
- 2026_wk11_wk16_named_rushing_yards_ensemble_shadow_v69.csv (163, 147 matched)
- 2026_wk15_wk16_14_carry_counterexamples_v69.csv (14)
- 2026_wk15_wk16_returning_teammate_scenario_examples_v69.csv (5)

All rows and data availability audited as specified above; do not interpret observed/price union as every actual on-field participant. 
