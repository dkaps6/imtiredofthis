# V68 — Named role-transition forensic and carry-mass repair shadow
Date 2026-12-27. Research only; no production promotion or selection/ranking change. User independently identified Braelon Allen's progressive role and superior conversion before W16. Test his example without training to its outcome, then test unrelated named cases. Existing RB mass-budget root cause document remains binding; this work reproduces its mechanism on exact recent archival inputs rather than declaring a new root cause.

## 1. Allen/Hall: chronological evidence and what happened
Official feed named rush leaders; W13 NYJ bye. Team attempts include QB/other rushers. Pair share denominator is Allen+Hall only; different from total team share.
| Week | Allen carries/yards | Hall carries/yards | Allen pair share | Team rushes |
|--:|--:|--:|--:|--:|
|10|8/40|11/41|42.1%|23|
|11|16/75|20/86|44.4%|37|
|12|13/54|11/23|54.2%|29|
|14|16/62|11/41|59.3%|30|
|15|24/86|13/40|64.9%|40|
|16|20/105|21/65|48.8%|44|

Before W16, recent three chronological NYJ games Allen 53/202 carries/yards (3.81 YPC), Hall 35/104 (2.97 YPC); last four 69/277 (4.01 YPC) vs 55/190 (3.45). Season-current archive YPC 4.64467 vs 3.44697; last3 share 53.54% versus 35.35% of total team rushing. The official recent counts and contemporaneous sources independently support Allen as increasingly important; a permanent takeover was not established. Hall had actually returned after five games missed with a quad injury (Dec 24 NY Post); both available W16 and neither on injury report (club Friday report and official inactives). Reports ahead of kickoff: [NY Post Dec 24](https://nypost.com/2026/12/24/sports/breece-halls-confidence-not-wavering-as-jets-uncertainty-looms/), [Athlon Dec 26](https://athlonsports.com/nfl/new-york-jets/new-york-jets-braelon-allen-breece-hall-new-england-patriots-week-16), [Athlon Dec 27 11:08 ET](https://athlonsports.com/nfl/new-york-jets/new-york-jets-face-running-back-rotation-question-against-rival), [Jets W16 Friday injury report](https://www.newyorkjets.com/news/jets-injury-report-week-16-vs-patriots-friday-12-25-2026), [Jets official W16 inactives 11:30 ET](https://www.newyorkjets.com/news/jets-vs-patriots-nfl-game-inactives-12-27-2026). Coach described two backs with allocation dependent on game flow. Do not infer starter identity purely from snap share. V65 Allen note already labelled RB1 (last3 carry share 54%, season 53%, W15 61% snaps, 4.64 YPC); Hall note RB2 and RED snap decline, W15 39% snaps. Allen evidence state mixed; Hall no ordinary numeric pass/fresh role path. The analyst **observed** the trend but did not reconcile it as an explicit competing-role/model disagreement, nor diagnose the opportunity mass. Avoid hindsight claim that no pregame evidence existed. W16 actual Hall led attempts 21–20, Allen won yards due 5.25 versus 3.10 YPC, team 44 carries in shutout. Allen 18 of 20 carries with lead; Hall 19 of 21. Role trend mattered, but W16 yardage differential cannot be attributed to a workload monopoly.

## 2. Exact pregame model trace — forensic mechanism reproduced
Sunday board run 52121920620, 14:27:48 UTC pre-kickoff; source code ac6e55e3742e6edb1dff38fcc4f4094e007ebc4c; archive commit bc25bde72e8f433d6c9040df6c24f2618ac9a624. Exact replay manifest source-run and source-git matched; player_form_consensus, metrics_ready, model_rule_simulation_inputs, injuries decoded and verified raw manifest SHA-256. PlayerForm hash cbcf0a163909ecc04c88874fe94e8b45045a69cf030b25bd7deaa6808ad1bde7; rules input 4ff65e059c309a68ac0451c39c98435d085265455748177fddeb3d922d078c8a. Full roster simulation universe at same archive commit; exact rules match named rows.

| Component | Allen | Hall |
|---|---:|---:|
| Frozen depth role | RB2 | RB1 |
| Last 3 carry share | .535354 | .353535 |
| Recency-weighted current share | .530820 | .374111 |
| Blended PlayerForm rush share | .428914 | .512397 |
| Rules/Bayes share | .431525 | .428673 |
| Rules YPC | 4.435026 | 3.917081 |
| ML attempts | 15.299657 | 9.669641 |
| State attempts | 14.19575 | 14.19575 |
| MC rush yards | 31.919715 | 27.832716 |
| ML rush yards | 55.483227 | 41.257720 |
| State rush yards (zero ensemble weight) | 58.580168 | 40.494655 |
| Final rush-yard mean | 42.359429 | 33.780607 |
| Observed rush yards | 105 | 65 |

Existing RB_CARRY_SHARE_RECENCY_V2 applied to both, last 3 states labelled HEALTHY_FULL in archived model. Role reversal from recent share to blended share and subsequent compression between the two is factual; not proof every adjustment mathematically incorrect. Frozen depth label itself not proof model uses label for shares. With code at source SHA, `scripts/simulation_v2.py`: top five, RB concentration gamma 1 (not promoted), then cap at .95. NYJ full roster raw share 1.651612; top 5 1.4249868213; factor .95/1.4249868213=.6666728322. Last3 team shares cannot simply all be normalized independently because player denominators may reflect games played, not common team-games; Nwangwu current_games=0, Davis=4, and prior roles differ. Top-five raw → allocated probability:
- Allen .431525→.287686, analytic attempts 7.1713.
- Hall .428673→.285785, analytic attempts 7.1239.
- Nwangwu .298342→.198897, analytic attempts 4.9580, current games 0 in frozen input.
- Davis .167071→.111382, analytic attempts 2.7765, current games 4.
- Geno .099376→.066251, analytic attempts 1.6515.
- Residual .05.
Raw team pool = 57.970877 estimated plays × (1−.57 pass rate) = 24.927477 expected rushes (analytic approximation prior to random simulation). Allen analytic yardage 7.1713×4.4350=31.8049, within .115 of archived MC 31.9197; Hall 27.9048 vs observed MC 27.8327. Thus known upstream compression and low modeled pool reproduce the scale of MC error. Nwangwu/Davis not listed inactive, but availability is not entitlement; actual Allen+Hall consumed 41/44 carries and other players at most three. No confident individual zeros for unnamed backups. This is NOT full stochastic simulator rerun. Final yardage ensemble blends MC .556954 and ML .443046; state weight 0. It underweighted the larger ML/State indications in this case but no reweighting justified from one. W15 exact NYJ archived universe also top-5 sum 1.427697, analytic pool 24.7641 vs actual 40. Existing mass-budget defect recurs; not solved by simply increasing recency.

## 3. Historical dataset expansion
Source NFL schedule/data reconciliation for W10 14 games, W11 13, W12 16, W13 14, W14 15 = 72 completed games with 144 team rows, 1,499 observed/archived-priced player-game union rows, 2,560 FD main-market mean rows. W10 supplemental for prior windows. Combined with V67 W15 16/W16 12 = 100 games, 2,133 player-game records. W10–14 not exhaustive snap-only unpriced players because no full participation files loaded for earlier weeks; named PBP tokens and official leaders plus pre-kickoff board; no alt grading or full film/snap confirmation. Preserve unresolved categories, no DNP inference. Source parser V67, indexed boards for W10–14. 144/144 team passing att/completion/gross yards reconcile after source leader overrides; Reconciled per-week rush att+yards: W10 25/28, W11 24/26, W12 30/32, W13 28/28, W14 29/30 = 136/144. Do not claim all individual named stats exact from team reconciliation.

## 4. Candidate role-trajectory rule FAILS as automatic correction
Time-ordered exploratory test W15–16; chosen after Allen example, NYJ excluded from comparison. Select top two prior RB/FB carry totals from preceding four team games, both named with positive known carries/yards each game; flag pair share gain >=10pp recent two vs older two and rising player led both recent games. Relative to only the two players, not team. 18/56 team-games qualified, 38 prior absence or unresolved excluded; 16 non-NYJ eligible (15 known both-positive target). Five non-NYJ flags; 4 known targets; rising player won carries in 3/4, but recent two-share estimate closer than prior-four in 0/4; one flagged Chase Brown inactive known at kickoff, no target pair grade. Non-NYJ 15 resolved: prior-four share error 12.28pp, recent-two 13.76pp, last game 13.48pp. Triggered 4 resolved: 10.55pp vs 18.20pp. Do not promote threshold. NYJ W15 flag would detect rise (43.64→56.86%, then observed 64.86%); W16 flag 48.33→62.5%, actual 48.78%. It detects a pregame disagreement, not guaranteed continuing gain.
Named rush-yard shadow (no market/price objective): 101 historical FD-priced RB/FB cases identified via prior known position; 57 had four positive-known prior games and observed actual, 53 non-NYJ. PRISM closer/lower error comparison of PRISM vs simple four-game mean (pool × pooled share × pooled efficiency), vs prior-four team pool × recent-two share × prior-four efficiency: non-NYJ mean absolute individual yard residual 24.89 vs 25.28 vs 26.35; four-game mean closer in 22/53, recent-sharing in 17/53. W15 31 non-NYJ and W16 22. No global override supported.

## 5. More promising actionable repair: common-team-game denominator and conserve opportunity mass
Exact W15 archive source runs and commits matched against main board and replay manifest for each actual team: 50060332687/73484296ac09047ebf852265c4a83c20b70c5f93; 50500956145/69939c34a78bd4fba8df050c4546dbcae750b098; 50632743548/8f3cca26072dcac27889a9ebf820bba36fa83b9e; 50652785273/1ce3b545a080dd0aeebec8edfa8cab0f6b400a03; 50859291915/3a58908db31dc287cee48401c552d9b02bf3540b. W16 exact morning Sunday universe 52121920620, 12 completed teams matched; six holiday teams/games already final but from different runs not captured here. 44 team rows, 790 universe rows. 42/44 top-five sums exceeded .95 (W15 31/32, W16 11/12).

Pre-game ablation using strictly prior four team games, sum known observed rushing counts over same team-game denominator. Only fully reconciled prior team attempt budgets, preserve nonmatched/prior-only identities as residual. No claim missing prior opportunity = injury or zero future participation. Do not force unavailable future players to zero; health/return/substitution investigation is next. 35/44 teams met strict full-budget gate (27 W15, 8 W16), 49 RB/FB named cases with >=3 positive prior games and known observed current carries. Actual involvement is used only to evaluate, not feature generation; selection for evaluability may bias results. All rows retained. Analytical baseline uses exact archived top-5 capped probabilities × archived team pool; with gamma neutral. Four comparisons:
| Analytic treatment | W15 (36 named cases) absolute carry error | W16 (13) | Combined (49) |
|---|---:|---:|---:|
| Existing raw rule pool + capped allocations | 4.95 | 6.38 | 5.33 |
| Prior-four team pool + existing allocation | 4.56 | 6.03 | 4.95 |
| Existing pool + coherent prior-four allocation | 3.78 | 4.32 | 3.92 |
| Prior-four pool + coherent prior-four allocation | 3.82 | 4.23 | 3.93 |

Coherent allocation with unchanged pool closer in 35/49 (26/36 W15, 9/13 W16), mean absolute residual down 26.4%. Full historical pool+allocation closer 35/49 (25/36 and 10/13). Isolating team volume alone closer in 34/49 but less overall improvement. On all 44 team-games, team pool mean absolute residual 6.97 archived rule vs 7.11 prior team mean; no universal replacement. The key is individual examples not aggregate optimization: Charbonnet W15 expected 6.52 carries vs same-pool coherent 14.44 vs observed15; Cook 13.26→17.47 vs20; Hubbard W16 9.94→19.15 vs27; Jaylen Warren W16 7.31→13.88 vs13. Counterexamples: Jaylen Wright W16 3.41→6.94 vs1; Raheim Sanders 4.22→8.32 vs1; W15 Derrick Henry 9.60→14.95 vs10. These errors demand individual-state, teammate and opponent investigation rather than selecting only success cases. NYJ W16 full common-share reconciliation blocked by one prior count budget/identity mismatch, though Allen/Hall individual official counts known; do not artificially qualify NYJ case. W15 full common share valid: Allen expected6.38→11.03 vs24, Hall7.67→11.03 vs13. V68 is not a promoted recipe or validation of yardage forecasts, and is not full simulation rerun. Retain unchanged PRISM, make this explicit additional research baseline; next identify the 14 worsened/tied cases, validate pregame role and health, enforce team mass and starter/backup availability with full roster, and run strictly-prior out-of-sample replay against exact production including calibration and individual-player outcomes. Separate game-dependent opportunity pools, don't automatically promote previous-game volume or fixed recent weights.

## 6. Artifacts
All under data/research/ranking_audit/:
- 2026_wk10_wk14_team_game_reconciliation_v68.csv (144)
- 2026_wk10_wk14_observed_priced_player_ledger_v68.csv (1499)
- 2026_wk10_wk14_archived_fd_main_projection_grade_v68.csv (2560)
- 2026_wk15_wk16_role_transition_pair_benchmark_v68.csv (18)
- 2026_wk15_wk16_role_transition_pair_exclusions_v68.csv (38)
- 2026_wk15_wk16_named_rb_recent_share_shadow_v68.csv (101)
- 2026_wk15_wk16_team_rush_mass_ablation_v68.csv (44)
- 2026_wk15_wk16_named_player_carry_mass_ablation_v68.csv (790)
- 2026_wk10_wk16_NYJ_Allen_Hall_trajectory_v68.csv (12)
- 2026_wk15_wk16_exact_archived_rush_universe_v68.csv (790)
Research replay script scripts/research/prism_role_and_carry_mass_replay_v68.js, commit f1557522680caf76a5165d787f64d011d0f42a49. Imported exported `run` and tested against serialized CSV input (18 pairs, 38 exclusions, 44 team, 790 named universe rows, 49 evaluable). CLI wrapper not separately run; reproducibility requires archived files in repo. No production modifications.
