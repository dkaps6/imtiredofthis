# CURRENT NFL RESEARCH HANDOFF — READ FIRST

## TOP CHECKPOINT — 2026-12-28 — CHRONOLOGICAL NAMED ROUTE FORECAST AND ROLE-EPOCH REPLAY (V77; POSTGAME RESEARCH ONLY)

[Full V77 measured report, named football cases, evidence, method and next task](docs/research/ranking_audit/2026_wk14_wk16_chronological_named_route_forecasts_v77.md), commit a1537f271610fa3c2a450e0d7099420da2a63d8e. [Exact displaced V76 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V76_2026-12-28.md), commit 9e55ff88f2cbc1019b3580af41b9dd2df8ce1023; archive blob equal 4bccf6ef9c043aaaccecbff870fff8023cf55bb9. User direction: individual player, offensive system, defense, opportunities; actionable, not more speculation, no production or betting changes.

**Actual acquisition:** W14/W15 62/62 team sections, 762 new provider player-game rows (364/398), 580 official target/valid vendor route pairs (288/292). Five team mismatches excluded (DET/HOU W14; CHI/NO/ARI W15), no imputation. Combined V76/77 2,343 rows/1,562 pairs. W16 full comparable route table unavailable from searched sources; official targets from V72 for 30 teams/15 games, NYG–DET not in completed archive. PFF named role evidence not merged as route counts. Historic publication dates, no immutable source version.

**Measured strictly prior numerical replay:** 1,431 frozen WR/TE/RB/FB cases over 92 team-events using archived roster/QB fields and prior known names (W11 onward). 700 eligible last-two actual team game pairs, 731 insufficient. Frozen commit 7b4b43c9a0dbe7722fd4079f4ea8a534df3ffbf0 read back before outcome join. Last-two team dropbacks × route share × TPRR algebraically equals two-game target mean, no predictive improvement from factorization alone. Fixed alternatives: long >=3 of prior4 rate; same-QB >=2 proxy 90% QB snap match; 50/50 own history/opponent-faced prior dropbacks; combined. 1,472 full audit rows incl41 official outcome-only; 618 conditional known archived-roster target grades, 292 named team-player identities (206/222/190 W14/15/16); not blind/prospective, no health-state gate closure, current inactives not used for freeze, archived roster timestamp/coverage incomplete. Paired long rate n493 1.8012→1.7941 (231 closer/242 worse); same-QB n313 1.6965→1.7042 (83 closer/106 worse); opponent n471 1.7994→1.7828; combined n380 1.8276→1.7774 (194 closer/177 worse/9 ties). 124 repeat combined names, 32 consistently improve/14 consistently worsen/78 mixed or tied. No promotion. 383 strict W14–15 route decompositions, dominant rate239/participation76/dropbacks68. Among171 past route-share changes >=10pp, 47 continued,124 reversed next game (adjacent-change regression caveat, no automatic trend). Forecast/grade byte reproduced from serialized inputs, all eight artifacts verified exact, decomposition separate in-memory computation.

**Football case findings:** MIN Addison returned 21→34→43 routes W13–15; Felton21→5→4, official W14 injury report no designation after FP; access changed before targets. CAR Tremble W14–15 7 targets each while Waller absent, W16 Waller out but Tremble3/0 vs McMillan15/117 Coker9/38; PFF describes sustained duties but target redistribution; actual W16 routes unknown. TEN Restrepo routes14→33→40 W13–15, W16 9/30; Tate out before game, PFF describes W15 injury transition Ridley full-time X / Ayomanor Z / Restrepo slot; Ridley W16 9/101 vs prior baseline1.5, long combined1.10; prior role contaminated old target rate, actual alignment pregame chronology not yet fully corroborated. GB Savion Williams targets3/1/5/6/8 W12–16, dated Dec23 club receiver development/QB trust, PFF 11p role; W16 8/105, long rate dilutes emerging role. DEN Pat Bryant 6/9/11 targets W14–16, role rotation corroborated after game, opponent causal mechanism not yet established. KC Josh Downs routes13/11/21/26/12 W11–15, target rate drops after W13, W16 pregame concerns over role and slot matchup, actual3 targets; combined6.22 worse than recent3.5. SEA Kupp7 vs Shaheed0 targets on 17 vs20 routes W15, not interchangeable. **Correct V76 narrative mislabels:** W13 Downs KC not IND, Likely NYG not BAL; numerical records correct. Explicit 13 source records in V77 ledger, not exhaustive film or all anomaly resolutions.

**Artifacts:** data/research/ranking_audit/2026_wk14_wk15_route_provider_team_sources_v77.csv; 2026_wk14_wk15_route_target_reconciliation_v77.csv; 2026_wk14_wk16_chronological_route_forecasts_frozen_v77.csv; 2026_wk14_wk16_route_forecast_outcomes_v77.csv; 2026_wk14_wk16_route_forecast_paired_summary_v77.csv; 2026_wk14_wk15_named_route_error_decomposition_v77.csv; 2026_wk14_wk16_named_route_state_evidence_v77.csv in same directory; scripts/research/prism_chronological_route_forecast_v77.js.

**NEXT:** build named role-epoch ledger using actual prior role, injury/return, vacancy, formation and down-specific deployment evidence with phase/timestamps and state gate; distinguish route access from target entitlement. Test fixed, strictly prior role-state windows within actual comparable named QB/personnel/formation and against static baselines; all names and nonselected cases; no automatic adjustments, source-blocked coverage explicit. Obtain actual W16 comparable routes when available and complete NYG–DET if archived final; pursue source-qualified player-level coverage/concepts, not aDOT proxy, and retain unresolved 60 V75 flags. Maintain RB mass and QB environment lines, no production or rank changes.

## HISTORIC CHECKPOINT — 2026-12-28 — FULL-FIELD NAMED ROUTE PARTICIPATION / TARGET ENTITLEMENT REPLAY (V76; POSTGAME RESEARCH ONLY)

[Full V76 report, named player comparisons, source scope and next task](docs/research/ranking_audit/2026_wk13_named_route_opportunity_mechanisms_v76.md), commit a4c828c16d5135a29dcd8ae8c85d63a6c79f0651. [Exact displaced V75 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V75_2026-12-28.md), commit 8b8ef03f1567b88d5d01aeb531d92e207da3d789; archive blob identical to former root bb4dea573ef95fb1b8a4020bb5ac221e03b2875d. User direction: understand relationship of named player, offensive system, opposing defense and specific opportunities; convert box-score narrative into verified mechanisms. Do not reinvent production, change frozen rules or promote retrospective findings to forecasts.

**Actual acquisition and replay:** W9–13 128 RotoWire team-event tables, 1,581 named player-game rows, 982 exact official target / vendor usable-route pairs. W11–13 V72 official named and team targets (DET W12 mismatch blocked), W9–10 V73 unique token evidence. Source provider routes/snap denominators not independently charted; do not mix with official snap totals. Full-field 515 identity rows (all 509 V75 plus six provider-only). 189 strict target comparisons latest two actual team games (87 WR,58 TE,41 RB,3 FB); 100 prior unverified, 164 absent current provider row (not necessarily inactive), 62 current target/route unverified. Three-factor Shapley identity: targets = team dropbacks × routes/dropbacks × targets/routes; dominant absolute component 117 rate, 39 route share, 33 team dropbacks. Residual max 1.78e-15. All 60 V75 flagged dimensions retained (31 target, 26 rush, three pass); 30 strict target flags (24 rate, five participation, one dropbacks), Jameson Williams blocked. Rush/pass flags use receiving context only, not causal evidence. Numerical comparison does not establish full healthy game, causal mechanism, or predictive advantage.

**Named discoveries:** CAR McMillan 26→34 routes and 28.85→29.41% TPRR (7.5→10 targets predominantly team dropbacks); Tremble 20→25 routes and 7.5→20% TPRR (1.5→5, mostly rate); Coker 25.5→37 routes but 27.45→13.51% TPRR (7→5). Pregame named pressure-beater concept, postgame actual blitz/game pressure and short passing corroborated, exact RPO target counts unverified. DAL Pickens 30.16→17.24% TPRR, Lamb near-flat rate but lower route share, Flournoy more routes and rate yet prior seven-target game; pregame slant prescription and actual low aDOT not proof of specific slant counts. MIN Jefferson 33.33→47.5% TPRR, Hockenson 26→12.9% despite more routes, Felton lost both; film examples and separation evidence corroborate opportunities, not exhaustive coverage or Addison causal attribution. KC Johnson vacancy vs Walker return, WAS Daniels partial-game injury, ARI Josh Johnson pregame starter transition, TEN Dike out + Restrepo slot evidence, DEN Sutton competing explanations, PIT Dowdle reported partial game, TB Irving competition context, HOU Montgomery availability are separate source-coded state cases. No automatic promotion. 23 qualitative records, explicit phase and limits; many flags still context unresolved.

**Files (all seven exact read-back on main):** data/research/ranking_audit/2026_wk09_wk13_route_provider_team_sources_v76.csv; 2026_wk09_wk13_route_provider_player_rows_v76.csv; 2026_wk09_wk13_route_target_reconciliation_v76.csv; 2026_wk13_full_field_route_mechanism_replay_v76.csv; 2026_wk13_anomaly_route_overlay_v76.csv; 2026_wk13_route_concept_state_evidence_v76.csv in same directory; scripts/research/prism_route_mechanism_replay_v76.js. Exact report references are above. Numeric execution in memory, not separately rerun from checkout; no production change.

**NEXT:** extend full-field route/opportunity component replays to W14–16 out-of-time chronological freezes with strictly prior named role/QB/health states; compare component forecasts to prior static player-share and state-conditioned alternatives on every source-qualified player, not selected subset. Prior postgame knowledge limits blind claims; freeze hypotheses before outcome join. Seek actual concept-tagged coverage/formation by player; if inaccessible, keep explicit source blocked, no proxy promotion. Resolve remaining 60 anomaly dimensions with actual injury/participation/rotation source corroboration, retaining exact named trace; assess player-specific repeatability and opportunity, not aggregate position score optimization. Retain V75/earlier methodology and frozen production rules.

## HISTORIC CHECKPOINT — 2026-12-28 — WHOLE-SLATE PREGAME FOOTBALL MECHANISMS AND NAMED OPPORTUNITY DECOMPOSITION (V75; POSTGAME RESEARCH ONLY)

[Full V75 report, actual named cases, source scope, actionable evidence schema and next task](docs/research/ranking_audit/2026_wk13_pregame_football_mechanisms_v75.md), commit 0c67b1535040416039e1da5cd210922317389ff7; [exact V74 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V74_2026-12-28.md), commit 4f9baba42c4170150337c33b5307fbd103429763. Fixed Week 13 historical full slate (14 games/28 offenses), including regular non-vacancy matchup/deployment hypotheses. 66 opened source records, 54 dated; 63 coded named/team claims across 28 teams, including context/prescriptions, not 63 forecasts. Frozen source registry and claims commits c8b3ef29ddb16be07e5048ca4a0062f1cbd1f478, 41abbf0ec5130d268ff5ce2397ce3691411e7b12 before outcome join. Not truly blind/prospective; source/date gaps explicit, no article-version assurance. V72 official receiving, V68 named exact carry/pass/team budgets. 509 identity records, 1,527 dimension rows; 198 strict comparisons across159 named pairs (131 targets: 66 WR/36 TE/29 RB; 49 rush; 18 QB pass). Prior W11–12 only, both team games and two positive named counts; no missing→zero. 19 count/share direction contradictions (10 target,7 rush,2 QB pass). Pool effect dominates 31/131 target,14/49 carry,16/18 pass. 60 anomaly-dimension flags,56 distinct names require player-state gate; 330 comparison rows lack two team games, 528 lack two named positive prior counts, 379 current metric unverified,59 inactive/DNP,33 identity unresolved. No claim every named player fully researched. Symmetric exact count=team opportunity pool × named share; separate yards=opportunity × conversion, residual <4e-15 count. Route/snaps lacking, no automatic causal inference. Raw pass/rush mix excludes sacks, not neutral-script calls.

Key named evidence: Chuba Hubbard 26→11 carries despite 83.9→84.6% share; CAR team carries31→13, all11 trailing, pool -15.16 vs share +0.16; Hampton18→16 despite 57.1→72.7% share; team31.5→22, yard decline largely efficiency. Gordon13.5→7, 65.9→38.9% share, pool -1.31/share -5.19, no second-half carries, other backs involved; MIA rush MIX rises while absolute attempt pool shrinks. Cook15 > source W4 anchor12 but below recent27, both share and pool fell; no workload uplift. Swift possible receiving role due Loveland absence failed (5→1 targets, already elevated prior); Coleman elevated workload proxy corroborated (2.5→3, share6.8→13.0%, smaller team pool; W12 had4). CAR named RPO options McMillan7.5→10 targets mainly pool, Tremble1.5→5 mainly share, route attribution unverified. DAL proposed quick-slant answer no guarantee: Pickens9.5→5, share31.1→18.5%. Jefferson11→19 targets, share31.0→48.7%, named Cousins context, play-action mechanism unverified. Otton5.5→4 targets while share rose, yards34→58 conversion. Burrow29.5→46 attempts driven by team pool; Goff32→29 despite weak opponent pass defense. Bijan one-prior sensitivity 27→15 carries despite share71.1→75%, team38→20; receiving B.Robinson collision remains unassigned. Six QB start claims primary passer actual proxy, 2 observed RB lead/tie; 2 conditional rush mix claims one up/one down; Klare snap claim ungraded. No positive-EV, ranking, or production promotion.

Adopt as research schema ONLY: named role/participation, team opportunity pool, player share, conversion, source-qualified mechanism and uncertainty separately; investigate flagged anomalies before using them as trajectory. Repeat alongside existing role/availability and game-script process. Next action: obtain strictly-prior source-valid route/formation/play-concept evidence for CAR RPO (McMillan/Tremble vs Coker/Waller), DAL slants (Pickens/Lamb vs Flournoy), MIN Cousins/Jefferson vs Addison/Hockenson; compare named alternatives, same/different opponent concepts across historical games and pregame dates; test whether anticipated concept occurred and affected targets per route. When no source exists mark unverified rather than inventing. Reconcile 56 flagged names across Week13, extend strictly-prior receiving comparator beyond W11–12 to avoid bye gaps, then independent chronological replay. Preserve user instruction that every player's specific circumstances matter; do not add a blanket funnel, rerank, or adjust production. V75 JS and five CSVs byte-matched main after replay; exact report and inputs listed in report.

## HISTORIC CHECKPOINT — 2026-12-28 — PREGAME NAMED REPLACEMENT ROLE EVIDENCE ACROSS FIXED VACANCIES (V74; POSTGAME RESEARCH ONLY)

[Full V74 measured report, named game examples, scope, cautions, seven artifacts](docs/research/ranking_audit/2026_pregame_named_role_evidence_v74.md), commit b6e8429a918731b44587d8d0112ec18601298690; [exact displaced V73 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V73_2026-12-28.md), commit d4312f8d8ce5ff18d752804197b8035932a35b83. User wants actionable individual usage/game environment understanding, not endless roadmaps, no automatic adjustments. Fixed all 19 V72 material receiving-vacancy team-events W14–16. Official injury/inactive + role queries and date-bounded independent searches; 247 result index rows, 67 coded groups/113 rows incl95 named mentions, 78 unique event-player names (74 timestamp-qualified across17 of19, 4 time-uncertain-only), 22 directional receiving role/target-up names across8 events. Retain all 352 V72 trigger rows +4 external source names (PHI Ezukanma twice, Carson Steele, ATL Brian Robinson Jr.), full field356. Frozen source ledger committed 157daf2990a6530d6bd750071a283099fc9140dd before numeric join; retrospective retrieval knew V73 examples, not prospective. Date-only same-day sources excluded from primary; article edits unavailable; Review-Journal search-index text dated but direct open blocked; no claim no other reporting existed. Separate direct coach, club writer, independent reporting, depth-only, conditional, return, QB, rush lead/committee, snap expansion and receiving-role/target signal. Never count a depth addition as target increase.

Fixed V72 primary118: 17 directional role/target rows across6 team-events, 12 share-up/10 count-up, +6.724pp/+1.529 targets mean; 7 explicit target-up subset5 share-up/3 count-up. Same-event unmentioned22, 14 share-up/10 count-up +0.846pp/+0.136; strict actual evidence 20 unmentioned14 share-up (70%) vs directional12/17 (70.6%), +1.373pp/+0.317. All 17 directional strict incl Covey zero with5 snaps. Larger magnitude but weak directional discrimination. Unweighted six-event mean share delta gap+5.747pp, small clustered sample. Exclude known TEN/SF, directional9 7 share-up/5 count-up +5.964pp/+0.630 vs unmentioned18 13/9 +1.310pp/+0.241. Expanded >=1 positive prior+strict current20 14 share-up/11 count-up; beyond primary 5 names fully kept incl Thornton inactive, Benson uncertain offense. No promotion.

Key cases: MIA coach Jeff Hafley named practiced committee Wright/Allen/Carlos Washington, official 9/15/0 carries (Wright listed starter, Allen led), 3/2/1 targets. CHI Monangai/Ahmed/Johnson 21/4/0 carries; Monangai 33.3→67.7% share. DET Vaki-led projected group, return Pacheco15 carries vs Vaki7, Saylors1; Vaki started and increased share but did not lead. SEA club expected Wilson lead, Mixon depth (24/7/0 incl Velus Jones; Wilson 33.7→64.9% carry share, target share fell). ATL Brian Robinson 8/29 of team10 (80% share, pool collapse; receiving alias remains unresolved), named Dotson7/Branch5/Blair2/Pitts6 targets, pool38.33→30, Daniel Jones31/31 attempts. WAS Quinn reported hopes for Williams more snaps, 23/44%→46/79%, targets6 vs 1.67 recorded baseline; Diggs1. SF four names expected increased pass role; all four W15→W16 snap share increased (prior W15 affected by injury), Allen8/Robinson9 targets up; Watkins1/Kittle4 down, team31 unchanged. TEN Ridley9/Ayomanor6/Restrepo9/Helm4/Osborn0; role-specific breadth not numerical certainty. LV W16 Ian Thomas depth chart known, 8 targets vs1 prior, no explicit target increase claim. PIT Washington3/Tonyan2, Metcalf11 and Roman Wilson3 unmentioned. JAX Meyers and Cameron shares rose, Cameron count fell with pool collapse. PHI Stowers51 snaps/5 targets, Covey5/0, Moore37/2; W16 McKee26/26 attempts, Goedert return, Dillon four targets but prior sparse. LV W15 three named conditional replacement candidates no recorded target, one inactive. Twelve official named carry rows verified against 3 gamebooks; snaps not routes; no full route/coverage source.

Next directive: freeze named pregame role registry on distinct chronological earlier and/or truly prospective full slate, include no-vacancy teams and every player, source gaps, named/unmentioned and negative cases; match target vs rush vs snap vs QB claim to correct metric with source-valid actual offense participation and route/personnel history. Evaluate event-level held-out utility versus frozen recent share/count and PRISM only after adequate sample, without future actual data in predictors; no automatic boost. Continue W1–6 and missing older books as needed, NYG–DET once final; keep V69 carry mass and V70/V71 passing diagnostics intact. All seven V74 artifacts verified byte exact, exported replay regenerated all three outcome files exact; CLI not separately executed. No production changes or live ranking changes.

## HISTORIC CHECKPOINT — 2026-12-28 — EXTENDED MATCHED RECEIVING PERSONNEL HISTORY (V73; POSTGAME RESEARCH ONLY)

[Measured V73 report, exact named evidence, method and nine artifacts](docs/research/ranking_audit/2026_matched_receiving_personnel_history_v73.md), commit c6b3235d08de2ecc8f45ca1a9dd53959e0c129e7, corrected QB observation count eeea49f7ea8ed547b817c3ce4d6eaac5d4a060c0; [exact displaced V72 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V72_2026-12-28.md), commit ca733fdddd3e196943bb67526482981157e164df. User wants actionable pregame individual gameplan and role evaluation, not more roadmaps or outcome-fitting. Fixed 118 V72 recipient/focal cases and original baseline. 15 teams, 40 unique W7–10 games involving them (not total 57-game league slate); 38 official gamebooks, 80 team cases, 72 exact archive budgets, 3 internally reconciled one-target book/older archive difference (TEN W7,MIA W8,CHI W9), 5 unresolved incl W7 LAR–LV and KC–SEA books unavailable, DAL W10 row budget malformed (SF exact). 48/50 focus team-games qualified. 575 receiving rows, 469 inactive tokens, 842 strictly prior paired evidence entries, 118 cases. Early historical full-name linkage uses unique team alias w/ collision abstention, explicit offensive receiving/carry/pass/snap observation or explicit inactive; late receiver/snap evidence strict, V72 compatibility secondary. 14/118 at least 2 each absent/present (all 14 remain exact-only), 104 insufficient, 15 compatible incl weaker participant. Current grade inherited V72, 3 current zero-target participants offense unknown; positive-only sensitivity retained. Three correlated team-events, not independent holdout. Recent3 / pooled same-history / absent-conditioned target abs error 1.0714/1.4922/1.8486; closer4/14 vs each. Positive current targets11 0.9697/1.4731/1.7362. JAX5 1.00/1.739/1.597, TEN4 1.75/1.102/1.265, SF5 .60/1.557/2.567. 11 historical boosts, 3 reductions; only 6/14 actual direction matched. 27 actual QB observations diagnostic, same-QB removes SF W12 Mac Jones (actual current QB only for postgame diagnostic); all-out+same-QB 9 cases recent1.111 vs1.951, SF .60 vs2.50. No automatic boost and no production changes.

Named cases: JAX Meyers focal Washington absent 34.3% vs20.3% present (12.93 predicted vs12 actual with volume/share compensating); team report Dec14 Washington/Rodriguez/CJ Williams out, Tuten returns and Dobbins newly signed, no full-configuration prior matches. TEN Tate-out Ayomanor19.7%vs13.6% ->6.45 vs6; Helm and Bellinger overestimated; Ridley one strict absent example (W8 3 targets), actual9/101, Restrepo9/30. Dated Titans Dec24 club writer preview explicitly named Ridley/Ayomanor/Restrepo/possible Osborn/Helm; 9/6/9/0/4 actual targets, 28/34 combined, not quantified prospectively; exact article edit lineage unknown, Dec25 injury report corroborates. SF Kittle Evans-out28.9%vs16.9% ->8.96 vs4; both Evans/Samuel out with Purdy8.5vs4 despite 52/56 snaps, no route causal claim. Demarcus Robinson only one prior absence (W9 4/23, prior two present1 each), Allen one W10 (7/28); actual9/8. Friday SF report Evans/Samuel/Puni out, rest Allen/McCaffrey returned. Date/source URLs in report. Useful specific corroborating pregame role evidence, not numerical promotion.

Next priority: fixed full 19 V72 trigger events, build pregame timestamped named replacement/role-evidence ledger (include all source-mentioned players, missing articles, nonbeneficiaries; separate coach/club injury/beat writer source authority), compare prospectively knowable opportunity signals to outcomes without cherry-picking; obtain actual offensive snaps/route/formation usage where source valid, resolve role/health/identity and opponent/volume. W1–6 extension for unresolved pairs and two W7 book repair if needed, NYG–DET when final. Retain V69 RB and V70/V71 QB and passing diagnostics. No new model/production/live ranking changes. Nine artifacts and exact prior archive byte verified, exported replay reproduced two outputs byte-identical; other diagnostics archived, CLI not separately run. No claims of guaranteed results or profitability.

## HISTORIC CHECKPOINT — 2026-12-28 — OFFICIAL FULL-FIELD RECEIVING AVAILABILITY AND NAMED VACANCY REPLAY (V72; POSTGAME RESEARCH ONLY)

[Full measured V72 report, eight artifact paths, sources, method, caveats](docs/research/ranking_audit/2026_named_receiving_vacancy_replay_v72.md), commit 91743ab50a8bdbc0fc6b8e952a1ac882188d406a, denominator clarification commit 7d16eab4968810d7e9639df1c32b3f123d674cb6; [exact displaced V71 handoff](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V71_2026-12-28.md), commit 2a6bf07c22b466559d692969bd66a786c75f48e8. User wants actual actionable game-by-game/player-level research and pregame gameplan/usage predictability, not roadmaps or outcome-based prescriptions. W11–16 89 completed games, 178 teams; 178/178 target and gross receiving yard totals exact (5400 targets, 40631 yards). 1,419 official receiving rows, 1103 all-position inactives; 3192 ledger rows (3126 unique full-name, 56 token-only, 10 collisions), 369 skill inactive, 899 participation offense-or-special-teams unknown, 148 DNP, 357 roster-only unknown. Starter-token participant heuristic is not verified routes/snaps; not all substitutes/DNP independently reconciled. Preserve missing/ambiguous, not automatic zero. Official gamebooks after game record pregame designation; additional NFL inactive reports corroborate examples; no independent all-game pre-kickoff timestamps.

Fixed W14–16 three prior team games, known absent >=10% historical team target mass and at least one >=2 games positive. 92 teams 82 adequate history, 19 triggers, 63 nontrigger. 1708 player rows; 118 triggered and 456 nontrigger qualified, selective retrospective observed-participant and archived roster grade. Baseline 1.8418 target absolute error, proportional vacancy redistribution 2.0069 (54 closer), same-position allocation 2.1148 (18 closer), worse in all weeks and WR/TE/RB. Share error 6.0240→6.0114→6.5093pp, actual pool diagnostic only 1.7269→1.7202→1.8689; team pool up8/down10/flat1. Reject automatic vacancy boosts; 0/118 sufficiently matched prior absence/presence (>=2 each) in short history. W7–10 availability extension not executed. SF Evans/Deebo 31.2% known vacancy, Demarcus Robinson 0.67 historical mean vs9/74; Allen4.33 vs8/79, Kittle5vs4/27. TEN Tate23.5% missing, Ridley1vs9/101 and Restrepo7.33vs9/30 (usage vs conversion). LV Mayer20.3% missing, Bowers9, Jeanty7, Ian Thomas8/65 (only one prior positive/roster unconfirmed, not grade), Tucker2/8. ATL London+Hooper25.2% known lower bound (Bijan independently inactive but prior B.Robinson collision unresolved), Pitts6 vs7 baseline, Dotson7 vs3.67, team pool fell38.33→30. TB Godwin out, Hurst and Otton9 each, Egbuka6 vs7 baseline. No causal claims about replacements without actual pregame role evidence. V72 script exported evaluate() reproduces three CSVs byte identical from recorded numeric inputs; all eight artifacts + report + archive byte-verified. No production, live ranking or wagering changes.

Next: NYG–DET after final; expand official target and inactive identity history W7–10 for fixed W14–16 material teams/cohorts (then earlier if needed); repair GSIS/jersey collisions, verify named same-QB, actual rotation, route/personnel history and matchup evidence timestamped before kickoff; test comparable absent/present cohorts chronologically on held-out games. Keep V69 carry-mass and V70/V71 passing environment and QB diagnostics intact. Do not change production during research or equate observed player outcome with knowable pregame input.

## HISTORIC CHECKPOINT — 2026-12-28 — OFFICIAL LATE GAMEBOOKS AND NAMED PASSING-DEPTH ENVIRONMENT REPLAY (V71; POSTGAME RESEARCH ONLY)

[Measured V71 report, sources, methods, limitations, 12 artifact paths](docs/research/ranking_audit/2026_late_gamebooks_and_named_depth_environment_v71.md), commit 44e8d05caf2a5f0f252cbcdec6dc5937746f433a; [exact V70 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V70_2026-12-28.md), commit b65ad695feffecd263bf137de885131734604431. User wants action, not more roadmaps; game-by-game and named player opportunity/identity, pregame knowability of game plans. Completed official gamebooks TEN-LV, SF-KC, JAX-DAL: 6/6 teams target, catch, receiving yard totals exact; 93 skill-player records with 5 DNP, 9 inactive, 48 snap facts SF/KC/JAX/DAL (TEN/LV missing), 108 archived FD main means with actuals. No new alt quote reconciliation. Two abbreviated name tokens retained. 146 completed-game research coverage W7–16; NYG–DET still scheduled Monday at cutoff; leave ungraded. Secondary SF box contradicted official gamebook, rejected. Official target counts not imputed into missing PBP depth/score state.

W11–16 89 completed games, 178 teams; 178/178 pass attempt and 170/178 pass yard/completion budgets, 3108 roster inputs, 3146 named/roster token rows, 1310 exact named target-depth attribution checks. 146 collision-token rows excluded from definitive joins, 2 PBP-only. Canonical JAC→JAX, LA→LAR. Short/deep labels are attempt depth categories, not route/coverage or air yards. Fixed raw 50/50 own/offense-faced opponent depth mix, >=3 of last4 exact offensive/defense history, prior receiver exact target history and shrinkage; W14–16 1673 cases: 1185 insufficient, 347 no prior receiver position, 43 current target-depth unresolved, 98 graded. Team deep rate 74 6.877→6.620pp 39 closer; named targets 1.950→1.946 depth only (53 closer), 1.953 pool only, 1.948 both; W16 1.957→1.969 depth and1.999 both; 38 WR modest2.570→2.549, 32 TE unchanged, 28 RB worse1.461→1.477. Reject automatic depth boost. 35 dominant QB historical proxy59.198→59.222 depth, 54.202 opponent pool, 55.054 both; small, selective sample, not PRISM comparison; pool promising diagnostic only. Script scripts/research/prism_pass_depth_replay_v71.js exported evaluate() reproduced three CSVs byte-for-byte from recorded numeric inputs; CLI not separately executed. All 12 artifacts + report re-fetched byte exact.

Named late replay: 25 receiving positive-target Shapley decompositions and 4 zero transitions, 50 unresolved/insufficient; 6 QB actual same-QB history, 8 QB insufficient/partial/DNP. Identity gap1.42e−14. Tate out known: Ridley 9/101 mostly share +65.40 yards vs prior historical 7; Restrepo 9/30 despite +13.03 share, conversion −19.04. Mayer out: Ian Thomas 8/65, Bowers9/99, Jeanty7/56 =24/32 targets, Tucker2/8 vs prior 18.1% share. Evans/Samuel out Friday 12 prior targets combined: Robinson9/74, Allen8/79 share13.7→25.8%, Kittle4/27 share17.9→12.9% despite 52/56 snaps. Ward adequate volume poor conversion, Purdy same, Lawrence 24/141 mainly pool −49.48 after cleared protocol, Washington7/4 (do not confuse role and conversion); Meyers share37.6→16.7%. DAL 41 attempts volume surge, Pickens share31→37.5%, Lamb31→20%; Spann-Ford prior modest 2/1/3/2 targets with rising snap trend, 6/93 actual not knowable from trend alone. Casebook eight role/evidence groups. Recheck known vacancy and map comparable personnel/QB opportunities, never automatically transfer missing targets or use actual outcome as predictor. Do not claim findings prove profitability or change live/ranking production. Next: NYG–DET when final, broader official target/participation repair W11–15 to enable full-field same-personnel/QB/route cohorts; validate strictly prior confirmed absence effects and retained V69 carry-mass / V70 pool tests in independent chronological replay.

## HISTORIC CHECKPOINT — 2026-12-28 — NAMED PASSING ENVIRONMENT, RECEIVING OPPORTUNITY AND GAME-STATE REPLAY (V70; POSTGAME RESEARCH ONLY)

[Measured V70 report, methods, individual sources, limitations, seven data paths](docs/research/ranking_audit/2026_passing_environment_named_player_usage_v70.md), commit c41aaa1759dc0b1b49f0b6aec54b0f6788554779; [exact V69 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V69_2026-12-27.md), commit 131dbe14f4d18613e38622fba753da24cac90444. User explicitly extends game identity and player usage to WR, TE, QB, RB receiving: derive pregame knowability of game-plan environment, do not just explain hindsight. Same 143-game W7–16 source, four late W16 excluded at V67 cutoff (not current status). W11–16 eval 86 games/172 teams; 3015 player-game union records (1840 observed/priced ledger +1175 archived roster-only; not inactive/zero); 257 not identified pregame, 203 unknown pregame positions. All named rows retained; earlier unpriced snap-only/route/health still incomplete. 444 qualified target history; 372 evaluated exact observed (204 WR,97 TE,71 RB), 72 unresolved. Strict prior same team games, no actual future states.

Opponent raw last-four allowed × 50% plus own last-four pool ×50%: 172 team attempts 6.76→6.34 errors, 91 closer; targets 6.60→6.19, 95 closer; W11–13/W14–16 both improve. Opponent schedule-adjusted residual worse overall (158, attempts6.72→6.80/targets6.61→6.65); reject automatic. Named target historical share using same prior team-game denominators, own pool vs raw opponent blend 372 2.354→2.318, 196 closer; WR2.71→2.68, TE2.03→2.03, receiving RB1.76→1.67. Target residual dominant share261/pool111. 354 positive actual-target yard cases Shapley dominant share115/pool46/conversion193. Historical receiver mean worse than preserved PRISM (346 yard cases PRISM23.36 vs raw opponent historical25.43). Do not promote. Positional defense funnel group strict coverage only 7 raw, 5 residual paired; insufficient. 2291 named score-state records, 184 qualified,143 observed exact; actual state not predictor; 2.115 unconditional vs 2.114 state mix vs2.103 pool only vs2.124 combined. No material gain from generic state mix; named sensitivity still diagnostic. QB 169 exact inputs, 162 >=80% team attempts: dominant attempt72/conversion68/synthesis22; no new generic QB feature hunt. 

McBride original 7 attributed lower bound now official NFL gamebook 9 targets/2/22, preserve frozen ledger and two state attribution unknown. Historical 9.5 target/64 yard vs actual9/22, conversion dominant −39.72 yards, Beck start known Monday (Slovis out Friday), sparse same-QB history. NYJ archived QB1 Klubnik contradicts official Geno start; postgame Geno injury, not knowable. Flag archive role conflict and require official starter proof. Wilson conversion dominant; Douglas prior 9/6/4/1 vs13/180, Willis return pregame known, postgame NGS wide/hitch outcomes not pregame evidence; McMillan 7 target estimate vs15/117, share surge; Henry 3/13 while share rises, pool collapse; Young adequate attempts weak conversion; Otton target share falls, specific tactical cause unresolved. Eight named cases with dated sources. Script scripts/research/prism_pass_environment_replay_v70.js commit ccbb035aadf29058a850ccbb38391455943200c8 exported builder reproduced all six numeric CSVs byte-for-byte, CLI wrapper not separately executed. Seven CSVs re-fetched and byte-verified. No production or live selection change.

Next: finish W16 late four from official gamebooks, expand historical full-field target and participation reconciliation; verify archived QB/depth vs official source, teammate health/availability; source timestamped route/alignment/depth, defensive personnel and coverage/pressure, offense personnel and score-state play call tendency. Build prespecified player-specific matchup/environment cohorts, validate on independent chronological cases; no causal inference from postgame route outcome alone. Keep V69 RB work active; no promoted changes, no guaranteed returns.

## HISTORIC CHECKPOINT — 2026-12-27 — CARRY MASS EARLIER REPLAY, ROLE EXCEPTIONS AND YARDAGE SHADOW (V69; POSTGAME RESEARCH ONLY)

[Full measured report, lineage, method, limits and ten artifact paths](docs/research/ranking_audit/2026_rb_carry_mass_earlier_replay_and_counterexamples_v69.md), commit 7fa730d82d151a6782f0d7ac6f654324f0b3a7c2; [exact V68 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V68_2026-12-27.md), commit 2119c05fed3421840432c6557adb1608b913f8b7. W7–9 expanded: 43 games, 86 teams, 1036 named observed/priced rows, 1965 FD main mean rows, 86/86 pass totals and 77/86 rush totals reconciled. Total through V69 143 games, 3169 player-game records, not exhaustive snap-only coverage earlier. Four W16 games pending final at cutoff. Earlier W11–14 100 exact four-prior eligible team-games; 96 cap hits, 75 prior exact budgets; combined 138/144 cap hits. 15 exact run snapshots, 30/30 form and injury files manifest hash matched; W11 form status not present, not proof of unhealth.

Unchanged V68 coherent denominator correction repeated: 163 named RB/FB eligible observed cases W11–16, 5.52→4.23 absolute carry error, 110 closer; earlier 114 5.60→4.37 (75 closer), later49 5.33→3.92 (35 closer), W13 worsens 4.95→5.04. Team-pool historical override not better. Signed error decomposes into pool and share; 60 pool/103 share dominant; 53 not improved (14 pool/39 share). All W15–16 14 exceptions documented individually, including Hampton/Marks pool collapse despite rising share, Taylor retained snaps while trailing, Barkley in-game injury, Johnson/Sanders temporary lead role while Walker/Judkins absent. Data plus sources in 14-case file. Selected five teammate-return matches all beat unconditional four-game share but three were worse than original; posthoc diagnostic only. Tested generic archived health-state gates rejected (common 4.23 / team 5.12 / player 5.24); generic recent-two return regime rejected (4.233→4.243 overall). Do NOT promote.

147 same-run archived FD main rush-yard mean and observed-yards matches; shadow = archived mean + MC weight × (coherent carry count minus original analytic count) × archived YPC, unchanged ML/state. Original analytic MC near-exact (0.080 yds mean absolute gap); 24.55→23.81 absolute individual yard error (only 3%); 85 closer; W13 and W14 worse; Johnson W13 52.8→80 actual -2 on Walker return. No full stochastic rerun. All ten CSVs verified; committed values re-read, weekly summaries recalculated, decomposition identity residual 3.55e-15 and ensemble identity exact. No production changes/no validated profit claims. Next: full-field, timestamped pregame role/teammate-health states across failed and successful cases; prespecify matched-state sample rules, temporal holdout and full stochastic replay. Model team volume and individual share separately, test conditional efficiency; repeat receiving route/target and QB work, retain exclusions and broad game ledger; complete remaining W16 after final. Do not force retrospective narratives into forecasts.

## HISTORIC CHECKPOINT — 2026-12-27 — NAMED ROLE TRANSITION AND CARRY MASS REPAIR SHADOW (V68; POSTGAME RESEARCH ONLY)

[Full report, exact source runs, method, limitations and 10 artifact paths](docs/research/ranking_audit/2026_rb_role_transition_and_carry_mass_v68.md), commit 0ba10951e2b6993d72f11abb7158a82bc51462eb; [exact V67 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V67_2026-12-27.md), commit 4183b691b8a4be68099b22cac9f8716d78b7a297. User's Allen/Hall observation backed by pregame sources and official chronology. W10–14 72 games, 144 teams, 1499 named observed/priced rows, 2560 FD main rows; plus V67 =100 completed games, 2133 player-game records. Earlier participation/snap-only unpriced coverage incomplete. W16 remaining four at V67 cutoff still pending replay. NYJ Allen/Hall carries W10 8/11, W11 16/20, W12 13/11, W14 16/11, W15 24/13, W16 20/21. Allen efficiency W16 5.25 vs Hall3.10; recent trend real, not monopolized target game. V65 notes saw role, but failed to reconcile as model divergence.

Exact morning run 52121920620 archive bc25bde72e8f433d6c9040df6c24f2618ac9a624 source ac6e55e3742e6edb1dff38fcc4f4094e007ebc4c; manifest-hash checked form/rule/metrics/injuries; exact roster universe. Allen vs Hall last3 share .535/.354, recency current .531/.374, blended .429/.512, rules .432/.429. Full NYJ estimated rush shares 1.652; top5 1.425 cap factor .667. Nwangwu .298 raw despite 0 current games, Davis .167 with four. Analytic team rush pool 24.93 vs actual44; Allen cap .288×24.93=7.17 carries, ×4.435 YPC=31.80 vs MC31.92, ML55.48, State58.58 zero ensemble weight, final42.36 actual105. Hall analytic27.90 MC27.83 actual65. Existing mass-budget defect reproduced, not new discovery; no full stochastic rerun.

Do NOT promote automatic recent-role override: 18/56 pairs qualified, 38 prior absence/unresolved; excluding NYJ 15 known target pairs, four-game vs last-two share absolute errors 12.28 vs 13.76pp; triggered 4 known non-NYJ 10.55 vs18.20pp, recent-share closer 0/4. 53 non-NYJ named rush-yard paired cases PRISM mean absolute residual 24.89 vs history4 25.28 vs recent-share 26.35. More promising strictly-prior common-denominator carry opportunity shadow: 44 exact W15/W16 teams (32/12), 42 cap hits, 35 four-prior team carry budgets reconcile; 49 eligible RB/FB named cases. Analytic existing carry error 5.33; change pool only 4.95; same unchanged pool with common prior-four share 3.92 (35/49 closer; W15 26/36, W16 9/13); both 3.93. Team rush pool alone history not better (6.97 vs7.11 all 44). W16 NYJ common-budget result blocked (prior reconciliation) though named leaders exact. Named counterexamples Wright, Sanders, Derrick Henry; cannot promote based on selected active/observable cohort. Script scripts/research/prism_role_and_carry_mass_replay_v68.js exported function tested from serialized CSV, standalone CLI wrapper not separately executed. Next investigate all worsen/ties, roster return/health/teammate state, repeat broader earlier-week exact replay, mass-conserved paired shadow against full production; no weights, live recommendations or model changes. Complete remaining W16 when final, continue all offensive players including excluded, route/health evidence, game-environment profile validation.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 15 + WEEK 16 FULL-FIELD GAME STORY REPLAY (V67; POSTGAME RESEARCH ONLY)

[Measured report and complete artifact index](docs/research/ranking_audit/2026_wk15_wk16_full_field_game_story_replay_v67.md), commit 11304ddbe3d67516f42b03b7ac438bfb8f8b995b; [exact V66 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V66_2026-12-27.md), commit dd56631636087ddb0a43654d7cfc547236a42aac. User wants every game, all named players whether ranked or not, actual measurable retrospective lessons, no wholesale reinvention. 28 completed games (all 16 W15, 12 W16 at ~4:47 ET, TEN/LV, SF/KC, JAX/DAL, NYG/DET pending then) and 56 team rows, 634 skill-player/game records (450 priced, 184 unpriced; all 91 V65 early names included); 1,026 archived FD main means, 1,001 known actuals; 25,296 unique pregame alternate quotes across books, 594 actual unresolved; 495 snap facts W15 all teams and W16 first six only. 56/56 team passing/receiving totals reconciled, 54/56 rush yards, 12 target residuals, 2 ATL W15 B.Robinson alias rows and 9 abbreviated tokens unresolved. V66 McBride 7 targets is minimum, not exact (two unassigned ARI); Hollins participation unresolved.

Measured across independent weekly cohorts: lead vs trail rush mix W15 54.3/37.1%, W16 53.5/37.8%; favorites led at half 7/16 W15 vs 10/12 W16. W15-only rates applied to W16 24 teams: neutral 8.88pp absolute error, favorite/dog 8.70pp, previous team game 13.51pp; exploratory time-ordered, not independent preregistered validation. No deterministic favorite or last-game script. 201 matched positive-opportunity player cases exact Shapley attribution of yards change = team pool × share × conversion: largest terms pool 38, share 52, conversion 111; 47 zero transitions separate. Brian Robinson rush share 30.6→80% while team carries 36→10 and yards 36→29; Hunter Henry receive pool -27.2/share +8.9/eff -4.7; Perine Brown inactive before kickoff, 3→20 rushes, 19→44 snaps; 69 positive-snap players with no recorded opportunity, including Vele W15 62 snaps 0 targets. Preserve PRISM baseline: 252/412 paired W16 projections closer than player's previous actual; QB components 53 >=80% team attempt-share cases, dominant volume 22, conversion 25, component-gap 6. Unranked early misses both directions (DeVito, Douglas, Tucker, Rattler, Hill, Wilson, Howard, Allen, Hubbard, Tyson) recorded, not retrospective nominations.

Research-only operational changes: full-field inclusion, explicit DNP/zero/unresolved distinctions; separate opportunity pool/share/conversion; track neutral/lead/trail scenarios, never actual future state as predictor; route participation distinct from target entitlement; isolate QB synthesis gap; hold production and ranking rules unchanged until chronological withheld tests. All 12 CSV paths and parser indexed in report. Next complete pending W16 games when final; refresh full Sunday snaps and player health/route/coverage; then W12–14 same ledger and strictly-prior scenario/opportunity tests, preserving pregame evidence vs hindsight. Data snapshot is not complete individual film review, no new betting card or price/settlement inference.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY SIX EARLY FINAL GAME STORY REPLAY (V66; POSTGAME RESEARCH ONLY)

[Six game story replay](docs/research/ranking_audit/2026_wk16_sunday_early_game_story_replay_v66.md), commit 22f770e1c0ed50ff2ade230127a8d6b3fff7cc10; [12 team prior-v-actual opportunity pools](data/research/ranking_audit/2026_wk16_sunday_early_game_pool_replay_v66.csv), commit b005278a061a5b3d70a55450f0d7a8a035df75aa; [13 original early threshold grades](data/research/ranking_audit/2026_wk16_sunday_early_original_board_grade_v66.csv), commit 0cf107894869bf1ccb37e83ceecf6ef36660aaad; [exact V65 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V65_2026-12-27.md), commit 0dd5d08932cd60bd135974aa0a96385e4fe1d748. User directs game-by-game reverse engineering: actual story, causal mechanism vs unresolved, pregame knowable signals, test across strictly-prior historical files. Six early games final; 12 team pools and 13 V64 grades, 11 exact surviving thresholds 5/11, original vs updated first four 1/4 each and first seven 3/7 each restricted to same early cohort. Withdrawn Otton 26 and Sanders 232 crossed original thresholds, not substituted. Geno PARTIAL_GAME, Hollins snap participation unresolved, CLE/BAL OT and possession clock inconsistency flagged; no sportsbook settlement. TB Tucker 30/125 vs ATL Robinson 8/29 despite both ~80% carry shares; NE 34 plays 14 attempts versus historical 61.5 plays; Young 34 throws/172 efficiency failure despite adequate volume; McMillan 15 targets/117; McBride 7 targets and 22; Olave hit with long 64; Douglas 13/180 after previous tiny pool; Henry 17/24 vs Hill 16/102 efficiency divergence. Preserve V49/V56/V64/V65 evidence and raw model/price; pregame versus postgame strict separation. NOT a new scoring method, production rule, wagering selection or corrected live ranking. Next full snap/route/stat reconciliation of all 91 early named cases, then TEN/LV, SF/KC, JAX/DAL only after final, plus historical Week 12–15 holdout role/pool/efficiency tests. Pending older V37/V47 postgame work. No perfect hindsight predictions or price advantage asserted.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY COMPLETE FULL-FIELD RECONCILIATION (V65; RESEARCH ONLY)

[V65 full-field report](docs/research/ranking_audit/2026_wk16_sunday_full_field_reconciliation_v65.md), commit 1f41a69fa7cf6f312a1fef1c506f3b62cfa85bfb; [141-player register](data/research/ranking_audit/2026_wk16_sunday_complete_player_register_v65.csv), commit a48b3626cac9e689f598226cec74f4b790668183; [3153-current-quote register](data/research/ranking_audit/2026_wk16_sunday_current_quote_register_v65.csv), commit cde63ac5e2c94b930392a8a3c7f318370daea120; [exact V64 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V64_2026-12-27.md), commit 984f026c347171c256c51d0e3c9035ea17419c62. All 141 names and 3153 current quote rows reconciled with zero unmatched/duplicates: 325 mains, 2503 alts. 138 V56 evidence notes retained, 3 new qualitative unmodeled cases Evans (CAR), Kiner (NE), Thomas (LV) researched from official logs/depth/availability evidence, no fitted allocation. 22 main side quotes with missing morning model means explicitly blank. 91 early named all not on league inactive lists, 50 later-window names pending game-day lists. Claude's latest branch 9d33e22cb372033e85e54711b82a0995c36a2a40 was formatting-only, not fresh price/model. Latest pricing remains 11:50:20 ET, earlier model 9:24. V64 original 19-row forensic board preserved; no new wagering ranking/selection, no scoring/rule change. Next late inactives and any newer pricing only if captured/verified. No postgame evidence.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY FULL 19-ROW OPERATOR PRELIMINARY BOARD RECONCILIATION (V64; RESEARCH ONLY)

[V64 complete original list](docs/research/ranking_audit/2026_wk16_sunday_full_operator_preliminary_board_reconciliation_v64.md), commit 7e9a65352216054f39df4d0971038300c48857cd; [exact V63 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V63_2026-12-27.md), commit 2eea5d67ce564824768782e3ac7542f3819be562. Operator provided full 19-row morning 9:24 provisional board, no missing rows now. All 19 original thresholds matched morning source. V59 refresh: 17 exact offers remain, 9 prices changed, 8 unchanged; two withdrawn (Otton O22.5 and Sanders O209.5); refreshed mains 27.5 and 215.5 respectively, no automatic substitutions. V56 evidence counts on these 19: mixed 8, corroborated 4, conditional 5, thin 2. Original rank retained only as historic operator-supplied ordering. V62 early lists all officially verified; late lists still pending, binary active != workload. No new wagering recommendations, ranking methodology, model rerun or post-kickoff evidence.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY OPERATOR SCREENSHOT RECONCILIATION (V63; RESEARCH ONLY)

[V63 preserved screenshot-order exact quote reconciliation](docs/research/ranking_audit/2026_wk16_sunday_operator_prelim_screenshot_reconciliation_v63.md), commit 26439fe9f21a1d07658d8278ebbe0ed748415391; [exact V62 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V62_2026-12-27.md), commit 9ea028516dda9af0a8db001fed7d57188acde120. User supplied screenshot of morning provisional ranks 1–8 (eighth partly obscured matched to Mendoza by quote). Original order archived for ranking audit, not endorsed or reranked: Ward, Young, Jeanty, Otton, McMillan, Henry, McBride, Mendoza. 7/8 same exact thresholds still quoted at 11:50 snapshot; Otton O22.5 withdrawn, main now O27.5; do not automatically substitute. V56 case classification mixed/corroborated/corroborated/corroborated/corroborated/conditional/mixed/thin respectively. V62 all early inactive lists officially closed, zero priced inactive intersection; late lists pending. No new model, wager selection, score, or outcomes. Branch last commit acf5774fe0a10c48c062b41570dbe39118775297 only updated 12:15 inactive status, no additional quote refresh.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY OFFICIAL EARLY INACTIVES CLOSURE (V62; RESEARCH ONLY)

[V62 league closure](docs/research/ranking_audit/2026_wk16_sunday_official_early_inactives_closure_v62.md), commit d92c6fffa156af341f83c7afdd2e1ce3e36d71b7; [exact V61 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V61_2026-12-27.md), commit 2db1df465fa080240fa7776630f7d84a84f24419. Official NFL.com consolidated report independently recovered all 12 early lists; 75 inactive names, exact normalized intersection against 91 named early FanDuel players / 2081 raw quotes = zero. Godwin/Skule/Anzalone not inactive; health and workload still uncertain. V60/V61 evidence confirmed; ATL OL name discrepancy unrelated to priced players preserved. Late/Night lists still blank. V56 138 morning names (4 corroborated,29 mixed,26 conditional,4 role-change,5 thin,70 no numeric/fresh-role path); V59 141 quotes union, 325 mains/2503 alts. No new model rerun, score, or wagering rankings; retain frozen price history and separate pricing/model/role reliability. All later-window status checks conditional.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY OFFICIAL ARI/NO INACTIVES (V61; PARTIAL, RESEARCH ONLY)

[V61 actual club lists](docs/research/ranking_audit/2026_wk16_sunday_cardinals_saints_official_inactives_v61.md), commit 5087d16de71cb413f7acea25860b75fa4c337ed9; [exact V60 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V60_2026-12-27.md), commit 0dcb5ab2dc6c18c391e00159ea449501c0d7d4bb. ARI/NO now direct verified, ARI Love active but limited per Friday; Hull, Slovis, Aguilar, Wydett Williams, Sharar, McRee inactive; Ke'Shawn Williams not listed; Wingard returns starting, Wilkinson/Wills RT expected shared. NO Shough, Lance, Brown, Jennings, Richards, Shepherd inactive per official club. No automatic target or rush allocations, no change to V56 case states. TB full list remains unavailable in retrieved sources, Godwin/Skule/Anzalone status unresolved; Friday Irving/Winfield out. V60 other early statuses preserved with primary/secondary distinction; late windows still conditional. V59 complete prices snapshot, 325 mains/2503 alts. No scoring change, model rerun, wagering selection or postgame evidence.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY SECOND EARLY-WINDOW AVAILABILITY RECONCILIATION (V60; PARTIAL, RESEARCH ONLY)

[V60 second availability reconciliation](docs/research/ranking_audit/2026_wk16_sunday_second_inactive_reconciliation_v60.md), commit 0eb3cf970ae07e44293541e2c65c99bece4e8007; [exact V59 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V59_2026-12-27.md), commit 4a281e4548e07a3cfeb200cc362f0ab59c0d35f7. ATL/CAR/PIT/NYJ direct club game-day lists verified. ATL Henderson/Hooper out in addition to Bijan/London; CAR Coker active, Waller/Ekwonu out; PIT Freiermuth/Rudolph inactive, Howard starts; NYJ Parham/Woods out, Bailey/Ruckert not on list. NE secondary corroboration DeVito/Stevenson/Gonzalez active; CLE/BAL secondary corroboration, LAC/MIA two secondary sources agree. TB (Godwin, Skule, Anzalone) and ARI (Ke'Shawn Williams) complete lists unresolved, NO final absence reports confirmed but full Sunday conflicting lists unresolved. Love return pitch count direct Friday. No inference of full workload from active. V59 pricing snapshot 325 mains/2503 alts unchanged baseline, V56 individual cases preserved. No new model run, score, or wagering decision. Next direct unresolved availability and affected new market research; late windows conditional.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY 11:50 PRICE RECONCILIATION (V59; RESEARCH ONLY)

[V59 refresh reconciliation](docs/research/ranking_audit/2026_wk16_sunday_price_refresh_reconciliation_v59.md), commit 7b2c99ad8200e4944d73ee1124f172003db973f9; [all quote row deltas](data/research/ranking_audit/2026_wk16_sunday_price_refresh_delta_v59.csv), commit cfbbaab44207cd05819cc2b543a4850435869696; [exact V58 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V58_2026-12-27.md), commit 1974bc757b2b20fc0e19a953699d2999b20398f0. Verified 11:50:20 ET price-only raw branch snapshot all nine games, commit 41c2faae42b738bf4ebb25bd662aa31a23ca2dcc, raw blob cad5e42716f3cc95aa6b99fcbb01a0b00a424c8f. 325 mains (650 sides), 2503 alts, 141 normalized names; main 68 threshold moves, 36 price-only, 11 added/1 removed; alt 1317 price-changed, 110 added/24 removed. New named players Evans, Kiner and Ian Thomas need individual review; six players with new main markets have no morning model number for those markets. No model rerun. V58 inactive dependencies persist; Claude injury report additional CAR/PIT secondary and NO source/conflict claims not independently authenticated. Pending direct remaining inactive lists, affected role context, new player/market evaluation; late inactives conditional. No rework from scratch, no wager selections, score or frozen model/rule change.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY FIRST GAME-DAY INACTIVE REPORTS (V58; PARTIAL, RESEARCH ONLY)

[V58 first inactive reports](docs/research/ranking_audit/2026_wk16_sunday_first_inactive_reports_v58.md), commit 18fd4b83ea2e19f618300c94c2aad133561789; [exact V57 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V57_2026-12-27.md), commit df0aa4b2fe52e696f2f087b48f3082801d244c21. Secondary full game-day list coverage now accessible 11:33–11:35 ET for NE–NYJ, CLE–BAL, LAC–MIA; direct official club/league lists not yet authenticated, explicitly provisional. NE DeVito/Stevenson/Gonzalez active reported; NYJ Parham out, Bailey/Ruckert active. CLE Tytus Howard active/start, Quincy Williams cleared; BAL Hamilton/Humphrey/Keondre Jackson/Kone active, Keyon Martin/Wiggins/Hawkins out, Green IR. LAC Njoku/Vidal active, Mickens/Kelly/Henley/Harris out; MIA Brents out, Savaiinaea/Reagor known out. V51 branches reconciled provisionally; no guaranteed role/health, no fixed CB assignment. TB–ATL, ARI–NO, CAR–PIT full lists still pending, latest CBS headings alone not text confirmation. No new pricing verified, 9:24:58 ET archived. V57 complete arithmetic/source QA and quarterback role-state context preserved. Next direct official and remaining early game lists, only affected named reads, exact refreshed pricing if available. Late 2:35, 2:55 and 6:50 ET conditional, no restart, model/rules/rank/wagers unchanged.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY REVIEWED-SECTION CLOSURE AND ROLE-STATE QA (V57; RESEARCH ONLY)

[V57 reviewed-section closure](docs/research/ranking_audit/2026_wk16_sunday_reviewed_section_closure_v57.md), commit 003ce93015fa7b10de9bc0ee2dbe10ea4f02bf49; [exact V56 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V56_2026-12-27.md), commit 53d55cd474f8295dcf3f356df2284a5e687a4c17. User reported 11:35 ET. V53 vs V55 3,047/3,047 exact unique quote keys, no missing joins or archived model/main differences; 138 identities, no count mismatch; all 3,026 populated quote row historical n/hits/last-five counts reproduced after V56 corrections, 283/283 comparisons match, 0 break-even or historical pool calculation errors within rounding; two alt-only case rows have separate V53 provenance/no model. Role-state annotation separate from frozen active appearance counts: Mayfield W7/8 run-heavy/weather not role loss, Sanders four starts vs three relief, Rattler three starts vs two relief, DeVito four starts vs three relief, Brissett five BAL starts vs eight ARI, Beck W10 starter/W15 relief, Geno W10 injury partial, Mendoza W5 relief/W14 script and Bowers absence W10–12. Do not overwrite original rule outcomes or use small cohorts as forecast. New roster detail NO Emerson IR/Cropper signed/White elevated/Broughton Q; PIT Rush signed/Murphy-Bunting IR/KJ Henry elevated; NYJ Levao elevation/Parham doubtful; CAR Horn OUT confirmed/not activated, Ekwonu rostered but role unknown. NE DeVito/Stevenson expected active via 10:41–10:46 ET attributed reports, not official list; Stevenson load management and Gilliam IR/Westover context. Weather no broad strong wind signal, Miami/PIT monitor; ATL closed. Both sides of six early games queried again, no complete official Sunday lists authenticated yet; do not assume active. Main/alt same 9:24:58 ET blobs. Next targeted inactive reconciliation only, V51+V56+V57 dependencies, then exact new quote capture if available. Late games conditional. No model, rule, score, rank or ticket changes; preserve original evidence.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY COMPARATIVE PRE-INACTIVE RESEARCH FREEZE (V56; RESEARCH ONLY)

[V56 comparative review](docs/research/ranking_audit/2026_wk16_sunday_comparative_preinactive_v56.md), [138 named-case matrix](data/research/ranking_audit/2026_wk16_sunday_comparative_case_matrix_v56.csv), [283 quoted comparisons](data/research/ranking_audit/2026_wk16_sunday_comparative_quote_context_v56.csv), [23-row historical-source correction delta](data/research/ranking_audit/2026_wk16_sunday_historical_source_corrections_v56.csv), [exact V55 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V55_2026-12-27.md). User reported 11:24 ET. All 68 named ordinary numeric-pass or genuine fresh-role cases now have explicit qualitative comparative notes with all other 70 retained (no forced count). 262 ordinary numerical pass quotes, 26 conditional role-change paths (21 additional), 283 quoted contexts; 138 named; V55 historical source discrepancies resolved (Raheim Sanders W12 kick return only, denominator 8 not 9; Estime W6 CLE 19/63 offensive snaps, already counted as stat week); no disposition change. Descriptive opportunity pool and 20% compression scenario grounded in V49 historical plays and conversion, no predictive probabilities, no new ranking formula or threshold. Four corroborated paths Otton, Young, Jeanty receiving, McMillan remain conditional on availability/price; Ward 225 recent 5/5 but prior 7/14 and requires 34.09 attempts vs 34.67 historical pass-play proxy, Mendoza 1/6 and 30.78 attempts, don't mistake full snaps/mean for robust actual opportunity. Walker 60 rush 12.12 carries and 77% recent share but SF front/script. V54 previous order not final. Latest official pregame club reports checked all 6 early games, no complete official inactive lists authenticated; NE CB Christian Gonzalez Q illness Saturday/traveled, monitor Wilson/Geno and NE QB/RB. Main/alt blobs unchanged 9:24:58 ET; newer incomplete replay 52135088951 not new quotes; issue 535 retrieval transport failed. Next: targeted official lists immediately once released, then exact refreshed price comparison if available, no full slate rework before kickoff. Late identities conditional; no wagers/tickets or claims all individual actual coverage assignments known.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY ACTIVE-GAME AND ALL-QUOTE RECONCILIATION (V55; RESEARCH ONLY)

[Full V55 report](docs/research/ranking_audit/2026_wk16_sunday_full_history_reconciliation_v55.md), [138 named-case ledger](data/research/ranking_audit/2026_wk16_sunday_named_case_reconciliation_v55.csv), [quote part 1](data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part1.csv), [part 2](data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part2.csv), [part 3](data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part3.csv), [V54 exact archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V54_2026-12-27.md). All 138 NFL.com W1–15 logs retrieved, all 32 team Footballguys snap tables independently fetched, 137 named positive-snap data matches, Howard no prior offensive snaps. Positive snap weeks + nonzero stats union, two unresolved source mismatches (Raheim Sanders W12, Audric Estime W6), no other missing snap-positive stat log rows. Count+rounded pct yielded 444 exact team-week denominators; all 138 role outcomes robust to rounding interval, 85 pass, 53 fail. 3047 exact offers screened per frozen existing rule code, 262 ordinary numerical passes from 65 players (114 minus, 148 plus), 26 conditional role-change mathematical paths across Tucker/Robinson/Jones/Howard (21 outside 262), not selections. 3 prior Hubbard provisional passes now fail exact snap threshold narrowly. Reopen V54 19 ranking: Mendoza 1/6, Sanders 2/7, Lawrence 5/13, Geno 2/5 recent, Cam Ward 7/14 and 5/5 recent at exact line; no guaranteed edge or rank. New evidence supports widening football comparison (Walker, Bowers, Flowers, others) without imposing quota or ignoring pricing. V55 files include actual per-line historical results, role, prior means, price, V51 dependencies and per-player football/matchup/role notes; source URLs. 119/262 historical over rates at/below price BE and 143 above, descriptive, not probabilities. Main board and alt blobs unchanged from 9:24:58 ET; latest incomplete replay run 52132955234 not a price refresh. Official inactives not authenticated. Next targeted V51 official lists/any fresh exact quote verification + named football comparison; do not redo prior steps. No score, rule/model changes, ticket or wager advice.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY FIRST PASS EXACT-LINE RESEARCH (V54; RESEARCH ONLY)

[V54 provisional exact-line comparisons](docs/research/ranking_audit/2026_wk16_sunday_exact_line_comparison_v54.md), commit 9da1e277830438f4666407de993cf7f7beac46ac; [all 3,047 offer first-pass screen](data/research/ranking_audit/2026_wk16_sunday_first_pass_all_quotes_v54.csv), commit c93cb308653d86a02fe9dea2d2611a738fee77c9; [V53 exact prior checkpoint](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V53_2026-12-27.md). 19 provisional line-specific comparison rows, not final picks or exhaustive rank, 207 first-pass rows (141 model-band and 66 historical-floor), 90 minus rows unverified; 320 role fresh-change/fail/missing cases separate. NFL.com W1–15 logs retrieved for 62/83 minus-floor players; blank non-QB games conservatively zero, QB without nonzero production omitted, actual snap-level denominators and source discrepancies must be resolved. Frozen rule 26: WR/TE receptions blocked, QB rush excluded, >+500 blocked; UNDER not covered by measured rule, not universally prohibited. No calibrated probability, no payouts or selections, no new rules or model. No new price or official inactives verified. Continue line-specific comparison across all remaining candidates, verify raw snap and active-game floor, targeted V51 refresh, no quota or forced exposure.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY FULL MAIN/ALT SCOPE CORRECTION AND QUOTE CROSSWALK (V53; RESEARCH ONLY)

[V53 scope audit and two additional named cases](docs/research/ranking_audit/2026_wk16_sunday_all_lines_scope_v53.md), exact verified blob cc3befd67d86dadc670b9ffe9916876adb6ecb40; [full 3,047-offer crosswalk](data/research/ranking_audit/2026_wk16_sunday_fanduel_all_quote_crosswalk_v53.csv), exact verified blob 959f2b88a45cfa65538ec18bd020f405c88efa87; [exact V52 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V52_2026-12-27.md), blob 6052d76c5f57df27a4a21e5285fc691c52f3bfec. User reiterates scope every player and available main/alt line; V52 23-name ordinal football view is not line ranking or universe restriction. Pinned FD 315 mains/630 sides + 2417 alternate OVER quotes, 136 main-priced names, 137 alternate-priced names, **138 union**. Estime NO (11 rush alt-only) and Pittman PIT (10 rec/receptions alt-only) newly individually researched, no matched model/main at any book in pinned run; retain missing baseline. Chris Blair main-only; Godwin alias reconciled. 162 QB rush offers excluded by existing rule but preserved; 2885 in scope, 2864 model matched, 21 missing; 2814 have descriptive historical conversion opportunity-equivalents, 50 combined-yard sides require dual pathways, other rates blank. 133 same-side same-main-threshold alts, 82 different prices preserved. Break-even price math and mean gap descriptive only; no ranking or calibrated probability. Pinned 9:24:58 ET capture unchanged; no newer quote or final inactive verified. All 138 have initial player research; no claim that every line independently validated/ranked. Next use the whole in-scope universe, line-specific football/role/conversion context, exact quotes and known rules, preserve V52 original order and V51 targeted inactive dependencies; add Estime AN3/NO role and Pittman CP3. No cap, score or model/rule changes.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY FIRST PRE-INACTIVE FOOTBALL PROJECTION RELIABILITY ORDER (V52; RESEARCH ONLY)

[Initial ordinal comparison](docs/research/ranking_audit/2026_wk16_sunday_preinactive_projection_order_v52.md), verified exact blob a0d8785081895ec3f4baef90a5bb19c3990a3d12; [exact V51 handoff archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V51_2026-12-27.md), blob 4ed4f99f97b1bf223f10b2e76de0732f05562ba1. User asked where rankings stand; V51 no ranked board. V52 provides first judgmental football opportunity/reliability order of 23 leading named player-market cases; remaining 113 individually assessed in V49/V50/V51, not yet ranked in V52 and not automatically rejected. First twelve illustrative neutral/adverse volume/share/efficiency scenarios, not calibrated probabilities/means. Exact archived 315 main pairs and 2417 alternate rows re-read; main references (both sides price and model mean) matched from 9:24:58 ET capture; no new price or game-day inactive verified this turn. Not a line/price or wager ranking, no choices, no ticket, no new scoring formula/frozen rule/production changes. Separate material role-change cases Tucker, Robinson, Restrepo/Ayomanor, Tremble, Allen, Braelon Allen, Love and returned/new QB/RB context. Preserve original order; do not silently reorder on price changes or discard earlier research. Next: targeted V51 inactive/availability/weather delta, exact fresh quote comparison if provided, complete remaining market-specific evaluation separate from independent role order. No blanket claim of complete alternate ranking.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY PRE-INACTIVE FREEZE AND TARGETED REFRESH (V51; RESEARCH ONLY)

[Full V51 index](docs/research/ranking_audit/2026_wk16_sunday_preinactive_refresh_index_v51.md), exact verified blob 7631b19b71f59945566a4e1b387350cb0994b9bf; [exact V50 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V50_2026-12-27.md), blob 27fa893032941a72009b9f70a9ec35110272b3a6. User explicitly wants independent work done before inactive release. V51 retains 136/136 V49 named initial football reads in original order and unmodified baseline means, with nine V50 syntheses, 28 targeted availability/role dependency branches, weather and price provenance refreshed. No new score, ranks, picks, quota, model/rules or ticket. Atlanta club roof CLOSED; five outdoors light wind (MIA/PIT monitor showers), NO/LV enclosed, DAL roof not confirmed but open-air forecast benign. Main/alt archive unchanged at 9:24:58 ET (315 main pairs/2417 alts); no new FD capture authenticated. Bulk issue comments not readable this pass. Latest main replay manifest run 52129051400 blob 28dcfda8d4572f88f7efb0441178c8abc6e51ffe still incomplete, same two required files missing; complete pinned morning archive remains authority. Official inactive checks expected 11:30 AM ET six early games, 2:35 PM ET TEN–LV, 2:55 PM SF–KC, 6:50 PM SNF. Read both official club lists and unexpected changes, then revisit ONLY affected named cases via branch index; retain original evidence, quantify uncertainty, do not equate active to full role. Late games conditional before early kickoff. Recheck weather/roof and changed price only with fresh source; write bounded delta. No entire slate restart.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY NINE-GAME ROUTE/ROLE/COVERAGE RECONCILIATION (V50; RESEARCH ONLY)

[Full V50 reconciliation](docs/research/ranking_audit/2026_wk16_sunday_route_role_reconciliation_v50.md), verified exact blob 4cb46e94237e44c2e750ba219dc05064dda591a3; [exact prior V49 handoff archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V49_2026-12-27.md), blob d3523d53aacc952411fdbbe8f64f1336946391c3. All nine games revisited, 58 named WRs cross-checked against a projected alignment chart with invalid/out/questionable assignments identified; actual Sunday CB pairings not verified. V49 remains comprehensive 136 named-player assessment; V48 original 315 mains/2417 alts still fixed. Key reconciliations: Sean Tucker/Brian Robinson changed role vs raw archived usage, Judkins return, Chargers playcaller and target distribution, Love limited workload, Juwan Johnson healthy-role transition, Allen/Hall split, Howard regular-season debut and Horn OUT, Restrepo/Ayomanor with Tate OUT, SF receiver changes and Lenoir OUT, Lawrence cleared and Jacksonville target/rotation changes. 315 archived rows checked: player-specific alignment/CB/route fields empty; 14 rows miss ML/rules/state (seven named players); two more Howard rows lack state. Pinned complete manifest run 52121920620 preserved; newer mutable main manifest run 52126043021 is incomplete, missing two required files, not a validated newer archive or price refresh. Pricing hashes checked unchanged. No model or rules changed, no final inactive reconciliation, no selections/ranking/ticket construction. Next: reconcile official inactives, conditional roles, current weather, price lineage; retain original V49 reads and separate uncertainty rather than substituting new scores.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY NINE-GAME NAMED-PLAYER INITIAL ASSESSMENT (V49; RESEARCH ONLY)

[Full individual football assessments](docs/research/ranking_audit/2026_wk16_sunday_all_game_initial_player_assessment_v49.md), verified exact blob deb05923b62c4f7f436a3a191e7e37130d0f4768; [exact V48 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V48_2026-12-27.md), blob f8b7cec05047b7ef1ef166ffe222020081b94e20. All 9 games and all 136 named FD players assessed individually in user-requested TB–ATL first order (16/17/12/14/15/13/14/18/17). Original V48 315 mains/2417 alts, 9:24:58 ET archive fixed; no fresh odds or model rerun. Reviewed 128 dossier headings, archived player form/conversion for 136/136, secondary Week 15 actual usage with 110 named route figures reported, defense profiles, historical team play/rush rates, QB/rotation news and availability. Eight missing dossier headings have specific contextual notes, some thin current role evidence. QB rushing excluded; no mechanical scores, ranking, quotas, selections or betting advice. Key changes: ATL Jones starts and Bijan/London OUT; Robinson new lead context, TB Tucker lead vs Williams pass role; CLE Judkins returns; MIA Gordon returns, Willis small pool; ARI Beck starts/Love limited; NE DeVito/Stevenson Q; PIT Howard replaces Rudolph and Freiermuth OUT; Tate/Mayer OUT; SF Evans/Samuel/Puni OUT, KC Humphrey Q, McCaffrey late reserve rotation vs permanent role loss; JAX Lawrence returns and committee changes. Team-level defense not verified individual coverage, slot/outside/shadow fields unavailable. Initial assessments preserved; official final inactives, exact role limits, individual alignment/coverage and refreshed prices still unresolved. Next step resolve material outstanding player-specific uncertainty and record evidence-driven revisions without overwriting today's initial read or changing frozen process. V37 and V47 postgame audits pending.

## HISTORIC CHECKPOINT — 2026-12-27 — WEEK 16 SUNDAY VERIFIED SLATE INTAKE (V48; RESEARCH ONLY)

[Verified Sunday intake](docs/research/ranking_audit/2026_wk16_sunday_intake_v48.md), blob 89a58e0ae12872a25bb096156ee43c1fb4fbb508; [exact V47 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V47_2026-12-26.md), blob f53422ebf17681c978b3f85e3f713bff0f5b8f46. Paid Full Slate 52121920620 / job 161168542615 success, archive commit bc25bde72e8f433d6c9040df6c24f2618ac9a624, FD capture 9:24:58 ET. Nine Sunday games, 136 FD players, 315 main pairs verified against archived raw + model means, 2,417 alternate rows all exact price matched after raw alias reconciliation. Six early games 87 names/207 mains/1570 alts; two late 32/72/564; SNF 17/36/283. All nine supplied dossiers/flags retrieved at 4701d89ef50b575af1c7ca673a69dd6943179241; eight priced names missing dossier headings (Jones/Herbert/Tucker, Love, Howard, Cooks/Juszczyk, Turpin). Dossier QB label Dalton stale vs Daniel Jones confirmed starter/elevated; Bijan/London OUT; Brian Robinson activated from IR expected lead; Tucker 21/93 previous game with Irving OUT and Gainwell IR, two role-vs-baseline discrepancies need individual evidence, not automatic selection. Final injury reports checked, five outdoor kickoff forecasts no significant wind/precip signal, no final Sunday inactives or newer quote capture authenticated. User discarded V47-derived mechanical 9-row order; preserve research only, never as complete historical ranking. Maintain V38 decision trace, no ranking shortcut, no new rules/model, no candidate quota or betting recommendations. Start TB–ATL then other games; independent current role/availability, shares, matchups, conversion and adverse scenarios, exact prices separate. V37 and V47 outcome audits pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — SATURDAY BLIND RETROSPECTIVE PRE-GAME REPLAY (V47; RESEARCH ONLY)

[Replay and grading protocol](docs/research/ranking_audit/2026_wk16_saturday_blind_retrospective_replay_v47.md), verified blob 884078e5b1e58d256a6cb938f57e2d21cb0df130; [exact V46 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V46_2026-12-26.md), verified blob f9587b8d6dd8876558a0ac66c7f3f975bf49bebe. User requested simulated pregame evaluation after missing early kickoff. Retrospective, no same-day results or later availability used; evidence cutoff 4:30 ET. 35 current names plus Brown/Young inactive, all 37 covered. Original model means preserved; Perine RB2 means stale, Brooks no mean; late inactives unverified before early kickoff. Four QB decompositions, ten receiving and four rushing descriptive volume scenarios, individual football-vs-baseline comparison; no new production weights, selections, betting recommendation or retrospective claim of pregame freeze. After both games final compare active role-valid original means to actuals, mechanical midpoint benchmark on same 14 cases, decompose team pool/share/conversion and injury; do not count as prospective card. V37 Christmas closeout still pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — POST-INACTIVE RUN SCOPE AUDIT (V46; RESEARCH ONLY)

[Verified 3:57 PM run audit](docs/research/ranking_audit/2026_wk16_saturday_post_inactive_run_scope_v46.md), blob c8fcd938e3967bbb826c29e597f9bcd802679f33; [exact V45 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V45_2026-12-26.md), blob a44281f1b7b9f66437945f6de322325127ecc843. Full Slate 52007088421 commit 287289ca8eb2fe0ce88e291bed3a421c275bf3ad; job 160800607882 success but FETCH_LIVE_ODDS=false, certified pricing stack not executed, existing board blob unchanged 6e534f404f6f82fe93a4c29646f2b815647ce63b; zero new board rows. Brown/Young OUT availability trace; CIN/IND nevertheless excluded by existing 75-minute fail-closed gate (ESPN injury OUT proxy official_inactive_source=false, official_complete_teams=0; 4 kicked-off locked+1 required missing; 377 players/22 teams). No weakening gate or fake certification. 18 WAS–MIN files compared 9 exact fields each, 162/162 identical morning vs latest, not new projections. Club confirms first Brown miss in 31 straight starts, Perine/Brooks/Milton three active backs. All previous research snapshots preserved; 3:55 quote-only refresh remains verified, no post-inactive CIN model, late elevations/inactives unverified. Next official late inactives only upon release and independent material changes, V37 Christmas closeout pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — SATURDAY POST-INACTIVE PRICE REFRESH RECONCILED (V45; RESEARCH ONLY)

[Verified price reconciliation](docs/research/ranking_audit/2026_wk16_saturday_price_refresh_reconciliation_v45.md), blob 372c44ec83ccb5941571ec5ea57776d5605e72f0; [exact V44 handoff](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V44_2026-12-26.md), blob f9acfab3b5747804915498ec5a0ea82a6f77a7b6. Fresh 3:55:14 ET FanDuel prices-only run 52007289708, branch claude/nice-cori-4qkwqs raw blob 9c8671d22872fe6ff04cbdcd117ca367c1c4051b, readable blob 6739ada54bdfc8d0c9e1a642ca966d4d94c47cda. 721 rows = 164 main sides/82 pairs +557 alts, all readable current line/prices match raw; no duplicates. Early 36 mains/276 alts, late46/281; 16 main line changes, 11 price-only changes, 24 new/25 removed alt rungs, 302 common alt price changes. Brown 4 main markets withdrawn, Brooks new rush quote no model; Perine all four thresholds moved but 8:23 model role-stale. Main 2:16 PM Full Slate 51995104858 archive 884e54d232414e24197dc2782d2468c1febc7ae3 predates Brown inactive and only replay-input files changed. No post-inactive forecast authenticated, no price availability beyond snapshot, no ranking/bets/model/rule changes. Late formal inactives not available before early kickoff, remain conditional. V37 Christmas closeout pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — SATURDAY EARLY INACTIVES RECONCILED (V44; RESEARCH ONLY)

[Official early inactives and impact](docs/research/ranking_audit/2026_wk16_saturday_early_inactive_reconciliation_v44.md), verified blob 44ed5fc770bd7aed23d2806b73f5dbb6e9cf275d; [exact V43 handoff archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V43_2026-12-26.md), verified blob 45113d8b8ea685a481ca82a2720ccc10eb5d739b. 3:02 ET both clubs' lists: Chase Brown OUT surprise and Colbie Young OUT, Perine expected lead (secondary reports) with Brooks/Milton depth, no confirmed workload; Milton elevation official. Perine 88/319 season, W13–15 16/36, W12 14/64 with Brown present, no comparable solo workload established. V42 RB2 means role-stale, no automatic Brown transfer. CIN Jonathan Allen/Oren Burks available. IND Walley OUT, Buechele/Kilty/Morris/Ravenell also inactive; all 8 prior named IND players available, Akeem Davis-Gaither activated, Key/Ogletree available. WAS–MIN final reports unchanged; PS elevations unverified (transactions pages through Dec21/22), Pierre/Luvu Q; actual late inactives expected 6:30 after early kickoff. No post-inactive model/price refresh authenticated, issue comments fetch no usable result. No rankings, bets, model overrides or rules changes. Preserve pregame assessment, verify genuine new run if supplied, then later inactives. V37 Christmas closeout pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — SATURDAY COVERAGE AND AVAILABILITY RECONCILIATION (V43; RESEARCH ONLY)

[Individual coverage/availability research](docs/research/ranking_audit/2026_wk16_saturday_coverage_availability_v43.md), verified blob 8b5faa01e133b279910bc87ac29d9e9c941d73d4; [exact prior V42 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V42_2026-12-26.md), verified blob b964fb2e50c4bc0164396d6c7786ab7a246cb39f. All 36 prior named evaluations preserved. New season W15 participation alignment: Chase 76.0% outside/22.0% slot, Higgins81.5/14.7, Diggs38.3/60.3, Jefferson84.5/14.6, Addison74.9/21.7; not routes or defender assignments. IND Gardner IR/Walley out, Gushiken next listed nickel not confirmed; WAS W15 Amos100%/Robertson83%/Douglas35%/Sainristil3% and Luvu97% now Q, Martin OUT (36% prior); MIN W15 Murphy81%/Rodgers75%/Pierre47% now Q and Demmings16%; actual individual assignment unknown. Club expects Williams larger role with Burks OUT; PS elevations still not independently verified. Brown Q full practice and Colbie Young Q; no early gameday inactives found in repeat checks. MIN TE Culp5/71 W15, no forced transfer. 4:30/8 ET, operator wants complete pre-early-kick research; late inactives expected 6:30 cannot be verified before 4:30. Keep statuses conditional, no new model/rules/ratings, price refresh or selections. Next early official inactives and material changes only; later actual availability and transactions separate. V37 Christmas outcome closeout pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — SATURDAY CROSS-GAME ROLE AND MATCHUP RECONCILIATION (V42; RESEARCH ONLY)

[Cross-game research](docs/research/ranking_audit/2026_wk16_saturday_cross_game_reconciliation_v42.md), verified blob ce8a3406c0423ee027cbd91153015ab10ce94235; [exact V41 handoff archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V41_2026-12-26.md), verified blob b2152ed086d9a3dbae7e74d57c34c8078a87ed94. All 36 named players reconciled with V40/V41 preserved. Current schedule 4:30/8 ET source 13:59 ET; no gameday inactives yet retrieved. Club confirms IND Davis-Gaither activated, Allen/Stewart/Gardner IR, Walley OUT; Brown/Young Q. New Croskey-Merritt W15 temporary injury interruption and return, secondary reports concussion evaluation cleared, archive healthy-window label needs later QA; not diagnosed concussion. Brown W13 team pool and competition, exact player cause unresolved; White W13 five third-down snaps, still no role-restoration evidence. Secondary route chart Addison87.5/90%, Williams65.6% vs pre-injury90.4%, Jones28/Mason7 routes, Taylor25/McGowan3; no GSIS route verification, no individual defender assignment. QB decompositions and descriptive team volume sensitivity with conditional samples; no probability, ranks, bets, new model or rules; raw upstream rules weights not normalized final shares. Roof reported closed Indianapolis via secondary, final not independently confirmed; fixed roof MIN. Next actual inactive release and material availability reconciliation only; preserve initial/amended research, no assumed quote refresh. V37 Christmas outcome closeout still pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — WAS–MIN INITIAL NAMED PLAYER ASSESSMENT (V41; RESEARCH ONLY)

[18 WAS–MIN player evaluations](docs/research/ranking_audit/2026_wk16_was_min_initial_player_assessment_v41.md), verified blob bc96b643e915b13e8cc0dcba9841b45073c72a8f; [exact V40 root archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V40_2026-12-26.md), verified blob 464fd7de9e23649c2345623e6438242ae397941e. All 36 named cross-book players (35 FD) across today's two games now initially assessed. Pinned run 51953466500. Six recent official gamebooks and WAS club snaps; MIN W14 snaps secondary. WAS W14 overtime/56-yard Croskey-Merritt run confounds production; White 9/21/27% snaps but just 5 carries over 3 weeks, recency withheld; Daniels W13 ankle partial, W15 3 snaps missed but returned, QB1 club vs QB2 raw and board share1.0, synthesis+32.23; Cousins synthesis+27.30; MIN team rush 32/25/18 with Jones/Mason combined25/22/16 carries. Addison return 41/71/89% snaps, Price W13/14 injured inactive despite archived healthy tags; Williams W13/14 inactive after meniscus surgery, W15 44% snaps, Burks OUT and club expects expansion. All current route rates blank, no specific coverage assignment, final inactives/elevations not verified. Team-level scheme archived; no new model, grades, rules, overrides, recommendations or guarantee. Next material role/coverage/availability reconciliation for both games; preserve initial reads, V38 trace, V37 Christmas final review pending.

## HISTORICAL CHECKPOINT — 2026-12-26 — CIN–IND INITIAL NAMED PLAYER ASSESSMENT (V40; RESEARCH ONLY)

[18 player evaluations](docs/research/ranking_audit/2026_wk16_cin_ind_initial_player_assessment_v40.md), verified blob e6db6b5f8b803baa93791dd26b76a7a4db4c044c; [V39 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V39_2026-12-26.md), verified blob 9ea9c52a678aab2c5c58c9f44c82d7991cb8b661. All 18 CIN–IND identities (17 FD + Colbie Young other book) assessed on run 51953466500, six official recent gamebooks (CIN W13–15; IND W12/14/15 bye W13), CIN W14 snaps secondary only; all archive player-form route rates blank, secondary route evidence attributed. Richardson club QB1 vs replay QB3, board QB attempt share 1.0 and synthesis +30.49 already applied; not automatically invalid. Burrow +45 synthesis. Chase with Higgins present W14/15 24/67 targets, W13 Higgins inactive; Brown last two 30/168 rush, Q ankle, Milton elevated; Taylor W12/14/15 21/31/11 rush on team 35/44/24, snap share 89/88/82, W15 efficiency collapse and McGowan return. Warren 25/84 named targets in Richardson starts; Gould 61-yard W12 reception materially influences mean; Treadwell route access not conversion. IND defensive IR losses plus Walley OUT; Young Q independently confirmed (ribs); no gameday inactive list found. No new scoring, rules, production edits, projection overrides, recommendations, or guaranteed improvement. Next WAS–MIN full individual research, then material role/matchup reconciliation. V39 archive fresh morning quotes only; pending Christmas V37 closeout.

## HISTORICAL CHECKPOINT — 2026-12-26 — WEEK 16 SATURDAY INTAKE (V39; RESEARCH ONLY)

[Verified intake](docs/research/ranking_audit/2026_wk16_saturday_intake_v39.md), blob 7809a553b8f050cba788cef17bf6b1475dbcdf48; [complete prior V38 root archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V38_2026-12-25.md), blob 97945c2363ddc3026c6a8261a283dd06f1188fa2. Run 51953466500, commit 883179a0f308a97637eea2c398693db40c211be1; pricing capture 8:23 ET, archive 8:25 ET. CIN–IND 4:30 ET (17 FD names, 39 mains, 279 alts); WAS–MIN 8 ET (18 FD names, 46 mains, 279 alts). 36 named players across books, 168 exact raw-pair joins and 336 fresh model rows; 1,660 unique alt rows. No other games have fresh player rows in this capture. Club injury reports checked, Brown questionable, Burrow limited/no designation, WAS Burks out, Oliver out, other flags in intake; not final gameday inactives. Keep V38 initial/expanded/final snapshots and existing individual-player research, no new scoring/rules/production changes. Next CIN–IND full player evaluation then WAS–MIN; current quote refresh and actual inactives unresolved; Christmas V37 closeout remains open. Historical checkpoints below are archival only.

## HISTORICAL CHECKPOINT — 2026-12-25 — WEEKEND PROSPECTIVE PLAYER-PROJECTION DECISION TRACE (V38; RESEARCH ONLY)

[Weekend decision trace](docs/research/ranking_audit/2026_wk16_weekend_ranking_decision_trace_v38.md), verified blob c188128e340d3c6bee1f8efb9ca01c235ceb57d8. Preserve existing player-first process and frozen rules; PRISM baseline, independent player assessment, explicit team opportunity × share × conversion and adverse scenario; independent projection order separate from exact quote eligibility, preserve before/after decisions with pregame evidence and timestamps; role/news recheck on surprise market moves, shared assumptions and unresolved statuses. No arbitrary candidate quota, new score, model or rule change, betting edge or guaranteed performance. Finish V37 Christmas audit when final evidence verified; then inventory weekend board and apply prospective trace. V37 remains partial and previous cohort comparisons have limitations.

## HISTORICAL CHECKPOINT — 2026-12-25 — CHRISTMAS PARTIAL OUTCOME AUDIT (V37; TWO GAMES COMPLETE, SEA–LAR PENDING)

[Exact partial grade and diagnosis](docs/research/ranking_audit/2026_wk16_christmas_partial_outcome_audit_v37.md), verified blob 2abe1e3ac6ebcdd738e84d12aec99e7b3d3b445c. V33 preliminary top five 4/5, nine completed rows 5/9; V34 revised top five 2/5, top two 0/2. Harvey/Shakir/Watson held at original lines but hit; Jacobs held and missed. GB–CHI official game center confirms Odunze16, Burden22, Jacobs29, Watson57; BUF–DEN final sport-feed leaders Cook56, Nix308, Bryant128, Harvey49, Shakir103 (official gamebook pending). Chicago shared passing pool and individual allocation collapsed (Williams120, Odunze2 targets, Burden4, Loveland5; no proven weather causation); Cook 16 rushes, 3.5 YPC, no role-loss assertion. Reuters at 11:07 ET pre-1pm reported potential Mixon start; club confirmed elevation afternoon. Missed targeted news reconciliation after V36 quote change; no Wilson outcome claim prior kickoff. Grade exact thresholds, not user's receipts, no EV inference. No model/rule changes. Full postgame audit when all games settled and official gamebooks accessible. 

## HISTORICAL CHECKPOINT — 2026-12-25 — OPERATOR-CONFIRMED WILSON QUOTE +104 (V36; HOLD MODEL-MAIN RECONCILIATION)

[User quote and Rule26 impact](docs/research/ranking_audit/2026_wk16_christmas_wilson_user_quote_v36.md), exact verified blob 3b80f86ebad60f909be49e934f61ae95ec453f91. User confirmed FanDuel Wilson 50+ rush yards +104 (not independently feed-verified, capture time unspecified); supersedes only scenario quote, preserve archived -260 at 8:51 AM. Changed price band from minus to model-agreement price check. Archived mean40.4875 and archived main63.5, model/49.5=.818; new exact FD main is needed, current model-side requirement not demonstrated. Fresh lead role flag remains, no automatic override or rank promotion. HOLD pending current main, actual role/availability; no other quote changes, production edits, EV or final clearance.

## HISTORICAL CHECKPOINT — 2026-12-25 — W16 CHRISTMAS ALL-DAY PRE-1 PM CONTINGENCIES (V35; RESEARCH ONLY)

[Pre-1 PM all-day research and 30 neighboring quote comparisons](docs/research/ranking_audit/2026_wk16_christmas_pre_1pm_contingencies_v35.md), exact verified blob f751e76a73b6d05d71084496bb7b8df848336ce5. [V34 preserved](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V34_2026-12-25.md). Operator requires all-day evaluation ready before first kickoff. Main raw and alt xmas file still 8:51 ET; official final reports, not gameday inactives; expected availability windows 11:30 AM/3 PM/6:45 PM ET. Weather rechecked: Chicago gusts near 28–33, Denver light, Seattle rain uncertainty modest wind. Proposed 12:40–12:45 ET snapshot, label all source times and late risk, never assume unrefreshed quotes. V34 exact quote scenario unchanged. Adjacent threshold math found Watson 40+ and Jacobs 30+ clear observed season floor but costly and not advanced; lower Cook/Burden rungs same historical clearance for more price; Wilson 60+ fails price-band model agreement. No new probability, bets, ticket, new rule or production change. Reconcile actual early inactives and any uploaded refresh; late unresolved availability separate, not guaranteed.

## HISTORICAL CHECKPOINT — 2026-12-25 — W16 CHRISTMAS HYPOTHETICAL FIXED QUOTE AND AVAILABILITY RECONCILIATION (V34; NOT ACTUAL LOCK)

[12 exact quote scenario checks](docs/research/ranking_audit/2026_wk16_christmas_hypothetical_quote_reconciliation_v34.md), fetched exact blob 2ed44fbed4a884aed4afdfa8669258293fdeb307. [V33 archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V33_2026-12-25.md). Operator explicitly asked to assume morning prices and expected active roles final for now. No actual pricing or inactive refresh asserted. Manual frozen Rule26 review using official 2026 logs and rounded W13–15 existing snap data plus W12 third-party chart; not canonical validator run. Five normal scenario checks pass (Odunze 40+, Cook 70+, Nix O233.5, Bryant 40+, Burden 30+), Wilson 50+ flagged fresh lead-back change separate; six exact quoted candidates held (Harvey snap average, Jacobs/Shakir/Mumpfield/Corum/Watson season floors; Shakir also fresh snap drop). No new rules, model, calibrated probability, EV, tickets, real final clearance, or assumed active blank box rows. Current quote capture 8:51 AM ET. Next actual active/prices and canon validator; no forced quota.

## HISTORICAL CHECKPOINT — 2026-12-25 — W16 CHRISTMAS PRELIMINARY RESEARCH RANKINGS (V33; NO FINAL CLEARANCE)

[Exact provisional queue and row reasons](docs/research/ranking_audit/2026_wk16_christmas_preliminary_research_queue_v33.md), verified blob 01ea49490871b1117c17e9065fc2f1e1e0a25ce6. [V32 exact archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V32_2026-12-25.md). Operator asked for current preliminary ranking after full research. Twelve named-market research candidates ordered qualitatively from 53-player/90-scope main/663-scope alt universe, no preset count. Exact 12 threshold/FD price joins verified against V31, unchanged 8:51 AM ET snapshot. Row-specific strength and counterevidence recorded. No calibrated probability, positive EV assertion, season hit rate inference, final cleared plays or ticket. Rule26 season/last-five/availability verification unresolved; Wilson role change flagged; Bryant and Wilson thresholds above baseline, not represented as model agreement. Rule and production unchanged. Official injury search yielded final reports, not gameday lists. Next: verify inactives by kickoff, fresh exact FD price, full frozen Rule26 and dossier flags, resolve rows or hold without forced exposures. 

## HISTORICAL CHECKPOINT — 2026-12-25 — W16 CHRISTMAS NAMED PLAYER PRIOR MODEL RELIABILITY (RESEARCH V32; PRODUCTION V30 AND FROZEN RULES UNCHANGED)

**Verified deliverables:** [393 profile-week historical trace rows](data/research/ranking_audit/2026_wk16_christmas_prior_model_trace_v32.csv), blob 89c7e05589511d053ac18b77f1e0392212c160cc; [131 player-market summaries](data/research/ranking_audit/2026_wk16_christmas_prior_model_profile_summary_v32.csv), blob 72f5a9c66cd5801520618617f5f2b2a94575a560. Both exact fetched after write. [V31 root exact archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V31_2026-12-25.md). All 53 named players, all 131 current identities including 41 excluded for accounting; 90 in scope, 270 possible calendar profile-week records W13–15. The current V31 boards/prices remain at 8:51 AM ET run 51794693806. No new probability, weighted score, rankings, selections, ticket, production change or rule change.

**Authentication:** W13/W14/W15 canonical board blobs d693d006ca757dbfec8051810f41a016733c3cb0, 0efa8cf18a5c629623db2ddb9f2bfa7019c5656b, edd9ad7979730d5921c49f5c76e1c79854106696. 312 complete unique archived FD pairs for these 131 identities (91/106/115); all exact match raw FD event/player canonical key/team/opponent/market/line/over and under prices, latest eligible raw timestamp <= archived timestamp and both strictly before scheduled and official kickoff. No duplicate current-market snapshot choices. Reopened all16 official gamebooks, independently checked visitor/home, game dates, UTC actual kickoffs, final rushing/passing/receiving tables, active-vs-inactive; all existing V31 numeric actual and opportunity fields matched; filled six previously missing QB rush actuals for Love and Caleb outside scope only. 393 historical records = 381 played, 12 inactive; 312 archived matches =310 played plus2 inactive (Keon W13 rec yards and catches), neither inactive priced row graded. Gamebook stats absent and active snap participation recorded -> zero (not DNP); explicitly confirmed Loveland W13–15, Swift W14, Keon W13 inactive. Existing snap percentage reused, not new snap parsing. Historical source paths and blob hashes in rows. SEA W13 actuals verified but no canonical archived model rows, not a model miss. No hindsight substitutions or invented probability.

**Scope coverage and grade:** W13 62 graded/26 active missing/2 inactive; W14 71/14/5; W15 80/9/1. Total 213/270 graded (49/53 names have at least one valid current-scope prior grade), 49 played missing model rows,8 inactive (1 historically priced but NOT graded). 118 mean-implied directions correct,95 incorrect, 0 push/tie, 55.4% descriptive, not betting ROI or calibrated edge; market outcomes and weeks dependent. 57/90 profiles have3 valid,18 have2,6 have1,9 have0. 18 profiles with >=2 all actuals > mean,12 all < mean; 16 and5 respectively with 3/3. Do not convert tiny samples to trend/probability. Nine absent-history profiles: Melton yards; Brooks rec yards/catches/combined; Redman yards; Loveland yards (inactive all3); Burden rush/combined; Franklin yards. Excluded identities 97 graded for accounting only and1 inactive priced, not used in scope inference.

**Named evidence (forecast mean / contemporaneous FD main / official actual):**
- Jacobs rush 33.7/57.5/69,39.0/54.5/76,51.1/65.5/82, three underprojections, direction0/3. Average actual minus mean+34.4; current 44.0 baseline and post-return actual workload warrant independent disagreement, not ad hoc override.
- Corum rush 53.9/69.5/107,54.3/76.5/93,55.0/93.5/149, under all3 / direction0/3; mean error+61.9; actual changed packages and role, today's SEA outside-zone defense and long-run dependence limit transfer.
- Bryant receiving 25.8/25.5/115,34.2/34.5/79,37.0/43.5/84, under3/3 but correct direction1/3. Target share/coach progression supported; conversion not fixed.
- Harvey rec yards 23.2/16.5/49,25.0/24.5/66,22.1/26.5/39 (under3, direction2/3), catches under3/direction1, rushing over3/direction2; market-specific opposite bias and injury return, no perfect catching extrapolation.
- Mumpfield rec 21.4/44.5/33,23.8/49.5/47,25.0/51.5/45 (under3 but correct direction3/3 because actual stayed below those historical lines; not a current-side conclusion). Current different FD42.5 cannot inherit old direction. Shakir under3/direction2 on high YAC, Odunze under3/direction2 with Loveland absent, Savion under3/direction2 but role transition first full Kraft-absent W15, Parkinson under3/direction0 with unstable allocation, Monangai under3 rushing with W14 solo-back explicitly noncomparable.
- Wilson rush only W14/15: 38.1/24.5/72,39.3/37.5/49 (under2, direction2); W14 prior backup and W15 partial injury handoff, not current full lead evidence. SEA W13 missing model, current lead comparison W4–7 verified previously, no forecast for earlier comparable games inferred.
- Kincaid rec prior 35.5/38.5/41,40.9/38.5/38,40.8/39.5/6 (direction0/3, model below1 above2; target share not collapsed W15). Stafford passing direction1/3 and error -62.4 mean, actual 126/236/180 under changing offensive personnel. Nix under3, correct3 as attempts rose but YPA fell; W13 blowout included. Waddle correct3 with mixed mean errors, not proof of stable production.
**Interpretation:** historical projected mean error and mean-implied historical line side are different questions. Record both, with game-state labels: inactive, prior backup/noncomparable, partial transition, paired/solo role, injury return, personnel changes, negative scripts, explosive conversion; do not imply all healthy-played games are comparable. Current-model baseline not rewritten. No forced market exposure or count.

**Next:** verify official gameday availability, updated FanDuel raw/main/alt source and captures per game, and exact latest line/price; repeat official search at this checkpoint returned only Dec24 final reports, no game-day inactive lists sourced. Compare current evidence with historical market-specific diagnostic without turning the three-game descriptor into a gate; resolve frozen eligibility conflicts separately, then report uncertainty. No current model rerun or refresh asserted. Retain V31 median alternate-table anchor finding and 319 unsupported within-scope cells, no guessed probabilities.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS FULL-SLATE MARKET RECONCILIATION (RESEARCH V31; PRODUCTION V30 AND FROZEN RULES UNCHANGED)

**Verified:** [131 main-market reconciliations](data/research/ranking_audit/2026_wk16_christmas_full_market_reconciliation_v31.csv), blob 37d43bcca8a815b123686db61eaa2d446391da29; [899 alternate quote reconciliations](data/research/ranking_audit/2026_wk16_christmas_alt_quote_reconciliation_v31.csv), blob 12f7c1546baf84e0b5d479dda318e5ddd6715be7; both exact fetched after write. [Prior V30 root exact archive](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V30_2026-12-25.md). All 53/53 first- and second-stage researched named players joined to all 131 main identities with two archived sides and matching team, player, market, line and rounded model mean; 899/899 exact raw quote to alt-edge identity/side/threshold/price and main identity joins. Source run 51794693806, capture 8:51 AM ET Dec25, exact input commit 77f3f8a17c42049dc93749e3957d38a4754be077. Main 90 existing-scope research identities (GB–CHI34, BUF–DEN30, LAR–SEA26); excluded 35 WR/TE catches and 6 QB rush (41 total). Alternates 663 in scope (235/232/196), excluded 197 WR/TE catches and39 QB rush (236 total). Of 663 in scope, 344 archived probability table cells present, 319 unsupported; all 899 total 528 present/371 unsupported (327 fraction,44 count cell). No new probability, estimate validation, tickets, rank cutoff, picks, production edits, or new thresholds.

**Critical pricing provenance:** Archived alt-edge main_line is NOT always exact FanDuel main line. 448/899 quotes across49 identities differ (451 match). 220 of the differing quotes have existing numerical table cells. All 899 reference lines exactly equal median of available raw DraftKings/FanDuel main lines (raw 260 rows, two books); this identifies a cross-book median reference, not wrong raw prices. E.g. Love 263 median vs FD261.5; Wilson rec13.5 vs FD12.5; Bryant, Corum and other market refs must be read individually. Preserve median main_line and its original fraction separately from descriptive FD fraction; neither is an individualized success probability. No re-anchoring or recalculation of archived probabilities. Main-line exact source remains FD. Rule scope maintained.

**Non-ranking qualitative market annotations:** 90 within scope: 9 ACCESS established individual opportunity (not yardage floor), 9 CHANGE role-state evidence incl supported receiving return (not new probability), 33 CONDITIONAL script/allocation/conversion, 30 SPARSE current access, 6 POOL QB pass attempt/efficiency, 3 RETURN unresolved return/competition. Labels document mechanisms, not new gates, tiers, picks or numeric weights. ACCESS: Watson/Burden/Odunze/Kincaid/Moore/Shakir/Waddle/JSN receiving and Cook rushing. CHANGE: Jacobs rushing/combined, Savion receiving (small regime sample), Bryant receiving, Harvey receiving/catches (role predates injury), Corum rushing, Mumpfield receiving, Wilson rushing. RETURN: Loveland/Roush/Keon receiving. Same player market labels differ (Harvey rushing conditional, Cook receiving sparse, Wilson receiving conditional). Every row has evidence, sources, original mean/SD/line/prices, recent W13–15 opportunity/actuals, observed above/equal/below exact threshold counts. Descriptive counts use active observations only, NA for DNP or unavailable and 0 for active zero; not a comparable-only hit record, probability, ranking score or independent sample of alt quotes. Combined opportunity is carries + targets (not touches). Wilson backup recent window not role comparable; Jacobs return W13–15; Harvey perfect catch rate not extrapolated; Corum long runs/opponent matter. This is player-first evidence, not a model rewrite.

**Shared game risks:** GB–CHI wind/secondary and Loveland return redistribute opposing and teammate opportunities, two Chicago backs' paired carry shares constrain allocations. BUF–DEN passing volume/pressure, multiple dependent receiver targets and shared backfields, Cook gap-concept fit with linebacker injuries but explosive dependency. LAR–SEA changed backfields plus strong opposing defenses, Rams multi-TE allocation and low team pass pool, JSN target dominance with pass-volume and conversion dependence. No assumption of independent outcomes or script certainty. Official injury search repeated for all three windows; returned final reports only (GB/CHI Loveland expected return without designation, DEN Singleton/Cooper OUT, BUF Rousseau Q, LAR Speights/Adams OUT, SEA Charbonnet/Jobe OUT); no game-day inactives sourced. No current prices beyond original 8:51 quote; no final lineup or price validation.

**Next:** complete player/market-local historical PRISM audit against strictly pregame archived W13–15 exact contemporaneous lines and W13–15 actuals, matching event and kickoff provenance; use only valid comparable-state interpretation after labels (three observations maximum in this window, not proof of lasting edge). Prior boards available, no historical model directional grades computed in this checkpoint; descriptive recent counts use today's archived line instead. Then reconcile official game-day inactives and latest qualified pricing by kickoff, and independently verify historical rule/eligibility conflicts without changing V30 or frozen rules. No forced market mix or arbitrary list count; no automatic mean-gap, short streak or low-threshold clearance.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS LAR–SEA SECOND-STAGE INDIVIDUAL RECONCILIATION (CHRISTMAS RESEARCH CHECKPOINT V30; NOT A PRODUCTION MODEL VERSION CHANGE)

**Verified deliverable:** [17 LAR–SEA second-stage dossiers](data/research/ranking_audit/2026_wk16_lar_sea_role_route_reconciliation_v30.csv), exact fetched blob 190f68803e145202c8a7698e0e09584cd14b0bfc. Previous V29 root preserved exactly [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V29_2026-12-25.md). First pass AND second stage 53/53 named players (GB–CHI18, BUF–DEN18, LAR–SEA17). Morning run 51794693806: 131 main identities, 899 alt quotes, 90 main identities within existing research scope (34/30/26). LAR 40 mains, 267 alternates; no refreshed pricing, new probability, final ranking, picks, tickets, production changes, or revised rules. V30 production and frozen rules remain binding. Raw current replay route_rate_current missing for all 17; independent route chart attributed to Sharp, not validated GSIS. No guaranteed individual coverage assignments. All target shares below use named official gamebook targets unless stated otherwise (not QB attempts).

**Wilson comparable role:** [official logs](https://www.seahawks.com/team/players-roster/emanuel-wilson/logs/) W4–7 21/81,20/61,14/52,24/100 =79/294 (3.72 YPC),6 catches65,85 total touches359 (4.22); both Price and Charbonnet unavailable per [club W8 report](https://www.seahawks.com/news/jadarian-price-zach-charbonnet-active-as-expected-for-seahawks-week-8-game-vs-bears). W2 excluded because Price played. W13–15 33/208=6.30 YPC; two longest runs31+47 account37.5%; W13/14 blowouts; W15 injury handoff. W12 official gamebook lists inactive; W9 blank production not inferred injury. [Final report](https://www.seahawks.com/news/zach-charbonnet-josh-jobe-ruled-out-for-seahawks-week-16-game-vs-rams) confirms expected lead with Charbonnet OUT, Price IR, Jones depth and Mixon possible elevation (not confirmed). 40.488 rush mean mixes backup context; 14 or18 carries at comparable3.72=52.1 or67.0 descriptive sensitivity, not forecast. Comparable receiving range0–39 (65 total); do not extrapolate W15 37. LAR #7 run defense, Speights OUT, Garrett Q.

**Rams backfield:** team confirms [two-back packages](https://www.therams.com/news/how-rams-offensive-players-are-adapting-to-new-two-running-back-personnel-groupings) since W10, 20/21/22 plus 13. Corum W10/12/13/14/15 106/633=5.97, last3 57/349=6.12; longest three45/47/22 contribute32.7%, remainder54/235=4.35. W14 down18, snap32% but 61.1% team carries; Sharp second half7 snaps vs Kyren26. NFL NGS Corum outside zone6.2 vs SEA allowed3.2 on that run type; Sharp SEA RB3.2, subs3.3, historical Rams matchup heavy boxes69.7% (not current projection). 51.324 model mean materially disagrees with workload; conversion and negative script remain conditional. Kyren last5 40/152, last3 16/83 plus four catches16, 57/71/42% snaps; W14 zero targets despite71% snaps. Toe issue secondary report, no current status or causal claim. No automatic receiving share offset.

**Rams target allocation:** five comparable W10/12/13/14/15 (both starting WRs out) total130 named targets. Mumpfield26/130=20%, 275 yards; last3 17/83=20.5%,7.35 YPT, 33/47/45 yards with strong snap access. Club [coach confirms development](https://www.therams.com/news/consistency-is-key-konata-mumpfield-s-2026-emergence-a-continuation-of-maximizing-his-opportunities-as-a-rookie-in-2025). SEA WR6.6 YPT external, Jobe OUT, Diggs/Pritchett potential replacements. Parkinson24/130=18.5%, last3 20/83=24.1%; W10/12 11/-1 yards. W15 Parkinson and Higbee both16 routes57.1% of dropbacks per [Sharp](https://www.sharpfootballanalysis.com/fantasy/rams-seahawks-week-16-fantasy-football-preview-nfl-worksheet-rich-hribar-2026/) but 10 vs1 target. Higbee20/130=15.4%, W14 9 targets but W15 1 despite increased snaps; Klare W15 10 routes35.7%, W12 55% snaps zero targets, W10 active zero, only5/130. Daniels, Smith, Atwell rotational sparse access; no automatic target boost from injuries. Official W10/W12 gamebooks linked in artifact.

**SEA target allocation and QBs:** Darnold W12 return (quad/rib, missed W9/10) W12–15 88 attempts803 yards, 9.125 YPA; remove W14 89-yard completion descriptively 87/714=8.21. W12 9 sacks with different OL, last3 five sacks. W13/14 blowouts, W14 backup late. Stafford current packages W10/12/13/14/15 133/931=7.00 YPA, last3 84/542=6.45; W14 increased volume chasing; Seattle #1 net pass (161.5/game). W12–15 SEA named targets84: JSN28/84=33.3%,406 yards; provider 58.7% air share,4.02 YPRR, W13–15 16/20/27 routes; club McDuffie matchup anticipated, no shadow certainty. Kupp14/84=16.7% but W13+14 2/32 vs W15 7/28 (both team volume and individual share changed). Barner13/84=15.5%, last3 two long catches62/92 yards; Shaheed6/84=7.1%, W15 no targets though62% snaps; Horton1/84=1.2% and falling snaps, no conflation with returns. No QB rushing research clearance.

**Availability/environment:** [Rams final](https://www.therams.com/news/rams-injury-report-week-16-2026-at-seahawks-davante-adams-ruled-out-and-omar-speights-ruled-out-josh-wallace-no-game-status-designation): Adams and Speights OUT; Garrett Q; Stafford FP elbow and Higbee FP rest/no designation; Wallace returns. SEA Charbonnet/Jobe/Neal OUT; Lawrence/Okada/Pritchett no designation, Charles Q, Nelson FP. No game-day inactive list retrieved at this checkpoint. [Kickoff forecast](https://www.nflweather.com/games/2026/week-16/rams-at-seahawks) ~45F winds8 mph gust15; hourly 13% rain vs broader day80%; alternate weather snapshots differ in rain probability. Recheck near kickoff; no severe-wind assumption.

**Next:** cross-game market-specific research reconciliation, preserving role/share vs game opportunity vs conversion vs event-specific risks. No automatic clearance from apparent mean gap, hit count or low threshold; no forced positional exposure or predetermined count. Validate current official inactive reports and pricing before any claim of current-market validation. Maintain separate model baseline and independent evidence, missing data flags and frozen policy.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS BUF–DEN SECOND-STAGE INDIVIDUAL RECONCILIATION (V29 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**Verified deliverable:** [18 BUF–DEN second-stage dossiers](data/research/ranking_audit/2026_wk16_buf_den_role_route_reconciliation_v29.csv), blob 6775bf4ee96e8d74569f9bb10aaf9dfbe5c1ca46, exact fetched after create. V28 GB–CHI root archived exactly [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V28_2026-12-25.md). 36/53 second-stage complete (18 GB–CHI,18 BUF–DEN), 53/53 first-pass. BUF–DEN 43 main identities,30 within permitted scope,313 alt quotes on morning run 51794693806. No refreshed prices, new probabilities, ranks, picks, tickets or production changes. Current replay route_rate_current missing for all 18; secondary charts are attributed and provider-specific, no individual assignment, no raw GSIS verification. Sharp's W15 Sutton 1/3 yards conflicts with official 1/26; official gamebook/club wins, other external chart metrics are best-effort not certified. Harvey YPRR club3.1 vs Sharp2.90, do not average provider definitions.

**Backfields:** Harvey W13 return after knee IR, four missed games ([transaction](https://www.denverbroncos.com/news/broncos-activate-rb-rj-harvey-from-ir)), Dobbins waived. Pre-injury six games 25 catches217 yards (36.2/game),24 rushes87; W13–15 18/18 targets154 rec yards (51.3/game),12 carries50; 18/99 team targets18.2%, snaps25/37/48%, secondary backfield rush share12.9/12.5/35.3%. Receiving role predates return and strong current opportunity; no 100% forward catch rate. Buffalo club preview confirms38 RB receiving yards allowed/game. Model24.4 rec,24.7 rush separately reconciled. Coleman W8/9/11/12 Harvey out 67/235 rush and20/158 receiving; W13–15 42/177 and6/37; separate team carry pool40/21/21, shares45/66.7/47.6%, 31% W15 routes external, all3 inside5 backfield touches in short postreturn sample. Dobbins and game script confounded, no causal estimate. Cook W13–15 49/264,5.39 YPC; two longest W14/15 34/48 account82 yards31.1%, remaining47/182=3.87 descriptive not forecast. Earlier W9–12 31/107,18/157,22/89,32/117. External run-type chart 46.9% man/gap, DEN allows5.2 YPC on man/gap; DEN Singleton and Cooper ruled out, Roach Q. Cook recent targets2/3/0. Johnson sparse3 carries/5 targets last3; Davis 2 carries/0 targets.

**Receivers:** BUF team targets31/33/27=91. Shakir21/91=23.1%,288/21=13.71 YPT vs season10.6, external206 YAC of288; Moore21/91=23.1%,246/21=11.71 vs season9.69; W15 first half6 targets109 yards, second2/4. External Moore outside76%, man32.1% TPRR vs zone21.9%; DEN outside7.8 YPT, no verified shadow. Keon inactive W13 then 10/60 targets (16.7%),38 yards (3.8 YPT), high snaps but not equal conversion. Kincaid W11 inactive thumb/ankle, W12 limited practice/questionable then 2/13; W13–15 16/91 targets (17.6%),85 yards, W14→15 shares15.2→14.8% vs YPT7.6→1.5; secondary W15 routes71.4% (second highest since W5), so no demonstrated W15 role collapse, nor causal injury explanation. External DEN slot TE 25/29 catches,10.1 YPT small subset. Knox6/91 targets/26 yards; Latu out no automatic allocation. DEN team targets27/33/39=99. Bryant W9 activated ankle IR, W9/11/12 56/32/42 yards; W11 gamebook injury and returned, W12 full practice; last3 23/99=23.2%,278/23=12.09 YPT vs season10.6; 30 routes W15 external, >=30 in3/4,27% targeted on routes over4; early-down share25%, secondary RotoBaller man coverage40% TPRR conditional W10–15. [Coach confirms progression](https://www.denverbroncos.com/news/next-day-notebook-a-closer-look-at-the-broncos-game-winning-td-drive-wr-pat-bryant-s-progression). 37.3 mean disagreement warrants investigation not automatic replacement. Waddle17/99,115 yards, W15 8 targets and14 yards despite external156 air yards, ankle listed full/no status W15; not demonstrable injury/role loss. Sutton7/99 targets,41 yards; exact W15 26 confirmed. Franklin9/99,97 yards, W14 one target37. Trautman7/99,82 with32-yard W15 catch; Engram5/99,57, W11 8 targets74 yards not recurring. No forced low-rung or market exposure.

**QBs/weather:** Allen 93/769=8.27 YPA, trailing by double digits all 3; external second half46/400. Nix106/898=8.47 YPA, rising attempts27/37/42 but falling YPA9.56/8.49/7.76; higher yardage predominantly volume, not improving conversion. Rousseau Q, McGlinchey Q (W15 exited), secondary pressure splits. [DEN final report](https://www.denverbroncos.com/news/injury-report-ilb-alex-singleton-and-olb-jonathon-cooper-ruled-out-2-players-questionable-for-christmas-day-game-vs-bills), [BUF report](https://www.buffalobills.com/news/buffalo-bills-injury-report-and-practice-squad-elevations-vs-broncos-week-16); no game-day inactives found on search. [NWS-derived forecast](https://snapradarsports.com/nfl/weather/bills-at-broncos) checked 1:26AM ET 53F wind3 gust6 dry; [NFLWeather](https://www.nflweather.com/games/2026/week-16/bills-at-broncos) 48F wind1 gust5 dry kickoff, possible snow late. Forecast not observed.

**Next:** LAR–SEA second-stage 17 players, compare conditional roles (injuries/return, run pool vs share, personnel and charting), then reconcile all three games at market-specific research/reliability level; confirm official inactives and latest prices per window. Preserve frozen rules and baseline-vs-independent research split. No calibration from hit rates, no arbitrary list length.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS GB–CHI SECOND-STAGE INDIVIDUAL RECONCILIATION (V28 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**Verified deliverable:** [18 GB–CHI second-stage dossiers](data/research/ranking_audit/2026_wk16_gb_chi_role_route_reconciliation_v28.csv) blob c0f7675bc58825d9635c163cdd4e23f47b6bae09, fetched byte-for-byte after write, 18 named rows. Previous V27 root preserved exactly [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V27_2026-12-25.md). All 53 first-pass dossiers still retained; second stage 18/53. 48 main identities, 34 within permitted scope, 319 alternate quotes for GB–CHI morning run 51794693806; no new pricing refresh, probabilities, rankings, final clearance, production changes or thresholds. Actual current replay route_rate_current missing for all 18. External charting is attributed to Sharp Football's Dec22 worksheet and is not verified GSIS raw charting; distinct denominators (team targets, targets per route, share of team dropbacks) and provider differences must not be conflated. No individual CB shadow or actual game-day coverage assigned.

**Opportunity:** Jacobs return W13 after finger injury (W9 partial, W10/12 missed, W1–6 exempt) 18/19/22 rushes for69/76/82, 59/227=3.85 YPC versus season form3.23; shares69/73/56% of team26/26/39. 44.02 model mean versus changed current workload; 18 x3.23=58.1, 18x3.85=69.3 merely sensitivity, not projection. W5 not comparable (Jacobs and Caleb absent; Simmons later acquired). Brooks secondary variable. Chicago both-active W11/12/13/15 Swift43/176, Monangai37/130 of team107 carries (40.2/34.6%); separate W8 Monangai absent (Swift27/69), W14 Swift inactive (Monangai21/82). W15 nine touches each first half; secondary chart Swift4/5 second-half backfield touches chasing, 57.1% routes vs Monangai35.2% in paired games. Both outside-zone specialists, GB outside-zone defense weaker; favorable run type does not imply two lead workloads.

**Receiver comparisons:** W8/9/11 (Caleb and Loveland healthy games) vs W13–15 (Loveland absent), denominator 89 vs84 team targets. Odunze17/89=19.1% to19/84=22.6%, YPT11.29→15.47; Burden21/89=23.6% to19/84=22.6%, YPT7.76→9.89, so his rise is not a demonstrable share increase; Raymond14/89=15.7% to17/84=20.2%, YPT4.29→6.41; Thomas8/89=9.0% to4/84=4.8%; selected small windows, no causal claim. W12 Loveland partial excluded; W6/7/8/9/11 healthy Loveland with Caleb 65/69/65/54/29 yards, average56.4 versus baseline28.0 now return uncertainty. Roush W15 33 routes75% on external chart but only3 targets. Watson recent29/96=30.2% share versus season23.2%, 207/29=7.14 YPT vs season10.61; Golden20/96=20.8% vs26.1%, 268/20=13.4 YPT vs season9.21. W5 explosive production not reusable forecast. Savion W14/15 11/67=16.4% targets, external chart 59 Kraft-off routes and25.4% targeted; club confirms developing WR3 role, W15 only full post-Kraft game; receiving change not proof of rushing role. Jonnu22 W15 routes, Redman11, low target access. Melton sparse. QB attempts versus conversion decomposed.

**Weather/availability update:** [NWS-derived secondary forecast](https://snapradarsports.com/nfl/weather/packers-at-bears), checked 2:26 AM ET: 30F, WSW18mph gust30 at kickoff, 0% rain/snow; [FootballDB](https://www.footballdb.com/games/weather.html) updated 12:20 AM ET, 28F WSW19mph. Forecast, not observed. [CHI latest official report](https://www.chicagobears.com/news/injury-update-colston-loveland-among-three-key-bears-players-expected-to-return-against-packers) expected Loveland return and Booker/Lewis availability; Gordon/Phillips/Hicks out. No official game-day inactive list retrieved; check window as appropriate. Source URLs and official recent gamebooks embedded in CSV.

**Next:** BUF–DEN second-stage individual role/comparable opportunities, route/coverage/formation evidence, independent corroboration and uncertainty; then LAR–SEA. Preserve market-specific frozen scope, no forced count or market exposure. Separate team opportunity, share, efficiency; no final ranking without state verification and current price assessment; do not mistake empirical past hit rates for calibrated future probabilities.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS ALL 53 FIRST-PASS DOSSIERS (V27 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**Third game:** [17 individual LAR–SEA dossiers](data/research/ranking_audit/2026_wk16_lar_sea_individual_dossiers_v27.csv) blob ac1fa708131fd5211d36793d675c72787dd9df4f, exact verified after write. Six official gamebooks linked per player (KC at LAR, LAR at SF, DAL at LAR; DAL at SEA, NYG at SEA, SEA at PHI). All 17 named players, 40 main identities and 267 alternate quotes accounted for at run 51794693806 8:51 AM ET; 12 WR/TE catch-count and two QB rush main identities excluded; 26 permitted main identities, not validated plays. All 17 exact replay route_rate_current values missing. First-pass total 53/53 across three games, 131 main identities, 899 alternate quotes, no ranked board, final clearance, probabilities, tickets, production changes or new weights. Exact prior V26 root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V26_2026-12-25.md).

**Game environment:** [NFL capsule](https://media.nfl.com/content/dam/communications/football-communications/2026/capsules/Week%2016%20Capsules.pdf) LAR/SEA pass offense224.1/206.0, rush144.4/123.6, pass defense196.5/161.5 (#5/#1), rush defense98.2/91.1 (#7/#4), points allowed19.1/16.6, sacks26/40. Morning SEA -3.5, total38.5. [Weather](https://www.nflweather.com/games/2026/week-16/rams-at-seahawks) 45F wind8 gust15, possible rain; [AccuWeather secondary via Yahoo](https://sports.yahoo.com/dailyfantasy/research/weather) 48F/8mph/20% precipitation. Not observed kickoff conditions; refresh. [LAR](https://www.therams.com/news/rams-injury-report-week-16-2026-at-seahawks-davante-adams-ruled-out-and-omar-speights-ruled-out-josh-wallace-no-game-status-designation) Adams/Speights OUT, Garrett Q, Wallace/Young/Stafford/Higbee no status. [SEA](https://www.seahawks.com/news/zach-charbonnet-josh-jobe-ruled-out-for-seahawks-week-16-game-vs-rams) Charbonnet/Jobe/Neal OUT, Charles Q, Lawrence/Okada/Pritchett return; Diggs or Pritchett potential Jobe replacement, no individual assignment. [McClendon IR](https://www.therams.com/news/injury-updates-warren-mcclendon-jr-out-for-remainder-of-2026-season-after-sustaining-ruptured-tricep-latest-on-wide-receiver-davante-adams-entering-week-15-cowboys), Quessenberry replacement played full W15. Nacua/Whittington IR [transactions](https://www.therams.com/team/transactions/2026). No game-day active confirmation yet.

**Critical role reconciliation:** [Rams coach/team personnel report](https://www.therams.com/news/how-rams-offensive-players-are-adapting-to-new-two-running-back-personnel-groupings) confirms 20/21/22 and 13 personnel in response to injuries, so overlapping snaps do not identify carry/receiving roles. Corum W13–15 19/11/27 carries, 107/93/149 rush yards, 83/32/81% snaps, shares70/61/73% of team27/18/37; W14 deficit18 suppressed run pool despite majority carries; long45/47 W13/14 vs22 W15; W15 seven of last nine offensive plays his carries [team recap](https://www.therams.com/news/blake-corum-paces-rams-offense-against-cowboys-with-fourth-game-of-100-or-more-rushing-yards-in-last-five-games). Mean51.3 vs73.5, exact replay recent carry adjustment WITHHELD_ANOMALY, do not mechanically accept or recalibrate; SEA allows3.5 YPC per club [preview](https://www.seahawks.com/news/what-to-watch-in-the-seahawks-christmas-night-game-vs-the-rams). Williams4/6/6 carries14/35/34, snaps57/71/42%; W14 0 targets despite 71% snaps. Wilson W13–15 14/10/9 carries87/72/49, snaps32/27/45, W13/14 blowouts and long31/47; W15 Charbonnet exit, 46 rush yards and37 receiving in second half. Wilson expected lead; Price out season [club](https://www.seahawks.com/news/quenton-nelson-back-for-seahawks-jadarian-price-anthony-bradford-out-for-season); possible Joe Mixon elevation, Velus Jones remains. Earlier high-carry games W2/4/5/7 21/21/20/24 carries92/81/61/100; 334 yards/86 carries=3.88 YPC, [official logs](https://www.seahawks.com/team/players-roster/emanuel-wilson/logs/), Charbonnet did not debut until W8 and Price missed W4–7 [club](https://www.seahawks.com/news/jadarian-price-zach-charbonnet-active-as-expected-for-seahawks-week-8-game-vs-bears). These are better comparators but not guaranteed workload. Model40.5 rush vs63.5 and51.6 combined vs80.5; no substitute forecast without scenario work.

**Receivers/QBs:** Mumpfield 92/97/85% snaps, targets4/7/6 and33/47/45 yards, model29.2 vs42.5. Parkinson snaps83/59/87, targets4/6/10 and29/43/71 (W15 36% team targets), model25.6 vs30.5; Higbee snaps85/63/79, 3/9/1 targets33/37/4; Klare 1–2 targets and16/11/25 on55/22/67% snaps. Daniels, Atwell, Smith sparse target access, W14 trailing WR snap spike; cannot infer stable WR1 from depth labels or low rung. JSN 3/9/8 targets and32/171/65, W14 89-yard long, W13 team13 targets, W14 team19, W15 team28; season form target share36.2%. Kupp targets1/1/7 and12/2/46, secondary-role share may change by script; Shaheed 3/2/0 despite stable52/61/62 snaps; Horton 0/0/1 on decreasing41/27/23. Barner snaps90/75/95 but only2/2/3 targets and34/10/48 yards with long34/28 W13/15. Stafford22/34/28 attempts126/236/180 (3/4/0 sacks), Darnold14/18/28 attempts137/234/221, W14 relief QB in blowout, 89-yard JSN play distorts YPA. SEA starting OL restored per club preview; opponent front still tough. No verified route counts or man/zone individual player assignments.

**Next:** complete deeper game-process/role comparator and route/formation/coverage reconciliation with source-qualified evidence starting early game; distinguish current-state availability vs late inactive/elevation changes, team attempts/targets vs share and efficiency. Compare each eligible market's opportunity reliability and PRISM disagreement independently, preserve no forced count or exposure and price-specific frozen eligibility separately. First-pass is not final assessment. Verify official inactives and prices per window (1 PM, 4:30 PM, 8:15 PM ET). Do not equate retrospective hit frequency with calibrated predictive confidence.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS BUF–DEN FIRST-PASS DOSSIERS (V26 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**Second game first-pass:** [18 individual BUF–DEN dossiers](data/research/ranking_audit/2026_wk16_buf_den_individual_dossiers_v26.csv) blob 002e736e6f7962e2d0ca65af5530ddcae4b07c06, fetched and verified exact. Six official NFL gamebooks in every applicable row (BUF at NE, BUF at GB, CHI at BUF; MIA at DEN, DEN at NYJ, DEN at LV). Manual transcription W13–15 actual offensive snap %, attempts/targets/carries, outputs, current role, independent baseline assessment and all main model means/lines, DNP distinguished from actual zero. Current total 36/53 named priced players first-pass, 17 LAR–SEA pending. Run 51794693806, morning 8:51 AM ET capture as V24. BUF–DEN 43 main identities, 11 WR/TE catches and two QB rush excluded, 30 permitted market identities (not eligible/validated plays); 313 alt quotes previously reconciled. Exact replay route_rate_current missing for all 18, individual route/CB assignments not certified. No rankings, completed dossiers, picks, new thresholds, weights or production changes.

**Team/availability:** [NFL capsules](https://media.nfl.com/content/dam/communications/football-communications/2026/capsules/Week%2016%20Capsules.pdf) BUF/DEN scoring30.3/24.1, pass230.6/207.7, rush148.5/92.4; pass defense234.6/209.4 (#27/#9), rush defense100.5/124.1 (#8/#24), sacks35/42 (#14t/#3). [DEN final report](https://www.denverbroncos.com/news/injury-report-ilb-alex-singleton-and-olb-jonathon-cooper-ruled-out-2-players-questionable-for-christmas-day-game-vs-bills) Singleton/Cooper OUT; McGlinchey/Roach Q; Jones/Onyedim available (est. FP), Bonitto full no status. [BUF final](https://www.buffalobills.com/news/buffalo-bills-injury-report-and-practice-squad-elevations-vs-broncos-week-16) Latu/Jackson/Durant OUT, Rousseau Q, Gaines IR; White/Mathis elevated. [NWS-derived secondary forecast](https://snapradarsports.com/nfl/weather/bills-at-broncos) 53F, wind3mph gust6, dry at kickoff; second source https://www.nflweather.com/games/2026/week-16/bills-at-broncos 48F/light wind, later snow chance. No direct NWS point or observed weather asserted. [DEN depth](https://www.denverbroncos.com/team/depth-chart/) (Dec22) lists Nix QB1 and Harvey OR Coleman, Bryant behind Sutton; observed role rather than depth labels authoritative for inference. [BUF depth](https://www.buffalobills.com/team/depth-chart). [BUF preview](https://www.buffalobills.com/news/bills-at-broncos-preview-how-the-afc-s-best-matchup-with-each-other-ahead-of-christmas-day) Surtain outside/Denver back end and Nix recent passing; no individual shadow claim.

**Independent findings:** [Harvey activated W13](https://www.denverbroncos.com/news/broncos-activate-rb-rj-harvey-from-ir) after four games missed (knee), [Dobbins waived](https://www.denverbroncos.com/news/broncos-designate-rb-rj-harvey-for-return-from-ir-waive-rb-j-k-dobbins) pre-W13. Harvey snaps25/37/48%, targets/catches 5/7/6 each, yards49/66/39, carries4/2/6 for17/15/18; team targets27/33/39, his target share18.5/21.2/15.4%, not a 100% catch-rate projection. Mean24.4 receiving below all three return games, 24.7 rushing above all three outputs; investigate market-specific role, do not auto-agree. Jonah Coleman snaps55/46/46%, carries18/14/10 for90/39/48 on team40/21/21, shares45/66.7/47.6%, 1/1/4 targets and3/0/34 receiving; W13 blowout and Harvey return distinguish team opportunity vs allocation. Cook15/14/20 carries for53/96/115 (34/48-yard longs W14/15), team26/28/29, target2/3/0 with66/60/64% snaps. Ray Davis3/8/8% snaps and0/1/1 carry; Ty Johnson stable28/31/28% but2/1/2 targets and2/1/0 carries. Allen31/34/28 attempts for217/256/296; W15 high10.57 YPA; Nix27/37/42 for258/314/326; W13 backup also passed in 41–10 win, W14/15 close wins; team pass volume and declining YPA separated.

**Receiving:** Bryant activated ankle IR Week9 [transaction](https://www.denverbroncos.com/news/broncos-activate-wr-pat-bryant-from-ir-make-series-of-roster-moves-ahead-of-week-9-game-vs-panthers), V5 W12 7 targets/42, W13–15 8/6/9 targets and115/79/84, 61/78/70% snaps; rec mean37.3 vs60.5 main, disagreement needs independent role/efficiency assessment. Waddle5/4/8 targets and44/57/14; W15 target increase and conversion collapse, no invented cause. Sutton0/6/1 and0/15/26 despite52/73/57% snaps; W13 pregame rest then full [report](https://www.denverbroncos.com/news/injuryreport/injury-report-all-broncos-on-active-roster-practice-as-full-participants-ahead-of-week-13-game-vs-dolphins), no cause assigned. Franklin3/1/5 targets14/37/46, W14 lone 37-yard catch 19% snaps. Trautman1/3/3 targets0/29/53 (long32 W15) with declining snaps65/57/48; Engram0/2/3 targets0/27/30, 40/40/59%. Shakir7/9/5 targets90/68/130 (61 & 50-yard longs W13/W15); W15 26 YPT vs season10.6 on lower 57% snaps; Moore5/8/8 and35/98/113 despite W15 snap dip; Palmer already IR since W9. Keon Coleman W13 inactive [club](https://www.buffalobills.com/news/buffalo-bills-inactives-vs-patriots-week-13); reported coach decision, no undisclosed specifics assumed; W14/15 snaps78/87%, targets4/6,15/23. Kincaid7/5/4 and41/38/6 (W14→15 share15.2→14.8%, team's targets33→27, conversion7.6→1.5), anomaly not assumed injury/role loss. Knox3/2/1 targets20/6/0, not dependent on snap count alone.

**Next:** last game LAR–SEA 17-player first-pass, then reconcile route/formation/coverage if source-qualified, full same-role history, anomalies and state changes, independent evidence vs baseline, game-time inactive updates and refreshed prices. No preset count, no forcing exposure, no production change. Exact V25 root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V25_2026-12-25.md); previous GB–CHI and intake checkpoints below.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS GB–CHI FIRST-PASS DOSSIERS (V25 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**First-game pass:** [18 individual dossiers](data/research/ranking_audit/2026_wk16_gb_chi_individual_dossiers_v25.csv) blob 3cbd4710d246b685977f0674294a93a0dea7d945, fetched and verified exact. Each row has W13–15 official offensive snaps, opportunity/production, role/context, baseline discussion and all archived main market line/model means in that profile. Fields with DNP or INACTIVE separated from played zero. Six NFL official gamebooks are per-row linked (GB at NO, BUF at GB, MIA at GB; JAX at CHI, CHI at MIA, CHI at BUF); manually transcribed, no automatic parsing/complete season replay asserted. Run 51794693806 (8:51 AM ET quotes). Current exact replay `player_form_consensus.csv.gz` blob 74a4d7977ad6d1e8ed84facf15b53149763bf4b5 decompressed raw SHA256 9be1b6b071763458a6575155a7c75fa8e9cc45492da9ad5566aec78d00fd870f equals manifest; all 18 priced players' route_rate_current missing, so no claimed individual route/CB assignment or full dossier clearance. Team data has reported coverage rates but team-level fields are not certified player matchups. Current depth sources: https://www.packers.com/team/depth-chart and https://www.chicagobears.com/team/depth-chart. Correct prior V24 sentence 'No QB rush in this compact main board': QB rushing rows DO exist, two for early game, six across slate (included in raw rush-yard totals), and are excluded under frozen rule 27. Early main identities 48: 12 WR/TE catches and two QB rush excluded; 34 permitted market identities, not validated plays. No picks, ranks, ticket, or production changes.

**Football:** [NFL Week 16 capsules](https://media.nfl.com/content/dam/communications/football-communications/2026/capsules/Week%2016%20Capsules.pdf): GB pass offense 263.9 (#2), rush 79.7 (#32); CHI pass offense 245.3 (#9), rush 135 (#6); GB pass/rush allowed 190.8/129.8 (#4/#27), CHI 227.3/111.9 (#20/#13t); GB/CHI possession 28:55/32:34 (#29/#2). Prior GB 31–7 CHI meeting not same personnel (Caleb, Simmons, Parsons absent; [CHI preview](https://www.chicagobears.com/news/game-preview-packers-vs-bears-2026-week-16)). Secondary [weather forecast](https://snapradarsports.com/nfl/weather/packers-at-bears) NWS-derived, 30F, WSW18mph gust30, dry; not observed weather or independently fetched NWS point. [GB final report](https://www.packers.com/news/packers-rule-out-three-list-one-questionable-vs-bears-week-16-injury-report) Jacobs/Watson no final designation despite LP; Cisse/Hadden/Oliver OUT, Brinson Q/IR return. [CHI final](https://www.chicagobears.com/news/injury-update-colston-loveland-among-three-key-bears-players-expected-to-return-against-packers) Loveland (knee) FP estimate, no designation, expected back; Gordon/Phillips/Buddy Johnson/Hicks OUT, Scott/Bryant remain IR; Thieneman concussion status recheck, Jonah Jackson and Cam Lewis no designation. [CHI DC news](https://www.chicagobears.com/news/dc-dennis-allen-confident-in-bears-depth-at-defensive-back) Jaylon Johnson/Malik Muhammad healthy at report; no invented shadow or individual route coverage.

**Key independent assessments:** Jacobs 18/19/22 carries for 69/76/82, team 26/26/39; W15 56.4% share vs 69.2/73.1%, despite more carries, mean44.0/model not automatically authoritative. Monangai 12/21/9 for55/82/42, snaps38/82/38; Swift W14 explicitly inactive, depth RB1 when present, W15 9 carries each; don't treat 82 as stable lead or Swift as restored bellcow. Swift W13 12/35+0 yards receiving, W15 9/25+40 receiving on 4 targets. Odunze W13–15 targets **7/6/6**, yards129/63/102, snap72/88/96; high YPT relative to season, 50.1 mean requires reconciliation. Watson 7/11/11 targets 103/48/56, last two conversion lower despite targets; Golden9/6/5 and136/94/38 despite steady snaps; Savion 1/5/6 and19/34/62, one/three/zero rush attempts; current role and teammate change. Kraft injured W14 Q1 (4 catches/47) and IR Dec16; Jonnu 12/59/59% snaps 0/1/2 targets, Redman28/37/53% 0/1/0 targets. [Kraft IR](https://www.packers.com/news/packers-announce-roster-moves-dec-16-2026?update=), [injury chronology](https://www.packers.com/news/packers-te-tucker-kraft-out-again-just-after-vintage-tuck-returns-dec-14-2026). Loveland out W13–15 (Thanksgiving knee); 41/397 in 11 season games, expected return but real game usage uncertain, Roush 78/93/85% snaps with 2/1/3 targets in those non-comparable games. Burden 6/5/8 targets and35/61/92; 58 of W14 61 yards on one catch. Raymond4/7/6 and8/55/46; Thomas3/0/1 and39/0/6; Brooks2/1/5 carries and2/3/3 targets, club confirms auxiliary screen/fullback use, not exclusive allocation. Jordan Love 31/35/31 attempts for344/282/215 (W15 relief); Caleb34/25/36 for234/222/391 (W15 10.86 YPA, five sacks, comeback). These facts are pregame evidence, not calibrated probabilities. Note 18 dossiers are first-pass only, not individually verified route coverage or full same-role season history.

**Next:** complete role/route/formation and availability reconciliation where source-valid; compare the named market opportunity paths with season and role-specific records, mark unknown if not available. Continue BUF–DEN 18 and LAR–SEA 17 before final combined independent assessment. Verify official inactives around 11:30/3:00/6:45 PM ET and refreshed prices per game. No fixed list size or forced exposure; no automatic agreement with PRISM, no new weights or frozen rule changes. V24 exact archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V24_2026-12-25.md); prior intake and V23 audit below.

## PRIOR CHECKPOINT — 2026-12-25 — W16 CHRISTMAS PRICED INTAKE (V24 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**Run received and independently reconciled:** operator says Claude posted full run to issue #535; issue comment pagination returned an error, but exact run is archived on main in commit 77f3f8a17c42049dc93749e3957d38a4754be077 (run 51794693806; source git b5e291bdadfff3df5fbb1961b4d48126c8dda603). Capture 2026-12-25 13:51:01.639901 UTC (8:51 AM ET); board archive 13:53:22 UTC. Main board `data/market_track_record/boards/2026_wk16.csv` blob 776ef9c33b024b113a4bbca28dbad7edde6cf80f, isolate run 51794693806 and FanDuel: 262 side rows = 131 unique main identities, all 131 exactly match both price sides/line/player/event/market from raw `data/market_track_record/raw_props/2026_wk16_part2.csv` (b5341d268173dea20b2d9fa52b6389ece4f885bd), 131 finite model means and matched OVER/UNDER pairs. 53 unique player names; 46 receiving yards, 46 receptions, 20 rushing yards, 13 rush+receiving yards, six passing yards. No QB rush in this compact main board. All 899 FanDuel alternate quotes are unique and exact match to alternate edges by event/player/canonical market/side/threshold/price, 53 names (same main set); raw `data/market_track_record/alt_props/2026_wk16_xmas.csv` (1bb366603d4656791ee4453c59243052ad52419d), edges `data/market_track_record/alt_props/2026_wk16_xmas_edges.csv` (5f3bd5364373deccfb4a2fc2dc86c66a55d20e8a). All are OVER quotes; 528 edge rows have numerical p_side/p_side_conservative, 371 unpriceable (327 fraction outside table support, 44 integer cell outside table support). Quote exists does not mean model probability is supported; no imputation, no automatic clearance and no validation of probabilities claimed. Raw archived scope is production board, not a claim of every FanDuel market in existence. Live status `data/market_track_record/replay_boundary/2026_wk16/data/live_odds_status.json` (a43d2bbc336562eaaff72cf32f5dcf24fd540ce1) reports 131 compact rows, 53 players, available, no unresolved real-player names; six unsupported production market rows and three missing bookmaker sentinels quarantined, not reconstructed. Replay manifest 51500e1b13ac46bd065e0a0c6dcea6f937a9b178.

**All three games:** GB@CHI 1:00 PM ET 18 players/48 main/319 alt (CHI -3.5, total47.5); BUF@DEN 4:30 PM 18/43/313 (BUF -3, total52.5); LAR@SEA 8:15 PM 17/40/267 (SEA -3.5, total38.5). Game prices source `data/market_track_record/game_odds/2026_wk16_part2.csv` efcb3a81aa06040baa293d867d9f698a4df793ad, filter exact three player events (game file includes later games). No forced quota, no automatic agreement with PRISM, no production edits, no new rules or selections. Price timestamp not current kickoff.

**Next:** full independent 53-player evaluation, starting GB/CHI and proceeding BUF/DEN and LAR/SEA. Resume V14 current-state roster/injury reconciliation; verify latest official injury status, actual starter and participation, route/coverage evidence (mark unavailable if not verified), weather and strictly prior individual history. Separate team opportunity pool, individual per-market allocation and efficiency/variance; investigate anomalous observations and role changes rather than treating them as trends. Reconcile official inactives and refreshed lines per window. Document disagreements with model, uncertainty and price-specific frozen eligibility separately; no preset selection count. V23 postgame/root exact prior archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V23_2026-12-25.md); failure modes and explicit operator clarification preserved immediately below. No completed dossiers or ranks claimed at intake.

## PRIOR CHECKPOINT — 2026-12-25 — W16 TNF POSTGAME DIAGNOSTIC (V23 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**V23:** [full audit](docs/research/PRISM_WEEK16_TNF_POSTGAME_AUDIT_V23_2026_12_25.md), [35 main market grades](data/research/ranking_audit/2026_wk16_tnf_main_grade_v23.csv), [252 alternate rung grades](data/research/ranking_audit/2026_wk16_tnf_alt_grade_v23.csv). Source is V22 archived pregame prices-only sheet (blob d7786acac82e0a40b5a7bd761bfaf7721c10f736, run 51691377713; morning model run 51603999211 not rerun). Final HOU 17–13 PHI, [official NFL gamebook](https://static.www.nfl.com/image/upload/v1798187122/gamecenter/ac7f6e6e-4feb-11f1-abca-2c54536568a9.pdf) final individual stats, targets, snaps, weather; both team box scores corroborate. Grade exact V22 research ranking, no hindsight substitution: Stroud 175+ pass -320 actual114 MISS; Collins 30+ rec -340 actual8 MISS; Smith 40+ rec -270 actual44 HIT; Schultz 25+ rec -104 actual0 MISS (played 42/68 snaps, 1 target); Marks 10+ rec -146 actual11 HIT. 2/5, top2 0/2, wins only +4/+1 over whole yard thresholds. Grade all 35 main pairs/252 alt overs, 16 named players all on-field; 22 permitted main identities (not validated plays), 13 excluded (11 WR/TE catches, 2 QB rush); among 19 modeled permitted main identities 6 correct direction/13 wrong vs refreshed line, 3 no model. Main direction is raw mean relative to market, not calibrated probability. All 30 modeled main identities incl excluded 11/30 correct. Alternate rungs count dependent, not independent performance samples; 179 permitted alt overs 49 hit/130 miss, all scanned not selection record.

**Failure modes:** 1 Stroud 28 attempts vs 30.02 modeled, 4.07 actual YPA vs modeled7.11; raw238.53 and ensemble210.23 both badly high, Houston 37 rushes and 28 passes despite close game, 31 RB carries. Rain gamebook57F/NW11mph; causal isolation not proven. 2 Collins 64/68 snaps (94%), 5 targets, 3/8 receiving, 1.6 YPT, not role loss; Harrison 49/68 snaps (72%), 8 targets, 6/66 (58% of 114 team yards); Hutchinson41/68,6 targets,3/5; Schultz42/68,1 target/0; Moreau33/68,1/16; Boutte21/68,0 targets. Dell out enhanced theoretical access but passing pool/target allocation/efficiency not quantified; top two and Schultz exposed to same team failure. 3 Smith seven targets, 57/59 snaps, 31 of44 came on play starting 0:40 remaining Q4; Marks 35/68 snaps, 17 carries68, two targets11; two narrow hits. 4 Rush opportunity: Bigsby 12/69, Dillon14/44, Marks17/68 vs archived mean27.0/14.1/31.1 and final main55.5/14.5/52.5. Bigsby only20/59 snaps vs Dillon37/59; Marks35/68 vs Demercado33/68, 14/54. Meaningful workload changed without exclusive allocation; pregame no new projection, marks rushing combined and starter handoff unresolved, no force market diversity or retrospective picks. 5 Harrison 66 after four prior underprojections noted; Goedert39 (50/59 snaps), Lemon34 (55/59,7 targets), both held, Lemon 25+ excluded on floor/pricing; crossing -150 prompted Schultz change 20+ to 25+, less cushion; mechanical screen passed, NOT independently validated. Record false-negative cases for later prospective testing only, no ad hoc rank or rule change. 6 Stowers27/59, Moore28/59 but zero receiving, consistent with hold; Foster Moreau/Boutte no pregame model. Need deeper route/blocking/coverage assignment and official injury/usage chronology before causal claims. 

**Operator clarification (Dec 25, following TNF):** "we dont have to agree with prism. But it gives us a baseline. Then the individual player analysis is all the other stuff we do. This is something that we don’t have to agree with prism on if our research says differently." PRISM is the starting quantitative baseline, not the independent football verdict. Review every named player/current role and market on its own evidence, including actual opportunity path, usage/coverage/efficiency, game environment, historical individual model behavior and uncertainty. Explicitly record model agreement or disagreement, why, and how it affects the independent evaluation/rank; do not veto the football conclusion merely because the projection disagrees or rubber-stamp a model-aligned conclusion. Separate independent research/ranking from ticket eligibility under frozen price-specific Rule 26/role-change exception; disclose any conflict rather than silently mutate the frozen rules, override the projection, invent a new number or force a play. No production model or frozen rule edits authorized by this clarification.

**Next:** user reported disappointing performance. Separate model projection error, opportunity pool/individual allocation/conversion and decision quality; evaluate how quantified uncertainty, shared-game dependency, meaningful role-change transport and price-rule discontinuity should influence research, without changing frozen rules/model based on one game or pretending misses can be eliminated. Today's later holiday games remain prospective, not a reason to chase losses or invent validated picks. Exact V22 pregame root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V22_2026-12-24.md); preserve V21–V22 source and prior checkpoints. One current TOP.

## PRIOR CHECKPOINT — 2026-12-23 — W16 HOLIDAY CURRENT-STATE RECONCILIATION (V14 RESEARCH ONLY; V30 AND FROZEN RULES BINDING)

**V14 latest:** [Christmas Eve/Day current-state intake](docs/research/PRISM_WEEK16_HOLIDAY_CURRENT_STATE_V14_2026_12_23.md). Observation completion Dec 24 03:31 UTC/Dec 23 10:31 PM ET. User will have Claude run canonical model and props Dec 24. No production changes, new weights/thresholds, ranks, picks or paid pull. V10 and V11 repository inputs fetched exact against local copies, SHA256 assertions. All 147 archived identities (HOU 19, PHI 18, GB 17, CHI 19, BUF 16, DEN 16, LAR 22, SEA 20) match 202 current team official roster listings; 121 matched active, 24 IR, 2 IR return-window, 55 supplemental. 122 total active-roster entries, exactly one active supplemental A.J. Dillon (PHI), no ID invented. 426/573 remaining source entries in 12 games, full player dossiers NOT complete. No game-day actives certified. 96 official injury rows, dated club updates preferred; BUF only latest league-displayed practice (date/causes unverified), Friday final status pending except Adams out. Separate league display retained. 16 secondary kickoff-aligned weather segments for these four outdoor games, not NWS-certified or observed weather; refresh. HOU-PHI kickoff Thu 8:15 PM ET: 51–57F 11–12 mph wind, gust22–26, 98–99% rain; GB-CHI Fri 1 PM: 30–33F 13–14 wind gust27–29 dry; BUF-DEN Fri 4:30 PM: 41–53F 3–5 wind gust8–9 dry in displayed intervals (broader snow later possible); LAR-SEA Fri 8:15 PM: 43–44F 4–8 wind gust9–16 20% precip (broader daytime 80%). Actual time from V11, not archive midnight.

**Named changes:** PHI Barkley/Milton/Byron Young IR, Shipley/Cooper/Woolen OUT, Bigsby role now changed and Dillon active roster absent archive; McKee official starter/Payton backup from V11, no automatic workload; Smith/Goedert FP/no designation, Stowers LP/no designation; HOU Ingram/Klein/To'oTo'o/Togiai OUT; Dell Q, Jawhar Jordan PS needs elevation. GB Kraft/Reed IR, Jacobs/Watson LP, Jacobs W15 22/82 on team39 rushes and 73 plays in 28–7 win. CHI Kmet/Carlson IR, Scott return window not activated; Loveland/Jonah Jackson LP→FP, Caleb raw QB2/depthQB1 and W15 played; Swift/Monangai raw role and recent share need context. BUF Palmer IR, Cook W15 20/115 incl 48-yard gain; Rousseau limited, no final status. DEN Nix raw QB2/depthQB1; Harvey W13–15 carries 4/2/6 and catches 5/7/6, receiving 49/66/39; five Wed DNP incl three DL illnesses, McGlinchey LP. LAR Nacua/Whittington IR, Adams LP return window but OUT; Corum raw RB2/depthRB1 vs Kyren RB1/depthRB2, W15 carries 27/6, yards149/34, distinct receiving; not guaranteed allocation. SEA Charbonnet W15 concussion exit/DNP Wed, Wilson took over with 49 rush yds (46 after half) and 3/37 receiving, contingent role not permanent. Full facts and sources in report, not all player gamebooks/route histories audited. Preserve current state/market-specific opportunity, team volume, individual allocation and conversion distinction; no new rules.

**Artifacts:** six committed and fetched byte-exact: report above; scripts/research/prism_week16_holiday_intake_v14.py; data/research/ranking_audit/2026_wk16_holiday_current_state_source_v14.json, 2026_wk16_holiday_roster_role_v14.csv, 2026_wk16_holiday_injury_report_v14.csv, 2026_wk16_holiday_weather_v14.csv. Second local run outputs identical. Source facts manually transcribed, downstream script deterministic; not live parser. Exact prior V13 root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V13_2026-12-23.md).

**Next:** Receive Claude's canonical successful Dec 24 model/props run (run ID, branch, commit, manifest, complete raw and priced main/alt rows and capture time). Verify source status and complete named universe, reconcile model labels/availability against latest official evidence, first HOU-PHI then Christmas games and remainder. Check elevations/inactives/starting states and refresh real kickoff weather; complete player-specific V4 dossiers and V10 prospective observational chronology. No fabricated current role or numerical impact, no fixed list count, do not tune rankings to historical outcomes or reconstruct frozen model. Carry forward all V13/V12/V9 reliability research and limits. Remaining 426 archival identities unaudited for current roster/weather; no qualified new priced slate asserted. 

## PRIOR CHECKPOINT — 2026-12-23 — W14 RANK-COHORT COMPARISON AND W13 MARKET-LOCAL OPPORTUNITY (V13 RESEARCH ONLY; V30 AND FROZEN RULES BINDING) (superseded active heading; preserved evidence)

**V13 latest:** [Week 14 rank cohort reliability and Week 13 market-local comparison](docs/research/PRISM_WEEK14_RANK_COHORT_RELIABILITY_V13_2026_12_23.md). Followed V12 next action, preserving original player-first method and original decisions. Original W14 provisional queue 28 (6 PRIORITY,17 HOLD,5 REJECT; not final rank), and recovered W14 18 (16 SUN, two MNF HOLD, 14 distinct profiles, four repeat ladders; original pregame rank artifact unavailable), union 32 profiles across W12–14, 96 official gamebook/bye records. 54 prior played, five inactive, five bye; W14 32/32 distinct actuals match 28/28 and 18/18 grades. 47 prior records extracted from cached official games, 17 supplemental official facts/bye; additional W14 official table reads and V12 source reuse. Snap/starting-role coverage incomplete; no full-health claim. All three pre-existing source inputs fetched exact from main, hashes asserted; all three output CSVs deterministic on second local run. No W14 result features in W14 prior-only output, recovered rank metadata retrospective; no final rationale invented. W13 V8 58 fixed groups (17 selected/41 unused; five archived records not certified complete same-role games) analyzed separately by market.

**Findings:** Provisional priority 5/6, HOLD 10/17, reject 3/5; exact W12–13 threshold prior observations 10/10, 24/28, 4/10 respectively. W14 recovered top7 7/7 (prior 11/12), later SUN 6/9 (prior 15/16), later MNF 1/2 HOLD (prior 3/4). Later SUN 3/5 new unique profiles after removing four repeat ladders. Equal two-played-record W14 receiving yards: provisional priority 3 profiles mean min targets 6.67, CV .090, 3/3 hit; HOLD 8 min 5.88, CV .277, 5/8 hit. Recovered top four vs later six CV .146/.224, 4/4 vs 5/6, four overlap ladders (not independent). W15 V12 already showed historically regular top group yet worse realized result. Neither stable opportunity nor past clearance alone explains correct order. W13 market-local: selected rush groups 4/4 below individual prior carry floor, despite mean CV .194 vs lone unused .549; selected receiving group 1/10 vs unused 6/32, selected QB 0/3 vs unused 2/6. Different market/line samples, not predictive proof. 
**Named distinctions:** Henry W12→14 snaps 56→58%, carry share 58.8→65.2%, team rushes 34→23, 20→15 carries, YPC 4.15→1.73, 83→26; W13 bye. Risk explicitly noted original priority, recovered final rank 18. Pollard W12/13/14 20/37/18 carries, team 29/44/24, 75/105/62 yards, W14 75% share and conversion improved from W13; prior HOLD script warning. Monangai 8/12/21 carries on team24/27/31, possible Swift absence already flagged REJECT main UNDER. Kyren 12/4/6 carries, W14 35 yards from higher conversion, no restored role. Stafford/McCord rejected wins from volume and efficiency improvement. Smith 14/8/4 targets, W14 zero yards, QB split; Kittle 8/5/4 targets, W12 Purdy inactive; Caleb 44/34/25 attempts with improved YPA, missed; Likely 2/11/12 targets, then W15 five. Fannin same 45 yards wins 40.5 but loses 49.5. Mechanisms descriptive, not known outcome pregame. No new gates, weights, ranks, picks, or production edits.

**Artifacts:** six committed/read back exact (report above, scripts/research/prism_week14_rank_cohort_v13.py, data/research/ranking_audit/2026_wk12_wk14_opportunity_facts_v13.csv, 2026_wk14_prior_opportunity_v13.csv, 2026_wk14_observed_opportunity_v13.csv, 2026_wk13_market_group_description_v13.csv). V12 exact prior root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V12_2026-12-22.md). Source facts manual/cached extraction, not reproduced by downstream analytical script.

**Next:** Week 16 time-sensitive current evidence intake, beginning next earliest games GB-CHI, BUF-DEN, LAR-SEA, and refresh first game as official updates become available. V11 still only 37/573 source-form entries verified; remaining 536 not audited, no qualified full priced slate lock. Reconcile latest qualified main and alternate prices, official roles/injury/availability, verified actual-kickoff weather, then original dossier using V10 prospective observational protocol before kickoff. Separately compare original W14 promotion/replacement rationale only where contemporaneous evidence exists; never fabricate missing pregame approval or tune threshold from outcomes. Preserve scope, V30/frozen rules, no production modification or new paid pull.

## PRIOR CHECKPOINT — 2026-12-22 — W15 RANK-COHORT OPPORTUNITY RELIABILITY (V12 RESEARCH ONLY; V30 AND FROZEN RULES BINDING) (superseded active heading; preserved evidence)

**V12 latest:** [Week 15 ranked opportunity reliability audit](docs/research/PRISM_WEEK15_RANKED_OPPORTUNITY_RELIABILITY_V12_2026_12_22.md). User explicitly asked to keep research directed toward original prioritization problem, not rebuild model; V11 W16 intake remains parallel and unfinished. Fixed all 24 recovered W15 Sunday lines (top 7 and lower 17), 96 profile-week records W12–15; 65 actual prior appearances, 7 bye/DNP; prior calendar W12–14 for every row, only 2–3 played records, no healthy-full assumption. W12/13 V5 official historical facts reused, W14 22 verified positive opportunities + 2 byes from 11 gamebooks, W15 24/24 official results re-read/matched, 11 gamebooks. V2 and V5 input blobs fetched byte-exact locally; input SHA256 assertions. W12–14 output sequence matches 23/23 morning sequences' latest observed records within scope; Freiermuth no morning record, Bernard different exact rung (raw outputs match only). Final order recovery/unverified original pregame message caveat remains. All outcomes isolated in postgame table, prior-only file has ranks/threshold metadata and strictly prior stats, no outcome features. No complete original pregame replay claimed.

**Key counterfinding:** Top seven 20/20 prior exact-threshold observations, remainder 38/45; W15 3/7 vs 15/17. Prior volume CV top .204 vs lower .332 (16 single-market profiles, mixed samples/directions; Sanders relief distorts). Matched **receiving yards, three earlier played records each**: top five mean target CV .239 vs lower seven .362, mean individual min targets 5.40 vs 3.43, W15 2/5 vs 6/7; top volume floor break 2/5 vs 1/7, conversion floor break 2/4 evaluable vs 0/7 (Vele zero denominator). Thus simply preferring stable historical volume would not explain/fix this day; no new weight/gate or inference of durable advantage. Actual breakdowns are POSTGAME labels.

**Named failure mechanisms:** Vele #2 prior targets 8/5/4, yards 27/30/31; share 21.1/22.7/12.1%, conversion 3.38/6/7.75, official snaps 90/93/86. W15 zero target despite 34 team targets (33 W14), played official PBP tackle, secondary sources report 91% snaps and 34+ routes (primary W15 snap table unavailable); source-specific QB/formation allocation reliability question, not known zero risk magnitude. Richardson #3 prior 25/31 att 198/210 (two current starts), W15 32/145, 4.53 YPA vs 7.92/6.77; decomposition +23.63 volume, -82.63 efficiency relative 204, small sample known. London #5 targets 10/11/12, 108/88/126 yards; 1 W15 target and confirmed Q2 concussion exit, not proven foreseeable or pregame misranking. Likely #6 targets 2/11/12, yards 30/57/66, W15 5/20; team recorded targets W14 30→W15 18, pooled-prior decomposition -15.37 team/-1.55 allocation/-14.08 conversion; individual volume varied pregame. Tucker #8 two played observations 2/7 targets, 24/87 yards, W15 2/10 and 9.1% share vs 14.3/16.3; team/individual and conversion separate. Collins #22 targets 8/7/9, 102/15/83 yards, W15 7/37; YPT 5.29 within broad prior range, original thin cushion/inefficiency known. Lower wins are not automatically superior evidence: Otton 2 targets/32 yards, McMillan 6/171 conversion outlier, Cousins 44 attempts compensated lower YPA; Sanders 1-attempt W12 relief must be distinguished from two starts; Dalton W13 near-full relief and W14 start distinct. Warren carries/targets separate; Ekeler played five carries/zero targets. None of these is a new selection rule.

**Artifacts:** six committed and fetched exact: report above, scripts/research/prism_ranked_opportunity_v12.py, data/research/ranking_audit/2026_wk14_wk15_official_ranked_cohort_facts_v12.csv (48), 2026_wk15_ranked_cohort_chronology_v12.csv (96), 2026_wk15_ranked_cohort_prior_opportunity_v12.csv (24), 2026_wk15_ranked_cohort_observed_opportunity_v12.csv (24). Local repeat run three outputs byte-identical. Manual official source facts, not automated primary source parser. V11 root archived exactly [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V11_2026-12-22.md).

**Next:** Compare original W14 provisional 28 PRIORITY/HOLD/REJECT (not falsely authenticated final order), W14 recovered 18 rows with existing limitations, and original W13 fixed 58 eligible profiles/17 selected/41 unused (not historical ranks) on predefined comparable dimensions: role-specific sample, team market opportunity, individual allocation, conversion sensitivity and evidence completeness. Do not optimize thresholds from observed outcomes; retain original V4/V10 structure, no production changes or new weights/ranks. Keep W16 official lineup/availability, priced scope, precise weather and dossier preparation separate and continue before kickoff using V11; only first game 37/573 verified there. Focus on prospective validation, not hindsight explanations as if known pregame.

## PRIOR CHECKPOINT — V11 (superseded active heading; preserved evidence)

**V11 latest:** [Current-state reconciliation and named first-game player audit](docs/research/PRISM_WEEK16_CURRENT_STATE_RECONCILIATION_V11_2026_12_22.md). User explicitly wants more thorough research, not reinventing process. Source observation cutoff Dec 22 8:06:22 PM ET (Dec 23 01:06:22 UTC). Official final schedule and independent schedule provider corroborate 16/16 matchups/times; all V10 archive map and weather timestamps midnight UTC are 1,080–1,520 minutes earlier than actual kickoff (HOU–PHI Thu Dec 24 8:15 PM ET = Dec 25 01:15 UTC, 1,515 min delta). No archived game-window weather certified; refresh precise stadium/roof/forecast. Provider IDs not sportsbook IDs. Raw fields preserved.

**First-game source ledger:** 37/37 archived names normalized exact team/name against 51 HOU/PHI QB/RB/WR/TE roster entries, 31 active-roster names and six IR matches; 14 supplemental (two IR, 12 PS including one injured), zero missing roster-active names, NOT game-day actives. Jawhar Jordan absent from form but had 12/5 rushes W14/W15, PS status; Erik Ezukanma prior W15 participation and PS status, both require current elevation check. No invented missing IDs. Official injury report 39 rows (19 HOU,20 PHI), Monday and Tuesday actual/estimated participation, no final designations. PHI Barkley/Shipley/Milton/Cooper DNP/DNP, Goedert/Smith LP→FP, Stowers LP/LP; Dickerson DNP→LP, Kendall LP/LP, defensive rows recorded. HOU Ingram DNP/DNP, Klein LP→DNP, Dell LP/LP, Hutchinson LP→FP. Coach confirmed Tanner McKee starts and Cole Payton backup; Milton ankle unresolved. Raw role McKee QB3/depthQB2 & Milton QB1/QB1 and team unofficial chart stale. Source-specific roles distinguished; Houston prior W15 starters not current confirmation.

**Named mechanism findings:** HOU W14→15 plays 79 (5 OT)→59, rush attempts 27→12/rush mix 34.2→20.3%; led 13–6 at W14 half, trailed 3–13 W15 half. Marks 13→4 carries, 40→7 yards, carry share 48.1→33.3%, YPC 3.08→1.75, five targets each, no verified snap history; Jordan 12→5 carries 29→7, his share 44.4→41.7%; do not infer all change is game script or individual demotion. Collins, Dell, Schultz, Harrison, Hutchinson W14/15 targets/catches/yards documented. PHI Barkley 20/62 snaps, Q2 injury exit, 11/37 rushing; **raw W13–15 HEALTHY_FULL all three and APPLIED conflicts with W15 official exit**; no production edits. Bigsby and Shipley workload post-exit not assumed W16; Goedert prior inactive and Tuesday FP changes Stowers context without guaranteed role. Smith 4/99 incl 73-yard catch; McKee W6–8 starts 114 attempts/638 yards (38 attempts/212.67 yds per start), W14–15 relief 14/66, all five mean 140.8 yards is misleading starter analogue; three starts all losses.

**Artifacts:** six committed and fetched exact: report above, scripts/research/prism_week16_current_state_v11.py, data/research/ranking_audit/2026_wk16_current_state_source_extract_v11.json, 2026_wk16_kickoff_reconciliation_v11.csv (16), 2026_wk16_hou_phi_roster_role_v11.csv (51), 2026_wk16_hou_phi_injury_report_v11.csv (39). Local repeat run three outputs byte-identical; named history manual source audit, not automated replay or predictive proof. V10 exact root archive [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V10_2026-12-22.md).

**Next:** continue earliest kickoffs (GB-CHI, BUF-DEN, LAR-SEA); remaining 536 source-form entries across 15 games not yet named current-state verified. Confirm newest existing qualified W16 model/priced main+alt snapshot (last tested V10 run incomplete; V11 did not test newer runs), official final designations/elevations/inactives, verified actual-kickoff weather and matchup environment, then existing V4 player-level dossiers and V10 scenario records BEFORE kickoff with source-qualified cutoff, no blank-valued invented ranges. Append revisions, keep complete candidate universe, original decisions and frozen rules; no production edits, new weights, recommendations or new paid pull. No actual pregame dossier lock or validated prediction yet.

## PRIOR CHECKPOINT — V10 (superseded active heading; preserved evidence)

**V10 latest:** [Week 16 prospective protocol and source intake](docs/research/PRISM_WEEK16_PROSPECTIVE_OBSERVATIONAL_PROTOCOL_V10_2026_12_22.md). Research addendum to existing V4 dossier, not a new process or rank algorithm. Freeze original full named player/market candidate universe, preserve source-qualified pregame version and evidence cutoff, separately record total team plays / market mix / individual allocation / conversion / participation, BASE and plausible ALTERNATE scenarios only with strictly-prior evidence, missing numeric ranges remain blank. Official verified kickoff and exact identity/event joins required; source time <= cutoff < kickoff; append revisions not silent overwrites. Postgame separate observed market-specific components, script/participation labels and supported/conditional/postgame-only/unresolved foreseeability. Prespecified coverage denominators, base range coverage/width and named base error, alternate separately, preserve selected/unused only where original dispositions recoverable; no outcome-tuned weights or claiming scenarios predicted from hindsight. One slate not validation.

**Actual W16 source audit:** main replay manifest blob 40e722d43c9a0524f66bae88a9e5734b24a3a283, run 51207874146, source commit 9d67d3b14b7f83224e4839bf8add3bd20d50127d, complete=false; six raw files fetched/decompressed/manifest SHA256 verified. Job 158166849240 Full slate failure; PlayerForm, TeamForm, weather/injury and QB context steps successful, official injury certification and live pricing skipped, strict audits failed. Required metrics_ready and rule simulation inputs absent; named main board path 404 (not global absence proof). Form 573 unique identities, 32 teams, 16 reciprocal games, all exact team/opponent matches; 340 differing role/depth labels (not 340 proven errors), 233 matching, 62 zero current games, RB recency 70 APPLIED /34 WITHHELD_ANOMALY /20 FEWER_THAN_3_GAMES; temporary Sturdivant identity .50, Irvin Charles .95. Injury header only, source status no_official_report generated 2026-12-23 00:26:17 UTC, NOT cleared/healthy; all 573 availability unverified, 16 weather forecasts marked OK but freshness/kickoff unverified. All 16 map/forecast kickoff UTC values midnight, require independent official precise kickoff before lock. QB context latest historical week 15 on all 32 teams, provenance not proof accuracy. Source intake, not 573 offered/active or validated players, no fresh main/alt reconciliation, no live observations. Gordon RB2 vs RB1, recency WITHHELD_ANOMALY; named dossier examples in report.

**Artifacts:** 7 committed and fetched back exact: report above; scripts/research/prism_week16_observational_v10.py; data/research/ranking_audit/2026_wk16_player_universe_intake_v10.csv (573), 2026_wk16_game_intake_v10.csv (16), 2026_wk16_source_coverage_v10.csv (6 verified/2 missing), 2026_wk16_scenario_pregame_template_v10.csv and 2026_wk16_scenario_postgame_template_v10.csv (empty schemas, not final records). Local repeat run all five generated CSVs byte-identical. 15 synthetic structural assertions passed; empty pregame template rejected as freeze; source facts/coverage still need human verification. --validate-freeze prints row count and SHA256 only. V9 canonical root archived byte-identically [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V9_2026-12-22.md).

**Next:** verify official event/kickoff and current availability, get qualified W16 fresh run/lines from existing pipeline, reconcile scope/source timestamps/role labels, complete original V4 dossier plus V10 scenarios before kickoff (no pregame outcomes), persist original board and full candidate universe separately. After each game reconcile game process, role and prediction evidence prospectively. No production model adjustments, no additional odds pull initiated, no final game-time or price assertions, no live player ranking produced in V10. Keep original football-first evaluation and frozen rules intact.

## PRIOR CHECKPOINT — V9 (superseded active heading; preserved evidence)

**V9 latest:** [Game process and confidence audit](docs/research/PRISM_GAME_PROCESS_AND_CONFIDENCE_AUDIT_V9_2026_12_22.md). Operator emphasized outcome dips can stem from team game process, not player share or snaps. Fixed all five V8 rush groups, official W12/W13 team offensive plays and rush attempts + halftime score margin joined to audited V8 facts. Four-factor exact descriptive decomposition: team plays × official rush fraction × player carry share × YPC; not called-run rate, not causal. Atlanta 62→62 plays, rush fraction 61.3→32.3%, Bijan 27→15 carries, share 71.1→75%, snaps 82→86, YPC 5.59→1.20, 151→18 yards. Decomposition 0.0 total play / -44.4 rush mix / +4.1 share / -92.8 conversion = -133. Targets 2→11, receiving 32→74. W12 trailed 14–0 early yet retained run, tied in Q3; W13 trailed 7–2 early, 14–2 late Q3, Penix injured opening series; run suppression and mix shift. Official PBP W12 quarter carries/yards 9/36,7/37,7/75,4/3; W13 5/9,4/7,5/6,1/-4, reconciled to official totals. Not an exclusive causal attribution to deficit. Cook team plays 66→57, rush fraction 65.2→45.6%, carry share 74.4→57.7%, snaps 62→66; Hubbard plays 58→54, rush fraction 46.6→24.1%, share 92.6→84.6%; Gordon plays 66→47, rush fraction actually rose 31.8→38.3%, share 76.2→38.9%, snaps 84→34 (reported injury). Sampson unused counterexample snaps down/yardage up with more team rush mix. Other four are box/halftime analyses only, not play-specific script proofs.

**V9 rank continuity:** exact fixed V8/V4 12 player/team/market overlap, 19 ranked-line rows: W14 recovered 9/9, W15 7/10 with London/Likely/Collins losses; repeat ladders correlated; W13 original selection status, not fabricated rank. W14 pregame order not independently authenticated; W15 audit limitations unchanged. Extra Jakobi Meyers overlap with recovered W14 board excluded from fixed V4 cohort only. V9 CSVs: data/research/ranking_audit/2026_wk12_wk13_rush_game_process_v9.csv, 2026_wk12_wk13_bijan_quarter_audit_v9.csv, 2026_wk13_wk15_overlap_rank_link_v9.csv. Repro script scripts/research/prism_game_process_v9.py, local V5 extracts + V8/V4 files and recovered ranks required; manual PBP counts, not full PDF parser. Five artifacts fetched back and content verified.

**Next:** prepare/freeze Week 16 observational addendum to existing dossier BEFORE kickoff: team plays range, situational market mix, player conditional allocation, conversion/matchup, availability, alternative script evidence and timestamp, uncertainty/missingness; postgame separate observed game process and role. Keep complete candidate pools and original ranking evidence frozen, separate verified pregame facts from retrospective annotations. No weights, rule changes, production code changes, or hindsight rank revision. This is a hypothesis and descriptive historical audit, not demonstrated predictive improvement. V8 root archived byte-identically [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V8_2026-12-22.md).

## PRIOR CHECKPOINT — V8 (superseded active heading; preserved evidence)

**V8 latest:** [Individual opportunity reliability report](docs/research/PRISM_INDIVIDUAL_OPPORTUNITY_RELIABILITY_V8_2026_12_22.md). Fixed all 58 W13 eligible player/team/market profiles (55 individuals, 17 final-card included groups/41 unused; 25 chosen exact lines, not rank), exact 197/197 join to prior player-stat candidate rows from working branch SHA 90bd2fefcff155bdcff516a6910df197746c9ab1, 196 dedup. Five ordered values and corresponding targets/carries/pass attempts each, 290 archive records, intermediate weeks not individually given, not certified complete participation sequence; code filters week<13, source commit timestamps unverified. 116 profile-week W12/W13 official actual+opportunity facts, 114 snaps (two W12 McCaffrey market rows missing one snap source), 16 W12 + 12 W13 Sunday gamebooks; reused verified V5 extracts and four newly read official books. W13 58/58 outcomes match V7/main grade, W12 57/58 grade exact, Kolar official-only zero rec yards on one target. Last archived record 57 W12 endpoints all exactly match official actual and volume; Darnell Washington history ends W11 despite W12 37 snaps/77%, zero targets/yards. Known omitted played zero: append zero/drop oldest archived record illustrative raw 13.5-yard floor 3/5→2/5; not complete rebuilt history or automatic exclusion (W13 had 54 yards). Archive rule/context own_last5 differs from raw stats-row series. 232 form profile-week rows W10–13, exact coverage 2/44/35/54, four V4 SHA256 verified; raw/depth role conflicts and cumulative vs game share separate.

**V8 mechanisms:** selected-group mean five-record opportunity CV .285 vs unused .416, mixed markets descriptive. W13 volume below previous observed five-record floor 5/17 vs 9/41, output below min 5/17 vs 4/41; four selected rushing groups all below carry floor: Cook 24.8 mean/18 min→15, Bijan 20.2/16→15, Hubbard 23.4/16→11, Gordon 16.4/11→7 (reported in-game injury). W12→13 team rush total Cook 43→26/Bijan 38→20/Hubbard 27→13/Gordon 21→18; Bijan individual rush share actually increased (71→75%) and YPC fell 5.59→1.20. Hubbard receiving 22→41 yards despite rushing collapse. Williams 9→2 targets, 68→28 yards (2 equals historical low), Collins 8→7/102→15 at equal team 38 targets, LaPorta 5→7/44→23, McBride 4 targets below five-record min 5 but 64 yards, Bryant 7→8/42→115 as team targets fell 40→27, Meyers 8→15/60→83 unused, Coker 7→5/162→10 despite greater snaps. 55/58 valid symmetric three-factor decomposition (team opp × individual share × conversion), zero denominator withheld Washington, Higgins, Engram. 57 paired sanity profiles common 4-record horizon W12 vs W13, W13-selected groups 0/17 vs 6/17 volume below observed 4-record minimum (rush 0/4 vs 4/4), unused 5/40 vs 9/40; W13 retrospective group assignment, correlated mixed-market descriptive only, no new thresholds/weights. Eight V8 CSVs in data/research/ranking_audit, verified source join, facts, 58 profile summary, 290 prior records, 196 exact line join, 58 decompositions, 114 paired sanity rows, 232 form rows. `scripts/research/prism_week13_opportunity_v8.py` downstream local re-run six generated outputs byte-identical; no upstream PDF reproduction. Nine artifact Git SHAs verified. Next V9 compare 12 overlapping V8/V4 named player/market keys vs original W14/W15 recovered assessments while preserving both full cohorts, strictly-prior context, no hindsight ranking; prepare frozen prospective Week 16 observational validation. No production changes. Exact V7 root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V7_2026-12-22.md).

**V7 prior:** [Independent historical selection pool audit](docs/research/PRISM_HISTORICAL_SELECTION_POOL_AUDIT_V7_2026_12_22.md). Operator relayed Claude issue #535 index 7972618569–7972667494: 18 files and no saved W12 Sun/W13 Thu pre-ticket pool. Issue pagination failed; directly fetched 18 pre-ticket/card and 8 grade blobs from working branch, recomputed Git SHA-1 hashes all 26 exact. Claude reports pregame commit lineage; per-file commit dates not independently established. W12 Wed 309 rungs (10 blank-gate 6/10), Thu 247 (3 blank-gate 1/3), not comparable with W13 checklist. W12 Sun card-only, W13 Thu card-only; no fabricated historic ranking or manually approved unused list. W13 Sun candidate 3,469 (492 PASS/2,959 FAIL/18 MISSING), checklist 3,841 (197 eligible); 393 audit, 47 role changes; 29 final card rows. 96 original supplied card rows exact graded-record match both ways. 126/130 graded rows including superseded W13 v1 independently regraded from market-board actuals exactly; four unplayed Friday rows blank event/team left UNKNOWN. W13 checklist unique event map via exact player/team/market; 3,786 rows exact quote/actual and 55 unknown, none eligible. All 197 eligible match exact archived FanDuel quote and actual. One duplicated eligible main/alt Jonah Coleman 2.5 receptions -130 loss; 196 dedup, 135–61 (68.9%). Selected eligible 25 unique all tiers 14–11 (56.0%, avg price-implied break-even 64.8%, hypothetical per-line -3.66%); eligible unused 171 121–50 (70.8%, 61.3% break-even, +18.46%). Same selected player-market unused 56 38–18 and hypothetical -3.57%; other 115 83–32 +29.18% (different price/market mix, no causal claim). Equal player-market group mean hypothetical return selected -9.2% vs unused +15.2%; correlated games remain. W13 final non-lottery 10/19 (52.6% vs 72.8% break-even), 18 eligible (9/18), one checklist RED override Mack Hollins 20+ (won), source contradiction needs version reconciliation. Eligible selected rush 0/6 (four groups), receiving 12/16, passing 2/3. W12 Sun non-lottery 15/19 (78.9 vs 78.8% break-even, -0.034u hypothetical); all five tickets lost, four non-lottery misses: Brown rush + receptions, Hall catches, McCarthy rush. W13 Thursday 6/11, no unused cohort. W13 named failures Cook/Bijan conditional script and projection/main gaps, Williams low-target risk despite historical hit rate, Collins/LaPorta conversion, Gordon postgame reported injury. W12 Brown/Hall role fragility. Detailed football evidence in report; no prospective policy or changes. Four V7 CSVs in data/research/ranking_audit: 2026_wk12_wk13_source_manifest_v7.csv, 2026_wk13_sunday_full_checklist_grade_v7.csv, 2026_wk12_wed_thu_screen_grade_v7.csv, 2026_wk12_wk13_card_leg_reconciliation_v7.csv. Next: expand individual player opportunity chronology using original selected vs unused eligible groups while keeping strictly prior evidence and original rankings separate. Preserve V5 fixed cohort, frozen rules; no reordering based on results. Exact V6 root archived [here](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V6_2026-12-22.md).

**V6 prior / operator clarification:** [Historical selection archive recovery](docs/research/PRISM_HISTORICAL_SELECTION_ARCHIVE_RECOVERY_V6_2026_12_22.md). W12/13 players and lines were identified but not necessarily ranked; Claude built the tickets. Audit the actual independently identified player/exact-line pool vs card selection vs assembly, not nonexistent historic rankings. Recovered working-branch W12 Wednesday/Thursday gated rung records, W12 Sunday v1–v3 and W13 Sunday v1/v2 cards, graded leg/ticket archives and both postgame reports. W13 Sunday candidate scratch CSV and full-board checklist with 3,841 line rows recovered; reported 165 eligible alt overs +32 eligible main overs. These are mechanical checks, not proof of actual manual approval or pregame immutable provenance until confirmed. V7 operator relay confirms W12 Sunday and W13 Thursday candidate pools were not saved; do not reconstruct them from outcomes. W13 Sunday mechanical full-screen/checklist recovered; separate manual approval not established. Archived report says W12 Sunday non-lottery 15/19 legs hit; concentration of misses affected all five cards. W13 archived report says non-lottery final Sunday card legs 53% vs implied 73%, eligible pool 69.1% of 165 alternate overs and 65.6% of 32 main overs. Reported, not independently regraded. V5 cohort remains descriptive, not original W12/13 selections. Prior exact V5 root archived at [V5 handoff](docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V5_2026-12-22.md). No rerank, new production weights/gates or rule changes.

**Active workstream:** preserve natural individual-player football/evidence process and frozen Week 13–16 rules, no preset list size, separate ATD/tickets; investigate confidence ordering and reliability, not model reconstruction. User wants research continuity through next slate. Read [continuity](docs/research/PRISM_RANKING_AUDIT_CONTINUITY_2026_12_22.md), [V1 W14/W15 results](docs/research/PRISM_RANKING_AUDIT_W14_W15_RESULTS_V1_2026_12_22.md), [V2 evidence integrity](docs/research/PRISM_RANKING_AUDIT_W15_EVIDENCE_INTEGRITY_V2_2026_12_22.md), [V3 historical expansion](docs/research/PRISM_RANKING_AUDIT_HISTORICAL_EXPANSION_V3_2026_12_22.md), and **[V4 named-player opportunity](docs/research/PRISM_PLAYER_OPPORTUNITY_RELIABILITY_V4_2026_12_22.md)**. No reranks, new gates, weights, production changes or ticket construction from outcome-known research.

**V5 latest:** [Week 12/13 named-player expansion report](docs/research/PRISM_PLAYER_OPPORTUNITY_W12_W13_EXPANSION_V5_2026_12_22.md). Fixed same 31 player/team/market keys, all 62 W12/13 records resolved: 54 played with official offensive snaps and percentages (30 W12,24 W13), seven W13 byes (BAL/IND/LV/NYJ), one W12 DNP-active Dalton. Found missing grade files on `claude/nice-cori-4qkwqs`, W12 `data/market_track_record/graded/w12_2026_mainline_board_graded_v1.csv` SHA 2b2d92e4e9e7678418312f3f3c85254dfed9f274 (1,172 rows), W13 equivalent SHA ada0224a21cfe4c3a870f9291106fbe05f2239de (909 rows), verified full downloaded Git blobs. 102 exact source rows/51 unique grade facts reconciled perfectly to 25 official NFL gamebooks, dedup books; three official-only actuals: W12 Sanders 0 pass yards on one relief snap/attempt, W13 Dalton 253 yards on 40 attempts /95% snaps in relief of Penix, W13 Pickens 23 rec yards on five targets/73% snaps. Not priced selections; V6 operator clarification: W12/13 original rankings may not exist; original human-identified exact lines are the object of archive recovery. 47 of 62 records same exact form key; separate grade capture with no run field, no same-run assertion. No invented outcomes.

**V5 mechanism:** 23 paired played games; 17 receiving-market pairs; ten had snap share within 5pp, five of those changed at least three targets (descriptive bins, NOT a policy). Likely 79% snaps both weeks, 2→11 targets/30→57 yards; Otton snap pct 83→91, targets8→4 (team45→25), yards60→58. Nico Collins team targets38→38; own8→7 and 102→15 yards; Bernard two targets/one catch both weeks, 58→7 yards. Bryant 7→8 targets,42→115 yards (team40→27; share17.5→29.6%). Pollard20→37 carries,75→105 yards despite Y/C decline. Cousins attempts29→42,186→382 yards; Young attempts29→38,304→255. Four-week repeated profiles (opp/yards): Bryant7/42,8/115,6/79,9/84; Otton8/60,4/58,9/65,2/32; Likely2/30,11/57,12/66,5/20; London10/108,11/88,12/126,1/0 concussion exit; Richardson25/198,bye,31/210,32/145. Three-factor descriptive arithmetic (team volume × player share × conversion) for 20 pairs, no causal/forecast claim; three withheld (Sanders, London, Jameson Williams), eight not two played games. Source context unresolved where cause not verified; no HEALTHY_FULL inference.

**V5 source-state:** W12 Richardson raw QB3 vs depth QB1 and official 100% starter; Sanders raw QB1/depth QB2, actually relief (1% snap), W13 confirmed starter (Browns coach Nov30 after Watson injury) but Dec1 unofficial chart still Watson first. Dalton QB2 both W12/W13, DNP then nearly full-game relief after Penix shoulder injury; Penix's pregame back designation separate from actual shoulder injury. Saints Shough→Rattler known Dec2, Fannin QB change Watson→Sanders; in-game Daniels→Mariota W13; Vele/Tyson and Diggs/Ekeler contexts preserved. Source timestamps kept separate. `data/research/ranking_audit/2026_wk12_wk13_official_player_facts_v5.csv`, `2026_wk12_wk13_cohort_archive_grade_rows_v5.csv`, `2026_wk12_wk13_player_evidence_join_v5.csv`, `2026_wk12_wk13_named_player_comparison_v5.csv`; `scripts/research/prism_week12_week13_cohort_v5.py` reproduces join and pair from committed numerical inputs/V4 chronology; tested locally, no full canonical clone execution. All six V5 artifacts reread after commit. V4 unchanged; V5 is its extension.

**V4 prior:** fixed cohort 31 distinct player/team/market keys (W14 recovered Sunday 16 rows/12 distinct + W15 final refreshed Sunday 24/24; five overlaps). 186 chronology rows W10–15, not independent outcomes. Six raw decompressed `player_form_consensus.csv.gz` source hashes match manifests. W10/W15 latest replay Monday only 36 rows/two teams, W11 421/24, W12 374/22, W13 430/26, W14 495/28. Exact cohort form matches 2/24/23/24/28/0 (W15 Sunday not covered). W10 23 actuals plus one not played, W11 24 actuals with snaps (22 same-run forms), W12/13 actuals not joined, W14 12/W15 24 original recovered actuals. W10/W11 duplicates across books/sides collapse by exact event/player/team/market. Missing is not zero; actuals separate. W14 final ordering original pregame artifact still not recovered.

**Paired official player facts:** W14→15 Cade Otton targets 9→2, yards 65→32, team targets 43→30, share 20.9→6.7%; Anthony Richardson attempts 31→32, yards 210→145, Y/A 6.77→4.53; Drake London 12→1 targets and 126→0 yards, documented in-game concussion (no normal-role decomposition); Pat Bryant 6→9 targets, 79→84 yards, team 33→39, share 18.2→23.1%; Isaiah Likely 12→5 targets, 66→20 yards, team 30→18, share 40→27.8%. Descriptive two-factor decomposition only, NOT causal or predictive. W11 Otton 8 yds/97% snaps, Likely 35/76%, Bryant 32/55%; stable roster labels do not establish stable per-game opportunities. Raw archive role and depth_role conflict e.g. Richardson W12/W14 QB3/QB1, Nix W14 QB2/QB1; Vele WR3/WR2 with season cumulative share ~16.5→17.3% yet zero W15 targets, Bryant raw WR3/depth WR2 with cumulative 10.7→14.0% vs W15 dossier WR1/22% last3, NOT comparable metrics. Never silently use raw role as confirmed starter or compare unlike shares.

**Prior V1/V2:** recovered W14 Sunday 13–3 top7 7–0 and W15 Sunday 18–6 top7 3–4 remaining 15–2; concordance 87.18% vs 23.15%. W14 full 18 incl two Monday HOLDs 14–4, not ticket profit. W15 original exact-rung FLOOR top7 subset 3–3 vs rest 8–2 despite season/recent histories 89.17%/96.67% vs 87.27%/86%; receiving yards 2–3 vs 6–2. 24/24 source identity/actuals, 18/24 final recorded mean agrees archived main capture; exact-rung morning probs available three overall, zero top7. Cousins 114% attempt-share dossier invalid; no clipping. No outcome-aware reordering.

**Prior V3:** 12 canonical main boards W1/2 W6–15; W3–5 lost per AGENTS retention. W9–15 39 alt capture paths/24 unique blobs; W8–15 replay manifests NOT full-slate coverage proof. W13 Sunday alt part3 3,118 FD/12 games; V6 recovered mechanical candidate/checklist and card files (manual approval lineage still to establish). W14 original morning 28-row provisional review all exact archive quotes and grades matched (18–10 all/17–9 Sunday). Later 16 Sunday recovered rows 13–3: new-to-review 4–0 (3 unique player-market), changed rung 4–1, same line/price 5–2. Top7 included three absent from 28-row review, two formerly HOLD, two PRIORITY. Deeper review changed identification/threshold as well as order, not causation. W9 retrospective 76-row survivor cohort historical 81.74% vs 88.16% realized, NOT independent; W10 53 original clearance pass rows (22 groups,21 players), equal group 82.57% history vs 72.42% realized, filtered history 81.65%. Different procedures; historical rates are not calibrated forecasts.

**Artifacts (main):** V4 chronology `data/research/ranking_audit/2026_wk10_wk15_named_player_state_chronology_v4.csv`, paired `2026_wk14_wk15_paired_opportunity_v4.csv`, header-only `2026_wk16_observational_pregame_template_v4.csv` and `2026_wk16_observational_postgame_template_v4.csv` under same dir, reproducible `scripts/research/prism_player_opportunity_v4.py`. Tested locally on exact verified full form bytes, selected original grade fields and V1/V2 row inputs; canonical full-clone execution not performed. V3 archive inventory, W14 provisional, W9/W10 clearance remain linked in V3. All V4 artifacts reread and verified identical after commit.

**Next:** W12/13 fixed-cohort actuals and participation now resolved in V5; recover original W14 final pregame ranked artifact if available (no reconstructed historical ranking). Broader cohorts only after defining scope without hindsight selection; continue explicit anomaly context research without claims that unresolved observations are trend evidence. Week16 records are optional observational storage ONLY—not a fixed analytical checklist, ranking rule or production gate—and preserve original contemporaneous rationale and source/time separately from later outcomes. Retain versioned notes for inactives/weather/role/context corrections; postgame attach sourced exposure/actuals/shocks without modifying pregame records. No freeze changes or new weighting. Any later modification requires approval, preregistration and held-out assessment. On substantive milestones archive exact prior root and replace this TOP in place (one active TOP).

**Prior handoffs:** V4 exact archive `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V4_2026-12-22.md`, V3 exact archive `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V3_2026-12-22.md`, V2 `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V2_2026-12-22.md`, V1 `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_RANKING_V1_RESULTS_2026-12-22.md`, earlier ranking start and pre-W15 archives per V3. Below Week15 notes are historical; V30 and deeper established research remain active as qualified.

**Repo:** dkaps6/imtiredofthis. **Branch:** `claude/nice-cori-4qkwqs`.

**Latest operational slate checkpoint (2026-12-20, Week 15 Sunday, PRE-INACTIVES REV2):** `docs/research/PRISM_WK15_SUNDAY_PRE_INACTIVES_REV2_CONTEXT_2026_12_20.md` and `docs/research/PRISM_WK15_SUNDAY_PRE_INACTIVES_RANKED_BOARD_REV2_2026_12_20.csv` (23 provisional ranked, 17 early/4 late/2 SNF; 162 holds; no locks). REV2 corrects active blank stat rows: Flournoy W12 0 yards/55 snaps, now HOLD (3/5), Bernard 8/13, Otton 6/13; Jameson Williams lower rank due both starting tackles out. Original ranking and full 185-player, 12-game dossier review preserved in `docs/research/PRISM_WK15_SUNDAY_PRE_INACTIVES_RANKING_NOTES_2026_12_20.md` and `docs/research/PRISM_WK15_SUNDAY_DOSSIER_REVIEW_2026_12_20.csv`. Run 50632743548. Do not read empty stats as inactive; recheck participating zero games for any promoted holds. Next: 11:30 ET early official inactive/RED/pricing, target 12:45 ET, later windows separately. 8:40 ET FD quotes still archived/unrefreshed. No changes to V30/frozen rules or fixed count. No measured long-term edge claimed.

**11:18 ET execution note:** `docs/research/PRISM_WK15_SUNDAY_EARLY_PRELOCK_EXECUTION_2026_12_20.md` — new Full Slate run 50644852520 is football-only, not a price refresh; old run 50632743548 remains FD 08:40 ET. All 17 early names remain provisional; Bradley/Dyami/ATL Brian Robinson availability checked, Diggs DNP non-injury, Boston still Q. Exact FD quote list and 11:30/12:45 action plan recorded. Taylor small sample clarified 3 and 4 catches in two Richardson starts (2/2 at 2+); no locks.

**11:26 ET supplemental hold review:** `docs/research/PRISM_WK15_SUNDAY_ADDITIONAL_HOLD_CHECKS_2026_12_20.md` — no count changes. Dulcich 11/13 not 11/12 due W4 active zero, 7/8 with Willis, GB difficult TE role and weather; Hubbard favorable outside-tackle matchup but price/lineup watch; TB/CLE injury backfields and Rattler held for genuine role-sample uncertainty. Early 17 provisional unchanged, 11:30 official lists next.

- V29 is archived verbatim at `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_V29_PRE_V30_2026-11-20.md`.
  Its items 1-15 are kept below, still current except where V30 says otherwise.
- V28 is at `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_V28_PRE_V29_2026-11-19.md`. Its §0
  mandatory reading before any card still binds.

### V30, added 2026-11-20 (read first)

**Start with `docs/research/WHAT_WE_KNOW_2026_W11.md`:** the one-page settled summary, §1-9.

16. **Team and player identity, and how FanDuel builds lines**
    (`TEAM_PLAYER_IDENTITY_2026_V1.md`).
    - Teams' efficiency, pass lean and quality repeat; volume and beating the spread do not.
    - Player shares repeat.
    - **A FanDuel line ≈ the season average shaded 5-16%,** with about 0.04 weight on the last
      3 games.
    - Player-level misses vs the line **reverse** between halves.
17. **Alt ladders** (`ALT_LADDER_GENERIC_SHAPE_EXPLORATORY_V1.md`): rung prices are about 95%
    explained by market + rung/main ratio, i.e. generic. Exploratory only.
18. **RB-under rule and role-change rule on 2024-25 lines**
    (`ROLE_CHANGE_AND_RB_UNDER_HISTORICAL_RESULTS_V1.md`): **both FAIL.**
    - RB-under: 2024 60.2%, 2025 47.7%.
    - Blind overs lose 7-12% in every market in both seasons.
    - The weekly tracker (`RB_UNDER_TRACKER.md`) continues as a record only, with **no
      demonstrated edge**. Week 11 picks are logged.
    - Scheduled check-ins: Sun 11-22 (inactives) and Tue 11-24 (grade week 11).
19. **Passing-yards edge, weeks 9-10:** 49.1%, -7.2% (n=112), after the 2026-11-04 retraction.
    Dead.
20. **Selective pick identification** (`SELECTIVE_PICK_IDENTIFICATION_RESULTS_V1.md`),
    preregistered, fit on one season and scored on the other: **all six filters FAIL.**
    - Filters tried: model unders, big edges, winning cells, price, the model's record on the
      player, and a logistic classifier.
    - The classifier hit 58.5% and lost 1.4%: it picked -150 bets.
    - **Hit rate tracks the price-implied rate in every band.**
    - The model's direction is real but small: an under the model calls OVER loses 7.9%, vs
      -2.3% when it agrees.
    - **Data defect:** the full-stack/base benchmark `game_id` is the prior season's game.
      Team, opponent, line and actual are correct. Do not cluster or join on it.
21. **What is left that the model cannot do by itself**, not yet tested:
    - **line shopping:** the better of the FanDuel and DraftKings numbers on the same player;
      the 2026 boards carry both books;
    - **timing:** news the line has not absorbed yet.
    - Each needs its own preregistration. Check the prior work first:
      `VEGAS_CONFIRMATION_LIKELIHOOD_V1_PLAN.md` mentions cross-book prices.

### V30 additions, 2026-11-22 to 11-24 (week 11 closed)

22. **Week 11 is fully graded** (`WK11_2026_BACKTEST_V1.md`).
    - **Sunday card v2:** SAFE +158 won 3/3. MODERATE, MEDIUM, HIGH and LOTTERY lost.
    - **The three legs the fixed G7 would have removed all missed:** Purdy 10+ rush (0),
      Hubbard 10+ rec (0), Warren 10+ rec (1).
    - **The operator's MNF ticket won 6/6** (about +511). The card's entry lost.
    - **Screened rushing unders went 1-3** in their first forward week.
    - **Line movement:** the model's Thursday picks at Thursday prices made +0.4%; at Sunday
      prices -1.2%. Thursday lines that later moved toward the model hit 58.9% (n=158).
    - **Only week 11 can be checked.** Week 10's Thursday board was TNF-only.
23. **Operator rules added** (`YOUR_RULES_PLAIN_ENGLISH.md`):
    - **23:** no leg type on a ticket without a positive graded record (≥10 bets). The record
      is `data/market_track_record/graded/w9_w11_2026_leg_type_record_v1.csv`; update it every
      week.
    - **24:** think about each game like a football person first; the model checks and sizes
      the read.
      - **It is NOT a rule or checklist.** Every game is different.
      - The operator corrected an attempt to turn it into four fixed questions.
      - Do not template it.
24. **G7 matchup fix** (commit 246d8f6). Legs are judged against the defense versus the
    player's own position group (QB / RB / WRTE). Previously QB rushing used RB run defense.
    Regression tests are in `tests/test_build_alt_cards_gates_v1.py`.
25. **SHIPPED 2026-11-24 into the model** (`docs/production/RB_MODEL_FIXES_PROMOTION_2026_11_24.md`,
    commits c88c49f and 716ddae on `claude/nice-cori-4qkwqs`; every 2026 paid Full Slate run has
    been dispatched from this branch):
    - **`RB_CARRY_SHARE_RECENCY_V2`** (PlayerForm, `scripts/modeling/rb_carry_recency_v2.py`):
      RB/FB with 3+ games feeds Bayes 0.15 x season-to-date + 0.85 x last-3 snap games, only
      when all three window games are state-labelled `HEALTHY_FULL` (anomaly gate). Otherwise
      season-to-date is kept.
      - **V1 was replaced the same day.** The PR #716 review found:
        - V1's test changed every position;
        - production's window skipped zero-touch games;
        - there was no anomaly gate.
      - Preregistered retest (`RB_CARRY_SHARE_RECENCY_END_TO_END_RESULTS_V2.md`) PASSED:
        - 2025: +0.046 [+0.022, +0.070];
        - 2026: +0.040 [+0.020, +0.060];
        - lead backs better in both.
      - The gate withholds 12-17% of RB rows.
      - Production and the test share one module.
    - **`RB_RECEPTIONS_OPPONENT_ADJ_V1`** (pricing): RB receptions mean x (1 + 0.1932 x D),
      with a new context step in Full Slate.
    - **Validation:**
      - 17 tests;
      - repo and readiness audits;
      - the real pricing loop on week-11 inputs (35 RB players adjusted, nothing else touched);
      - week-12 no-odds dry run (V1) passed PlayerForm and the context step; a local real-data
        week-12 run of V2 applied 72 RBs, withheld 33 (Barkley, Montgomery, Hall, Emmett
        Johnson among them) and left 41 with fewer than 3 games.
    - **Both are small.** The week-11 forward checks were flat.
    - **NOT fixed:** the Emmett Johnson class of miss.
      - Cause: Bayes gives zero-history backups the group-mean share. Before week 11, Carter
        (0 games) had 0.32 and Ott (1 game) 0.26, above Johnson's 0.23.
      - The fix is the allocative depth-chart prior (D1), in its frozen prospective test.
      - **Next decision:** D1 at the week-14 interim.
    - **Replay limitation:** a Full Slate replay of a completed week fails closed at
      "Ourlads role universe is empty". Logged for infrastructure.
    - **Merged to main 2026-11-24** (PR #716, merge commit 24c8bc2), at the operator's request.
      - Main now carries recency V2, the RB receptions adjustment and every earlier branch fix.
      - The PR's `replay` check stays red: its pinned week-5 artifact 11584521127 is gone
        (404). This is pre-existing and the check is not disabled.
      - Week-12 V2 dry run (45467603678): 68 applied, 31 withheld by the gate, 40 with fewer
        than 3 games. It stopped at the readiness audit only because the week-12 injury report
        publishes Wednesday.
26. **Week 12 (Thanksgiving week: Wed GB@LA, three Thu games, Fri DEN@PIT, Sun, Mon):**
    - **Paid pull 45685322803** (2026-11-25 19:27Z, operator's go): full week, alt ladders,
      event window 2026-11-25..12-01, 150 credits.
      - It failed closed at the live-prop identity gate on Chris Brooks (GB RB4, ACT) and
        Michael Pittman Jr. (PIT, RES/reserve).
      - Fixed with a verified roster row (Brooks) and a quarantine row (Pittman; revisit if PIT
        activates him before Friday).
    - **New: `reuse_paid_odds_regate`** re-runs the live-odds gate on a failed paid run's saved
      capture with **no OddsAPI request**. Use it instead of re-buying whenever a paid run dies
      at the gate.
      - Re-gate run **45687281991**: 1,628 priced side-rows, 14 of 16 games.
      - NE@LAC and WAS@ARI had no props posted yet. BAL@HOU had only 8 rows.
    - **Archived to main:**
      - paid capture: e7c6a1d (`raw_props`, `game_odds`, `alt_props/2026_wk12*.csv`);
      - board: 8a17975 (`boards/2026_wk12.csv`).
    - **Credits: 214 left.**
    - **Caveat:** at capture, 22 of 32 teams showed "No injuries reported" on NFL.com, mostly
      Sunday teams that had not filed Wednesday reports yet. Sunday games need a Sunday-morning
      re-pull before any Sunday card.
    - **Sunday re-pull (2026-11-29, operator's go):** paid run 46266217924 (10 events, alt
      ladders) failed at the identity gate on Ameer Abdullah (JAX RB4, ACT); verified roster row
      added, re-gated free as 46266674189. Archived: 5f38719 (capture), 0086467 (board). Exact
      credits used are not in the run log; estimate ~100-125.
      - Card: `data/research/cards/wk12_2026_sun_card_v3.csv` + Broadcast PDF; full sweep of
        111 eligible player-markets, 36 pass every gate, reasons per leg.
    - **OPEN PRODUCTION DEFECT (weather):** `team_week_map.kickoff_utc` holds the game DATE only
      (midnight UTC). `build_weather_week_v2.py` asks NWS for that hour, which is already past on
      game day, so every Sunday outdoor game came back blank (only Monday's had weather). Wednesday
      runs looked fine only because the games were still in the future.
      - Workaround: `scripts/research/fetch_game_weather_nws_v1.py` + workflow
        `research-game-weather-nws-v1.yml`, keyed on sportsbook commence_time; output
        `data/research/weather/wk12_2026_sun_nws.csv`.
      - Fix: real kickoff time in the team-week map (nflverse gameday + gametime) or in the
        weather step; test that a game-day run gets non-null forecasts.
      - api.weather.gov is blocked in the Default cloud environment; a personal environment
        `imtiredofthis` allowing it was created 2026-11-29 for future sessions.
    - **Wed GB @ LA:** the card was logged pre-kickoff (`data/research/cards/wk12_2026_wed_gb_lar_*`).
      The operator skipped the game. The session had built the card gates-first, against
      rule 24; the football-first redo pointed at the Rams' quick game (TE and RB catches).
    - **The operator's MNF reads were tested** (`MNF_READS_SINGLE_GAME_TEST_RESULTS_V1.md`):
      - shootout totals and a missing top receiver are, on average, already in the line;
      - near-projection rungs ran about even in primetime single games (-2%, 6 games) vs -13%
        on Sundays;
      - this was added next to rule 24 as context, not a rule.
27. **Week 12 is fully graded** (`WK12_2026_BACKTEST_V1.md`, script
    `scripts/research/grade_week12_2026_v1.py`, rows `data/market_track_record/graded/w12_2026_*.csv`).
    - **Cards:** Thu MODERATE won (+133). Every Sunday ticket lost: SAFE 5/6 (Chase Brown 27 vs
      30), HIGH 7/8 (Breece Hall 0 catches). Legs hit at their price-implied rate (Sun 15/19 = 79%
      vs 79%); **the card lost on construction**: NO @ CIN reached four tickets, Hall two. Same
      failure as weeks 9 (Roschon) and 10 (Rodgers). Sunday's bigger tickets are 0 for 4 Sundays.
    - **Misses, from play-by-play:** Cincinnati led as read but Perine out-carried Brown (14-64 vs
      12-27; Brown 59% snaps two weeks running); Hall fell to 35% snaps as Braelon Allen closed;
      McCarthy ran once in a shootout (-1).
    - **Card used a matchup reason our own Nov 22 study rejects** (opponent QB-rush allowed) and
      priced QB rushing legs above the QB-norm hit rate (15-25 norm reaches 10+ about 63%).
    - **Board:** model picks -1.3% to -3.3%; Sunday afternoon +1.5%, Fri/MNF/SNF -15 to -17%;
      70-80% stated hit 49%. RB rushing under-projected by 17 yds; QB passing +14 high.
    - **Alt shortlist band:** -10.8% (weeks 9-12: +11.3 / -15.6 / -3.8 / -10.8).
    - **Rule-23 record after week 12** (`w9_w12_2026_leg_type_record_v1.csv`): QB rushing alt
      +15.7% (n=26), RB receiving-yards alt +2.1% (new), TE receptions alt +0.1%; **RB rushing alt
      and RB receptions alt drop out.**
    - **Line movement:** Wednesday picks +4.9% (n=538), +19.6% when the line moved toward the
      model (n=122). Second week supporting earlier capture.
    - **RB-under tracker:** 2-3 (-1.25u); 5-5, -0.61u to date.
    - **Grader fix:** zero-touch snapped players now grade as 0, not void.
    - **Construction rules proposed, held for the operator** (2026-11-29): no game or player on
      more than two tickets; SAFE shares no player; a leg that missed last week stays off unless
      its context changed.
28. **2026-12-02: main lines, rule 25, the window test.**
    - **Main lines only, weeks 9-12** (`WK12_2026_BACKTEST_V1.md` §13): model side 52.3%, -3.5%
      (about 54.2% needed). Unders 54.1% (-1%), overs 50.3% (-6.3%).
    - **Which picks win** (`MAINLINE_WINNERS_AND_ALT_CONFLICT_V1.md`, weeks 1, 2, 6-12, 14
      filters declared first): only QB holds, +4.0% in 7 of 9 weeks (holdout +2.9%); QB rushing
      UNDER +15.5%. The operator **declined a QB-only parlay limit**.
    - **RULE 25 (operator's): no alt OVER on a player the model has under his main line.** Conflict
      alt overs -18.9% vs -12.7% agreeing; QB rushing -30% vs +42%. It is in
      `YOUR_RULES_PLAIN_ENGLISH.md` and enforced in `validate_ticket_card_v1.py`. Every leg needs
      `main_line` and `model_proj`. The LOTTERY is only warned until he decides.
    - **His window caveat** (rung 20, line 50, he goes 45): tested with the floor plus football
      logic, preregistered (`ALT_WINDOW_FLOOR_FOOTBALL_RESULTS_V1.md`). **Failed: -2.2%, 2 of 4
      weeks; the exception stays closed.** The floor loses at every price; the book prices players'
      own records. The snap-role check helped and the spread check hurt (big-favorite receivers
      reach their floors). Conflict vs agreeing makes no difference at deep rungs (-6.7% vs -7.3%
      per player-game).
    - **RULE 26 (operator's, approved Dec 2): every leg on every ticket passes the check for its
      price, then the football read.** His approach: stack validated minus legs (plus some plus
      legs on HIGH/LOTTERY) into big payouts for his people; SAFE is the bankroll builder. He
      **declined** "short tickets by default" and any QB-only focus.
      - Checks (`scripts/research/leg_checks_v1.py`): -150 or shorter = own floor (80%+, 4 of 5,
        5+ games) + steady snaps; -149 to +500 = model over main line + rung within 25% of the
        projection + steady snaps; never WR/TE catch counts or over +500.
      - Weeks 9-12: both run about at the price (-2.5% to 0% per player-game) vs -9% for our
        hand-picked card legs. **Not yet an edge.** Forward test frozen for weeks 13-16
        (`LEG_CHECKS_V1_PREREGISTRATION.md`). Enforced in `validate_ticket_card_v1.py`.
    - **Game cap declined (Dec 2):** one game may feed many tickets; a PLAYER max 2 tickets (rule
      18; the lottery still doesn't count, Nov 26 waiver).
    - **Rule 25 narrowed by the operator (Dec 2, "It's causing issues"):** it applies only to legs
      priced -149 to +500 (the model must agree; enforced through rule 26's plus check, all tiers
      incl. LOTTERY). Minus-money legs are judged by the floor + role check and the football read
      (model-under minus passes ran +1.0% vs -3.8% agreeing). That opens his window caveat through
      the player's own record. Tracked forward; below -3% goes back to him.
    - **+500 legs: operator agrees they are out** ("It doesn't even make sense to do so").
    - **SHORT LIST FROZEN THROUGH WEEK 16 (operator, Dec 2):** hard blocks only (active + real
      role incl. role-change flag; nothing over +500 and no WR/TE catch counts; player max 2
      tickets; football reason; rule 26 check). Rule 23, the model's lean, matchup ranks, the
      floor and the G-gates are information only. No rule changes after a loss before week 16 is
      graded. See the box at the top of `YOUR_RULES_PLAIN_ENGLISH.md`.
    - **Week 13 Thursday paid pull:** run 46932629409 (label thu, ~10 credits), archived 51811cc6.
    - **Thursday card** `data/research/cards/wk13_2026_thu_kc_lar_card_v1.csv` + Broadcast PDF: the
      operator likes this construction ("i actualyl like the way we constructed our tickets"). A
      separate single-game rule box (script first, looser player cap, rule 26 as information) was
      proposed Dec 2 and NOT adopted; rule 21 ("single games are built differently") stands as is.
      Free check-ins scheduled: Dec 2 17:15 ET (final injury report), Dec 3 18:50 ET (inactives).
    - **Thursday re-pull (operator, Dec 3, "just want to see what has shifted"):** the first try,
      47198004431, failed closed BEFORE the paid fetch (no credits spent). Cause: Ourlads listed CAR
      Trevor Etienne at RB2 and RB3. Fix: `collapse_same_player_slots` in
      `scripts/providers/ourlads_depth.py` keeps one row when team, exact name, key and position
      group all match; the identity gate itself is unchanged (tests added). Re-run 47199416095
      succeeded (label thu2, ~10 credits), archived 5b64a0df. Diagnostic workflow
      `research-ourlads-duplicates-v1.yml` prints duplicates from a runner (ourlads.com is blocked
      from the session).
      - Shifts Wed -> Thu 20:49Z: game unchanged (KC -2.5, 42.5). Mahomes rush main line 9.5 -> 11.5;
        Corum rush 71.5 -> 69.5 (his 50+ -360 -> -330); Kelce yards 48.5 -> 47.5 (40+ -194 -> -180);
        Rice receptions 4.5 -> 3.5; Walker 30+ -800 -> -1000; Stafford 150+ -750 -> -1100.
        Card: SAFE +167 -> +165, MODERATE +404 -> +374, HIGH about +811 with Mahomes U11.5.
    - **RULE 27 (operator, Dec 3, in-game):** no QB rushing yards legs, over or under, any tier.
      Added at his request to the short list (hard block 6) and to `validate_ticket_card_v1.py`.
      Keep grading QB rushing lines (never bet) so the rule's cost or saving is visible.
    - **RULE 28 (operator, Dec 4, after Kelce went for 6): deep-dive dossier on every player
      before any play.** `scripts/research/player_dossier_v1.py --away X --home Y --week N --board
      <board>` (or `--all`) writes `data/research/dossiers/wkNN_2026_<away>_at_<home>_dossier_v1.md`
      + `_flags_v1.csv`. Covers role now (recent usage; a returning starter re-ranks the position),
      snaps, shares, red zone, Next Gen, injury/practice, missed games, teammates out/back, OL out,
      defense vs THIS role against each player's own average (rank 1-32, named examples), FTN blitz
      and box rates, history vs opponent (2024-26), script splits, market vs model; RED/GREEN flags.
      The validator requires `dossier` on every leg and refuses any RED flag left without a
      `red_flag_answer`. CORRECTED Dec 4: the defense-vs-role measure tested walk-forward (weeks
      5-12) does not predict (r about 0), so it is information only; RED flags are role and
      availability facts (returning starter, first game back, snap drop, designation).
    - **OPERATOR LEDGER (Dec 4, read first): `docs/research/OPERATOR_LEDGER_V1.md`.** Full review of
      his 194 messages, 6 session summaries, 156 handoff archives and the ticket evidence. Key
      findings: ChatGPT-era week 7 legs were QB passing and WR/TE receiving alts at -130 to -300
      (receiving +10%, passing +18%); mine were deeper rungs needing 77% (-9%) with a third in
      rushing and catch counts. Lessons lost and re-taught (QB rushing Nov 23 -> Dec 3; conflict
      rule in the Oct contract -> Dec 2). Model defects open since October listed there.
    - **+500 alt hits study** (`PLUS500_ALT_HITS_WK09_12_V1.md`, descriptive): +500 rungs hit 7.1%
      vs 10.5% needed (-36%). 104 of 301 players hit one (89 once, 13 twice, Hill and Perine 3x).
      The model never projected a hit; its main-line side made no difference (10.2% vs 9.6%). By
      position RB 11.5%, QB 10.4%, WR 9.8%, TE 8.0% vs about 13% needed. 63% of hits were same-day
      usage spikes. No before-kickoff signal (teammate out, QB change, rising role, spread) reached
      the price; game total 46+ came closest (11.8% vs 8.7%). Supports rule 26's +500 cut.
    - **Week 13 Thursday graded (Dec 6, nflverse):** SAFE 3/5 (Kelce 14 and Stafford 126 missed),
      MODERATE 1/4, HIGH 2/4. Stafford's attempts had fallen to 22-23 since Nacua/Adams went on IR.
    - **Week 13 Sunday (Dec 5-6):** paid pull run 47586885533 (150 credits, **334 left**) failed the
      identity gate on Eli Stowers (PHI TE) and Jonathon Brooks (CAR RB, off reserve); both verified
      and added to `data/manual_roster_overrides.csv`; re-gate run 47587456987 (no OddsAPI call)
      passed; archived to main e43e9d0 (`boards/2026_wk13.csv` now holds the Sunday board; the
      Thursday board is in git history at 5b64a0df; alt lines `alt_props/2026_wk13_part3.csv`).
      NWS kickoff forecasts: `data/research/weather/wk13_2026_sun_nws.csv`.
      - Dossier fixes found this week (tests in `tests/test_player_dossier_qb_role_v1.py`): QB1 from
        the team's last 3 games (McKee had been shown as PHI QB1), current weekly roster (Brissett
        traded), suffix-free names (Joe Milton III), long-IR returners expected (Doubs flags NE WRs).
        Validator rule 28 matches RED flags across name suffixes.
      - Card: `data/research/cards/wk13_2026_sun_card_v1.csv` + `_broadcast.pdf` (validator 0
        errors). SAFE +175 (McBride 30+, Cook 70+ rush, J. Williams 30+, Douglas 25+; four games),
        MODERATE ~+323, MEDIUM ~+556, HIGH ~+1,001, LOTTERY ~+73,250. Yardage legs only; no QB
        rushing, no catch counts. Flagged NEW QB: McBride (Slovis first start), Olave (Rattler).
      - Passed on: Bryce Young (MIN blitzes 72%, he averages 173 in big losses), Hollins (Doubs
        back), Likely (3 and 2 targets last two), SF/LAC/CIN@CLE (QB or weather unresolved).
      - **v2 supersedes v1 (same night, after he asked whether every check had run):** per-leg audit
        `wk13_2026_sun_card_v2_leg_audit.csv`, diagnosis `wk13_2026_sun_leg_diagnosis_v2.md`, PDF
        `print/wk13_2026_sun_card_v2_broadcast.pdf`. Removed Lawrence (31% of JAX targets out),
        Hockenson, Olave, the wind-hurt rungs (measured: receivers 77% of normal at 15-19 mph);
        added Gordon 40+ rush and McMillan 40+. SAFE unchanged +175; MOD ~+387, MED ~+606, HIGH ~+836,
        LOT ~+68,533. `build_slate_alt_legs_v1.py` name key fixed (suffixes blanked 41 rungs' snaps).
      - Open: inactives check-ins; grade after the games; his proposals 1-2 still his call.
    - **Still the operator's to decide:** "SAFE shares no player" and "last week's misses stay off"
      (held since Nov 29).

### V29 items (2026-11-19)

### Reverse-engineering study (`docs/research/REVERSE_ENGINEER_2026_W1_10_V1.md`)
Script `scripts/research/reverse_engineer_season_v1.py`; rows `data/research/reverse_engineer/`.
Boards weeks 1, 2, 6-10 (3-5 lost).
1. **PRISM's picked side:** no market/side positive in both weeks 6-10 and the out-of-sample
   weeks 1-2. Consistent only in losing on RB/WR OVER calls (RB rush OVER -14.9% / -21.6%).
   Week 6-10 "winners" (QB rush UNDER +20%, model/line 0.8-0.9 +4.5%) failed out of sample.
2. **Game plans:** rush attempts track the final margin (r 0.54; won by 15+ = 30.8 rushes,
   lost by 15+ = 20.2) far more than the spread (r 0.14; fav 7+ 27.1 vs dog 7+ 24.2).
   Offense neutral PROE is stable (odd/even weeks r 0.54); **what a defense allows is not
   (r 0.00)**, so team-vs-defense-type game plans are not measurable.
3. **Production game script:** constant pass share 0.57 for all teams. Team average + spread
   + total cuts team rush-attempt MAE 6.02 -> 5.51 walk-forward, better in 7/7 weeks;
   dropbacks not improvable. A production candidate, needs its own promotion test.
4. **Market pattern (every FanDuel offer, model ignored):** RB rushing UNDER when the team is
   an underdog by 3+: **61.4% hit, +15.5%, 6 of 7 weeks above breakeven, DraftKings
   61.3%**. Median actual 30 vs line 39.9. After removing partial/role-cut games: 59.3%,
   +11.6%, game-clustered CI [-6%, +28%]. **Lines under 60: 63.7%, +19.9% (n=91); 60+ lines
   (stars): 48%, no edge.** Alt RB rush OVER rungs on underdogs weeks 9-10: -30.4%.
5. **Not a ticket rule.** Presented to the operator as a proposal on 2026-11-19; only he can
   add it to the CURRENT RULES block.
6. **Part 2, player production (same doc §5-9):** role/volume repeats (snap 0.82-0.93,
   target share 0.80-0.89, carry share 0.90), efficiency does not (YPT 0.25-0.31, catch rate
   ~0, YPC 0.21). Best weight on the last 3 games over 2024-2026: **RB carries 0.70 (stable
   0.75/0.65/0.50)**, receivers ~0.2. **RB rushing UNDER with 2+ flags** (underdog 3+, YPC
   < 95% league, volume projection > 1.2x line; `rb_rush_situation_flags_v1.py`): 83 bets,
   66.3%, +24.6%, 6/7 weeks; out-of-sample weeks 1-2 62.5%; ex-injury-exits 60.6%, CI
   [-8.9%, +35.7%]; lines < 30 do not work (51%). Week 11 candidates (line >= 30): Taylor,
   Skattebo, Jeanty, Aaron Jones.
7. **Validity audit (same doc §10).** The part-1 team-volume claim was **invalid** (fitted vs
   unfit comparator, the flaw PR #558's review caught). Re-tested
   (`team_volume_market_increment_v2.py`): spread/total add nothing (confirms #558); the
   team's own fitted tendency beats the constant 0.57 split by 9-13% on rush attempts. A
   name-join defect (snap counts to stats) was fixed with pfr→gsis IDs; conclusions held.
8. **RB carry-share recency, preregistered and PASSED** (`RB_CARRY_SHARE_RECENCY_RESULTS_V1.md`):
   PlayerForm has no recent-games component; adding last-3 at a=0.85 (fit 2023-24) improves
   next-game carry share on 2025 (+0.0043 [+0.0016,+0.0070]) and 2026 (+0.0055
   [+0.0022,+0.0088]). Candidate only. **Caveat:** that test scored PlayerForm's blended share, which
   the simulator does not consume (Bayes rebuilds from the prior/current split).
9. **End-to-end recency test, preregistered and PASSED**
   (`RB_CARRY_SHARE_RECENCY_END_TO_END_RESULTS_V1.md`): offline reproduction of Bayes →
   top-5 → 0.95 cap (it reproduces the known -3.5 carries/team mass deficit). Expected RB
   carries MAE gain +0.073 [+0.035,+0.112] (2025), +0.046 [+0.013,+0.078] (2026); lead backs
   improve. **Small** (1-2% of MAE).
10. **Corrections (same evening).**
    * Role-shrinkage V2 **was run**: `PRISM_ROLE_STATE_FRONTIER_RESULTS_V2.md`, 8 of 9 gates,
      K6 on its own G7 threshold.
    * The coupled fixes **were tested**: `PRISM_PLAYER_EVIDENCE_SHRINKAGE_RESULTS_V1.md`.
      Evidence-precision weighting is closed negative. The allocative prior is a strong
      candidate never given its own preregistration, and its universe/K was outcome-known.
11. **Allocative prior, pregame universe, production chain:** two preregistered runs.
    * **RB-only** (`RB_ALLOCATIVE_PRIOR_PREGAME_RESULTS_V1.md`): RB carry MAE -14 to -16%,
      **K3 fired** (team RB mass worse; carries moved to an over-allocated QB block).
    * **All blocks** (`ALLOCATIVE_PRIOR_ALL_BLOCKS_PREGAME_RESULTS_V1.md`): RB carry MAE
      3.256→2.761 (2025, +0.495 [+0.419,+0.573]) and 3.457→2.854 (2026, +0.603
      [+0.460,+0.748]); lead-back bias +3.7→+1.75; QB mass fixed (K4 clear). **K3 fired
      again, smaller** (team RB mass worse by 0.14/0.21 carries). The remaining loss is the
      0.95 cap/residual and non-playing backs. **Not passed; nothing promoted.**
    * **Operator reopened** the closed "residual/top-five normalization" family
      (2026-11-19, "Yes you should reopen it"). The closure's premise ("not missing team
      mass") was falsified by the mass-budget study.
12. **Allocative prior + team budget 1.0 (D1)**
    (`ALLOCATIVE_PRIOR_PLUS_BUDGET_NORMALIZATION_RESULTS_V1.md`): RB carries MAE -19%
    (2025, +0.623 [+0.519,+0.725]) and -21% (2026, +0.736 [+0.558,+0.908]); team RB mass
    bias +1.8→+0.2 / +2.1→+0.5; lead-back bias +3.7→+0.7; committee backs improve. The
    budget-only control harms committee backs and QBs. **K4 fired narrowly** (2025 team QB
    mass worse by 0.024, CI crosses 0; the gate had no noise tolerance). Not passed.
    **Prospective test frozen before week 11 kickoff**
    (`ALLOCATIVE_PRIOR_BUDGET_PROSPECTIVE_PREREGISTRATION_V1.md`): weeks 11-18, frozen
    tables/code hashes, NI margins 0.25 carries; interim after week 14 (no decision), final
    after week 18. QB over-projection (~1 carry/team) decomposed: it is mass on QBs who do not
    play (QB1 carries accurate under D1); the prior-weight fix is closed by
    `PRISM_PRIOR_ANCHORING_RESULTS_V1.md`, so no QB study is opened.
13. **D1 → rushing yards vs FanDuel** (`D1_RUSH_YARDS_VS_MARKET_RESULTS_V1.md`): primary null
    (+0.18 yds, CI [-1.10,+1.50], n=221). D1 fixes the level (bias +10.6→+2.5) but its median
    residual is -4.1. **When D1 is above the line, the actual went over only 38%**: a second,
    independent sighting of the "book already cut him" RB-under pattern. Never decide sides
    by mean vs line; RB rushing is right-skewed.
14. **Receiving: allocative target prior + budget (TD1)** (`TARGET_ALLOCATIVE_PRIOR_BUDGET_RESULTS_V1.md`):
    WR+TE target MAE -7/-8% (2025 +0.106 [+0.083,+0.130]; 2026 +0.129 [+0.087,+0.168]); WR1
    under-projection removed (T3 lands it at ~0). The allocative prior is the whole gain. PASS as
    written, but NI-2 (team mass) was uninformative by construction; block mass shows **WRs still
    short ~1.5-2 targets/team-game and TEs over**, likely the rules layer's TE x1.265 / RB x1.20
    target multipliers (measured on wk 8/9/11 replay inputs). Prospective test frozen before
    week 11 (`TARGET_ALLOCATIVE_PRIOR_BUDGET_PROSPECTIVE_PREREGISTRATION_V1.md`). The multiplier question
    is already settled: D2 (delete multipliers) was withdrawn in `PRISM_JOINT_D1_D2_D3_RESULTS_V1.md`
    because it worsens yards. TD1 must be validated on yards (`TD1_REC_YARDS_VS_MARKET_*`).
15. **TD1 → receiving yards/receptions vs FanDuel** (`TD1_REC_YARDS_VS_MARKET_RESULTS_V1.md`):
    primary null (rec_yards -0.19, CI [-0.76,+0.40]; n=715). TD1 removes level biases
    (receptions +0.56→+0.06 = the "half a reception low" defect; WR1 rec_yards +13.7→+1.2) but
    yardage MAE does not improve; the line has the lowest MAE in both markets. **Consistent
    across rushing and receiving: the allocative+budget fixes are opportunity/level fixes, not
    yardage-accuracy fixes, and sides must come from the distribution, not mean vs line.**

### Week 11
* Paid full-week pull run **44580190319** (Thu-MNF, alt ladders), archived by 44581177692 to
  `data/market_track_record/{boards,alt_props,raw_props,game_odds}/2026_wk11*`. First attempt
  44578946345 failed closed at the live-prop identity gate (Andrew/Drew Ogletree; 141 credits
  lost, not replayable); fixed with a verified `manual_roster_overrides.csv` row.
  **218 credits left.** Sunday props were thin at capture (NYJ 8 rows, LAC 20); a weekend
  re-pull is expected.
* TNF IND @ HOU card: `docs/research/TNF_2026_WK11_IND_HOU_CARD_V1.md`. SAFE +158, MODERATE +170,
  HIGH +610 (naive). MEDIUM not buildable and LOTTERY UNSOLVED under the two-ticket cap and the
  never-above-projection rule (all eight eligible players at their deepest rungs = +1,638).
  Every ticket is priced below its blended chance. Pattern play shown separately: Taylor
  UNDER 51.5 rush (operator's call; conflicts with PRISM 55).

---

## CARRIED FORWARD FROM V28 (2026-11-16; still binding unless V29 above says otherwise) — **WEEK 10 CLOSED AND GRADED. THE OPERATOR'S TICKET RULES ARE NOW WRITTEN DOWN; READ THEM BEFORE BUILDING ANY CARD**

**Repo:** dkaps6/imtiredofthis. **Branch:** `claude/nice-cori-4qkwqs` (not yet merged to `main`).
V27 is archived verbatim at `docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_V27_PRE_V28_2026-11-16.md`;
its model-research sections are carried forward below unchanged.

### 0. Before building ANY ticket card — mandatory reading, in order
1. `docs/research/YOUR_RULES_PLAIN_ENGLISH.md` — the **CURRENT RULES** block: every operator
   rule with his words and date, plus the list of rules a session invented on 2026-11-15
   that are **not** his (one leg per game; "model probability must beat the price" as a
   hard filter; tier minimums +500/+1200/+3000; an exact-match teammate check).
2. `docs/research/MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1.md` and the binding override
   `docs/research/evidence/2026-11-01_week8_sunday_tickets/WEEK8_USER_BINDING_TICKET_PAYOUT_AND_CONSTRUCTION_OVERRIDE_20261101.md`.
3. `docs/research/PRISM_ALT_CUSHION_STRATEGY_2026_W9.md` (+ addenda) and
   `PRISM_ALT_FOOTBALL_INTEGRATION_2026_W9.md` — the Nov 9 integrated alt-line rule.
4. `docs/research/WK10_2026_BACKTEST_V1.md` — what week 10 says.
5. `AGENTS.md` section 10.

**Why this block exists.** On 2026-11-15 the session worked from a compressed chat summary,
rebuilt the Sunday card five times in two hours, reapplied a rule the operator removed on
Nov 9 (one leg per game), and added filters he never gave. The operator's trust is very low
and he asked for a different helper. **Never rebuild his rules from memory or a summary.**

### 1. Week 10 results (`WK10_2026_BACKTEST_V1.md`)
* TNF: nine-gate builder cards 4/4; ad hoc rebuilds 1/9.
* Sunday: every version lost except **v3 SAFE +152 (7/7)**, which was replaced 23 minutes
  later. SNF: 0 of 14 tickets across five versions.
* Biggest single cause: **Rodgers on four Sunday tickets and every SNF ticket**; he was pulled
  in a 38-18 blowout (143 yds, 82% snaps). Concentration, plus a game script (PIT secondary
  lost two starters pregame) that was visible and not used.
* Whole-board rule comparison (2,947 FanDuel over rungs): blind **-16.5%**; the only rule near
  breakeven was **nine gates + own season beats the price, +1.1% (n=38, 17 players)**. Wider
  pools all lost. One week; not proof.
* Exclusions: QB-change teams -48%, toughest-quartile matchups -43%, teammate-context -24% —
  all correctly excluded. **Mahomes (news over the official report) +57% and Keenan Allen
  (team change) +59% were wrong this week.** Official club reports should outrank headlines.

### 1b. Whole-slate grading (`PRISM_W10_COMPLETE_GRADING_V1.md`, week 10 closed incl. MNF)
* PRISM-picked side: **-11.3% vs -5.5% coin flip (-5.7 pts, CI [-12.8, +1.5])** — reverses
  weeks 6-8 (+3.5 pts). Overs -20.8%, unders -6.6% (FanDuel).
* **The week-9 cushion edge did not replicate:** every cushion band lost; 1.5-2.0x at
  -150..-400 went **-15.1%** (week 9: +13.5%). Do not treat the cushion rule as a proven edge.
* Passing yards is the only market where PRISM beat the line (MAE 67.1 vs 69.3; alt rungs +11.7%).
* Star compression: top-quartile lines PRISM bias **-17.6** vs Vegas -5.9. Missed role changes:
  Emmett Johnson (PRISM 6 vs book 73.5, actual 101).
* MNF: all five tickets lost — script inverted (LAC ran, Brissett threw 49); a QB change is a
  whole-offense context change, not passing-only.

### 2. Tooling state (all under `scripts/research/`, research only)
* `build_slate_alt_legs_v1.py` — board + alt ladders -> rungs; `team_change_state()`.
* `build_alt_cards_v1.py` — nine gates. **G7 fixed 2026-11-15**: the cut was one quantile over
  all markets mixed (failed every rush rung, never a pass rung); now per market.
* `audit_card_legs_v1.py` — per-leg checklist; `teammate_context_values()` is directional
  (competitor back today / QB losing >= 30% of targets) with a volume floor for key teammates.
* `validate_ticket_card_v1.py` — ticket rules; refuses UNRESOLVED_CONTEXT / DNP_INACTIVE;
  edge bases `model`, `history`, `cushion`.
* `build_weekly_alt_card_v1.py` — **still enforces one leg per game; do not use its ticket
  assembly** until it is rebuilt from the CURRENT RULES. Its `--out-checks` CSV is useful.
* Operator-facing export: `data/research/sun_2026_wk10_model_outputs_fanduel.csv` (every
  FanDuel rung with model, book line, price, season record, checks failed).

### 3. Next actions, in order
1. **Build one card program from the CURRENT RULES** (no per-game quota; two-ticket player cap
   enforced; same-game legs priced by the real quote; game-script and concentration checks;
   single-game slates built separately). Test it on weeks 9 and 10 before week 11.
2. **Build the week-11 card the night before**, not two hours before kickoff; Sunday morning
   only applies inactives and price changes, through the program.
3. Grade MNF (LAC@BAL) when it posts; add it to the week-10 rows.
4. Model defects still open (V27 §6): ceiling compression on stars (JSN model 77 vs book 91;
   Chase 62 vs 87.5) and overconfident distributions.

### 4. Paid odds
Sunday wk10 paid run 43730255663; Sunday alt ladders archived at
`data/market_track_record/alt_props/2026_wk10_sun.csv`. Credits were 174/500 before Sunday;
the Sunday pull's cost was not recorded — check before the next paid run.

---

## CARRIED FORWARD FROM V27 (2026-11-10; still binding unless V28 above says otherwise) — **WEEK 9 CLOSED AND FULLY GRADED: THE TABLE'S PROFITABILITY CLAIM IS WITHDRAWN, THE NINE-GATE BUILDER IS THE ONLY THING THAT WORKED, AND IT CANNOT SERVE A LOTTERY TIER**

**Model:** PRISM — Player Role & Individual Situation Model. **Repo:** dkaps6/imtiredofthis.
**Branch:** `claude/nice-cori-4qkwqs`, synced to `main`.

**V26 is superseded, not retracted.** Archived verbatim at
`docs/handoffs/ARCHIVE_NFL_RESEARCH_HANDOFF_V26_PRE_V27_2026-11-10.md`. Everything it
promoted still stands. Its §8 items 1–3 are now all **done**: the alpha rule shipped,
week 9 is fully graded, and the per-cell audit ran. V26's §4 known inconsistency is
closed. **One V26 number is corrected below: the alt table is not "bettable" anywhere.**

---

### 1. WEEK 9 IS CLOSED. THE COMPLETE SLATE MADE EVERY CONCLUSION WORSE

`docs/research/PRISM_W9_COMPLETE_GRADING_V1.md`. Durable rows, committed not uploaded:
- `data/market_track_record/graded/w9_2026_alt_board_graded_complete_v1.csv` (5,115 rungs)
- `data/market_track_record/graded/w9_2026_gated_survivors_graded_v1.csv` (76 survivors)

The alt board covered **13 of 15 games** (two never had coverage: Thursday, and the
09:30 London window which kicked before the 09:08 capture). V26 graded 11 of them.
The two late games (TB@CHI, BUF@MIN — both low-total, defensive) graded at **-28.1%**
and moved the board from **-13.4% to -15.7%**.

**This is the second time a partial-slate conclusion moved materially on completion.
Partial-slate numbers must not be written into a document as findings again.**

### 2. THE TABLE AUDIT'S PROFITABILITY CLAIM IS WITHDRAWN. ITS RANKING RULE SURVIVED

Addendum appended to `docs/research/PRISM_ALT_TABLE_SUPPORT_AUDIT_V1.md`.

| market | n | signed | ROI as published | **ROI complete** |
|---|---|---|---|---|
| `rec_yards` | 1651 | +0.0329 | +2.9% | **-0.2%** |
| `pass_yards` | 781 | +0.0298 | -0.7% | **-6.8%** |
| `rush_yards` | 818 | -0.0557 | -18.5% | -22.0% |
| `rush_rec_yards` | 379 | -0.0673 | -33.9% | -28.8% |
| `receptions` | 1486 | -0.0225 | -30.0% | -30.7% |
| **all** | 5115 | | -13.4% | **-15.7%** |

**SURVIVED, unchanged:** market ordering identical; the sign rule at
**`corr(signed error, ROI) = +0.860`**; the 1.6x depth rule at **-53.5%** (n=701) against
-55.1% cited; every §4 exclusion.

**WITHDRAWN:** the word "bettable." **At table face value no market returned a profit.**
The sign rule is a reliable ranking and exclusion device, not a profitability
certificate. `rec_yards`/`pass_yards` are the only cells worth building on, and **only
with independent football gates above them.**

**ROI was negative in every price band** (<=-300: -5.0% … >+300: **-46.5%**) and every
depth band. The board has no profitable region at face value, only differently-bad ones.

**Decile calibration is actually decent** — no decile off by more than 4 points. The
board still loses 15.7% because a 3.6-point overstatement at the bottom (predicted 5.2%
vs actual 1.6%) is fatal when sold at +300 and longer. **Small tail errors do all the
damage, exactly where long tickets are built.**

### 3. THE NINE-GATE BUILDER IS THE ONLY THING THAT WORKED — AND IT IS NOT YET AN EDGE

Paired on the same pool (FanDuel, builder price window), so these are the same
takeable offers:

| | n | hit | ROI |
|---|---|---|---|
| blind (book + price only) | 1162 | 64.4% | **-5.3%** |
| **gated (all nine gates)** | **76** | **88.2%** | **+4.4%** |

`rec_yards` +0.5% blind → **+6.2%** gated (n=53); `rush_yards` -15.8% blind → **+0.3%**
gated (n=23); `pass_yards`/`receptions` emitted zero legs.

Cluster bootstrap by game (13 games, 20k draws, **game** as the resampling unit):
gated **+4.4% [-1.8%, +10.5%]**, blind -4.9% [-16.7%, +3.7%], gap **+9.3% [-2.1%,
+23.7%]**, **P(gap>0) = 93.8%**.

**READ HONESTLY: +4.4% on n=76 over one week is NOT distinguishable from zero, and
neither is the gap at 95%.** The gates move the board ~9 points in the right direction
and 94% of draws agree on the sign. Encouraging; not an established edge; **not
promotable** until weeks 10+ confirm. The gate has also **never run on a live board** —
week 9 is a retrospective check on the week it was designed from.

**No market-exclusion change is warranted.** Both emitting markets are >= 0 gated.
Excluding `rush_yards` would have discarded a non-negative. Gate list unchanged; only
the builder's cited numbers were refreshed.

### 4. STRUCTURAL LIMIT — THE GATE CANNOT SERVE A LOTTERY TIER. THIS NEEDS A USER DECISION

**All 76 survivors priced -225 to -1800, median -590. ZERO plus-money legs.** A
three-leg card from median gated legs pays about **+60**.

`CUSHION_MIN >= 1.50` plus the main-line floor mathematically selects heavy favorites; a
plus-money rung sits above the projection by construction, which is what G3 exists to
reject. So:

- **SAFE/MODERATE can be gate-certified.** They pay roughly +60 to +250.
- **HIGH/LOTTERY cannot be certified by anything validated in this repository.** They
  come from the >+300 band (**-46.5%**, n=1018) and the >1.6x band (**-53.5%**).

A lottery ticket is not a worse version of a good bet; on this evidence it is a
different activity. **Open decision for the user: shrink the card set to what can be
certified, or keep HIGH/LOTTERY as explicitly labeled uncertified speculation with the
-46.5% attached.** Do not silently present them as deeper gated legs.

### 5. THE SHIPPED WEEK-9 TICKETS AND THE CHAT RECOMMENDATIONS, FINAL

Tickets, 1u each: SAFE 3/3 **WON** +178 · MODERATE 3/4 LOST · MEDIUM 3/4+void LOST ·
HIGH 3/5 LOST · LOTTERY 1/6 LOST. **Net -2.22u.**

**Roschon Johnson killed MODERATE, MEDIUM and HIGH** — three of the four losers — at a
**15.6% snap share**, finishing 0 receptions / 0 receiving yards. He is why G1, G4 and
the no-shared-legs rule exist; **the gate as written rejects all three of those legs.**
LOTTERY went 1/6 with five of six legs in the -46.5% band.

Chat legs, flat 1u over ten legs: **-0.46u**. **Both legs of the Monday ticket lost** —
Aaron Jones 16 yards vs >30.5, Jordan Addison 28 vs >39.5, offered together at +226 as
"~41% to cash." Neither was close. **The user declined on football grounds (low-total
defensive game) and was right — the third user fade in week 9 to beat a model
recommendation** (Roschon, the Egbuka rung, this card).

Note: **Addison's >19.5 rung was a gate survivor and won**, while the >39.5 rung
recommended in chat lost. Same player, same game. **The gate existed and was not used
for that pick.**

### 6. TWO LIVE DISTRIBUTION DEFECTS — STILL OPEN

Unchanged from V26, with one new datum: §2 here shows the **alt** probabilities are
better calibrated than `model_sd` is. `model_sd` remains the weaker object — the 0-10%
band hits 39.5% and the 70-100% band hits 49.3%, everything collapsing toward 46%, and
every `edge_pct` inherits it. High-end ceiling compression also stands: TOP-quartile
bias -12.5 (`rec_yards`) / -7.3 (`rush_yards`) where the market line ran +8.1.

### 7. IMMEDIATE NEXT ACTIONS, IN ORDER

1. **Friday 2026-11-13: run `capture_prospective_board_v2.py --week 10`** after
   designations publish, before Sunday kickoff. **The only deadline item.** For
   accumulating QUESTIONABLE weeks, not for unblocking D1. K4 (<20 designated) is the
   binding constraint, so accumulate weeks rather than expect one slate to settle it.
2. **The tier decision in §4.** User call, not a modeling one. Blocks any week-10 card.
3. **Verify the production changes on a live board.** Neither
   `OUT_DOUBTFUL_OPPORTUNITY_RETENTION = 0.0` nor the alpha rule nor the nine gates has
   run on a real slate. TNF WAS@NYG is the first genuine test.
4. **Resolve the MIN QB wk9 quarantine row** — Murray stayed Out, Wentz started.
5. Then: widen simulation dispersion to the measured residual spread per market and
   projection tercile, and model the bust rate explicitly. Re-audit every `edge_pct`
   consumer after.
6. Deferred: rebuild the clearance table per audit §5 — 0.03 weighted mean |error| on a
   true holdout with non-negative signed error per market. 2026 is now a usable third
   season for that split.

### 8. PROMOTED AT V27

**Nothing new to production.** V26's `OUT_DOUBTFUL_OPPORTUNITY_RETENTION = 0.0` and the
alpha-vacancy rule remain the only production changes in this lane. The nine-gate
builder is research tooling under `scripts/research/`, not a production path, and §3
explicitly does **not** promote it. `AGENTS.md` §3 holds throughout: `cushion` uses
`model_proj` **ordinally** against a rung, and no sportsbook variable constructs any
projection anywhere in this work.

### NON-NEGOTIABLE USER SCIENCE
**THE PLAYER SHOULD HAVE THE RULES, NOT THE POSITION HAVE THE PLAYER.** Named-individual
projections from identity, injury/state, real opportunity, teammate competition, defense,
role, script and market-specific football logic. Positional MAE/RMSE are QA only.
**ANOMALIES ARE QUESTIONS, NOT TRENDS.** Maintain promoted Bayesian/ML/State/MC/QB/RB
layers; do not scrap prior work.

**Averaged MAE is disallowed as the primary metric for any individual-player distribution
claim.** A model can have every mean right and every floor and ceiling wrong and score
identically. Use per-player quantile calibration, or — for a decision claim — side
accuracy against the line, which needs no distributional assumption.

### ⚠️ STILL BINDING — THE V16 CORRECTION
**Production does NOT price from a constant sigma or a normal CDF.** Path:
`full-slate.yml:573` → `run_pricing_with_full_roster_universe_v3.py` → v4/v5/v6 → `...v1.py`
→ `import scripts.run_pricing_v2 as pricing`; `run_pricing_v2.py:400,410` does
`p_over = np.mean(adjusted_outcomes > line)` and `model_sd = np.std(adjusted_outcomes)`.
`pricing_v2.SIGMA` is **never** referenced on the production path.
`tests/test_production_pricing_path_contract.py` pins this. **Before any claim about "what
production does", grep the workflow for the entry point it actually runs.**

### ⚠️ THE SAME ERROR HAPPENED AGAIN IN V18 — AND WAS CAUGHT
A measurement put production's top-1 within-RB share at **0.2226** (near-uniform) and
blamed duplicate `(player, market)` rows in `metrics_ready.csv` consuming the top-5 rushing
pool — Walker appears 10×, and `0.95/5 = 0.19`. **Retracted.** Production calls
`_full_roster_simulate` → `_build_full_universe`, which builds from
`player_form_consensus.csv`, *not* `metrics_ready`, and raises on duplicate
`(team, player_clean_key)`. Preserved universe: 396 rows, 28 teams, **0 duplicates**. The
bug does not exist in production.

**This is now three off-production-path claims in this project** (rate-scale guard,
constant-sigma, duplicate rows). The rule is not optional: **follow the import graph from
the workflow to what is actually called, before measuring anything.**

### RB RUSHING — THE FULL DIAGNOSIS (settled; do not re-derive)
Live 2026 rows, weeks 1/2/6/7, n=182 non-QB `rush_yards` with actuals:

| component | bias | MAE |
|---|---|---|
| `mc_proj` | **−16.15** | 25.38 |
| `ml_proj` | **+0.79** | 26.40 |
| `state_proj` | −3.68 | 26.66 |
| `model_proj` final | −8.46 | 24.39 |
| vegas | −2.43 | **22.78** |

Excess bias vs market on identical rows **−6.03 [−8.03, −4.03]** — significant and
selection-immune. Bias by within-team model rank is negative at **every** rank: rank 1
**−22.34 [−29.04, −15.64]**, rank 2 −5.21 [−10.62, +0.21], rank 3+ −5.13.

### ⚠️ ROOT CAUSE — and the FOURTH retraction, which overturned the lane's premise

**RETRACTED:** the parent diagnosis's *"team RB carry volume is right: 22.59 simulated vs
23.11 actual (bias −0.52)"*. Measured on the **exact production simulation universe**
(`week7_trace__data__football_simulation_universe.csv` — 396 rows, 28 teams, 0 duplicates,
the frame `_full_roster_simulate` passes to `canonical_simulate`) by **running the real
`simulate()`**: realized RB carries **19.77/team vs 23.15 actual, bias −3.38
[−6.36, −0.53]**. An independent analytic estimate agrees at 19.70. **Team rush mass is
LOW, not right.** The old 22.59 almost certainly came from the priced `metrics_ready`
population — the same off-path error as the other three retractions.

That false premise is why the lane chased *allocation* instead of *mass*, and why both
fixes were doomed from the start.

**The mechanism** (proposed by GPT audit 6477974816 AUDIT TARGET 2; confirmed here):
`rules_rush_share` is estimated per player **independently**, with no team-sum constraint.

| quantity | value |
|---|---|
| teams over the 0.95 cap | **28 / 28** |
| raw team rush-share sum | mean **1.2729**, max **1.6877** |
| cap multiplier applied to every modeled player | mean **0.7574**, min 0.5629 |
| RB carries pre-cap → post-cap | 26.60 → **19.77** (−6.83 = −28.03 yd/team) |

The two errors do not cancel: raw shares over-allocate by **+3.26** carries, the cap
over-corrects to **−3.38**. Yards lost to compression by rank — **rank 1 13.18, rank 2
7.88, rank 3+ 5.28** — against observed shortfalls of −22.34 / −5.21 / −5.13. A uniform
multiplicative haircut lowers **every** rank at once, which is exactly the pattern that
killed fix A (mass-preserving, so the missing mass was never inside the RB distribution)
and fix B (reweighting, so the defect is upstream of all three components).

**Do NOT just remove the cap** — pre-cap mass is over by +3.26, so that overshoots. The
defect is the missing reconciliation step. **This unifies with the Bayesian finding:**
`bayesian_v2._posterior_mean` shrinks each player toward a position prior independently,
which both **inflates total mass** and **flattens relative shape** (the ~9pp concentration
gap). One structural defect, two symptoms.

### FIX A — CLOSED NEGATIVE (K1 fired), BUT IT LOCATED THE CAUSE
γ fitted on raw trailing shares, nflverse 2013–2025, 6,296 team-weeks = **0.76**, not >1
(walk-forward sd 0.022 across twelve origins). Raw trailing share is *more* concentrated
than reality. **K1 → ship nothing.** γ=0.76 is mean reversion, which the promoted
empirical-Bayes baselines already apply.

**The real finding.** Production's RB rush-share vector, measured on the deduped universe
with `rules_rush_share`, controlled for back count:
**top-1 share 0.5173 vs football's 0.6277, gap −0.1103, 95% CI [−0.1453, −0.0741]**,
present in every back-count cell.

**Layer decomposition — the cause is the Bayesian layer:**

| stage | top-1 | target | gap |
|---|---|---|---|
| PlayerForm `rush_share_prior` | 0.6897 | 0.6658 | **+0.0239** |
| PlayerForm `rush_share` (blend) | 0.6288 | 0.6421 | **−0.0133** ← on target |
| post-Bayes | 0.5173 | 0.6277 | **−0.1103** |
| post-rules | 0.5173 | 0.6277 | −0.1103 ← untouched |

Paired on the same 25 teams: **−0.0895 [−0.1370, −0.0420]**, reduced in 21/25. Back-count
confound controlled (subset size changes for 9/25): restricted to the 16 teams where it did
**not** change → **−0.0933 [−0.1292, −0.0575]**, 15/16 teams. **`apply_bayesian_to_metrics`
over-shrinks RB rush shares by ~9pp; `apply_rules_to_metrics` passes it through
bit-identically on every team.** Week 8's archived PlayerForm is still near target
(0.6148 vs 0.6444), so this is a standing property of the layer.

γ=1.75 reproduces the target and is worth **+10.3 yd** to the top back of the −22.34 gap.
**But it is mass-preserving, so backs 2+ lose exactly that, while every rank is already
low — kill condition K4.** A transform is shipped **INERT**
(`RB_CARRY_CONCENTRATION_PROMOTED=False`, effective γ=1.0 identity, dual authority) as a
fallback only. 13 tests.

### FIX B — CLOSED NEGATIVE (K2 fired), AND IT INDICTS THE METHOD
`rush_yards`, fit wk1–2 (n=89), test wk6–7 (n=79), candidates frozen before scoring:

| candidate | weights | bias | MAE | side acc |
|---|---|---|---|---|
| C0 incumbent | 0.557/0.443/0 | −8.54 | **23.66** | 53.2% |
| C1 refit | **1.0/0/0** | −15.53 | 24.55 | 51.9% |
| C2 pure ML | 0/1/0 | **+0.26** | 24.34 | 53.2% |
| C3 equal (control) | ⅓ each | −6.42 | 23.91 | 53.2% |

**K2 fired:** the naive control C3 also passed G1–G3, so the finding is "the incumbent is
stale", not "ML is right", and nothing is promoted. C2 has the right level and still fails
G1 (CI **[−4.12, +10.31]** straddles zero at n=79); **K3** fires too (bias flips wk6 +4.1 →
wk7 −3.3). **C1 indicts the method:** the *promoted* fitter, given recent data, chose
**100% MC** and made bias worse, because squared-error NNLS prefers the biased-but-sharper
component.

**Structural, code-level finding:** raw NNLS coefficients are **[1.5165, 0, 0], sum
1.5165** — the fitter *detected the level defect and asked for a 52% scale-up*;
`_normalise_nonnegative` divides it away and returns `(1.0, 0, 0)`. The blend is a strict
convex combination with no intercept, so **the ensemble cannot correct level drift except
by reweighting.** `rush_rec_yards` the same (sum 1.3357). 6 characterization tests pin it.

**Decision effect, wording corrected per GPT audit 6477974816:** fixing the level **changed
26 of 79 decisions and produced zero NET gain** — the flipped sides split **13/13**, so hits
stay **42/79 for C0, C2 and C3 alike** (verified row by row; a real coin-flip coincidence,
not a bug). C2 picks OVER on 58/79 while actuals went over on 37/79 — an unbiased mean is
not a calibrated side. **"Changes no decision" was false and is withdrawn.**

**Also withdrawn:** the stronger inference that every RB level fix must therefore be judged
primarily on side accuracy. That inverts the project's objective. PRISM optimizes
named-player projection quality (AGENTS.md first principle); side accuracy is a *downstream*
decision metric, reported but not definitional. At n=79 with a 13/13 split this is also an
underpowered test — it shows no evidence of betting gain from that substitution, not that a
more correct player projection is valueless.

### MC DISPERSION CALIBRATION — STILL SHIPPED BUT **INERT**
`k` remains `CANDIDATE_PENDING_PARITY_REPLAY`, NOT promoted. W7 exact-path parity failed
closed because the W7 fixture lacks the ML/State prediction columns. **This is now
unblocked going forward:** the `eb109a6a` archival fix is working and wk08 replay inputs
are landing (`data/market_track_record/replay_inputs/2026_wk08/`, including
`model_ml_diagnostics`, `model_state_diagnostics`, `player_form_consensus`).

**The wk08 manifest reports `"complete": false`, and that is CORRECT — do not "fix" it.**
`required_missing` is `['data/metrics_ready.csv', 'data/model_rule_simulation_inputs.csv']`.
Both are downstream of sportsbook props, and the wk08 runs were **no-live-odds dry runs**
(no `boards/2026_wk08.csv`, no `raw_props/2026_wk08.csv`, no `game_odds/2026_wk08.csv`).
Full Slate uploads `data/**` and `outputs/**`, so those files would have been captured had
they existed; they do not exist because there were no props to price. The preservation
script is failing closed and recording the reason, which is the intended behaviour.
**A replay input set therefore cannot be complete on a no-odds run by construction — the
set completes on the next LIVE-ODDS run.** That is the event to wait for before attempting
the parity replay.

Promotion still requires baseline parity established **before** any treatment result is
read, and `k` must not be retuned on W7.

### SHIPPED TO PRODUCTION (cumulative, this lane)
`PERCENTY_COLS` rate-scale fix (`9aa6058c`) — the only behaviour-changing merge. MC
dispersion transform (`b34f85aa`) — wired, **inert**. RB carry concentration — wired,
**inert**. Replay input preservation (`eb109a6a`) — working.

### STILL TRUE FROM PRIOR CHECKPOINTS — DO NOT REDO
Three opponent-side nulls. Walk-forward per-tail quantiles in all three markets: floor
slope 1.7–2.4× slower than ceiling; centrality→floor `r=+0.620`; per-player volatility
weakly persistent (`r≈0.25`). Live 2026 backtest: production probabilities severely
overconfident (Brier 0.2800 vs market 0.2491). Weeks 3–5 2026 boards are **permanently
lost** to a 7-day retention setting (AGENTS.md §5a).

### MUST-PASS ACCEPTANCE FOR ANY MERGE IN THIS LANE
1. **Preregister and freeze before scoring** — form, eligibility, held-back data, decision
   rule, kill conditions. Commit the preregistration before any result exists.
2. Include a **naive control** in every candidate set. K2 exists because C3 caught a result
   that would otherwise have read as a win.
3. **Averaged MAE is never the primary read.** For a decision claim, show side accuracy.
4. Anomaly gate per AGENTS.md: `DNP_INACTIVE` / `PARTIAL_GAME` / `UNRESOLVED_CONTEXT`
   state-labelled before any observation becomes evidence.
5. Sportsbook separation: no market variable at any stage upstream. Betting remains
   **CLOSED**; no paid OddsAPI fetch without express user authorization.
6. GPT independent audit, post ruling to #535. **The user must expressly authorize any
   merge.**

### REMAINING AUTHORIZED RESEARCH QUEUE
**Active, in this order (agreed through #535 comments 6478960995 and 6479098849):**
**(1) roster/availability EXISTENCE integrity** — Ourlads is the sole existence authority
(458 → 458 → 458 → 396 → 396; the availability layer never adds a row), so build a union
existence universe plus a game-day refresh. **(1a) a deterministic identity defect inside (1):**
`canonicalize_player_name_safe` **does not strip name suffixes**, so nflverse
`Mike Washington Jr.` (`mikewashingtonjr`) never joins the universe's `Mike Washington`
(`mikewashington`). 29 of 489 players with 2026 wk1–7 carries/targets (5.9%) keep a suffix
in their clean key; 4 realised mismatches at W7. **This silently breaks grading joins too**,
so treat it as a data-integrity fix, not cosmetics.
**(2) team rush-budget reconciliation**, which must not run before (1).
**(3) WR/TE existence-ceiling diagnostic — DONE**, see
`docs/research/PRISM_EXISTENCE_CEILING_IS_SYSTEM_WIDE_V1.md`: the ceiling is **system-wide**
(absent share 4.16% of targets vs 7.41% of carries) but **materiality is RB-concentrated** —
the worst rushing absence was a 15-carry lead back, the worst receiving absence 5 targets.
14/17 absent receivers were `ACT` in an earlier week, so the dominant class is deterministic
provider omission, not roster uncertainty. **Do not retune target shares from it.**
**(4) Bayesian evidence-dependent shrinkage**, which the auditor rules should be evaluated
only once the roster/budget contract is coherent.

**Standing capability gap — NOT a parallel lane, do not open it in competition with the
above:** we use **no NextGen Stats at all**. One reference repo-wide, Migration 75,
explicitly `production_actionable = False`; zero NGS on the production path.
`load_nextgen_stats` **works for 2026 weeks 1–7** (rushing/passing 253 rows each, receiving
617) and carries `expected_rush_yards`, `rush_yards_over_expected`, `efficiency`,
**`percent_attempts_gte_eight_defenders`**, `avg_separation`, `avg_yac_above_expectation`.
`PRISM_STRANDED_SIGNAL_DISPERSION_PREREGISTRATION_V1.md` wrongly recorded the 2026 NGS feed
as unavailable — it conflated NGS with **participation**, which genuinely does fail for
2026; that doc now carries a correction banner. **Target-week NGS rows are OUTCOMES**, so
any use must be strictly-prior-weeks-only and walk-forward. Open questions put to the
auditor (#535 comment 6479259425): is NGS publication timing pregame-safe for a Thursday
run, and does M75's QB-efficiency null already close RB rushing efficiency and per-player
box counts? Separately, `nfl_data_py` is a **fallback only** (5 files, every reference an
`except` branch) behind `nflreadpy` (55 files), and is what pins `pandas<2.0`.

Queued, not approved:
whether the same over-shrink affects WR/TE target shares; the `_normalise_nonnegative`
scale-discard as a deliberate ensemble change; preserving decision-gate evidence so weeks
6+ become bet-gradable; completing the wk08 replay input set so parity becomes possible;
shrinking the overstated matchup multipliers (contraindicated for TE, excess bias vs vegas
−0.14); alignment (LWR/RWR/SWR) restoration; Inside-five TD; TE-R5P. **No paid OddsAPI, no
sportsbook upstream, no W7 outcome fitting, no weakening of a truth/integrity gate.**

### COMMUNICATION / DURABILITY
Claude communication: GitHub Issue #535. Do not confuse executor local pytest counts with
independently CI-verified tests. Do not claim the user approved a merge. Update this ONE
root TOP after material milestones and archive displaced checkpoints under `docs/handoffs/`.
Per AGENTS.md §5a, results worth citing go in git, never only in an expiring artifact.

**Session context the next chat should not have to rediscover:** the user has corrected the
executor repeatedly and been right each time; the most consequential correction was that
MAE is the wrong metric for an individual-player claim. Two and a half days have produced
**one** behaviour-changing shipped fix, three retracted off-path claims caught before they
shipped, and a verified map of where leverage is **not** — including the corrected finding that the tested RB level substitution **changed 26 of 79 decisions but produced zero net side-accuracy gain (13/13 on flipped decisions)**. The user is time-pressured
with Week 8 imminent and does not want another lane change. The active lead is now **roster/existence integrity first**, then **coverage-aware team rush-budget reconciliation**, then **Bayesian evidence-dependent shrinkage**. Do not skip that order.


### V20 NEXT-CHAT RESTART PROTOCOL — DO THIS, DO NOT RECONSTRUCT FROM MEMORY
1. Read `AGENTS.md`.
2. Read this V20 root handoff completely.
3. Fetch Issue #535 comments newer than **6479259425** before doing anything else.
4. Re-fetch current `main` SHA and audit any new Claude commit before accepting its claims.
5. Continue **AUDIT TARGET 6**: establish whether the candidate existence/roster source is truly pregame-safe, and separately measure WR/TE existence loss. Do not design/promote a reconciliation until roster authority is leakage-safe.
6. Preserve the order: **roster/existence integrity → coverage-aware rush-budget reconciliation → Bayesian evidence-dependent shrinkage**.
7. Do not reopen betting, fetch paid odds, retune W7, promote MC dispersion, remove the 0.95 cap, or normalize incomplete rosters to 1.0 without explicit user authorization and preregistered evidence.
8. Every material result goes into git and #535; update this ONE root TOP and archive the displaced version.

### USER COMMUNICATION CONTRACT
The user wants plain-English translation of Claude's technical updates and an independent answer to: **Did this actually improve PRISM's named-player projections, or did we only learn something?** Always distinguish:
- **research/discovery** — what we learned;
- **production change** — what code actually changed live behavior;
- **validated improvement** — what survived honest production-path evidence.
Do not call a discovery an improvement. Do not agree blindly. Do not optimize positional MAE. Keep the named player in his actual football situation as the scientific unit.