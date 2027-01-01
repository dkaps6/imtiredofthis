# V79 — Named offensive personnel and opposing coverage interaction (2027-01-01)

**Research only.** Continuation of V78, not a live slate card, scoring rule, production change or evidence of wagering edge. The user's scientific unit is the individual player within his offense and his specific opposing defense. This study distinguishes team personnel frequency, named deployment, player route access, target priority, conversion, and game environment. No positional aggregate used as the objective.

## 1. Source-qualified full-field test

Source inputs are the V76 W9–13 team and player reconciliation tables, V77 W14–15 and V78 W16 team/player reconciliation tables, V78 frozen 1,431 player case universe and outcomes, plus the W16 archived team/week map (local archived copy SHA256 a563f1bd7852c7cc512af7e3d31d9d27279e261d7320ac6d33318dc4788a8d0d, subset W11–16 saved). All numeric inputs except this local schedule subset are canonical GitHub files listed in V76–78. Identity checks use same week/team/schedule opponent and the game's two team names. Require exact official team target and receiving-yard budgets, valid vendor plays/dropbacks, and explicit reported 11p percentage; missing 11p is NOT zero. Provider all-play rounded group percentages are not pass-play percentages or independently charted individual-formation route counts. V76 W9/10 lack comparable official team and schedule checks for this method, so W11 onward only. Provider team/yard mismatch or missing explicit 11p blocked, not filled. 172 W11–16 team-source rows; 155 passed, 17 blocked (14 budget mismatches, 3 missing explicitly shown 11p). Data may be updated after publication; no immutable historical provider version claim.

**Freeze before numerical grade:** For each of the 94 actual schedule team events W14–16 estimate 11p all-play % from both last two actual own games, requiring both qualified. Separately estimate the last two opponents faced by this week's opposing defense (same source/identity checks), then a fixed 50/50 blend. No current team realized personnel input. For each of the 1,431 V78 named WR/TE/RB/FB cases use preceding at most four actual team games within W11 onward, strict positive routes and official target pair. Keep V78 full field and baseline last two actual games; expected team dropbacks unchanged. Alternative windows:
1. Historical team game 11p within 10 percentage points of the predicted own 11p (>=2 prior named observations).
2. Same but using blend forecast.
3. Own 11p matching plus within 15 percentage points of the latest actual named prior route participation (>=2). This is a **numerical proxy** only, not actual individual personnel/deployment or health certification.
Compute pooled target per team dropback, pooled routes/dropbacks and receiving yards per team dropback, apply the fixed prior expected DB to count/yard projections; baseline prior two name/route pairs verified algebraically against V78 target forecast. Do not interpolate missing games. 71 own and 55 blend team forecasts; 537 own-matched, 297 blend-matched, 409 combined route-share proxy player forecasts (remaining rows explicitly empty). The 618 archived-roster known-target cases are the same V78 cohort; paired metric grades require available same baseline and alternative. Route/yard grade also strict current positive route and exact official target pair. Team schedule includes NYG–DET, but no retroactive widening of V78 player universe. Not a blind historical test, no current game metrics used in the numerical predictors, health state not fully resolved. Code and forecasts frozen in separate commits before join, including eb8297290fcd88cf675061c12b55333f7f87b796 and a48e89d10b190fb58d08875b3c21ec41d2b2bcf5.

### Results: team personnel predictability
Own two-game 11p forecast n65 grade, 10.4385pp mean absolute error; when both alternatives available n50, own 10.25pp vs opponent-blended 10.765pp (24 closer/25 worse/1 tie). Actual personnel response to opponent not captured reliably by averaging how prior opponents deployed. Do not use as a general opponent modifier.

### Named player diagnostics
| paired metric | own-window n, prior → alternative | blend-window n, prior → alternative | own+latest-route-proxy n, prior → alternative |
|---|---|---|---|
| targets | 443, 1.7393→1.7524 | 242, 1.6446→1.6951 | 358, 1.6844→1.6906 |
| routes/dropbacks (pp) | 408, 10.7230→10.5966 | 223, 9.9823→9.7105 | 329, 9.5431→9.3894 |
| receiving yards | 408, 19.3088→19.1553 | 223, 18.7220→18.6243 | 329, 18.9195→18.6637 |

Target closer/worse/tie: own107/103/233; blend76/91/75; role proxy76/80/202. WR target error slightly worse in all variants, TE/RB mixed; repeated same team+name own window n140, 39 better or tied across repeated games with >=1 improvement,29 worse or tied with >=1 worsening,72 mixed/all tied. Blend 18/24/16 of58, route proxy32/27/45 of104. Results are small, selected complete-pair samples, no independence or causal claim. Slight improvements in participation and yards do not validate a target or player-specific numeric override. Do not chase position average. All named row traces retained.

## 2. Dated source deployment window test — separate from team proxy

26 fixed named cases across source reports W14/W15, with explicit role and allowable prior weeks, prior-source dates, state gates; prior source statements preserved as paraphrases. PFF recap article displayed publication timestamps may not correspond to later-edited sections; only use claims about completed earlier games, no historical version guarantee. Full list not exhaustive film. Four cases have >=2 strict prior source-supported route pairs and a team DB expectation; three have paired baseline. For HOU W14 budget mismatch blocks common W14/15 role window, multiple new roles have just one eligible observation, no forced pooling. Examples:
- Gunnar Helm W15: reported prior three early-down expansion (>=76% early-down snaps), prior2 target 5.5 vs named window4.744 actual7; route-share error8.08→2.54pp while target error1.5→2.26. Better route access estimate, worse target entitlement estimate.
- Hunter Henry W16: season-long third-down duties, shared 12p with Eli Raridon. Prior2 target6 vs window4.856 actual3; route-share 51.95→58.56% vs actual70.59%. Target error3→1.856. No proof of future repeatability.
- Raridon W16: two usable prior role observations from W13/14; prior2 target baseline blocked, window1.627 actual0; W16 routes7/17 and no targets. W15 long TD not evidence of taking Henry's third-down role.
- Rice W16: prior two role window same as baseline4 targets, actual9, misses expansion in target rate even with known route access.
- BUF W15 Coleman led two-WR sets; W16 reverted to normal rotation according to PFF W16 report. CHI W15 Burden/Raymond 12p roles changed, W16 13p spike—single-week rotation cannot be assumed permanent. Explicitly no upgrade based on one observation.
- PHI W16 Goedert/Stowers/Mundt: PFF reports Goedert/Stowers shared 22 snaps, Mundt only 2 of 25 12p snaps. Stowers gained two-TE responsibilities yet had eight routes on 30 dropbacks and only one target; Goedert 23/30, three targets. Role in a run/heavy grouping does not guarantee receiving participation. PFF and RotoWire personnel/snaps are separately charted; don't combine into one denominator.

### Team change named contrasts (actual outcomes are forensic)
- SEA W16 own priors 33/35% 11p, forecast34%, actual10%. PFF reports 20 one-WR plays, often Horton lone WR; JSN still 22/25 routes,11 targets,121 yards, Shaheed14/25 and2/11, Kupp12/25 and3/12. Wilson24 carries/113 but only2 targets; separate rush and receiving opportunity including no-RB passing packages. No global WR downgrade nor causal claim from 11p alone.
- GB W16 team 11p predicted68%, actual68%; Savion Williams yet baseline5.5 targets → matched3.92, actual8, Jonnu Smith baseline1.5→matched0.78, actual6. Formation correctly forecast, named target priority wrong. Watson prior11 → actual8. Same team scheme can redistribute opportunity.
- CHI W16 40% 11p, 37% 13p; PFF 25 three-TE plays, Loveland third-down, Roush early-down and 12p, WRs all under65% routes. W15 mismatch blocks numerical prior forecast. Realized package distinct from predicted state.
- BUF W16 69% two-game 11p forecast vs actual65%; James Cook 15 routes and4 targets, Ty Johnson23 routes and5 targets. PFF credits increased third downs and two-minute usage for Cook's lower snap rate; no all-play-share substitute for down-specific role.
- NE W16 low 17 vendor team DB (club QB DeVito reported16 individual dropbacks); Henry 12 routes/3 targets; Hollins 15 routes/0 targets. Role access not the cause of all count misses.

## 3. Dated coverage claims — no blanket matchup adjustment

Fixed source set: three weekly Fantasy Life man/zone columns W14/15/16 (all nine titled player cases), PFF Dec11 man/zone playoff article all W14–16 named event claims (W14 Raridon AFTER game and excluded), NE club named Wilson/Gonzalez pregame, FantasyPros Nabers/Ward conditional, Sharp W16 Likely conflicting QB-conditioned split and RotoBaller Bryant. 24 source claims, 21 distinct event-player mentions, 4 timing/version blocked (Raridon PFF; FantasyPros date not corroborated; Sharp page modified after game; RotoBaller pregame timing not verified). All 18 implicated offense-events, 303 distinct player-event records including 26 QB, 75 RB,6 FB,78 TE,118 WR, 178 strict named route/current official target pairs; all known archive candidates AND provider names retained, no claims for unmentioned names, not negative controls. Current QB/TE health and actual individual coverages unresolved beyond separate limited evidence. No inference that coverage caused outcomes from this association.

Fantasy Life nine cases: all nine current strict outcomes, eight complete strict last-two team-game baselines (Wallace blocked due W15 ARI provider team mismatch). Just two of eight exceeded prior target count (Tremble and Likely), two exceeded prior TPRR (same names), two exceeded prior YPRR (Shakir and Likely), two exceeded prior yards. The columns identify favorable matchups, NOT necessarily a prediction above recent average; this is deliberately an independent diagnostic, not a hit rate for advice. Jefferson source explicit 10+ targets and 100+ yards met target threshold only (10/54, 48 routes); Harvey explicit five catches met (6 targets/5 catches/49). 
- Downs W14 Cincinnati: prior target7, actual5/17; 26 routes on38 DB, 19.2% TPRR vs prior43.75%. A favorable slot matchup and improved route access did not preserve high prior target rate. Kelce instead10/100; Rice4/25. Actual Cincinnati man/zone counts unverified.
- Shakir W15 Chicago: 5/130 on24 routes vs prior8 targets, 20.8% TPRR vs25.4%; YPRR5.42 vs2.51. Club QB confirms specific double-move completion vs Tampa-style coverage and screen TD vs six rushers; 96 YAC and125 second-half yards. DJ Moore6/113 on8 targets and 25 routes; club reports slot3/4/53 and 3/60 vs Yiadom on10 matchups, plus a Cover-2 variant TD via adaptable route. No claim the two split metrics overlap or all yards were generated by nominated coverage.
- Likely W16 11/96 on31/36 routes vs prior8.5 and prior YPRR1.72; Fantasy Life Dec23 season man TPRR27%, Detroit just over30% man. Sharp page has McCarthy-only man16.7% vs zone33.3%, Detroit23.7% man; page modified Dec29 after game, not qualified as historical pregame data. Different QB, time windows and providers may explain differences; must not average or treat one as disproving the other. Actual man-route split unknown. 
- Jefferson W15 source expected high man matchup; Vikings club reports seven sacks, 35/44/262 by Cousins and a tipped Jefferson target/interception, not proof every missed opportunity caused by pressure. Addison instead 9 targets/91 yards, source role expansion independently documented V78. 
- Warren W16 10/83 despite reported inferior man YPRR and Cincinnati's higher man tendency; Flowers10/59 despite unfavorable man grade; these do not prove actual man vs zone because no chart.
- Caleb Douglas W14 4/34 versus prior7.5; Fannin7/45 vs8; Tremble W15 7/50 vs6; Wallace W16 7/42 despite much prior source TPRR vs Cover-3. Do not infer exact concept rates from outcome.

For four PFF cases with both man/zone YPRR and exact opponent man % and complete recent comparator, simplistic two-bin scenario: opponent man rate times named man rate plus remainder times named zone rate (assume all classified routes; explicitly unvalidated exposure). Prior pooled YPRR absolute error1.7855 vs scenario1.4167; two closer (Downs/Nabers), two worse (Rice/Warren), tiny and non-independent. Juwan Johnson opponent man <10% yields interval only, no strict recent comparator. No actual game man mix estimated at individual level. Not a forecast rule or proof.

## 4. Actual individual exposure and concept evidence

Screened all 47 game IDs from archived official gamebook URLs for NFL Pro game insights using index queries. 16 exact ID pages had NGS-labelled excerpts, 31 did not yield exact hit; direct /insights attempts returned JS-only or inaccessible (not completeness certificate); direct two player page views JS-only. Search excerpts not a substitute for full route chart. Obtained directly opened club evidence in targeted specific cases:
- Wilson/Gonzalez: New England pregame club writer described 68 historical exposures,10 catches/92 yards; asked about slot travel. Week16 exact gross Wilson8 targets/7 catches/126 yards; both clubs 18 exposures of Wilson's29 routes (Jets credits NGS). Jets/NGS 4 catches/5 targets/50 yards against Gonzalez, Patriots writer5/77; **do not merge, retain discrepancy**, exact assignment attribution uncertain. Jets article and Patriots review describe backfield alignment TD against blitz, zone catch and scramble; QB Geno Smith injured early, Cade Klubnik took over. Pregame corner history cannot be applied to all routes or the unanticipated QB change. 
- Nabers/Ward: Giants club directly corroborates NGS index 5 matchups,3/3/52 including all targets caught; gross8 targets/6/94, low pass volume. Five matchups not a full-game shadow.
- Isaiah Williams single 22-yard TD: Patriots identify two TEs occupying deep help in Cover-3 and isolated backside post against Carlton Davis. Complementary routes matter even without receiving targets. No all-game concept claim.
- RB Allen/Hall: Patriots club credited 18 successful runs combined, Allen four explosive runs. V68/V69 carry mass remains binding; separate opportunity from efficiency, no permanent takeover assumed.
- Stevenson/Kiner: club describes workload management after W15 68 snaps, limited knee practice, 6/25 and5/14 first three quarters; truncated team possession. No pregame proof of exact plan; postgame no automatic role regression.
- See 14 source evidence records, including the contradictory attributions, direct club play examples and separate vendor report denominators. No availability of exhaustive charted named route × coverage × QB/deployment data established. The earlier M80 source-blocked QB broad research remains frozen; no new generic QB feature hunt.

## 5. What is now actionable

Use candidate historical games only when **documented role, named teammate competition and QB state** make them relevant; all-play formation match alone is a low-confidence context check, not a role tag. Explicit separate pregame columns:
1. Expected team dropbacks/rush pool and likely package mix with an uncertainty range (prior team and opponent-conditioned evidence without assuming realized flow).
2. Named player's actual prior package/alignments/downs and relative role; compare teammate duties; explicit health/injury/partial game flags.
3. Expected own route/carry participation *conditional on package and down*, then individual target/carry share within that access. Maintain mass budget. No stable route proxy treated as a named formation assignment.
4. Opponent's relevant likely scheme, **same-QB/role** individual response to it, denominator and source timestamp. No category like Cover-1 mapped to man automatically unless source definition permits. Expected exposure vs defender and routes not covered by him; separate direct source disagreements.
5. Conversion (air yards, catch efficiency, YAC, rush efficiency) and game-state contingency. For pressure and screens, distinguish specific actual play mechanism from prediction. Retain unresolved state or coverage source, not zero or forced confidence.

Next: acquire and reconcile actual **named situation-specific allocation** (early/third down and two-minute, run vs route vs block) from club/PFF sources and where qualified NFL Pro, prioritize full-field dated data not new aggregate models. Test comparable historical role windows with >=2 same-context games and prospective freeze of all covered source hypotheses before actual games, include the stable, changed and source-blocked cases. Use official play-by-play to match named touches and game-state segment pools, without constructing a route from target description; keep RB carry mass and frozen QB diagnostics; carry V75 anomaly flags and unresolved coverage/role states forward. Do not change PRISM, frozen weekly rules, production, rankings or wagers from V79. 

## 6. Durability and reproducibility

17 supporting artifacts created and fetched back byte exact on main: 
- `data/research/ranking_audit/2026_wk11_wk16_personnel_replay_schedule_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_team_personnel_forecast_frozen_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_personnel_forecast_frozen_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_coverage_claims_frozen_v79.csv`
- `data/research/ranking_audit/2026_wk15_wk16_named_deployment_windows_frozen_v79.csv`
- `scripts/research/prism_named_personnel_replay_v79.js`
- `data/research/ranking_audit/2026_wk14_wk16_coverage_baseline_frozen_v79.csv`
- `data/research/ranking_audit/2026_wk15_wk16_deployment_window_forecasts_frozen_v79.csv`
- `data/research/ranking_audit/2026_wk11_wk16_team_personnel_source_gate_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_team_personnel_forecast_outcomes_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_personnel_forecast_outcomes_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_personnel_paired_summary_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_coverage_claim_outcomes_v79.csv`
- `data/research/ranking_audit/2026_wk15_wk16_deployment_window_outcomes_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_coverage_source_team_full_field_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_nfl_pro_source_screen_v79.csv`
- `data/research/ranking_audit/2026_wk14_wk16_named_actual_matchup_concepts_v79.csv`

Numeric source qualification, team and player freezes, team and player grades, paired summary regenerated byte-identical from serialized inputs (six exact checks). Source claims/role windows and actual concept notes manually coded; coverage/role/source-screen joins computed in memory and archived, no standalone CLI for those. No claims of blind or independent validation. Public source URLs embedded in CSVs; only derived facts and paraphrases persisted. 
