# PRISM Week 16 Christmas Eve market-specific projection reliability — V18 (2026-12-24)

## Scope and guardrails

Continue V15–V17 for HOU at PHI, 8:15 PM ET. Research/diagnostic only: no production code/model/rule/weight/threshold change, no new probability estimation, no new ranks or ticket selections, no new odds pull or inactives certification. Player-first selection/ranking method remains frozen; no preset list length. Use V30 and frozen CURRENT RULES, not a new ranking formula. Treat V14 7/7 as descriptive, not proof of stable predictive advantage. User confirms Bigsby RB1 and Dillon RB2 with Barkley IR; this is a change of role, not a numerical workload assignment.

## 1. Full market intake and QA

- Original priced run 51603999211, capture 2026-12-24 14:27:36Z (9:27 AM ET), archive 14:29:57Z. Main blob c2ca1d1618befb41de9eb27bdc1bdd5606d8ca97, alt blob ba2636c226ee39420fa01468df9271c2b4613b3a, alt edges blob 340213bd935254c0e1653b6026d29e8bdf334bff; original run commit f3813580d498774258cc2c5b358b114432e19e9d. No later fresh pricing verified; V17 newer no-odds run not interchangeable.
- 130 main side rows (64 FD, 66 DK); 757 alternate rows (248 FD, 400 DK, 109 BetMGM); 887 total. 16 named players; 33 main player-market identities (32 FD; one DK-only Bigsby combined), 4 Jordan alt-only identities, 37 total. QB rush remains excluded in live review, but preserve all source rows.
- 757/757 alternate rows join exactly to archived edge records on event, normalized player, mapped market, book, side, numeric threshold and exact price. No missing/double joins. All modeled means/SDs equal across books and sides per profile. Edge anchor equals median of the available main lines across books for all 690 anchored alts, not necessarily same-book line. 67 Jordan alt rows lack main anchor, model mean or pooled clearance. Of 757, 351 supported by lookup table, 311 outside fraction support, 28 outside integer support, 67 missing anchor. FD: 130/248 supported, 88 fraction outside, 13 integer outside, 17 unanchored. Supported is a table coverage status, not probability authentication.
- E.g. Bigsby rush median 55 vs FD 55.5; FD alt over 24.5 lookup clearance .8250 alongside raw model mean 27.03, SD 13.26, main over probability .02784. Different constructions; do not cascade pooled probability into player-specific certainty, especially after role break. Smith and Bigsby receptions all FanDuel alt cells outside integer table support (8 and 5 respectively). No inference from missing cells as zero. No FanDuel alt offers for Moore/Stowers in this snapshot; Marks combined FD main but no FD combined alt, Bigsby combined DK-only.
- All main dispersion states candidate_not_promoted; raw SD/fair_prob archived, not verified calibrated player intervals or actual threshold probabilities. Do not convert mean-to-line distance into a calibrated Z probability. Mean and median/clearance differ: Collins rec-yards mean 50.78 > FD 49.5 while raw model P(over) .48108. Preserve both rather than correcting to agreement.
- QB synthesis: Stroud final 238.53 follows ensemble 210.23 +28.30; MC 213.48 and ML 213.68; model attempts 30.02, YPA 7.11. McKee final 180.25 follows ensemble 153.04 +27.21; MC 168.62 and ML 84.83; modeled 26.87 attempts, 6.28 YPA. These components are not independently validated as current game outcomes. RB synthesis applied flag 0 for Bigsby and Marks rush; do not imply a validated starter redistribution. Combined mean conservation is applied on their combined markets, not proof that a joint distribution is calibrated.
- Audit outputs: [37 profile records](../../data/research/ranking_audit/2026_wk16_tnf_market_profiles_v18.csv), [95 historical forecast observations](../../data/research/ranking_audit/2026_wk16_tnf_named_forecast_history_v18.csv), [887 exact price/market joins](../../data/research/ranking_audit/2026_wk16_tnf_market_row_reconciliation_v18.csv). Row-level source data are retained; no additional rows inferred. Scope column distinguishes QB rush exclusion and other books.

## 2. Historical forecast check — strictly previous games, not selection history

Join W12–15 main boards at their archived run IDs/timestamps to V16 official gamebook chronology using normalized name, team and week; one FD OVER row per named player-market, direction recomputed from full precision model mean versus line, actual from official gamebook (rec_yards mapped receiving_yards; rush_rec_yards sum). Include injury exit with explicit participation context; no absent game becomes zero. All 46 W12–13 matches independently reconcile exact line, raw model mean (1e-6 tolerance), and actual to existing graded W12/W13 files on claude/nice-cori-4qkwqs. W14/15 graded path unavailable; exact official gamebook values used instead. Board timestamps pregame; no W16 result used. This is a retrospective forecast diagnostic on tonight's named set, not an independent validation cohort or historical recommendations. 95 rows (22/24/23/26) including four excluded QB rush rows. 91 non-QB-rush rows: 43 mean-side matches, 48 misses, no pushes. Correlated markets/player-games, selective availability, different role states, and small samples prohibit an inferred probability/edge or model-wide grade.

| Named player | Market | Archive mean → official actual (original FD line, mean-side match/miss) |
|---|---|---|
| Dallas Goedert | rec_yards | W12 38.35 → 9 (line 30.5, MISS) |
| DeVonta Smith | rec_yards | W12 59.12 → 200 (line 65.5, MISS); W13 74.93 → 60 (line 71.5, MISS); W14 70.03 → 0 (line 69.5, MISS); W15 69.47 → 99 (line 59.5, MATCH) |
| DeVonta Smith | receptions | W12 5.53 → 11 (line 5.5, MATCH); W13 5.91 → 4 (line 5.5, MISS); W14 5.10 → 0 (line 5.5, MATCH); W15 4.98 → 4 (line 5.5, MATCH) |
| Dallas Goedert | receptions | W12 3.51 → 1 (line 3.5, MISS) |
| Makai Lemon | rec_yards | W12 27.67 → 51 (line 30.5, MISS); W13 32.68 → 21 (line 37.5, MATCH); W14 31.26 → 47 (line 35.5, MISS); W15 32.64 → 64 (line 26.5, MATCH) |
| Makai Lemon | receptions | W12 2.92 → 5 (line 3.5, MISS); W13 3.27 → 3 (line 3.5, MATCH); W14 3.23 → 4 (line 3.5, MISS); W15 3.24 → 4 (line 3.5, MISS) |
| Marvin Harrison Jr. | rec_yards | W12 17.48 → 63 (line 24.5, MISS); W13 20.00 → 48 (line 22.5, MISS); W14 21.07 → 38 (line 28.5, MISS); W15 24.80 → 58 (line 27.5, MISS) |
| Nico Collins | rec_yards | W12 49.82 → 102 (line 61.5, MISS); W13 54.36 → 15 (line 58.5, MATCH); W14 47.32 → 83 (line 62.5, MISS); W15 49.89 → 37 (line 66.5, MATCH) |
| Marvin Harrison Jr. | receptions | W12 1.37 → 4 (line 2.5, MISS); W13 1.45 → 4 (line 1.5, MISS); W14 1.74 → 5 (line 2.5, MISS); W15 2.09 → 4 (line 2.5, MISS) |
| Nico Collins | receptions | W12 3.86 → 6 (line 4.5, MISS); W13 3.94 → 3 (line 4.5, MATCH); W14 3.68 → 7 (line 4.5, MISS); W15 3.88 → 5 (line 4.5, MISS) |
| Tank Dell | rec_yards | W12 27.36 → 64 (line 35.5, MISS); W13 30.75 → 25 (line 30.5, MISS); W14 26.66 → 30 (line 33.5, MATCH); W15 22.40 → 68 (line 31.5, MISS) |
| Woody Marks | rush_rec_yards | W12 53.13 → 48 (line 38.5, MATCH); W13 45.77 → 59 (line 40.5, MATCH); W14 48.71 → 55 (line 66.5, MATCH); W15 47.75 → 16 (line 56.5, MATCH) |
| Woody Marks | receptions | W12 1.68 → 4 (line 1.5, MATCH); W13 1.78 → 2 (line 2.5, MATCH); W14 1.72 → 3 (line 2.5, MISS); W15 1.75 → 3 (line 2.5, MISS) |
| Woody Marks | rush_yards | W12 41.25 → 13 (line 27.5, MISS); W13 31.79 → 45 (line 25.5, MATCH); W14 36.40 → 40 (line 46.5, MATCH); W15 35.53 → 7 (line 37.5, MATCH) |
| Woody Marks | rec_yards | W12 11.88 → 35 (line 7.5, MATCH); W13 13.98 → 14 (line 11.5, MATCH); W14 12.31 → 15 (line 15.5, MATCH); W15 12.22 → 9 (line 14.5, MATCH) |
| Tank Dell | receptions | W12 2.10 → 4 (line 2.5, MISS); W13 2.41 → 4 (line 2.5, MISS); W14 2.32 → 3 (line 2.5, MISS); W15 2.03 → 5 (line 2.5, MISS) |
| Xavier Hutchinson | receptions | W12 2.62 → 1 (line 2.5, MISS); W13 2.27 → 4 (line 2.5, MISS); W14 2.61 → 6 (line 2.5, MATCH); W15 2.67 → 4 (line 2.5, MATCH) |
| Xavier Hutchinson | rec_yards | W12 29.68 → 11 (line 31.5, MATCH); W13 25.70 → 83 (line 21.5, MATCH); W14 30.39 → 47 (line 32.5, MISS); W15 31.19 → 24 (line 30.5, MISS) |
| C.J. Stroud | rush_yards | W12 8.52 → 27 (line 11.5, MISS); W13 9.15 → 3 (line 12.5, MATCH); W14 7.69 → 11 (line 11.5, MATCH); W15 6.93 → 15 (line 11.5, MISS) |
| C.J. Stroud | pass_yards | W12 252.30 → 346 (line 257.5, MISS); W13 248.59 → 238 (line 215.5, MATCH); W14 249.83 → 254 (line 262.5, MATCH); W15 245.81 → 235 (line 252.5, MATCH) |
| Dalton Schultz | rec_yards | W12 29.69 → 26 (line 26.5, MISS); W13 31.20 → 5 (line 23.5, MISS); W14 23.07 → 31 (line 20.5, MATCH); W15 28.88 → 36 (line 22.5, MATCH) |
| Dalton Schultz | receptions | W12 2.84 → 3 (line 2.5, MATCH); W13 2.94 → 1 (line 2.5, MISS); W14 2.15 → 3 (line 2.5, MISS); W15 2.55 → 5 (line 2.5, MATCH) |
| Elijah Moore | receptions | W13 1.27 → 0 (line 1.5, MATCH); W15 1.23 → 2 (line 1.5, MISS) |
| Elijah Moore | rec_yards | W13 15.50 → 0 (line 9.5, MISS); W15 15.07 → 22 (line 10.5, MATCH) |
| Eli Stowers | receptions | W13 1.38 → 3 (line 1.5, MISS); W14 1.73 → 0 (line 1.5, MISS); W15 1.55 → 4 (line 1.5, MATCH) |
| Eli Stowers | rec_yards | W13 17.35 → 17 (line 8.5, MATCH); W14 17.17 → 0 (line 15.5, MISS); W15 16.98 → 38 (line 13.5, MATCH) |
| Jawhar Jordan | rush_yards | W14 23.32 → 29 (line 21.5, MATCH); W15 27.81 → 7 (line 29.5, MATCH) |
| Tank Bigsby | rush_yards | W15 23.25 → 13 (line 9.5, MATCH) |

### Important repeated patterns

- Harrison: four consecutive archived receiving yard forecasts 17.5/20.0/21.1/24.8 versus 63/48/38/58 actual, all below line while actual above. Four catches forecasts also all below line and misses (actual 4/4/5/4). Repeated discrepancy is meaningful in the individual investigation; not a fitted correction, no guarantee of fifth repetition. Today's MC/ML disagreement remains material. Distinguish stability of receiving opportunities from conversion on partial route share.
- Dell catches, Collins catches and Lemon catches show repeated mean-side misses alongside actual route/target access, but tonight's Dell Q, Smith/Goedert active-role context, and opponent coverage affect transfer. Do not blindly invert the model.
- Marks combined and receiving-yard mean-side matched four historical weeks; rush matched three. That's not the same thing as forecast values close or low downside. W15 mean 47.7 combined vs 16 actual. Team rush pool collapse and share change, not lost snaps, illustrate why access, team volume, and efficiency are separate. Preserve user Bijan principle.
- Smith recent yards 200/60/0/99 and only one McKee+Smith prior start; yardage conversion and QB switch differ from catch volume. Stowers W15 was not same TE depth chart. Bigsby prior reserve data and McKee relief data cannot be transported to new starter states. No comparable recent priced main history for McKee or Dillon; Jordan only two priced rushing observations.

## 3. Per-market reconciliation (in alphabetical player order, not ranked)

Raw main line denotes FD unless DK explicitly; no FD/main/model value for Jordan. Rounded displayed projections/SDs for readability; CSV preserves original precision. Notes refer to evidence frozen in V16/V17.

| Player | Market | Original main line | Model mean | Raw SD | Reliability consideration |
|---|---|---:|---:|---:|---|
| AJ Dillon | rush_yards | 14.5 | 14.08 | 8.65 | New RB2 per user; W13 8/53 snaps, 0 carries, 2 targets/1 catch/16 yards; no equivalent reserve workload. Bigsby allocation determines carries; no quantitative transfer. |
| C.J. Stroud | pass_yards | 216.5 | 238.53 | 58.74 | Four full games 42/39/50/45 attempts, 346/238/254/235 yards; current 30.02 modeled attempts and 7.11 YPA differ from recent volume. Final 238.53 includes +28.30 synthesis over 210.23 ensemble. Game script and real weather need reconciliation; PHI secondary injuries. |
| C.J. Stroud | rush_yards | 12.5 | 7.96 | 11.56 | QB rushing excluded in live analysis; archive only. |
| Dallas Goedert | rec_yards | 25.5 | 29.53 | 16.96 | Return after shoulder exit W12 (9 yards) and three absences; McKee W6-8 61/48/30 yards, 36/24/25 routes. Availability not workload; Stowers allocation unknown. |
| Dallas Goedert | receptions | 3.5 | 2.87 | 1.66 | W6-8 McKee 6/5/4 catches; current 2.87 mean; W12 injury exit not comparable to full game. Return usage still unconfirmed, target competition. |
| Dalton Schultz | rec_yards | 21.5 | 28.13 | 15.34 | 26/5/31/36 yards; 35/22/30/24 routes; 5/2/7/8 targets. Recent volume support but PHI aggregate TE suppression and route decline; no blanket middle-coverage boost. |
| Dalton Schultz | receptions | 2.5 | 2.93 | 1.47 | 3/1/3/5 catches; recent targets 7/8, route participation not growing. Opponent TE restriction and game dropbacks matter. |
| DeVonta Smith | rec_yards | 55.5 | 54.09 | 23.50 | 200/60/0/99 yards, W15 73 of 99 on one catch; W6 McKee 75 yards on 14 targets, only same-QB game. Four recent archived forecasts miss three sides; yardage path fragile. |
| DeVonta Smith | receptions | 4.5 | 4.04 | 1.72 | 11/4/0/4 catches; W6 McKee 7 on 14 targets. Target share and QB transition not reliable enough to infer catch floor; Goedert returns. All 8 FD alternate cells unsupported by pooled integer table. |
| Eli Stowers | rec_yards | 10.5 | 23.02 | 14.54 | 0/17/0/38 yards, W15 route share 73% vs prior 31-34%, with Goedert absent. W6-8 comparison includes 0/53 in W7-8; W8 34 late yards. Current return of Goedert undermines carryover. |
| Eli Stowers | receptions | 1.5 | 2.15 | 1.58 | 0/3/0/4 catches; W15 increase in access while Goedert out; W7-8 0/3, no W6 row. No FanDuel alternate offering in snapshot. |
| Elijah Moore | rec_yards | 7.5 | 14.76 | 13.09 | 57/0/0/22 yards, W15 24 routes and 2 targets; low line does not ensure access. W13/15 archived model overestimates zero then underestimates 22. |
| Elijah Moore | receptions | 1.5 | 1.20 | 1.35 | 3/0/0/2 catches; sparse access and no same-QB comparator certified here; zeroes real, not unavailable. No FanDuel alternate offering. |
| Makai Lemon | rec_yards | 26.5 | 30.61 | 18.19 | 51/21/47/64 yards, 89-97% route share; McKee W6 with Smith 19 yards; W7/8 without Smith 67/57. Goedert return; Houston slot context plus independent MC/ML disagreement. |
| Makai Lemon | receptions | 3.5 | 2.86 | 1.97 | 5/3/4/4 catches on 6/4/5/5 targets; current 2.86 mean, three recent mean-side misses below expected catch count. W6 McKee 3 catches with Smith vs 7/6 without; Houston slot limits conversion. |
| Marvin Harrison Jr. | rec_yards | 26.5 | 24.97 | 19.41 | 63/48/38/58; all four prior archived means low and below line, same direction missed each. MC 16.21 vs ML 40.82. Routes 58/44/59/42%; target 4/6/8/5; 53-route Cover-3 subgroup contextual only. |
| Marvin Harrison Jr. | receptions | 2.5 | 2.12 | 1.86 | 4/4/5/4 on 4/6/8/5 targets; four prior means under 2.2, all four missed line direction; MC 1.18 vs ML 3.29. Part-time routes + high catch conversion; not a calibrated probability. |
| Nico Collins | rec_yards | 49.5 | 50.78 | 24.65 | 102/15/83/37 despite steady 8/7/9/7 targets; stable route access vs conversion variability. Mean 50.78 above 49.5 but raw over probability 0.48108. No forced directional agreement. |
| Nico Collins | receptions | 4.5 | 3.81 | 2.20 | 6/3/7/5 catches; 7-9 targets, 78-83% routes. Four prior means below line, three actual over; stable access does not fix catch rate. |
| Tank Bigsby | rec_yards | 8.5 | 7.49 | 8.22 | W4 one target/no catch, W14/15 zero catches as reserve. New RB1 does not establish receiving role; pass-down split unconfirmed. |
| Tank Bigsby | receptions | 2.5 | 0.92 | 1.23 | Same role break as rush; W4/W14/W15 sparse targets; no Barkley catch-role transfer. All 5 FD alternate cells unsupported by pooled integer table. |
| Tank Bigsby | rush_rec_yards | 68.5 DK | 34.51 | 15.50 | DK main only; rush role changes, passing downs unknown, combined conserved component mean not a separately validated distribution. No FanDuel combined offer. |
| Tank Bigsby | rush_yards | 55.5 | 27.03 | 13.26 | New RB1; W4 14/55 after Barkley injury, departed injured; W14/15 reserve 2/5 and 4/13. Raw 27.03 vs 55.5 and no RB synthesis applied; role transport unverified, not an authenticated under signal. |
| Tank Dell | rec_yards | 31.5 | 26.40 | 20.14 | 64/25/30/68 yards; MC 19.81 vs ML 37.58; QUESTIONABLE in last official report, availability/route limit and Boutte competition unresolved. |
| Tank Dell | receptions | 2.5 | 2.18 | 1.91 | 4/4/3/5 on 6/5/3/7 targets; four prior mean-side misses below the line. MC 1.42 vs ML 3.12; Q status must be resolved. |
| Tanner McKee | pass_yards | 174.5 | 180.25 | 44.89 | Earlier three starts 215/211/212 on 45/35/34 attempts; W14/15 relief 47/19 not equivalent. 180.25 includes +27.21 over 153.04 ensemble; attempts 26.87, YPA 6.28; HOU pressure and weather risk. |
| Tanner McKee | rush_yards | 8.5 | 11.33 | 9.12 | QB rushing excluded in live analysis; archive only. |
| Woody Marks | rec_yards | 11.5 | 13.16 | 10.93 | 35/14/15/9; -22 aggregate target air yards, receiving opportunity mainly short with variable YAC. Not same distribution as rush; PHI RB receiving context. |
| Woody Marks | receptions | 2.5 | 1.74 | 1.63 | 4/2/3/3 catches, 20 targets across four; recent starter catch access held while rush volume fell. Current mean 1.74; reserve/starting split matters. |
| Woody Marks | rush_rec_yards | 54.5 | 44.25 | 17.44 | Historical combined side matched all four, but W15 16 vs prior 55; game-script and team rush pool drive variation. Component totals align; no independence or calibrated combined probability. |
| Woody Marks | rush_yards | 38.5 | 31.09 | 14.00 | 7/10/13/4 carries and 13/45/40/7 yards; W14 to W15 team rush pool 27 to 12, share 48% to 33%, snaps 50% to 57%. Not a simple snap loss. Jordan signing, Ingram out and Carter Q matter. |
| Xavier Hutchinson | rec_yards | 30.5 | 29.77 | 17.65 | 11/83/47/24 on 3/7/10/6 targets; W15 45 routes vs Collins 39 but lower targets. Slot context supports access; conversion varies, not a guaranteed yardage threshold. |
| Xavier Hutchinson | receptions | 3.5 | 2.75 | 1.90 | 1/4/6/4 catches; 3/7/10/6 targets; recent route access increasing, MC 2.15 vs ML 3.50. Slot context and Dell/Boutte availability matter. |
| Jawhar Jordan | rush_yards | — | — | — | Alt only, no main/model anchor. W14/15 12/29 and 5/7 carries; practice squad, signing/activation not certified in V17. |
| Jawhar Jordan | rec_yards | — | — | — | Alt only, no main/model anchor. W14/15 7/3 yards; active status unresolved. |
| Jawhar Jordan | receptions | — | — | — | Alt only, no main/model anchor. W14/15 3/1 catches; active status unresolved. |
| Jawhar Jordan | rush_rec_yards | — | — | — | Alt only, no main/model anchor. W14/15 36/10 total yards; role and eligibility unresolved; no FD combined alt. |

## 4. Next action (not yet complete)

Before final market evaluation: verify current official inactive transaction/elevation status and starter/role reports (Dell, Boutte, Jordan, Carter, Jones/Ringo; others as updated), game-window weather at actual 8:15 ET kickoff (morning model weather invalid against actual start), and new FanDuel line/price capture and reconcile against existing rows. Check whether an authorized fresh model run actually incorporated material role/availability changes, not simply an odds-only run. Preserve old values and reasoning; record actual changed evidence market-by-market, without automatic reordering by raw gap or archive frequency. Full-slate V14 remaining 426 identities outstanding separately; exact named CB assignment/coverage, run-concept/high-value opportunity not independently verified. Do not certify exposure not present.

Sources: V16 [official chronology](../../data/research/ranking_audit/2026_wk16_tnf_named_player_chronology_v16.csv), V17 [route evidence report](PRISM_WEEK16_TNF_ROUTE_MATCHUP_RECONCILIATION_V17_2026_12_24.md) and [route observations](../../data/research/ranking_audit/2026_wk16_tnf_route_observations_v17.csv); W12 board 63a5dfabfa598f6be2f98c2d91daf7e31a0aae84, W13 board d693d006ca757dbfec8051810f41a016733c3cb0, W14 board 0efa8cf18a5c629623db2ddb9f2bfa7019c5656b, W15 board edd9ad7979730d5921c49f5c76e1c79854106696, W12 grade 2b2d92e4e9e7678418312f3f3c85254dfed9f274, W13 grade ada0224a21cfe4c3a870f9291106fbe05f2239de. No new live price or inactive source in V18.
