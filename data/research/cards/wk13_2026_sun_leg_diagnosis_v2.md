# Week 13 Sunday card v2: per-leg diagnosis

Every leg on `wk13_2026_sun_card_v2.csv`. Hard blocks (the short list) all pass: validator 0 errors.
Everything below the hard blocks is information for the read, shown for every leg as he asked:
the model's lean, its probability vs the price, matchup rank, the nine G-gates, the rule-23 type record
(weeks 9-12 legs that passed the rule-26 check), teammate context and the anomaly-gate state labels.

Measured this week for the weather legs (nflverse 2022-25, players' yards vs their own average):
receivers in 15-19 mph wind ran a median 77% of normal (n=180), QBs 85%; running backs were unchanged.

Removed after this audit (v1 -> v2): Trevor Lawrence (receivers holding 31% of JAX targets out: the
Stafford lesson), T.J. Hockenson (Addison/Jefferson back: 5 of 6), Chris Olave (new QB plus Jordyn Tyson
back: 3 of 4 with Tyson), Odunze 40+/60+ and Collins 50+ (do not survive the measured wind effect),
Isaiah Likely (3 and 2 targets last two), Bryce Young (toughest pass defense on QBs; a fair price, not an edge).
Removed by the final 14-point checklist (Sunday 10 AM): Jahmyr Gibbs 70+ at -500 (9 of 11 = 82% vs 83% needed:
fair at best), Stefon Diggs 30+ (his low games scaled by the measured storm-wind effect fall to 27). Added: Josh
Allen 175+ and Mack Hollins 20+ (Doubs flag answered). Every leg now passes all 14 checks
(`wk13_2026_sun_card_v2_final_checklist.csv`).

## Trey McBride (ARI TE) - PHI @ ARI
- **Game:** PHI -3.5, total 38.5, dome. Arizona's QB: Kedon Slovis, first NFL start (Beck out).
- **State (anomaly gate):** All 12 games HEALTHY_FULL (80-97% snaps) with four QBs. Under 40: wk4 31 on 12 targets (healthy), wk10 37 on 5 targets (Beck's first start, lost by 28) = the comparable game for today.
- **Last five:** 72 54 37 54 67; season own record and teammate-context record per rung below.
- **Teammates today:** Kendrick Bourne inactive; Michael Wilson inactive.
- **Model:** projection 46.4 vs FanDuel main line 54.5 (information only).
- **SAFE 30+ receiving yards at -500** (needs 83%): own 12/12, today's teammate context 12/12, model 79%, matchup percentile 0.92 (0 = toughest), snaps 89%. Type record (minus TE receiving yards): 81% hit, -2.4% ROI, n=119. Information gates: no model edge. Rule 26: PASS; **NEW QB flag:** Kedon Slovis's first NFL start (Arizona's 5th QB).
- **MEDIUM 40+ receiving yards at -270** (needs 73%): own 10/12, today's teammate context 10/12, model 58%, matchup percentile 0.92 (0 = toughest), snaps 89%. Type record (minus TE receiving yards): 81% hit, -2.4% ROI, n=119. Information gates: no model edge. Rule 26: PASS; **NEW QB flag:** Kedon Slovis's first NFL start (Arizona's 5th QB).
- **Read:** Arizona starts its fifth QB, Kedon Slovis, in his first NFL start. A first-start QB throws short, and McBride (6-yard average depth, 30-36% of Arizona's targets) is the short option. He has cleared 30 in all 12 games this season with four different QBs, 40 in 10 of 12. Philadelphia's defense faces 66 plays a game, the most of any defense on the card. Indoors.
- **Risk, answered:** The comparable game is Carson Beck's first start (week 10): 5 targets, 37 yards, a 28-point loss. That still clears 30 and misses 40, which is why 30+ is on SAFE and 40+ only on Medium. Kendrick Bourne and Michael Wilson are inactive, so fewer receivers compete for Slovis's throws.

## James Cook (BUF RB) - BUF @ NE
- **Game:** BUF -9.5, total 43.5, 44F, wind 5 mph, dry. NE QB: Tommy DeVito (Maye out).
- **State (anomaly gate):** All 11 HEALTHY_FULL (53-74% snaps; 71% of carries last 3). Miss at 70: wk1 57 on 13 carries (5-point game). At 80 also wk4 75 on 12 carries vs NE (lost by 3). Buffalo wins by 8+: 135, 154, 80, 107, 157, 89.
- **Last five:** 80 107 157 89 117; season own record and teammate-context record per rung below.
- **Model:** projection 79.2 vs FanDuel main line 89.5 (information only).
- **SAFE 70+ rushing yards at -280** (needs 74%): own 10/11, today's teammate context 10/11, model 61%, matchup percentile 0.50 (0 = toughest), snaps 63%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: G3 cushion, no model edge. Rule 26: PASS.
- **HIGH 80+ rushing yards at -180** (needs 64%): own 9/11, today's teammate context 9/11, model 45%, matchup percentile 0.50 (0 = toughest), snaps 63%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: G4 alt, no model edge. Rule 26: PASS.
- **Read:** Buffalo is a 9.5-point favorite in a dry, calm game; New England starts backup Tommy DeVito (Maye out). When Buffalo wins by 8+, Cook averages 116 rushing yards (13 games). He has 71% of Buffalo's carries over the last three and 80, 107, 157, 89, 117 in his last five.
- **Risk, answered:** Blowouts help him: in Buffalo wins by 17+ he ran for 80, 107, 157, 89. His one miss (57, week 1) came on 13 carries in a 5-point game.

## Jameson Williams (DET WR) - DET @ ATL
- **Game:** DET -6.5, total 53.5 (highest), dome. Penix (back) game-time decision.
- **State (anomaly gate):** All 11 HEALTHY_FULL (78-99% snaps). Under 40: wk2 33 on 4 targets, wk9 31 on 2 targets. Detroit wins by 10+: 47, 31, 50, 93.
- **Last five:** 70 31 50 93 68; season own record and teammate-context record per rung below.
- **Model:** projection 53.6 vs FanDuel main line 54.5 (information only).
- **SAFE 30+ receiving yards at -420** (needs 81%): own 11/11, today's teammate context 11/11, model 83%, matchup percentile 0.75 (0 = toughest), snaps 86%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **MEDIUM 40+ receiving yards at -240** (needs 71%): own 9/11, today's teammate context 9/11, model 67%, matchup percentile 0.75 (0 = toughest), snaps 86%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: no model edge. Rule 26: PASS.
- **Read:** Detroit is a 6.5-point favorite indoors in the slate's highest total (53.5). Williams takes 42% of Detroit's air yards on 78-93% of snaps; he has cleared 30 in all 11 games, 40 in 9.
- **Risk, answered:** In Detroit wins by 10+ he had 47, 31, 50, 93: all over 30, three of four over 40. His two sub-40 games came on 2 and 4 targets.

## Caleb Douglas (MIA WR) - MIA @ DEN
- **Game:** DEN -16.5, total 36.5, 33F, wind 3 mph, 53% light snow.
- **State (anomaly gate):** Weeks 3-5 DNP_INACTIVE (ankle, Out), week 6 bye; HEALTHY_FULL since week 7 (68-86% snaps): 70, 43, 70, 71, 30, 49. Week 2 miss (19 on 3 targets) was with Willis. McCord starts: 8, 10, 9 targets. Malik Washington (WR2) inactive.
- **Last five:** 43 70 71 30 49; season own record and teammate-context record per rung below.
- **Teammates today:** Malik Washington inactive.
- **Model:** projection 42 vs FanDuel main line 38.5 (information only).
- **SAFE 25+ receiving yards at -275** (needs 73%): own 7/8, today's teammate context 7/8, model 78%, matchup percentile 0.29 (0 = toughest), snaps 81%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **HIGH 40+ receiving yards at -108** (needs 52%): own 6/8, today's teammate context 6/8, model 48%, matchup percentile 0.29 (0 = toughest), snaps 81%. Type record (plus WR receiving yards): 47% hit, +0.4% ROI, n=218. Information gates: G4 alt, no model edge. Rule 26: PASS.
- **LOTTERY 50+ receiving yards at +148** (needs 40%): own 4/8, today's teammate context 4/8, model 31%, matchup percentile 0.29 (0 = toughest), snaps 81%. Type record (plus WR receiving yards): 47% hit, +0.4% ROI, n=218. Information gates: G6 own, G9 price, no model edge. Rule 26: PASS.
- **Read:** Miami is a 16.5-point underdog in Denver, so Kyle McCord has to throw; Douglas is his top target (8, 10 and 9 targets in McCord's three starts: 71, 30, 49 yds). Cleared 25 in 7 of 8 games. Light snow possible at 33F, wind about 3 mph.
- **Risk, answered:** He missed weeks 3-5 with an ankle injury and has been healthy for six straight games since (70, 43, 70, 71, 30, 49). In Miami losses by 10+ he went over 25 four times in five; the miss (19, week 2) was on 3 targets with Willis at QB.

## Josh Allen (BUF QB) - BUF @ NE
- **Game:** BUF -9.5, total 43.5, 44F, wind 5 mph, dry. NE QB: Tommy DeVito (Maye out).
- **State (anomaly gate):** All 11 HEALTHY_FULL (95-100% snaps). Over 175 in 10 of 11; the miss (81, week 12 vs KC, 3-point game) was a run-first plan, not an injury: Cook 32 carries. Buffalo wins by 8+: 248, 204, 289, 234, 196, 304. Not on the injury report.
- **Last five:** 289 234 196 304 81; season own record and teammate-context record per rung below.
- **Model:** projection 249.5 vs FanDuel main line 227.5 (information only).
- **MODERATE 175+ passing yards at -500** (needs 83%): own 10/11, today's teammate context 10/11, model 91%, matchup percentile 0.87 (0 = toughest), snaps 99%. Type record (minus QB passing yards): 81% hit, -7.2% ROI, n=129. Information gates: PASS. Rule 26: PASS.
- **Read:** Buffalo is a 9.5-point favorite in a dry, calm game against backup Tommy DeVito; New England is without CB Carlton Davis and DT Christian Barmore. Allen cleared 175 in 10 of 11, and in Buffalo wins by 8+ he threw for 248, 204, 289, 234, 196, 304.
- **Risk, answered:** His one miss (81, week 12) was a run-first plan (Cook 32 carries), so Allen and Cook never share a ticket.

## Bijan Robinson (ATL RB) - DET @ ATL
- **Game:** DET -6.5, total 53.5 (highest), dome. Penix (back) game-time decision.
- **State (anomaly gate):** All 11 HEALTHY_FULL (51-82% snaps). Over 60 in all 11: with Cooper Rush at QB (83, 72) and in all five losses by 8+ (72, 76, 100, 71, 151). Under 70: wk6 61 on 9 carries, wk7 63 on 20. Today's backup QB if Penix (MRI) sits: Andy Dalton (Tua Tagovailoa cut week 12).
- **Last five:** 63 76 100 71 151; season own record and teammate-context record per rung below.
- **Model:** projection 62.7 vs FanDuel main line 86.5 (information only).
- **MODERATE 60+ rushing yards at -420** (needs 81%): own 11/11, today's teammate context 11/11, model 50%, matchup percentile 0.17 (0 = toughest), snaps 74%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: G7 matchup, no model edge. Rule 26: PASS.
- **MEDIUM 70+ rushing yards at -245** (needs 71%): own 9/11, today's teammate context 9/11, model 35%, matchup percentile 0.17 (0 = toughest), snaps 74%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: G7 matchup, no model edge. Rule 26: PASS.
- **Read:** Bijan has cleared 60 in all 11 games on 16-27 carries (77% of Atlanta's carries over the last three); even in losses by 8+ he averages 75. Penix (back, MRI) is a game-time call; backup Andy Dalton would lean on the run.
- **Risk, answered:** Detroit's run defense is among the toughest (information only). He still cleared 60 in all five losses by 8+ (72, 76, 100, 71, 151) and with a backup QB (83, 72).

## Khalil Shakir (BUF WR) - BUF @ NE
- **Game:** BUF -9.5, total 43.5, 44F, wind 5 mph, dry. NE QB: Tommy DeVito (Maye out).
- **State (anomaly gate):** All 11 HEALTHY_FULL (49-81% snaps, a rotation WR2). Miss at 25: wk3 6 on 3 targets. With DJ Moore playing: 8 of 9 over 25, 7 of 9 over 30. Buffalo wins by 17+: 64, 58, 26, 101.
- **Last five:** 64 58 26 101 33; season own record and teammate-context record per rung below.
- **Teammates today:** DJ Moore back (absent 2/11).
- **Model:** projection 47.3 vs FanDuel main line 39.5 (information only).
- **MODERATE 25+ receiving yards at -310** (needs 76%): own 10/11, today's teammate context 8/9, model 84%, matchup percentile 0.79 (0 = toughest), snaps 64%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **MEDIUM 30+ receiving yards at -215** (needs 68%): own 9/11, today's teammate context 7/9, model 76%, matchup percentile 0.79 (0 = toughest), snaps 64%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **LOTTERY 50+ receiving yards at +148** (needs 40%): own 6/11, today's teammate context 5/9, model 40%, matchup percentile 0.79 (0 = toughest), snaps 64%. Type record (plus WR receiving yards): 47% hit, +0.4% ROI, n=218. Information gates: G6 own, G9 price, no model edge. Rule 26: PASS.
- **Read:** Buffalo's WR2 (22% of targets over the last three) works the short middle (6-yard depth). Cleared 25 in 10 of 11 and 30 in 9 of 11 (64, 58, 26, 101, 33 in the last five). Dry, calm weather.
- **Risk, answered:** His one miss (6, week 3) came on 3 targets; with DJ Moore playing he is 8 of 9 over 25 and 7 of 9 over 30. In Buffalo wins by 17+: 64, 58, 26, 101, so the 30+ rung carries the blowout risk.

## Rome Odunze (CHI WR) - JAX @ CHI
- **Game:** CHI -3, total 43.5, rain 95%, wind 15 mph (gusts 21). JAX: Parker Washington and Brenton Strange out.
- **State (anomaly gate):** All 11 HEALTHY_FULL except wk1 (48% snaps, Questionable/limited: still 52). Over 30 in all 11 with three QBs. Colston Loveland (CHI TE) Out today.
- **Last five:** 69 87 60 45 87; season own record and teammate-context record per rung below.
- **Teammates today:** Colston Loveland out today.
- **Model:** projection 50.1 vs FanDuel main line 49.5 (information only).
- **MODERATE 30+ receiving yards at -330** (needs 77%): own 11/11, today's teammate context 11/11, model 79%, matchup percentile 0.42 (0 = toughest), snaps 87%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **Read:** Chicago's WR1 on 84-99% of snaps; cleared 30 in all 11 games and 40 in 10 (69, 87, 60, 45, 87 in the last five). Jacksonville is a 3-point dog, so the game should stay close, where he averages 52.
- **Risk, answered:** Wind 15 mph: receivers in 15-19 mph wind ran a median 77% of normal (2022-25). His worst game (39) scaled that way is 30, so 30+ holds and 40+ is off the card. TE Colston Loveland is out: more targets for him.

## Nico Collins (HOU WR) - HOU @ PIT
- **Game:** HOU -2.5, total 37.5, rain 88% at kickoff, wind 16 mph (gusts 30). PIT QB: Mason Rudolph.
- **State (anomaly gate):** Week 7 INJURY_LIMITED (limited practice wks 5-7; 6 yds on 5 targets) excluded as evidence. Missed wks 2-3 and 8. HEALTHY_FULL since week 9 with snaps rising 73-91%: 55, 94, 58, 102.
- **Last five:** 6 55 94 58 102; season own record and teammate-context record per rung below.
- **Model:** projection 54.4 vs FanDuel main line 58.5 (information only).
- **MODERATE 40+ receiving yards at -300** (needs 75%): own 8/9, today's teammate context 8/9, model 68%, matchup percentile 0.33 (0 = toughest), snaps 77%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: no model edge. Rule 26: PASS.
- **Read:** Houston's WR1: 28% of targets over the last three on 85-91% of snaps. Cleared 40 in 8 of 9; the one miss (6 yds, week 7) came in a week he was limited in practice. Pittsburgh starts Mason Rudolph and the total is 37.5, so Houston's passing game carries its offense.
- **Risk, answered:** Wind 16 mph, gusts 30. Scaled by the measured wind effect, his healthy games since week 9 (55, 94, 58, 102) become 42-79: all over 40. 50+ did not survive that. Moderate only.

## Ollie Gordon II (MIA RB) - MIA @ DEN
- **Game:** DEN -16.5, total 36.5, 33F, wind 3 mph, 53% light snow.
- **State (anomaly gate):** Week 2 pre-role (19% snaps, 3 carries) excluded. Lead back since week 3 (56-84% snaps): over 40 in all 9, including every loss by 10+ (41, 55, 69, 65). De'Von Achane on reserve since week 7.
- **Last five:** 69 55 76 69 65; season own record and teammate-context record per rung below.
- **Teammates today:** De'Von Achane inactive.
- **Model:** projection 45.2 vs FanDuel main line 49.5 (information only).
- **MODERATE 40+ rushing yards at -235** (needs 70%): own 9/10, today's teammate context 9/10, model 55%, matchup percentile 0.62 (0 = toughest), snaps 63%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: no model edge. Rule 26: PASS.
- **HIGH 40+ rushing yards at -235** (needs 70%): own 9/10, today's teammate context 9/10, model 55%, matchup percentile 0.62 (0 = toughest), snaps 63%. Type record (minus RB rushing yards): 91% hit, +5.8% ROI, n=85. Information gates: no model edge. Rule 26: PASS.
- **Read:** Miami's lead back since week 3 (72-84% of snaps, 69% of carries over the last three). He cleared 40 in all 9 games since taking the job, including every loss by 10 or more (41, 55, 69, 65). Under McCord, Miami keeps the same 64% pass / 36% run mix even when down 10+, and Denver faces 65 plays a game. Denver is calm (3 mph wind); weather does not move rushing yards.
- **Risk, answered:** Week 2 (7 yards) came before he had the job (19% of snaps).

## Mack Hollins (NE WR) - BUF @ NE
- **Game:** BUF -9.5, total 43.5, 44F, wind 5 mph, dry. NE QB: Tommy DeVito (Maye out).
- **State (anomaly gate):** Week 4 PARTIAL_GAME (41% snaps, calf); weeks 5-8 DNP_INACTIVE (IR, calf); week 9 RETURN_FROM_INJURY (68% snaps, 36 yds); HEALTHY_FULL weeks 1-3 and 10-12 (51, 18, 87, 48, 32). Romeo Doubs activated from IR Saturday (4 targets a game in his 6 games). A.J. Brown on IR.
- **Last five:** 87 53 36 48 32; season own record and teammate-context record per rung below.
- **Teammates today:** A.J. Brown inactive.
- **Model:** projection 33.9 vs FanDuel main line 25.5 (information only).
- **MEDIUM 20+ receiving yards at -178** (needs 64%): own 6/7, today's teammate context 6/7, model 72%, matchup percentile 0.25 (0 = toughest), snaps 71%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **HIGH 20+ receiving yards at -178** (needs 64%): own 6/7, today's teammate context 6/7, model 72%, matchup percentile 0.25 (0 = toughest), snaps 71%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: PASS. Rule 26: PASS.
- **Read:** New England's lead receiver by snaps (77-92% since his return) and air yards (28%), trailing Buffalo by 9.5 with DeVito throwing. Healthy games: 51, 18, 87, 48, 32 (4 of 5 over 20), plus 53 in a partial week 4 and 36 in his first game back from IR; with DeVito 48 and 32.
- **Risk, answered:** Romeo Doubs returns from IR, but he averaged 4 targets a game; with Doubs playing (weeks 1-4) Hollins had 51, 18, 87, 53. His one healthy miss (18, week 2) came on 2 targets.

## Tetairoa McMillan (CAR WR) - CAR @ MIN
- **Game:** MIN -7, total 44.5, dome. MIN blitzes 72% of dropbacks (most in the league).
- **State (anomaly gate):** All 11 HEALTHY_FULL (68-95% snaps). Under 40: wk3 17 on 5 targets, wk10 35 on 7. Carolina blowout losses: 75 (-22), 40 (-30). Jalen Coker back (absent 1 of 11).
- **Last five:** 58 56 35 71 77; season own record and teammate-context record per rung below.
- **Teammates today:** Jalen Coker back (absent 1/11).
- **Model:** projection 55.7 vs FanDuel main line 58.5 (information only).
- **MEDIUM 40+ receiving yards at -300** (needs 75%): own 9/11, today's teammate context 8/10, model 72%, matchup percentile 0.04 (0 = toughest), snaps 83%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: G7 matchup, no model edge. Rule 26: PASS.
- **HIGH 40+ receiving yards at -300** (needs 75%): own 9/11, today's teammate context 8/10, model 72%, matchup percentile 0.04 (0 = toughest), snaps 83%. Type record (minus WR receiving yards): 84% hit, +1.5% ROI, n=335. Information gates: G7 matchup, no model edge. Rule 26: PASS.
- **Read:** Carolina's WR1 (25% of targets) in a dome. Minnesota blitzes on 72% of dropbacks, the most in the league, which forces quick throws to the top receiver. Cleared 40 in 9 of 11, and even in Carolina's two blowout losses he had 75 and 40.
- **Risk, answered:** The two misses were 17 (week 3) and 35 (week 10), both healthy games; Young's passing falls off in blowouts.

## Sam LaPorta (DET TE) - DET @ ATL
- **Game:** DET -6.5, total 53.5 (highest), dome. Penix (back) game-time decision.
- **State (anomaly gate):** All 11 HEALTHY_FULL (79-98% snaps). Under 30: wk7 18 on 2 targets, wk10 16 on 4 (won by 25).
- **Last five:** 33 32 16 62 44; season own record and teammate-context record per rung below.
- **Model:** projection 42.8 vs FanDuel main line 42.5 (information only).
- **HIGH 30+ receiving yards at -270** (needs 73%): own 9/11, today's teammate context 9/11, model 70%, matchup percentile 0.75 (0 = toughest), snaps 89%. Type record (minus TE receiving yards): 81% hit, -2.4% ROI, n=119. Information gates: no model edge. Rule 26: PASS.
- **Read:** Detroit's TE1 on 79-94% of snaps (16-17% of targets), indoors in the slate's highest total. Cleared 30 in 9 of 11 (33, 32, 16, 62, 44 in the last five); when Detroit wins by 8+ he averages 46.
- **Risk, answered:** His two misses (18 on 2 targets, 16 on 4) were both healthy games; the 16 came in a 25-point win. A Detroit blowout is the risk.

## Jared Goff (DET QB) - DET @ ATL
- **Game:** DET -6.5, total 53.5 (highest), dome. Penix (back) game-time decision.
- **State (anomaly gate):** All 11 HEALTHY_FULL. Over 275 in 6 of 11; in Detroit wins by 24+ he threw 271 and 303.
- **Last five:** 176 170 303 279 313; season own record and teammate-context record per rung below.
- **Model:** projection 258 vs FanDuel main line 256.5 (information only).
- **LOTTERY 275+ passing yards at +134** (needs 43%): own 6/11, today's teammate context 6/11, model 34%, matchup percentile 0.83 (0 = toughest), snaps 98%. Type record (plus QB passing yards): 35% hit, -8.6% ROI, n=256. Information gates: G4 alt, G6 own, G9 price, no model edge. Rule 26: PASS.
- **Read:** If Detroit's offense runs as it should in a dome with a 53.5 total, Goff throws for 291 a game when the score stays within 7. Model 258.
- **Risk, answered:** Detroit leading big turns this into a Gibbs day.

## C.J. Stroud (HOU QB) - HOU @ PIT
- **Game:** HOU -2.5, total 37.5, rain 88% at kickoff, wind 16 mph (gusts 30). PIT QB: Mason Rudolph.
- **State (anomaly gate):** All 11 HEALTHY_FULL (89-100% snaps), full practice this week. Over 225 in 7 of 11; misses 167, 153, 211, 194, all healthy.
- **Last five:** 153 384 211 194 346; season own record and teammate-context record per rung below.
- **Model:** projection 248.6 vs FanDuel main line 215.5 (information only).
- **LOTTERY 225+ passing yards at +112** (needs 47%): own 7/11, today's teammate context 7/11, model 63%, matchup percentile 0.63 (0 = toughest), snaps 99%. Type record (plus QB passing yards): 35% hit, -8.6% ROI, n=256. Information gates: G4 alt. Rule 26: PASS.
- **Read:** Houston's passing game carries its offense against a Rudolph-led Pittsburgh team (total 37.5); Stroud cleared 225 in 7 of 11 (353, 347, 312, 384, 346 among them). Pittsburgh's wind fell to 13 mph this morning. Model 248.6 vs main line 215.5.
- **Risk, answered:** Rain (82% at kickoff); his four misses (167, 153, 211, 194) were all healthy games.

## Pat Bryant (DEN WR) - MIA @ DEN
- **Game:** DEN -16.5, total 36.5, 33F, wind 3 mph, 53% light snow.
- **State (anomaly gate):** Weeks 5-8 and 10 absent; HEALTHY_FULL in his 7 games (36-70% snaps). Over 30 in 6 of 7 (42, 44, 47, 56, 32, 42); the miss (0) was 1 target in week 2. Not on the injury report.
- **Last five:** 44 47 56 32 42; season own record and teammate-context record per rung below.
- **Model:** projection 25.8 vs FanDuel main line 25.5 (information only).
- **LOTTERY 30+ receiving yards at +114** (needs 47%): own 6/7, today's teammate context 6/7, model 33%, matchup percentile 0.17 (0 = toughest), snaps 59%. Type record (plus WR receiving yards): 47% hit, +0.4% ROI, n=218. Information gates: G4 alt, G7 matchup, no model edge. Rule 26: PASS.
- **Read:** Denver's WR2 (15% of targets over the last three, 55-70% of snaps) cleared 30 in 6 of 7 (42, 44, 47, 56, 32, 42); the miss was 1 target in week 2. If Denver builds its lead through the air, he gets his.
- **Risk, answered:** In Denver's big wins his volume can shrink as they run the clock.

## Mitchell Evans (CAR TE) - CAR @ MIN
- **Game:** MIN -7, total 44.5, dome. MIN blitzes 72% of dropbacks (most in the league).
- **State (anomaly gate):** All 11 HEALTHY_FULL (27-61% snaps), full practice. Over 15 in 6 of 11; targets 1-5, rising (5 and 4 in the last two). Jalen Coker back (absent 1 of 11).
- **Last five:** 22 20 0 44 19; season own record and teammate-context record per rung below.
- **Teammates today:** Jalen Coker back (absent 1/11).
- **Model:** projection 18.2 vs FanDuel main line 10.5 (information only).
- **LOTTERY 15+ receiving yards at +138** (needs 42%): own 6/11, today's teammate context 6/10, model 51%, matchup percentile 0.04 (0 = toughest), snaps 47%. Type record (plus TE receiving yards): 45% hit, +3.1% ROI, n=153. Information gates: G2 role, G6 own, G7 matchup, G9 price. Rule 26: PASS.
- **Read:** Carolina's TE2, with targets rising (5 and 4 in the last two: 44 and 19 yards). Minnesota blitzes 72%, which forces quick throws to the tight ends. Model 18.2 vs main line 10.5.
- **Risk, answered:** 6 of 11 over 15 for the season; low-volume role (1-5 targets).

## Chuba Hubbard (CAR RB) - CAR @ MIN
- **Game:** MIN -7, total 44.5, dome. MIN blitzes 72% of dropbacks (most in the league).
- **State (anomaly gate):** All HEALTHY_FULL. 79+ in every game since week 8 (81, 79, 92, 120, 198); misses only in blowout losses (49 at -22, 33 at -30). Jonathon Brooks back from reserve (19-30% snaps in weeks 1-2).
- **Last five:** 81 79 92 120 198; season own record and teammate-context record per rung below.
- **Model:** projection 72.3 vs FanDuel main line 68.5 (information only).
- **LOTTERY 80+ rushing yards at +142** (needs 41%): own 7/11, today's teammate context 7/11, model 35%, matchup percentile 0.58 (0 = toughest), snaps 81%. Type record (plus RB rushing yards): 43% hit, +2.7% ROI, n=35. Information gates: G4 alt, G9 price, no model edge. Rule 26: PASS.
- **Read:** If Carolina keeps it close, Hubbard carries the offense: 79+ in every game since week 8 (81, 79, 92, 120, 198) on 85% of the carries over the last three. Model 72.3 is above the main line 68.5.
- **Risk, answered:** Both of his misses (49, 33) came in Carolina blowout losses.

## Every other line on today's board (Sunday 10 AM ET sweep)

Every FanDuel line was screened: 3,097 alt overs, 372 main overs, 372 main unders
(`wk13_2026_sun_full_board_checklist_v1.csv`; 393 alt legs also through the per-leg audit). Legs with a model edge and a teammate-context record at least
5 points over the price, not in a windy game, that are NOT on the card:
- (Josh Allen 175+, Mack Hollins 20+, and lottery legs Stroud 225+, Pat Bryant 30+ and Mitchell Evans 15+ were found
  by the full-board sweep and are now on the card. LaPorta 50+, McCord 175+ and Dulcich 30+ came off the lottery:
  their records with today's teammates did not clear their prices. Charlie Kolar 15+ (model 72%) was rejected:
  1 target in each of his last two games.)
- **Bryce Young 200+ passing yards (-235):** 10 of 11 in 2026 (blowout losses 361, 163, 209). Off because
  Minnesota is the toughest pass defense on QBs (toughest-5 bucket ran -11 yards walk-forward) and blitzes 72%:
  about a fair price, not an edge. (The earlier '173 in big losses' figure mixed in 2025 and is withdrawn.)
- Trivial rungs (Johnston 5+, Waller 10+, low Hollins/Henry/Douglas rungs) pay too little to matter.

Checked and rejected: San Francisco (Purdy expected to start, but Evans and Watkins return and every
receiver fails the teammate check; Purdy 200+ model under the price), LAC/TB (only trivial rungs pass),
Lawrence (31% of targets out), Hockenson (Addison back), Olave (new QB plus Tyson back), Likely (3 and 2
targets), Hubbard 50+ (both misses in blowout losses), McCaffrey 40+ (context record under the price).

Volume check: Denver's defense faces 65.5 plays a game and Philadelphia's 66.1 (league 61.4), so Miami
and Arizona get snaps; under McCord, Miami keeps a 64/36 pass-run mix even when down 10+.
