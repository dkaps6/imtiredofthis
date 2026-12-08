# Week 13 2026 backtest: every card, the whole board, the forward test of the leg checks

**Graded 2026-12-08.**

- **Actuals:** computed directly from the nflverse play-by-play (regular plays, two-point tries
  excluded), cross-checked against nflverse player stats. 324 players, 14 games.
  - Only one disagreement: Montgomery's receiving yards (25 vs 29). It touches no graded line.
- **Grading rules:** a leg is void only if the player took no offensive snap. A player with snaps
  but no touches is graded at 0.
- **Scripts:**
  - `scripts/research/grade_week13_2026_v1.py` (same method as weeks 11-12);
  - `scripts/research/leg_checks_v1.py --legs` (the preregistered forward test).
- **Rows:**
  - `data/market_track_record/graded/w13_2026_*.csv`;
  - `data/research/leg_checks_forward/wk13_2026_leg_checks_v1.csv`.
- **Board:** each game's latest capture. Thursday KC @ LA; the 12 Sunday games from Saturday at
  7:20 PM ET. DAL @ SEA (MNF) was never priced.

## 1. Every ticket

| card | ticket | est. | result | missed |
|---|---|---|---|---|
| Thu KC @ LA | SAFE | +167 | lost 3/5 | Kelce 40+ (14), Stafford 150+ (126) |
| Thu | MODERATE | +404 | lost 1/4 | Kelce 30+ (14), Higbee U29.5 (33), Stafford 150+ (126) |
| Thu | HIGH | +776 | lost 2/4 | Mahomes rush U9.5 (26), Higbee U29.5 (33) |
| Sun v1 (superseded Sat night) | all five | | lost | Cook, Williams, Gibbs 34, Bijan, Lawrence 149, Collins 15, Olave 9, LaPorta, Goff, McCord 162, Dulcich 20 |
| **Sun v2 (final)** | SAFE | +175 | lost 2/4 | Cook 70+ (53), J. Williams 30+ (28) |
| Sun v2 | MODERATE | +387 | lost 3/6 | Bijan 60+ (18), Collins 40+ (15), Gordon 40+ (32) |
| Sun v2 | MEDIUM | +734 | lost 4/6 | J. Williams 40+ (28), Bijan 70+ (18) |
| Sun v2 | HIGH | +1,119 | lost 3/6 | Cook 80+ (53), LaPorta 30+ (23), Gordon 40+ (32) |
| Sun v2 | LOTTERY | +37,506 | lost 5/7 | Goff 275+ (258), Hubbard 80+ (51); Stroud 238 hit |

**The legs did not hit at their price this week.** Unique legs:

| card | legs | hit | implied | as 1-unit singles |
|---|---|---|---|---|
| Thursday | 11 | 55% | 71% | -22.5% |
| Sunday v2, non-lottery | 19 | 53% | 73% | -26.1% |
| Sunday v2, all | 26 | 58% | 65% | -1.4% |

## 2. The finding: minus legs the model was under

Every placed card leg priced -150 or shorter (Thursday + Sunday v2), split by whether the model's
projection was above the book's main line:

| placed minus legs | n | hit | implied |
|---|---|---|---|
| **model under the main line** | 15 | **33%** | 74% |
| model agrees | 10 | **80%** | 78% |

- **Model under, missed:** Kelce twice, Cook twice, J. Williams twice, Bijan twice, Collins,
  Gordon.
- **Model under, hit:** Corum twice, McBride twice, McMillan.
- **Model agreed, hit:** Walker, Rice, Douglas, Allen, Shakir twice, Odunze, Hollins.
- **Model agreed, missed:** Stafford, LaPorta.

The forward pool (every rule-26 MINUS pass on the board) says the same:

| rule-26 MINUS passes | rungs | hit | needed | ROI | per player-game |
|---|---|---|---|---|---|
| model agrees | 121 | 85.1% | 83.4% | **+2.8%** | -6.2% (56) |
| model under the main line | 98 | 67.3% | 84.9% | **-22.5%** | **-11.3%** (42) |

**This is the preregistered trigger.** The Dec 2 addendum to `LEG_CHECKS_V1_PREREGISTRATION.md`
allowed MINUS passes on players the model has under, and said: "If that subgroup runs below -3% per
player-game over weeks 13-16, the rule 25 question goes back to him." Week 13 alone is -11.3%.

It is one week. The bar is judged over four. It is now in front of the operator, as the
preregistration requires.

## 3. Why each Sunday leg missed (play-by-play)

| leg | actual | what happened |
|---|---|---|
| Cook 70+ / 80+ | 53 on 15 carries | New England (DeVito) won 26-24. Buffalo threw 38 times and ran 21; the blowout script never came. |
| Bijan 60+ / 70+ | 18 on 15 carries | Penix left after one throw. Dalton threw 40 times (Atlanta 46 passes, 19 runs). Bijan was used as a receiver: 11 targets, 74 yards. |
| J. Williams 30+ / 40+ | 28 on 2 targets | His long was 28. 5 of his 11 prior games had 4 or fewer targets. |
| Gordon 40+ | 32, 34% of snaps | Injured in the second quarter; last carry at 8:12 of Q2. **PARTIAL_GAME, not knowable pregame.** |
| Collins 40+ | 15 on 7 targets (3 catches) | Houston lost 13-10 at Pittsburgh. Stroud threw for 238 (his lottery leg hit). |
| LaPorta 30+ | 23 on 7 targets | Gibbs caught 5 for 91 and St. Brown had 9 targets. |
| Goff 275+ (lottery) | 258 | Detroit led and threw 32 times. |
| Hubbard 80+ (lottery) | 51 | Carolina lost 30-17 and ran only 14 times. |

**Thursday:**
- Kelce had 14 yards on 7 targets; Josh Downs took 10 targets for 86.
- Stafford threw 126 on 22 attempts. His attempts had fallen since Nacua and Adams went on IR.
- Higbee 33 and Mahomes 26 rushing beat their unders.

## 4. The preregistered forward test of the rule-26 checks (week 1 of 4)

| check | rungs | hit | ROI | per player-game | in-sample (wks 9-12) |
|---|---|---|---|---|---|
| MINUS (-150 or shorter) | 219 | 77.2% | **-8.5%** | -8.4% | -2.2% to -2.5% |
| PLUS (-149 to +500) | 232 | 55.6% | **+38.2%** | +19.0% (lowest rung) | -0.9% to 0.0% |
| every FanDuel alt over (no check) | 3,396 | | -2.3% | | -16.3% |

By market:
- MINUS rec_yards -1.0% (146);
- MINUS rush_yards -37.8% (30, 53% hit);
- PLUS rec_yards +48.6%;
- PLUS pass_yards +55.9%. A high-scoring passing week: Cousins 382, Slovis 309, Jefferson 219,
  Tate 187, Chase 172.

**Placed card legs vs the baseline:** 25 minus legs hit 52% where 76% was implied. The baseline
from weeks 10-12 was 72% vs 79%. **The legs I picked did worse than the pool they came from
(77%).**

## 5. The full-board checklist (Sunday): did "every check passes" win?

| lines | eligible | n | hit | needed | ROI | per player-game |
|---|---|---|---|---|---|---|
| alt overs | yes | 165 | 69.1% | 63.3% | **+13.4%** | +15.3% (56) |
| alt overs | no | 2,887 | 38.9% | 39.9% | -0.9% | -6.0% |
| main overs | yes | 32 | 65.6% | 53.2% | **+23.6%** | |
| main overs | no | 335 | 51.6% | 52.7% | -2.0% | |
| main unders | (none eligible) | 367 | 47.1% | 53.7% | -12.3% | |

The eligible pool beat the rest by a wide margin in its first week. The card, drawn from it,
did not. That points at **selection**, not at the checks:
- the card concentrated in RB rushing minus legs (Cook, Bijan, Gordon), the market's worst
  slice this week;
- it concentrated in legs the model was under (section 2).

## 6. Main lines (FanDuel + DraftKings, 909 lines, 13 games)

| market | blind OVER | blind UNDER | model OVER picks | model UNDER picks |
|---|---|---|---|---|
| pass_yards | +43.6% | -54.7% | +48.7% (47) | +26.2% (3) |
| rec_yards | +9.3% | -20.0% | +11.7% (207) | -15.5% (112) |
| receptions | -5.7% | -7.7% | +3.0% (123) | -3.9% (195) |
| rush_rec_yards | -3.1% | -7.9% | +13.2% (20) | -2.3% (60) |
| rush_yards | -11.2% | +1.1% | -13.4% (52) | -1.4% (90) |
| **all** | **+1.6%** | **-13.3%** | **+10.4%** (449) | **-5.8%** (460) |

- **Model picks by window:** Thursday +12.1%, Sunday -0.4%, Sunday night +14.9%.
- **By position:** QB +24.9%, WR +5.3%, RB -3.3%, TE -3.6%.
- **Calibration is still off:**
  - when the model said 80%+, it hit 42% (n=114);
  - when it said 70-80%, it hit 60.5% (n=147).
- **QB rushing (rule 27 shadow, FanDuel, never bet):** 24 lines, overs -10.5%, unders +1.8%,
  model side -2.7%.
- **FanDuel main lines, the model's side:** 451 lines, 55.0% hit, +1.3%.
  - Weeks 9-13 combined: 2,475 lines, about -2.6%.

## 7. Projection accuracy vs the FanDuel line (MAE)

| market | n | MC | ML | State | ensemble | final | line | final bias | line bias | final closer |
|---|---|---|---|---|---|---|---|---|---|---|
| pass_yards | 25 | 69.4 | 63.9 | 67.8 | 65.1 | **58.9** | 65.1 | -1.4 | -24.5 | **72%** |
| rec_yards | 158 | 22.5 | 21.0 | 24.4 | 21.9 | 21.9 | **21.4** | -8.3 | -9.6 | 48% |
| receptions | 157 | 1.51 | **1.39** | 1.63 | 1.41 | 1.41 | 1.40 | -0.36 | -0.16 | 52% |
| rush_yards | 71 | 21.9 | 22.0 | 22.9 | 21.5 | 21.5 | **19.5** | -5.8 | -0.9 | 44% |
| rush_rec_yards | 40 | 28.0 | 28.0 | 32.1 | 28.0 | 28.0 | **24.6** | -11.9 | -1.1 | 45% |

- **Passing yards was the model's clear win** (the M89/M90 synthesis): closer than the line 72%
  of the time. The line under-shot the passing week by 24 yards.
- The line was closer in every other yardage market. Rushing remains the weakest.

## 8. Alt rungs and leg types (FanDuel overs, 3,396 graded)

| cushion | n | hit | needed | ROI |
|---|---|---|---|---|
| < 1.0 | 2,189 | 24.0% | 24.6% | -3.2% |
| 1.0-1.25 | 304 | 61.5% | 58.7% | **+7.7%** |
| 1.25-1.5 | 208 | 64.9% | 69.0% | -5.6% |
| 1.5-2.0 | 254 | 74.4% | 76.8% | -2.5% |
| 2.0-3.0 | 208 | 73.1% | 80.0% | -8.7% |
| > 3.0 | 179 | 78.8% | 84.5% | -6.5% |

- **Shortlist band (1.5-3.0x, -150 to -400), by week:** +11.3%, -15.6%, -3.8%, -10.8%,
  **-3.2%**. Four losing weeks of five.
- **Deep rungs (2x+ cushion) lose more than near rungs**, the same as weeks 9-12. This is the price
  discipline point (his proposal 2).
- **Leg-type record, weeks 9-13** (`w9_w13_2026_leg_type_record_v1.csv`, information only):
  - QB rushing alt +5.1% (n=31; -50% this week);
  - RB rushing alt +1.0% (100);
  - RB receiving-yards alt -0.1%;
  - WR receiving-yards alt -4.9% (292; +9.2% this week);
  - TE receiving-yards alt -14.5% (149).

## 9. The calls made on Sunday morning

- **Legs removed during the day (11):** 7 would have missed.
  - Gibbs 34, Lawrence 149, Olave 9, LaPorta 50+ (23), McCord 162, Dulcich 20, Kolar 6.
- **4 would have hit:** Diggs 30, Hockenson 68, Likely 57, Bryce Young 255.
- **The wind call was wrong this week.**
  - Receivers in the four games forecast at 15+ mph ran **1.33x** their own average (n=10). Calm
    outdoor games ran 0.92x; indoor ran 1.02x (mean).
  - The 2022-25 measure (0.77x median at 15-19 mph) did not show up.
  - Odunze 40+ and 60+ (removed for wind) would have hit (129). Collins 50+ would have missed (15).
  - One week, ten players; the long-run measure stands, but it cost legs this week.

## 10. What this week says (for the operator; the rules are frozen through week 16)

1. **Minus legs the model was under lost badly, on the card and on the board.** This is the
   preregistered rule-25 trigger, now in front of the operator.
   - Card: 33% vs 74% implied.
   - Board: -11.3% per player-game.
   - Minus legs the model agreed with hit at their price.
2. **The checked pool did its job; the picks from it did not.**
   - Eligible lines: +13% alt, +24% main.
   - Card: 52% vs 76% on minus legs.
   - The picks leaned into model-under legs and RB rushing, the week's two worst slices.
3. **Deep rungs keep paying too little**, the price discipline point.
4. **Passing yards is where the model beats the line** (72% closer this week; QB picks +24.9%).
   It was the best market on the board.
