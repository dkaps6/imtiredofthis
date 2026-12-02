# Week 12 2026 backtest: every card, the whole board, every leg type

**Graded 2026-12-02** from nflverse week-12 player stats, snap counts and play-by-play. All 16
games are final, Wednesday through Monday night.

**Script:** `scripts/research/grade_week12_2026_v1.py` (same method as week 11, so the weeks
compare). **Rows:** `data/market_track_record/graded/w12_2026_*.csv`.

- A leg is void only if the player took no offensive snap.
- **Grader fix:** a player who took snaps but has no nflverse stat row (no touches) is now graded
  at 0. The week-11 rule made those games voids (Darnell Washington, 77% of snaps, 0 catches).
- The board is graded from each game's latest capture: Wednesday (GB @ LA, DEN @ PIT, CAR @ TB),
  Thursday 10:30 (the three Thanksgiving games), Sunday 8:15 (the ten Sunday games).

## 1. Every ticket

| card | ticket | est. odds | result | missed |
|---|---|---|---|---|
| Wed GB @ LA (operator skipped) | MODERATE | +83 | lost 3/4 | Higbee 2+ catches: 1 |
| **Thu** | **MODERATE** | **+133** | **WON 4/4** | none |
| Thu | HIGH | +654 | lost 6/8 | E. Johnson 80+: 72; Loveland 4+: 1 (hurt in Q1, FanDuel voided) |
| Thu | LOTTERY | +27,703 | lost 3/6 | Kelce 6+: 4; Loveland, Goedert (both hurt in Q1, voided) |
| Fri DEN @ PIT read (not played) | 4 legs | +305 | 1/4 | Freiermuth 1, Warren 1, D. Washington 0 |
| Sun | SAFE | +254 | **lost 5/6** | **Chase Brown 30+ rush: 27** |
| Sun | MODERATE | +323 | lost 3/5 | Breece Hall 2+ catches: 0; McCarthy 10+ rush: -1 |
| Sun | MEDIUM | +352 | lost 5/7 | Chase Brown 3+ catches: 1; McCarthy 10+ rush: -1 |
| Sun | HIGH | +864 | **lost 7/8** | Breece Hall 2+ catches: 0 |
| Sun | LOTTERY | +77,388 | lost 1/6 | Shough 30+: 17; McBride 9+: 6; McCaffrey 6+: 5; McCarthy 25+: -1; Watson 40+: 26 |
| RB-under tracker | 5 singles | | **2-3, -1.25u** (5-5, -0.61u to date) | Dowdle 71, Pollard 75, Swift 65 |

**The legs hit at the rate their prices said.** Non-lottery legs:

| card | legs | won | hit | price-implied |
|---|---|---|---|---|
| Thursday | 9 | 7 | 78% | 78% |
| Sunday | 19 | 15 | 79% | 79% |

The Sunday card did not have bad legs on average. **It lost because four misses touched every
ticket** (section 3).

## 2. Why each Sunday leg missed (play-by-play)

**NO @ CIN: the game went exactly as read; the wrong back got the ball.**
- Cincinnati led all game (6-0, 9-0, 12-3, 19-9) and ran 32 times to 21 passes.
- **Perine had 14 carries for 64; Brown had 12 for 27**, on 59% of the snaps.
- **Brown was at 59% in week 11 as well** (73% in week 10). Last week's 6-yard game was
  explained as game script, but his share had already dropped. **Two straight weeks at 59% was
  a role signal, and the card treated it as noise.**
- With 21 passes, Brown saw 2 targets, both in the fourth quarter: 1 catch.

**NYJ @ MIA: the Jets led as read; Breece Hall lost the job that day.**
- New York led 17-3 at half and ran 27 times to 24 passes.
- **Hall played 35% of the snaps** (63% the week before). **Braelon Allen played 61%** and
  carried 9 of his 13 times in the fourth quarter.
- Hall was not on the injury report and was used in the fourth quarter, so this reads as a
  usage change, not an injury. Hall: 2 targets, 0 catches.

**NYG @ IND: McCarthy did not run.**
- He played 95% of the snaps in a 34-30 shootout and ran once, in the first quarter (1 yard),
  plus two kneel-downs: **-1**.
- **The card's reason was "Indianapolis gives up the 8th-most QB rushing yards." Our own
  2,100-start study (`OPPONENT_POSITION_DEFENSE_ADJUSTMENT_RESULTS_V1.md`, Nov 22) found that
  measure does not predict QB rushing at all.** What predicts it is the QB's own norm: a QB who
  averages 15-25 yards reaches 10+ about **63%** of the time.
  - McCarthy 10+ at -250 needs 71%.
  - Shough 10+ at -650 needs 87%.
  - **Both QB legs were priced above what our own research says they hit.** The same flawed
    reason ("Cincinnati allows the most QB rushing yards") was used for Shough.

**Lottery:** Bijan 151 hit. Shough 17 (30+), McBride 6 on 9 targets (9+), McCaffrey 5 (6+),
Watson 26 (40+) and McCarthy -1 (25+) missed.

**What the reads got right:**
- Hampton 100 (the Chargers leaned on the run with Herbert out).
- Bijan 151, Gordon 65, Hockenson 5, Okonkwo 4, Henry 5, Barner 4, McCaffrey 5, Watson 26,
  Daniels 27.
- The favourites the reads expected to lead (Cincinnati, Jets, Pittsburgh) all led.

## 3. The construction failure

- **One game (NO @ CIN) reached four of the five tickets:** Brown on SAFE and MEDIUM, Shough on
  SAFE, HIGH and LOTTERY. **Breece Hall reached MODERATE and HIGH.**
- SAFE missed by 3 yards (5 of 6). HIGH missed on one leg (7 of 8).
- **The same failure, again:**
  - week 9: Roschon Johnson sank three tickets;
  - week 10: Rodgers was on four Sunday tickets and every SNF ticket.
- The rule in force caps a **player** at two tickets. It never limited a **game**, and it
  counted Brown's rushing and catching legs as one player within the cap while both rode one
  read.
- **Sunday's bigger tickets (MODERATE, MEDIUM, HIGH, LOTTERY) are 0 for 4 Sundays.** SAFE is 2-2.

## 4. The leading-team catch legs

Every catch leg on a team that took an early lead missed:
- Brown (CIN, 21 passes), Hall (NYJ, 24 passes);
- Freiermuth and Warren (PIT led 14-0 in the first quarter, 16 passes);
- Higbee (LAR ran 47 times; Corum 184).

The catch legs on teams that trailed or played from behind mostly hit (Coleman 8, McBride 6,
Justice Hill 2, McCaffrey 5).

**On the whole main-line board, weeks 11-12** (receptions, by the final result of the player's
team):

| | team lost: overs ROI | team won: overs ROI |
|---|---|---|
| RB | **+15.2%** (n=86) | +3.8% (n=81) |
| TE | -37.7% (n=83) | -15.5% (n=89) |
| WR | -21.2% (n=191) | -14.7% (n=180) |

- **Backs on the losing team caught more, in the same direction as the card misses. Tight ends
  went the other way.**
- This is two weeks, sorted by the final score, which is only known afterwards. It is a lead for
  a preregistered test using the pregame spread, not a rule.

## 5. Main lines, FanDuel + DraftKings (1,172 lines, 16 games)

| market | blind OVER | blind UNDER | model OVER picks | model UNDER picks |
|---|---|---|---|---|
| pass_yards | +12.1% | -23.3% | +10.5% | -31.3% |
| rec_yards | -9.7% | -1.5% | -10.6% | -2.8% |
| receptions | -16.3% | +1.5% | -4.5% | **+5.5%** |
| rush_yards | -5.4% | -6.3% | -1.2% | -3.7% |
| rush_rec_yards | +10.3% | -21.7% | +29.4% | -13.3% |
| **all** | **-8.3%** | **-4.3%** | **-3.3%** | **-1.3%** |

**Model picks by window:** Sunday afternoon +1.5% (n=630), Thursday -1.0%, Wednesday +0.5%,
**Friday -17.3%, Monday -14.6%, Sunday night -15.7%.**

**Calibration is off.** On the side the model picked:
- when it said 70-80%, it hit **49%** (n=208);
- when it said 60-70%, it hit 56% (n=389).

## 6. Projection accuracy vs the FanDuel line (one row per player and market)

| market | n | PRISM MAE | line MAE | PRISM bias | line bias | PRISM closer |
|---|---|---|---|---|---|---|
| pass_yards | 32 | 58.9 | 55.2 | **+14.4** | -2.0 | 50% |
| rec_yards | 203 | 19.5 | 18.4 | -4.9 | -5.2 | 42% |
| receptions | 201 | 1.46 | 1.46 | -0.2 | 0.0 | 56% |
| rush_yards (RB) | 59 | 27.9 | 25.8 | **-16.7** | -10.5 | 37% |
| rush_yards (QB) | 32 | 11.4 | 9.3 | -6.9 | -1.9 | 50% |

- **The line was closer than the model in every yardage market.** Receptions were a tie, and
  TE receptions were the model's one clear win (closer 67% of the time).
- **RB rushing is under-projected by 17 yards** (Gibbs 62 projected, 205 actual; Corum 40 vs 184;
  Hubbard 79 vs 198). This is the known star-compression defect, still open.
- **QB passing ran 14 yards high.** The biggest misses were bad-weather or blowout games: Josh
  Allen 81 in the Buffalo rain, Josh Johnson 66, Burrow 141 in the Cincinnati rain, Stafford 140.

## 7. Alt rungs (FanDuel overs, 4,287 graded)

| cushion | n | hit | breakeven | ROI |
|---|---|---|---|---|
| < 1.0 (above the projection) | 2,821 | 21.1% | 25.4% | -23.9% |
| 1.0-1.25 | 367 | 55.9% | 59.9% | -8.3% |
| 1.25-1.5 | 267 | 65.5% | 70.1% | -5.8% |
| 1.5-2.0 | 300 | 71.0% | 76.6% | -8.3% |
| 2.0-3.0 | 258 | 73.3% | 80.1% | -9.1% |
| > 3.0 | 213 | 77.5% | 83.8% | -8.0% |

**Every band lost.** The shortlist band (1.5-3.0x, -150 to -400), by week:
- week 9: **+11.3%**;
- week 10: -15.6%;
- week 11: -3.8%;
- **week 12: -10.8%** (n=217).

**Three losing weeks out of four. The week-9 cushion result has not repeated.**

## 8. Leg-type record for rule 23, weeks 9-12 (shortlist band)

`data/market_track_record/graded/w9_w12_2026_leg_type_record_v1.csv`. It extends the weeks 9-11
record by weighted means, so earlier weeks are unchanged.

| leg type | n | hit | ROI | wk 9 / 10 / 11 / 12 | eligible after wk 12 |
|---|---|---|---|---|---|
| QB rushing alt | 26 | 81% | **+15.7%** | +25 / +44 / -30 / +18 | yes |
| RB receiving-yards alt | 86 | 71% | +2.1% | +13 / -18 / -6 / **+16** | **yes (new)** |
| TE receptions alt | 38 | 71% | +0.1% | +47 / -22 / +15 / **-17** | yes (barely) |
| RB rushing alt | 82 | 72% | -0.2% | +32 / -29 / +4 / -4 | **no (drops out)** |
| RB receptions alt | 26 | 69% | -5.6% | +31 / +2 / -6 / **-20** | **no (drops out)** |
| WR receptions alt | 51 | 65% | -10.6% | | no |
| WR receiving-yards alt | 232 | 66% | -8.6% | | no |
| TE receiving-yards alt | 122 | 62% | -14.2% | | no |

**Under rule 23 as written, next week's eligible leg types change:** RB rushing alts and RB
receptions alts drop out, and RB receiving-yards alts come in. Every type still swings week to
week; the samples are small.

## 9. Line movement: the model's Wednesday pick at Wednesday's line and price

| Wednesday-to-later move | n | hit | ROI |
|---|---|---|---|
| **toward the model's Wednesday number** | 122 | **64.8%** | **+19.6%** |
| away from it | 134 | 48.5% | -8.3% |
| no move | 282 | 57.8% | +4.8% |
| **all Wednesday picks** | 538 | 57.1% | **+4.9%** |

- **Second week in a row:** week 11's Thursday picks made +0.4%, and +9.7% when the line moved
  toward the model.
- **The model's picks taken early beat the same picks taken on game day:** +4.9% on Wednesday's
  numbers vs +1.5% for Sunday picks at Sunday prices.
- Which lines will move is only known afterwards. Two weeks support capturing and acting earlier.

## 10. Problems found in the pipeline and the tools

1. **Weather (production defect):** `team_week_map.kickoff_utc` holds only the game date, so the
   weather step comes back blank on game day. Workaround:
   `scripts/research/fetch_game_weather_nws_v1.py`. Fix still open (handoff item 26).
2. **Grader:** zero-touch players were voids, not losses. Fixed in the week-12 script.
   Week 11's card had no such case.
3. **Card injury field:** Brock Bowers (questionable, did not practice) passed G8 because the
   legs file carried no status. Every card player was re-checked by hand on Sunday. The field
   needs fixing at the source.

## 11. What this week says

1. **The legs were priced about right; the card structure lost.** One game and one player reached
   every ticket. Fixes proposed to the operator on 2026-11-29, held for his decision until this
   backtest:
   - no game or player on more than two tickets;
   - SAFE shares no player with any other ticket;
   - a leg that missed the previous week stays off unless its context changed.
2. **QB rushing legs must use the QB's own norm** (the Nov 22 study), not the opponent's QB
   rushing allowed. The card cited the opponent anyway and paid prices above the norm's hit rate.
3. **Snap share is the role signal.** Brown's two weeks at 59% and Hall's 35% were the story;
   the week-11 Brown miss was explained away instead of read.
4. **Catch legs on a team expected to lead early are fragile.** Two weeks, outcome-sorted; test
   it properly before it becomes a rule.
5. **Earlier lines did better than game-day lines, two weeks running.**

## 12. Model audit (added 2026-12-02 at the operator's request)

**Integrity:**
- **QB passing:** all 32 starters' final projections equal the promoted M89/M90 synthesis
  (max gap 1e-13), as AGENTS.md section 7 requires.
- **Board coverage:** 1,172 two-sided main lines, 16 games, 247 players, both books.

**Each model component vs the FanDuel line** (MAE, one row per player and market):

| market | n | MC | ML | State | ensemble | final | line |
|---|---|---|---|---|---|---|---|
| pass_yards | 32 | 62.0 | 65.7 | **56.5** | 59.9 | 58.9 | **55.2** |
| rec_yards | 203 | 19.5 | 20.9 | 24.0 | 19.5 | 19.5 | **18.4** |
| receptions | 201 | **1.45** | 1.59 | 1.73 | 1.46 | 1.46 | 1.46 |
| rush_yards | 97 | 24.1 | **20.5** | 23.4 | 21.2 | 21.2 | **19.2** |
| rush_rec_yards | 53 | 35.7 | **31.8** | 38.0 | 33.2 | 35.1 | 34.4 |

- **The line beat every component in every market but receptions** (a tie) and rush+rec (ML 31.8
  vs line 34.4).
- **ML was the best component for rushing; State was the best for passing.** The ensemble does
  not pick the best component per market.

**The two RB fixes shipped 2026-11-24, first forward weeks:**

| fix | rows | without | with | gain |
|---|---|---|---|---|
| carry-share recency V2, carries MAE, weeks 11-12 (`evaluate_rb_recency_forward_v1.py`) | 168 | 4.08 | 4.05 | **+0.03** [-0.04, +0.10] |
| same, lead backs | 58 | | | -0.02 [-0.18, +0.13] |
| RB receptions opponent adjustment, week 12 | 48 | 1.393 | 1.401 | **-0.008** (17 better, 31 worse) |

- **Recency:** the gain is in the same direction as the preregistered test (+0.04 in 2026) but too
  small to separate from zero in two weeks (week 11 -0.05, week 12 +0.09).
  - It moved Chase Brown down (14.6 to 13.1 carries; actual 12) and Perine up (7.6 to 9.1;
    actual 14), the right way in the game that sank the card, but far short of the actual split.
  - Breece Hall was withheld by the anomaly gate (a return-from-injury game in his window).
- **Receptions adjustment:** tiny by design (factor 0.96-1.05, average change 0.04 catches) and
  flat to slightly worse this week. One week cannot judge it.
- **The carries misses that matter are volume, not share:** Corum 32 carries (projected 12.9),
  Hubbard 25 (12.6), Gibbs 21 (15.3). That is the known star-compression defect.

## 13. Main lines only: the model's side, no alt lines (added 2026-12-02)

`scripts/research/mainline_model_side_wk09_12_v1.py` runs one method on every week:
- each week's archived board, each game's latest capture;
- FanDuel two-sided main lines, one bet per player and stat;
- the model's side is OVER if its projection was above the line, UNDER if below;
- graded with the week-12 rule (snapped players with no stat row count as 0).

Rows: `data/market_track_record/graded/wk09_12_2026_mainline_model_side_v1.csv`, plus a
`_summary_v1.csv`.

(An earlier version of this section said week 9 had no main-line board. That was wrong:
`boards/2026_wk09.csv` has 15 games.)

| week | lines | model hit | needed | ROI |
|---|---|---|---|---|
| 9 | 503 | 55.3% | 54.1% | **+2.8%** |
| 10 | 482 | 47.5% | 54.5% | -12.9% |
| 11 | 453 | 53.0% | 54.3% | -2.2% |
| 12 | 586 | 53.2% | 54.2% | -2.1% |
| **9-12** | **2,024** | **52.3%** | 54.2% | **-3.5%** |

| split (weeks 9-12) | n | hit | ROI |
|---|---|---|---|
| model UNDER picks | 1,079 | 54.1% | -1.0% |
| model OVER picks | 945 | 50.3% | -6.3% |
| QB | 226 | 54.0% | +2.1% |
| TE | 351 | 55.0% | +0.2% |
| WR | 747 | 52.1% | -4.7% |
| RB | 696 | 50.6% | **-6.1%** |
| rush+rec yards | 169 | 53.3% | +0.3% |
| receptions | 707 | 54.7% | -2.9% |
| rec / rush / pass yards | 711 / 323 / 114 | 50.6% / 50.8% / 50.9% | about -4% |

- **No market is positive in all four weeks.** QB and TE are around breakeven, and RB is the
  worst.
- **Model overs lose and model unders are close to breakeven,** the same as the
  reverse-engineering study found for weeks 6-10.

**The players on our own cards, main lines only:**

| week | player-stats | model side | ROI | model on the UNDER | main-line OVER |
|---|---|---|---|---|---|
| 9 | 12 | 75% | +58.7% | 2 | 75% |
| 10 | 66 | 44% | -17.3% | 41 | 45% |
| 11 | 23 | 30% | -42.7% | 14 | 48% |
| 12 | 30 | 57% | +2.8% | 26 | 43% |
| **all** | **131** | **47%** | **-10.2%** | **83** | 48% |

- **Correction:** week 12 alone suggested the card bet against a good model opinion (58% on its
  players' main lines). **Over four weeks it does not hold.** On the card players, the model's
  main-line side went 47%, worse than its 52.3% on the whole board.
- The card players are not players the model reads well on main lines.
