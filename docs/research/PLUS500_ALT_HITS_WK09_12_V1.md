# Who hits +500 alt lines, and why: 2026 weeks 9-12 (V1, 2026-12-02)

The operator's question: "look back and see how many players have hit a line +500 or more whether
our model agreed with it. Then see how many times that specific player has hit a line +500 or more
or if it was just a 1 time deal. Then tell me how often players in general have hit lines +500 or
more collectively and which positions those were... I want explanations for all of it."

**Kind of study:** descriptive. It changes no rule.
**Script:** `scripts/research/longshot_500_hits_v1.py`.
**Rows:** `data/research/longshots/wk09_12_2026_plus500_*.csv`.
**Data:** every FanDuel alt OVER priced +500 or longer, weeks 9-12. Those are the only weeks with
graded alt boards; before week 9 there are no alt prices. Football context comes from nflverse
weekly stats, snap counts, play-by-play and scores.

## 1. Short answer

- **As a group, +500 lines hit 7.1% of the time when their prices needed 10.5%.** Betting every one
  flat lost 36%. FanDuel charges the most on its longest prices.
- **How often players hit:**
  - 104 of the 301 players offered a +500 line hit one at least once;
  - **89 did it once, 13 twice, 2 three times** (Justice Hill, Samaje Perine);
  - no one hit in every week they were offered one.
- **Our model never saw a single hit coming.** In all 149 hits its projection was below the rung.
  Whether it had the player over or under his main line made no difference (10.2% vs 9.6%).
- **By position**, per player-game offered a +500 line: RB 11.5%, QB 10.4%, WR 9.8%, TE 8.0%.
  The first +500 rung's price needed about 13% at every position, so **no position hit often
  enough to pay.**
- **Why they hit:**
  - in 63% of hits the player got far more work than usual that day;
  - the rest were mostly shootouts and one long play.
  - None of the signals we can see before kickoff lifted the rate to the price: a teammate out, a
    QB change, a growing role, the spread or the total.

## 2. How often +500 lines hit, all players together

| measure | count | hit | needed | flat-bet result |
|---|---|---|---|---|
| every +500 rung | 3,341 | 7.1% | 10.5% | -36% |
| player-games offered a +500 rung, hit the first one | 1,493 | 10.0% | 13.3% (median price +640) | |

**Why the book wins here.** Long prices are where bettors pay most for a big payout. Books build
their biggest margin into them, the same favorite-longshot pattern horse racing shows.
- On short rungs FanDuel kept about 7-9% of what was bet (weeks 9-12).
- On +500 rungs it kept about 36%.
- These rungs needed to hit about 1 time in 10 to break even; they hit about 1 in 14.

## 3. Which positions, and why

**Per rung:**

| position | market | rungs | hit | needed | result |
|---|---|---|---|---|---|
| RB | receiving yards | 269 | 11.5% | 11.1% | +7.8% |
| QB | rushing yards | 136 | 8.8% | 11.6% | -30% |
| WR | receiving yards | 761 | 7.2% | 10.6% | -33% |
| RB | rushing yards | 391 | 7.4% | 10.5% | -34% |
| TE | receiving yards | 320 | 7.5% | 10.3% | -34% |
| RB | receptions | 250 | 7.2% | 10.8% | -38% |
| WR | receptions | 652 | 6.0% | 10.2% | -46% |
| QB | passing yards | 250 | 6.0% | 10.2% | -47% |
| TE | receptions | 286 | 4.5% | 10.3% | -59% |

**Per player-game** (did he hit his first +500 rung): RB 11.5%, QB 10.4%, WR 9.8%, TE 8.0%. Against
about 13% needed at every position.

The only row that beat its price, **RB receiving yards, was one week**: week 10 +68%, then -19% and
-25%. It is a fluke, not a pocket.

**Why each position hits (counts of the 149 hits; one hit can have several reasons):**

| reason | QB | RB | TE | WR |
|---|---|---|---|---|
| far more work than usual that day | 9 | 34 | 15 | 36 |
| shootout (55+ total points) | 9 | 16 | 7 | 24 |
| snap share jumped 15+ points | 1 | 10 | 3 | 15 |
| a same-position teammate was out | 4 | 1 | 0 | 21 |
| team trailed by 10+ and threw late | 1 | 9 | 2 | 13 |
| new starting QB | 3 | 8 | 5 | 8 |
| one long play made the number | 8 | 5 | 1 | 9 |
| team won by 10+ and ran late | 2 | 7 | 0 | 1 |
| none of these: normal work, efficient day | 1 | 2 | 4 | 4 |

- **Running backs (49 hits) hit most often, and nearly always on volume.**
  - Most were backups or change-of-pace backs who got the bigger share that day: Perine 14
    carries vs 5.8, Corum 32 carries vs 10.3, Hampton 22 vs 12.8.
  - Many hits were catches out of the backfield when the team was behind.
  - Only 5 of 49 needed one long run or catch. The book prices a backup's carries off his season
    average, so the day he becomes the lead back clears a +500 number.
- **Wide receivers (58 hits) hit when targets were handed out differently.**
  - In 21 of 58 a WR teammate was out (Omar Cooper Jr. 11 targets with Garrett Wilson and Tim
    Patrick out; Jeudy with Denzel Boston out).
  - 24 came in shootouts.
  - But a teammate out did not raise the rate overall: 10.9% vs 9.3%. FanDuel had already raised
    those players' lines once the news was out.
- **Tight ends (22 hits) hit least.** A tight end needs a big target day; there is no long-play
  route to it (1 of 22).
  - TE catch counts hit only 4.5% of rungs.
  - When the model had the TE under his main line, he almost never hit (5.0% vs 10.3%). That is
    the one position where the model's side mattered.
- **Quarterbacks (20 hits), two different stories.**
  - **Passing (10):** 8 of 10 needed one completion of 50+ yards, usually in a shootout: Stroud 63
    in a 66-point game, Purdy 74 in an 86-point game, Joe Milton 50 in a 77-point game. Take out the
    long ball and none of the 8 clears the number. One play decides it.
  - **Rushing (10):** extra scrambles or designed runs, on small numbers: Rodgers 29 vs 14.5,
    Mayfield 36 vs 29.5, Burrow 35 vs 24.5.

## 4. Did our model agree with the hits?

- **It never projected a hit.** For all 149 hits, the model's projection was below the first +500
  rung. Across all 1,493 player-games it did so twice. By design a +500 rung sits well above any
  projection, so "the model agrees" cannot pick these.
- **Its side on the main line made no difference overall:**
  - model over: 70 of 686 player-games hit (10.2%);
  - model under: 76 of 789 (9.6%);
  - no main line: 3 of 18.
- **By position:**
  - RBs and QBs the model had under hit a little more often (12.4% vs 10.7%; 11.8% vs 9.3%). That
    fits the model's known habit of projecting running backs too low (-17 yards in week 12).
  - TEs the model had under hit half as often (5.0% vs 10.3%).

## 5. Repeat hitters or one-time deals?

**Within weeks 9-12** (any market):

| +500 weeks | players |
|---|---|
| 1 | 89 |
| 2 | 13: Mayfield, Olave, Hubbard, Corum, Cam Ward, Deebo Samuel, DJ Moore, Burrow, Jeudy, Josh Cameron, Ollie Gordon II, Parker Washington, Etienne |
| 3 | 2: Justice Hill, Samaje Perine (3 of 3 weeks offered) |

**Season-long:** how many 2026 games each hitter cleared that same number. This uses the number
only, because there are no alt prices before week 9.
- 75 of 141 player-markets (53%) cleared it at most once all season. Those are one-time days. (11 of
  them show zero because their rung in the hit week differed from the median.)
- 66 (47%) did it 2+ times; 22 did it 3-5 times.

**Why the repeats repeated: backups whose role was growing.**
- Perine was taking Chase Brown's work (14-64 vs 12-27 in week 12).
- Justice Hill's carries and targets rose after Baltimore's QB change.
- Ollie Gordon's targets rose from 1.4 a game to 5-7.
- Corum became the lead back.
- Josh Cameron's targets rose from 1.9 to 7.

Their lines were set from season averages that still included the weeks they barely played.

**But that pattern does not predict the next hit.** A rising role (last 3 games 1.3x his season
average or more) hit 9.5%, vs 10.1% without. FanDuel moves lines on a visible role change. The
repeats are clear in hindsight, but the trend did not find them ahead of time.

## 6. Could we have seen the hits coming?

Each signal below is known before kickoff, tested on all 1,493 player-games. Share that hit the
first +500 rung (about 13% needed):

| signal | with it | without it |
|---|---|---|
| same-position teammate out | 9.8% (264) | 10.0% |
| new starting QB | 11.8% (204) | 9.7% |
| role rising (last 3 >= 1.3x season) | 9.5% (211) | 10.1% |
| game total 46+ | 11.8% (617) | 8.7% |
| spread | 8.6-11.7%, no order | |

**The game total comes closest** and makes football sense: more points, more plays, more chances.
It still falls short of the price, and **nothing tested reaches it.** The hits are driven by what
happens during the game (who gets the ball that day, one long play), not by what is known
beforehand. When something is known beforehand, FanDuel has usually priced it already.

## 7. What it means for the cards

- It supports rule 26's "no legs over +500": nothing we can see before kickoff makes them worth
  their price.
- Where a big ticket needs a long leg, the evidence points to **+100 to +500 legs that pass
  rule 26's plus check** (about even in weeks 9-12), not +500 longshots (-36%).
- **Worth tracking, not acting on:**
  - +500 legs in games with a total of 46+;
  - backup RBs whose role is growing;
  - RB receiving yards.

  Each needs a written forward test first.

**Caveats:**
- Four weeks.
- "Far more work than usual" is measured after the game.
- "Teammate out" is read from snap counts (50%+ snaps in his last 3 games, played in the last 3
  weeks, no snap anywhere this week).
- "New starting QB" is the team's leader in pass attempts, changed from the two games before.

## Appendix: every +500 hit, weeks 9-12 (149 player-games)

"rung hit" is the longest-priced rung he cleared that game. "model on main line" is the model's
side on his FanDuel main line for that market.

| wk | player | pos | team | market | went for | rung hit | price | model on main line | why |
|---|---|---|---|---|---|---|---|---|---|
| 9 | C.J. Stroud | QB | HOU | pass yds | 384 | 374.5 | +1260 | under | one long play (63 yds, without it 321); shootout (66 total points) |
| 9 | Shedeur Sanders | QB | CLE | pass yds | 297 | 274.5 | +550 | over | usage spike (attempts 31 vs 1.5 avg); snap jump (100% vs 3%); teammate out: Deshaun Watson; QB change; one long play (64 yds, without it 233) |
| 9 | Jadarian Price | RB | SEA | catches | 4 | 3.5 | +550 | over | QB change |
| 9 | Dawson Knox | TE | BUF | catches | 4 | 3.5 | +920 | over | usage spike (targets 5 vs 1.7 avg) |
| 9 | Denzel Boston | WR | CLE | catches | 6 | 5.5 | +580 | under | QB change |
| 9 | Kayshon Boutte | WR | HOU | catches | 4 | 3.5 | +750 | over | usage spike (targets 5 vs 3.3 avg); shootout (66 total points) |
| 9 | Omar Cooper Jr. | WR | NYJ | catches | 8 | 7.5 | +550 | under | usage spike (targets 11 vs 4.3 avg); teammate out: Garrett Wilson, Tim Patrick; trailed, threw late (lost by 23) |
| 9 | Tank Dell | WR | HOU | catches | 4 | 3.5 | +880 | over | usage spike (targets 9 vs 1.0 avg); snap jump (47% vs 23%); shootout (66 total points) |
| 9 | Xavier Worthy | WR | KC | catches | 6 | 5.5 | +550 | under | normal usage, efficient day |
| 10 | Brock Purdy | QB | SF | pass yds | 389 | 374.5 | +920 | under | one long play (74 yds, without it 315); shootout (86 total points) |
| 10 | Cam Ward | QB | TEN | rush yds | 39 | 29.5 | +640 | over | shootout (63 total points) |
| 10 | Deshaun Watson | QB | CLE | pass yds | 312 | 299.5 | +700 | over | one long play (65 yds, without it 247) |
| 10 | Drew Lock | QB | SEA | rush yds | 20 | 19.5 | +520 | under | usage spike (carries 6 vs 2.3 avg); teammate out: Sam Darnold |
| 10 | Jacoby Brissett | QB | BAL | pass yds | 340 | 324.5 | +850 | under | teammate out: Joe Fagnano, Lamar Jackson, Tyler Huntley; QB change |
| 10 | Joe Burrow | QB | CIN | pass yds | 409 | 399.5 | +920 | under | one long play (53 yds, without it 356); shootout (56 total points) |
| 10 | Justin Herbert | QB | LAC | rush yds | 51 | 49.5 | +750 | under | usage spike (carries 7 vs 4.2 avg) |
| 10 | Michael Penix Jr. | QB | ATL | rush yds | 29 | 24.5 | +630 | under | normal usage, efficient day |
| 10 | Patrick Mahomes | QB | KC | pass yds | 348 | 324.5 | +550 | over | one long play (50 yds, without it 298) |
| 10 | Trevor Lawrence | QB | JAX | pass yds | 352 | 349.5 | +800 | under | one long play (50 yds, without it 302); shootout (63 total points) |
| 10 | Trevor Lawrence | QB | JAX | rush yds | 27 | 24.5 | +630 | over | usage spike (carries 4 vs 2.6 avg); won big, ran late (won by 17); shootout (63 total points) |
| 10 | Austin Ekeler | RB | WAS | catches | 4 | 3.5 | +520 | under | usage spike (targets 4 vs 1.6 avg) |
| 10 | Blake Corum | RB | LAR | rush yds | 100 | 99.5 | +550 | under | usage spike (carries 17 vs 9.6 avg); won big, ran late (won by 28) |
| 10 | Breece Hall | RB | NYJ | rec yds | 67 | 49.5 | +850 | under | trailed, threw late (lost by 19) |
| 10 | Cam Skattebo | RB | NYG | rec yds | 44 | 29.5 | +640 | over | usage spike (targets 4 vs 2.2 avg); snap jump (89% vs 42%) |
| 10 | Chase Brown | RB | CIN | catches | 8 | 7.5 | +680 | under | usage spike (targets 9 vs 5.6 avg); shootout (56 total points) |
| 10 | Christian McCaffrey | RB | SF | rec yds | 161 | 89.5 | +1280 | under | shootout (86 total points) |
| 10 | Chuba Hubbard | RB | CAR | rec yds | 80 | 59.5 | +920 | under | normal usage, efficient day |
| 10 | Derrick Henry | RB | BAL | catches | 5 | 3.5 | +920 | under | usage spike (targets 5 vs 1.6 avg); QB change |
| 10 | Emmett Johnson | RB | KC | rec yds | 70 | 69.5 | +850 | under | usage spike (targets 7 vs 2.0 avg); snap jump (88% vs 25%); teammate out: Kenneth Walker III |
| 10 | James Cook | RB | BUF | rush yds | 157 | 149.5 | +640 | under | one long play (74 yds, without it 83); won big, ran late (won by 19) |
| 10 | Justice Hill | RB | BAL | catches | 5 | 4.5 | +580 | under | usage spike (targets 7 vs 3.1 avg); QB change |
| 10 | Ollie Gordon II | RB | MIA | rec yds | 39 | 29.5 | +920 | over | usage spike (targets 5 vs 1.4 avg); QB change |
| 10 | Ollie Gordon II | RB | MIA | catches | 4 | 3.5 | +630 | under | usage spike (targets 5 vs 1.4 avg); QB change |
| 10 | Omarion Hampton | RB | LAC | rush yds | 105 | 99.5 | +1500 | over | usage spike (carries 22 vs 12.8 avg); snap jump (63% vs 40%) |
| 10 | Quinshon Judkins | RB | CLE | rec yds | 33 | 29.5 | +920 | over | usage spike (targets 5 vs 3.0 avg) |
| 10 | Samaje Perine | RB | CIN | rec yds | 25 | 24.5 | +850 | over | usage spike (targets 4 vs 1.4 avg); shootout (56 total points) |
| 10 | Samaje Perine | RB | CIN | catches | 4 | 2.5 | +520 | under | usage spike (targets 4 vs 1.4 avg); shootout (56 total points) |
| 10 | Seth McGowan | RB | IND | rush yds | 77 | 59.5 | +700 | under | usage spike (carries 12 vs 4.8 avg) |
| 10 | Tony Pollard | RB | TEN | rec yds | 66 | 39.5 | +920 | over | usage spike (targets 9 vs 2.6 avg); trailed, threw late (lost by 17); shootout (63 total points) |
| 10 | Tony Pollard | RB | TEN | catches | 8 | 4.5 | +920 | over | usage spike (targets 9 vs 2.6 avg); trailed, threw late (lost by 17); shootout (63 total points) |
| 10 | Drew Sample | TE | CIN | catches | 3 | 2.5 | +640 | over | usage spike (targets 3 vs 2.0 avg); shootout (56 total points) |
| 10 | Harold Fannin Jr. | TE | CLE | rec yds | 91 | 89.5 | +750 | over | usage spike (targets 9 vs 5.9 avg) |
| 10 | Isaiah Likely | TE | NYG | rec yds | 127 | 109.5 | +1200 | under | one long play (66 yds, without it 61) |
| 10 | Isaiah Likely | TE | NYG | catches | 9 | 8.5 | +1100 | under | normal usage, efficient day |
| 10 | Josh Cuevas | TE | BAL | rec yds | 37 | 29.5 | +580 | over | usage spike (targets 3 vs 1.9 avg); QB change |
| 10 | Josh Cuevas | TE | BAL | catches | 3 | 2.5 | +550 | over | usage spike (targets 3 vs 1.9 avg); QB change |
| 10 | Mark Andrews | TE | BAL | rec yds | 82 | 69.5 | +1400 | over | usage spike (targets 8 vs 4.8 avg); QB change |
| 10 | Mark Andrews | TE | BAL | catches | 8 | 6.5 | +1200 | over | usage spike (targets 8 vs 4.8 avg); QB change |
| 10 | Tommy Tremble | TE | CAR | rec yds | 48 | 39.5 | +700 | over | normal usage, efficient day |
| 10 | Brian Thomas Jr | WR | JAX | catches | 3 | 2.5 | +630 | over | shootout (63 total points) |
| 10 | DJ Moore | WR | BUF | rec yds | 90 | 89.5 | +520 | under | one long play (45 yds, without it 45) |
| 10 | Elic Ayomanor | WR | TEN | rec yds | 79 | 69.5 | +640 | under | usage spike (targets 10 vs 3.2 avg); snap jump (95% vs 72%); teammate out: Carnell Tate; one long play (50 yds, without it 29); trailed, threw late (lost by 17); shootout (63 total points) |
| 10 | Elic Ayomanor | WR | TEN | catches | 5 | 4.5 | +550 | under | usage spike (targets 10 vs 3.2 avg); snap jump (95% vs 72%); teammate out: Carnell Tate; trailed, threw late (lost by 17); shootout (63 total points) |
| 10 | George Pickens | WR | DAL | rec yds | 145 | 124.5 | +880 | under | usage spike (targets 18 vs 7.8 avg); snap jump (89% vs 68%); shootout (86 total points) |
| 10 | George Pickens | WR | DAL | catches | 11 | 8.5 | +1200 | under | usage spike (targets 18 vs 7.8 avg); snap jump (89% vs 68%); shootout (86 total points) |
| 10 | Ja'Kobi Lane | WR | BAL | rec yds | 61 | 59.5 | +750 | over | usage spike (targets 11 vs 2.8 avg); QB change |
| 10 | Ja'Marr Chase | WR | CIN | rec yds | 231 | 174.5 | +1200 | under | usage spike (targets 14 vs 9.1 avg); shootout (56 total points) |
| 10 | Jaxon Smith-Njigba | WR | SEA | rec yds | 171 | 149.5 | +630 | under | one long play (71 yds, without it 100) |
| 10 | Jerry Jeudy | WR | CLE | rec yds | 74 | 59.5 | +880 | over | one long play (65 yds, without it 9) |
| 10 | Jordyn Tyson | WR | NO | catches | 11 | 9.5 | +1700 | under | usage spike (targets 13 vs 5.0 avg); snap jump (71% vs 24%) |
| 10 | Josh Cameron | WR | JAX | rec yds | 67 | 39.5 | +920 | over | usage spike (targets 3 vs 1.8 avg); shootout (63 total points) |
| 10 | Josh Cameron | WR | JAX | catches | 3 | 2.5 | +680 | over | usage spike (targets 3 vs 1.8 avg); shootout (63 total points) |
| 10 | Keenan Allen | WR | SF | rec yds | 61 | 59.5 | +630 | over | teammate out: Brandin Cooks; shootout (86 total points) |
| 10 | Konata Mumpfield | WR | LAR | rec yds | 81 | 79.5 | +700 | under | snap jump (63% vs 46%); teammate out: Puka Nacua; one long play (44 yds, without it 37) |
| 10 | Myles Price | WR | MIN | rec yds | 49 | 39.5 | +550 | under | usage spike (targets 4 vs 1.4 avg); snap jump (48% vs 22%); teammate out: Jauan Jennings, Jordan Addison; QB change |
| 10 | Myles Price | WR | MIN | catches | 4 | 3.5 | +520 | under | usage spike (targets 4 vs 1.4 avg); snap jump (48% vs 22%); teammate out: Jauan Jennings, Jordan Addison; QB change |
| 10 | Nico Collins | WR | HOU | catches | 9 | 8.5 | +1200 | under | usage spike (targets 16 vs 6.5 avg) |
| 10 | Parker Washington | WR | JAX | rec yds | 152 | 149.5 | +1400 | under | one long play (50 yds, without it 102); shootout (63 total points) |
| 10 | Stefon Diggs | WR | WAS | rec yds | 83 | 79.5 | +680 | over | normal usage, efficient day |
| 11 | Aaron Rodgers | QB | PIT | rush yds | 29 | 14.5 | +800 | over | usage spike (carries 5 vs 1.6 avg) |
| 11 | Baker Mayfield | QB | TB | rush yds | 36 | 29.5 | +880 | under | usage spike (carries 6 vs 2.8 avg) |
| 11 | Ashton Jeanty | RB | LV | rec yds | 90 | 89.5 | +1500 | under | snap jump (84% vs 58%); one long play (68 yds, without it 22); trailed, threw late (lost by 14); shootout (62 total points) |
| 11 | Ashton Jeanty | RB | LV | rush yds | 79 | 69.5 | +700 | over | snap jump (84% vs 58%); one long play (46 yds, without it 33); shootout (62 total points) |
| 11 | Justice Hill | RB | BAL | rush yds | 69 | 39.5 | +800 | over | usage spike (carries 6 vs 3.6 avg); shootout (68 total points) |
| 11 | Samaje Perine | RB | CIN | rec yds | 71 | 24.5 | +750 | over | usage spike (targets 4 vs 1.7 avg) |
| 11 | Travis Etienne Jr. | RB | NO | rush yds | 76 | 69.5 | +680 | under | one long play (46 yds, without it 30) |
| 11 | Trevor Etienne | RB | CAR | rush yds | 29 | 24.5 | +550 | over | usage spike (carries 6 vs 2.6 avg); shootout (68 total points) |
| 11 | Ty Johnson | RB | BUF | rec yds | 55 | 49.5 | +880 | over | usage spike (targets 8 vs 2.6 avg); snap jump (36% vs 21%) |
| 11 | Ty Johnson | RB | BUF | catches | 7 | 4.5 | +1100 | over | usage spike (targets 8 vs 2.6 avg); snap jump (36% vs 21%) |
| 11 | Evan Engram | TE | DEN | rec yds | 74 | 69.5 | +1280 | under | usage spike (targets 8 vs 3.3 avg); shootout (62 total points) |
| 11 | Evan Engram | TE | DEN | catches | 6 | 5.5 | +920 | under | usage spike (targets 8 vs 3.3 avg); shootout (62 total points) |
| 11 | Mike Gesicki | TE | CIN | rec yds | 77 | 69.5 | +920 | under | usage spike (targets 6 vs 3.5 avg) |
| 11 | Mike Gesicki | TE | CIN | catches | 5 | 4.5 | +580 | under | usage spike (targets 6 vs 3.5 avg) |
| 11 | Antonio Williams | WR | WAS | rec yds | 122 | 109.5 | +1700 | under | usage spike (targets 11 vs 4.6 avg) |
| 11 | Antonio Williams | WR | WAS | catches | 9 | 7.5 | +1280 | under | usage spike (targets 11 vs 4.6 avg) |
| 11 | Chimere Dike | WR | TEN | rec yds | 69 | 59.5 | +750 | under | usage spike (targets 7 vs 1.8 avg); teammate out: Wan'Dale Robinson; trailed, threw late (lost by 21); shootout (81 total points) |
| 11 | Chimere Dike | WR | TEN | catches | 6 | 5.5 | +920 | under | usage spike (targets 7 vs 1.8 avg); teammate out: Wan'Dale Robinson; trailed, threw late (lost by 21); shootout (81 total points) |
| 11 | Chris Olave | WR | NO | catches | 9 | 8.5 | +520 | under | usage spike (targets 15 vs 9.7 avg) |
| 11 | DJ Moore | WR | BUF | catches | 8 | 7.5 | +1400 | under | usage spike (targets 10 vs 5.4 avg) |
| 11 | Darius Cooper | WR | PHI | catches | 4 | 3.5 | +580 | over | teammate out: Marquise Brown |
| 11 | Deebo Samuel | WR | SF | rush yds | 27 | 24.5 | +550 | no main line | teammate out: Brandin Cooks; won big, ran late (won by 25) |
| 11 | Devaughn Vele | WR | NO | rec yds | 76 | 69.5 | +920 | over | normal usage, efficient day |
| 11 | Devaughn Vele | WR | NO | catches | 7 | 5.5 | +1260 | over | normal usage, efficient day |
| 11 | Josh Cameron | WR | JAX | rec yds | 44 | 39.5 | +580 | over | usage spike (targets 7 vs 1.9 avg) |
| 11 | Khalil Shakir | WR | BUF | rec yds | 101 | 99.5 | +1100 | over | usage spike (targets 9 vs 5.0 avg); snap jump (81% vs 61%) |
| 11 | Mike Evans | WR | SF | rec yds | 109 | 99.5 | +640 | under | teammate out: Brandin Cooks |
| 11 | Parker Washington | WR | JAX | catches | 8 | 7.5 | +630 | under | usage spike (targets 17 vs 7.1 avg) |
| 11 | Tai Felton | WR | MIN | catches | 6 | 4.5 | +920 | over | usage spike (targets 12 vs 2.4 avg); snap jump (72% vs 34%); teammate out: Jordan Addison; trailed, threw late (lost by 25) |
| 11 | Ted Hurst III | WR | TB | rec yds | 56 | 49.5 | +680 | over | usage spike (targets 7 vs 3.1 avg); snap jump (64% vs 33%); trailed, threw late (lost by 10) |
| 11 | Ted Hurst III | WR | TB | catches | 5 | 2.5 | +640 | over | usage spike (targets 7 vs 3.1 avg); snap jump (64% vs 33%); trailed, threw late (lost by 10) |
| 12 | Baker Mayfield | QB | TB | pass yds | 323 | 299.5 | +750 | under | usage spike (attempts 46 vs 25.0 avg); trailed, threw late (lost by 18); shootout (58 total points) |
| 12 | Cam Ward | QB | TEN | rush yds | 43 | 29.5 | +750 | over | usage spike (carries 7 vs 3.1 avg); shootout (57 total points) |
| 12 | Joe Burrow | QB | CIN | rush yds | 35 | 24.5 | +750 | over | usage spike (carries 8 vs 2.6 avg); won big, ran late (won by 10) |
| 12 | Joe Milton | QB | PHI | pass yds | 331 | 324.5 | +1260 | over | one long play (50 yds, without it 281); shootout (77 total points) |
| 12 | Sam Darnold | QB | SEA | rush yds | 26 | 24.5 | +880 | over | teammate out: Drew Lock; QB change |
| 12 | Bijan Robinson | RB | ATL | rush yds | 151 | 149.5 | +1000 | under | normal usage, efficient day |
| 12 | Blake Corum | RB | LAR | rush yds | 184 | 124.5 | +1260 | under | usage spike (carries 32 vs 10.3 avg); snap jump (74% vs 39%); won big, ran late (won by 13) |
| 12 | Chris Brooks | RB | GB | catches | 4 | 3.5 | +750 | under | usage spike (targets 5 vs 1.2 avg); trailed, threw late (lost by 13) |
| 12 | Chuba Hubbard | RB | CAR | rush yds | 198 | 149.5 | +1500 | over | won big, ran late (won by 18); shootout (58 total points) |
| 12 | D'Andre Swift | RB | CHI | rec yds | 97 | 69.5 | +1700 | over | usage spike (targets 8 vs 3.1 avg); shootout (74 total points) |
| 12 | D'Andre Swift | RB | CHI | catches | 7 | 6.5 | +1400 | under | usage spike (targets 8 vs 3.1 avg); shootout (74 total points) |
| 12 | Jahmyr Gibbs | RB | DET | rush yds | 205 | 174.5 | +1100 | under | one long play (70 yds, without it 135); shootout (74 total points) |
| 12 | Jonah Coleman | RB | DEN | catches | 8 | 7.5 | +1200 | under | usage spike (targets 10 vs 3.2 avg); trailed, threw late (lost by 22) |
| 12 | Jonathan Taylor | RB | IND | rec yds | 46 | 39.5 | +580 | over | snap jump (89% vs 68%); QB change; shootout (64 total points) |
| 12 | Jonathan Taylor | RB | IND | rush yds | 133 | 124.5 | +640 | under | snap jump (89% vs 68%); QB change; shootout (64 total points) |
| 12 | Justice Hill | RB | BAL | rush yds | 41 | 39.5 | +800 | over | usage spike (carries 8 vs 3.8 avg) |
| 12 | Ollie Gordon II | RB | MIA | rec yds | 48 | 39.5 | +880 | under | usage spike (targets 7 vs 2.0 avg); trailed, threw late (lost by 11) |
| 12 | Ollie Gordon II | RB | MIA | catches | 7 | 4.5 | +580 | under | usage spike (targets 7 vs 2.0 avg); trailed, threw late (lost by 11) |
| 12 | Rhamondre Stevenson | RB | NE | rush yds | 109 | 99.5 | +800 | under | usage spike (carries 18 vs 10.8 avg); won big, ran late (won by 25) |
| 12 | Rico Dowdle | RB | PIT | rush yds | 71 | 69.5 | +700 | under | QB change; won big, ran late (won by 22) |
| 12 | Samaje Perine | RB | CIN | rush yds | 64 | 59.5 | +580 | over | usage spike (carries 14 vs 5.8 avg); won big, ran late (won by 10) |
| 12 | Travis Etienne Jr. | RB | NO | catches | 5 | 4.5 | +640 | under | trailed, threw late (lost by 10) |
| 12 | Tyler Allgeier | RB | ARI | rush yds | 83 | 79.5 | +1100 | over | usage spike (carries 21 vs 9.2 avg) |
| 12 | Woody Marks | RB | HOU | rec yds | 35 | 29.5 | +750 | over | usage spike (targets 7 vs 2.4 avg) |
| 12 | Woody Marks | RB | HOU | catches | 4 | 3.5 | +680 | over | usage spike (targets 7 vs 2.4 avg) |
| 12 | Cade Otton | TE | TB | rec yds | 60 | 59.5 | +550 | over | usage spike (targets 8 vs 4.6 avg); trailed, threw late (lost by 18); shootout (58 total points) |
| 12 | Eli Raridon | TE | NE | rec yds | 69 | 59.5 | +1100 | over | normal usage, efficient day |
| 12 | Greg Dulcich | TE | MIA | catches | 7 | 6.5 | +1280 | over | usage spike (targets 8 vs 4.6 avg); trailed, threw late (lost by 11) |
| 12 | Jack Endries | TE | CIN | rec yds | 45 | 29.5 | +800 | over | snap jump (41% vs 25%) |
| 12 | Mason Taylor | TE | NYJ | rec yds | 50 | 49.5 | +880 | over | normal usage, efficient day |
| 12 | Sam Roush | TE | CHI | rec yds | 31 | 29.5 | +630 | over | usage spike (targets 5 vs 1.1 avg); snap jump (91% vs 50%); shootout (74 total points) |
| 12 | Sam Roush | TE | CHI | catches | 5 | 2.5 | +640 | over | usage spike (targets 5 vs 1.1 avg); snap jump (91% vs 50%); shootout (74 total points) |
| 12 | Tyler Warren | TE | IND | rec yds | 63 | 59.5 | +550 | over | QB change; shootout (64 total points) |
| 12 | Anthony Gould | WR | IND | rec yds | 61 | 59.5 | +880 | over | usage spike (targets 2 vs 1.0 avg); snap jump (66% vs 38%); QB change; one long play (61 yds, without it 0); shootout (64 total points) |
| 12 | Carnell Tate | WR | TEN | rec yds | 141 | 124.5 | +1200 | under | teammate out: Wan'Dale Robinson; one long play (49 yds, without it 92); trailed, threw late (lost by 17); shootout (57 total points) |
| 12 | Carnell Tate | WR | TEN | catches | 8 | 7.5 | +580 | under | teammate out: Wan'Dale Robinson; trailed, threw late (lost by 17); shootout (57 total points) |
| 12 | Chris Olave | WR | NO | rec yds | 129 | 124.5 | +630 | under | one long play (40 yds, without it 89); trailed, threw late (lost by 10) |
| 12 | DeVonta Smith | WR | PHI | rec yds | 200 | 149.5 | +1280 | under | teammate out: Marquise Brown; shootout (77 total points) |
| 12 | DeVonta Smith | WR | PHI | catches | 11 | 10.5 | +1200 | over | teammate out: Marquise Brown; shootout (77 total points) |
| 12 | Deebo Samuel | WR | SF | rec yds | 87 | 79.5 | +1500 | no main line | usage spike (targets 8 vs 3.9 avg); teammate out: Brandin Cooks, Jordan Watkins; QB change |
| 12 | Deebo Samuel | WR | SF | catches | 6 | 5.5 | +700 | no main line | usage spike (targets 8 vs 3.9 avg); teammate out: Brandin Cooks, Jordan Watkins; QB change |
| 12 | Emeka Egbuka | WR | TB | catches | 7 | 6.5 | +750 | under | snap jump (93% vs 78%); trailed, threw late (lost by 18); shootout (58 total points) |
| 12 | Jalen Coker | WR | CAR | rec yds | 162 | 124.5 | +1500 | under | shootout (58 total points) |
| 12 | Jerry Jeudy | WR | CLE | rec yds | 70 | 69.5 | +580 | under | usage spike (targets 8 vs 3.6 avg); teammate out: Denzel Boston |
| 12 | Jerry Jeudy | WR | CLE | catches | 5 | 4.5 | +580 | under | usage spike (targets 8 vs 3.6 avg); teammate out: Denzel Boston |
| 12 | KaVontae Turpin | WR | DAL | rec yds | 31 | 29.5 | +850 | over | usage spike (targets 3 vs 1.4 avg); shootout (77 total points) |
| 12 | Malachi Fields | WR | NYG | rec yds | 140 | 99.5 | +1280 | over | usage spike (targets 8 vs 4.4 avg); shootout (64 total points) |
| 12 | Rome Odunze | WR | CHI | catches | 6 | 5.5 | +550 | under | usage spike (targets 9 vs 5.5 avg); shootout (74 total points) |
| 12 | Tre Harris | WR | LAC | catches | 6 | 5.5 | +880 | over | usage spike (targets 8 vs 4.7 avg); QB change; trailed, threw late (lost by 25) |
