# Week 14 Sunday and Monday: player status and weather (data only, no picks)

Built 2026-12-13 about 9:15 AM ET from the official injury report (nflverse, final Friday
designations), weekly roster status (nflverse), 2026 game logs and NWS hourly forecasts.
Game-day inactives are NOT in this file: they post about 90 minutes before each kickoff
(about 11:30 AM ET for the 1:00 games, 2:35 for the late games, 6:50 for Sunday night).

Files: `wk14_2026_sun_mon_official_report_v1.csv` (every listed player, all positions),
`wk14_2026_roster_status_changes_v1.csv` (IR moves, cuts, signings since week 13),
`../weather/wk14_2026_sun_nws.csv` (hour-by-hour forecast at each outdoor kickoff).

## Quarterbacks: who is starting

| Team | Expected starter | Why | Status |
|---|---|---|---|
| ATL | Andy Dalton | Penix moved to injured reserve this week; Dalton started week 13 (40 attempts) | confirmed by roster |
| NO | Spencer Rattler | Shough OUT (shoulder), second straight week; Rattler started week 13 (24 attempts) | confirmed by report |
| CLE | Shedeur Sanders | Watson on injured reserve since week 13; Sanders played 100% of week 13 | confirmed by roster |
| WAS | Jayden Daniels | Week 13 at TEN was a PARTIAL_GAME: he hurt his left ankle in the first quarter, played 17% of snaps (4 attempts) and was held out after halftime; Mariota threw 24 passes for 240 yards and ran for 59. He was seen in a walking boot after the game. This week: no designation, full practice, and FanDuel's passing line is on Daniels (234.5) | RETURN_FROM_INJURY (ankle); news reports via thefantasyfootballers.com |
| PIT (Mon) | Mason Rudolph | Rodgers was cut in week 12; Rudolph started weeks 12-13 | confirmed by roster |
| IND | Anthony Richardson | Daniel Jones was cut by IND in week 12 (he is now on ATL's practice squad); Richardson started week 12 (IND bye week 13) | confirmed by roster |
| MIA | Kyle McCord | Malik Willis is listed Questionable but is on reserve | confirmed by roster |
| SEA | Sam Darnold | 100% of snaps in week 13, but only 14 attempts; Drew Lock on reserve | confirmed by roster |
| LAC, SF | Herbert, Purdy | both back as starters in week 13; no designation this week | |

All other Sunday/Monday teams: same starter all of the last three games, no designation.

## Skill players OUT or DOUBTFUL

| Team | Player | Status | Injury | Note |
|---|---|---|---|---|
| ATL | Beaux Collins (WR) | Out | concussion | |
| BAL | Rashod Bateman (WR) | Doubtful | illness | did not practice |
| CHI | Colston Loveland (TE) | Out | knee | |
| CLE | Quinshon Judkins (RB) | Out | concussion | CLE's lead back |
| GB | Skyy Moore (WR) | Out | rib | |
| HOU | Kayshon Boutte (WR) | Out | hip | |
| HOU | David Montgomery (RB) | **injured reserve** | | moved this week |
| IND | Will Mallory (TE) | Out | hamstring | |
| JAX | Parker Washington (WR) | Out | shoulder | Monday |
| LAC | Kimani Vidal (RB) | Out | knee | |
| MIA | Ollie Gordon II (RB) | Doubtful | ankle | hurt in week 13; did not practice |
| MIA | Jared Wayne (WR) | Out | quad | |
| MIA | Seydou Traore (TE) | **injured reserve** | | moved this week |
| NO | CJ Donaldson (RB) | **injured reserve** | knee | moved this week |
| NO | Barion Brown (WR) | Out | knee | |
| PHI | Dallas Goedert (TE) | Out | shoulder | |
| SEA | Jadarian Price (RB) | **injured reserve** | | moved this week |
| WAS | Antonio Williams (WR) | Out | knee | |
| WAS | Luke McCaffrey (WR) | Out | neck | |

## Skill players QUESTIONABLE (check at inactives)

| Team | Player | Injury | Practice (last report) |
|---|---|---|---|
| ATL | Kyle Pitts (TE) | foot | limited |
| CAR | Darren Waller (TE) | knee | did not practice |
| CAR | Feleipe Franks (TE) | wrist | full |
| CHI | D'Andre Swift (RB) | knee | limited |
| CHI | Hayden Large (TE) | abdomen | full |
| DET | Jahmyr Gibbs (RB) | ankle | limited |
| DET | Isiah Pacheco (RB) | back | full |
| GB | Josh Jacobs (RB) | finger | limited |
| HOU | Tank Dell (WR) | shoulder | full |
| IND | Seth McGowan (RB) | hamstring | did not practice |
| IND | Andrew Ogletree (TE) | knee | did not practice |
| JAX | Bhayshul Tuten (RB) | ankle | limited (Monday) |
| LAC | Theo Wease Jr. (WR) | groin | limited |
| LAC | Tre Harris (WR) | back | did not practice |
| LV | Brock Bowers (TE) | ankle | limited |
| PHI | Tank Bigsby (RB) | abdomen | full |
| PIT | Rico Dowdle (RB) | concussion | did not practice (Monday) |
| SF | Deebo Samuel Sr. (WR) | shoulder | limited |
| SF | Mike Evans (WR) | Achilles | limited |
| TB | Chris Godwin Jr. (WR) | shoulder | full |

Offensive line OUT of note: DET Penei Sewell (RT), MIA Austin Jackson, HOU Aireontae Ersery.
Full list by team in the CSV.

## Other roster moves since week 13
- J.K. Dobbins: cut by DEN, now on the JAX active roster (Monday).
- Brandin Cooks (SF WR) and Cedric Tillman (NO WR) promoted to the active roster.

## Kickoff weather (NWS, fetched this morning; DET and LV are domes)

| Game | Temp | Wind (max sustained) | Gusts | Rain chance | Note |
|---|---|---|---|---|---|
| CHI @ MIA | 82 F | **18 mph** | 31 | 22% | the only game in the 15-19 mph band |
| ATL @ CLE | 50 F | 12 mph | 21 | **75%** | light rain likely |
| PIT @ JAX (Mon) | 66 F | 10 mph | 15 | **99%** | thunderstorms; forecast is 40 hours out |
| KC @ CIN | 50 F | 6 mph | 13 | 63% | light rain likely |
| NYG @ SEA | 47 F | 5 mph | 9 | 83% | light rain |
| BUF @ GB (SNF) | 28 F | 3 mph | 10 | 0% | cold, calm |
| all others | 55-59 F | 5-10 mph | up to 18 | 2-18% | |

Measured context (2022-25, information only): receivers in 15-19 mph sustained wind ran 0.77
of their own average; that call was wrong in week 13 (windy-game receivers ran 1.33x, n=10).
Cold with calm wind showed no effect.

## Not yet checked
- Game-day inactives for every game (not posted yet).

## Board (added 9:10 AM ET)
- Paid pull run 49117244431 (lines fetched 8:50 AM ET) failed closed at the live-prop identity
  gate on two Houston players the Ourlads scrape had not placed: Jawhar Jordan (RB, practice
  squad, elevated for this game per the Texans' announcement after Montgomery went to IR) and
  Marlin Klein (TE, active roster all season). Both verified and added to
  `data/manual_roster_overrides.csv`; re-gate run 49117896197 (no new OddsAPI call) passed.
- Archived on main (754c7a71): `boards/2026_wk14.csv` (2,004 rows for 14 events: 13 Sunday games
  plus PIT @ JAX), `alt_props/2026_wk14_part2.csv`, `game_odds/2026_wk14_part2.csv`,
  `raw_props/2026_wk14_part2.csv`. OddsAPI credits left: 342.
- Every team's passing-yards line is on the starter listed above.

## Game-day inactives, 1:00 PM games (final sweep 11:50 AM ET)

Labels: OFFICIAL = team's inactive list, or a site publishing it; INSIDER = named national
reporter; REPORTED = one outlet; NOT ON LIST = absent from a published official list, so active.
Skill players in bold. This supersedes the 11:35 sweep (which carried an unconfirmed IND list that
turned out wrong on several names).

### Skill-position changes from the questionable list
| Team | Player | Game day | Label |
|---|---|---|---|
| DET | **RB Jahmyr Gibbs** | **INACTIVE**. Sione Vaki expected lead back; RB Isiah Pacheco active | OFFICIAL (Lions list via Pride of Detroit; theScore) |
| CHI | **RB D'Andre Swift** | **INACTIVE**. Kyle Monangai expected to start | OFFICIAL (Bears list: Swift, TE Loveland, QB Keenum, LB Elliott, OT McFadden) |
| TB | **WR Chris Godwin Jr.** | **INACTIVE** (shoulder) | OFFICIAL (Bucs list: Godwin, DL Capehart, DL Roberts, OT Skule, QB Stick, S Winfield) |
| BAL | **WR Rashod Bateman** | **INACTIVE** (illness) | OFFICIAL (Ravens list: Bateman, OL Vega Ioane) |
| CAR | **TE Darren Waller** | **INACTIVE** (knee); TE Ja'Tavion Sanders active | OFFICIAL (Panthers list: QB Haynes King (3rd QB), C Sam Hecht, Waller, OLB Pat Jones, DT TeRah Edwards) |
| CAR | **TE Feleipe Franks** | active | NOT ON LIST |
| IND | **RB Seth McGowan** | **INACTIVE** (hamstring) | OFFICIAL (Colts list: DB Kapena Gushiken, DL Arden Key, TE Will Mallory, McGowan, OG Easton Kilty, QB Shane Buechele) |
| IND | **TE Andrew Ogletree** | active | NOT ON LIST |
| MIA | **RB Ollie Gordon II** | **INACTIVE**. Jaylen Wright and Kaytron Allen expected to share | INSIDER (Schefter, relayed by one outlet; Dolphins list not seen) |
| PHI | **RB Tank Bigsby** | active | NOT ON LIST (Eagles list: TE Goedert, LB Trotter Jr., CB Woolen, CB J. Jones, CB Ringo, OT Cornelius) |
| ATL | **TE Kyle Pitts** | expected to play | INSIDER (Rapoport); ATL list seen (QB Jack Strand, DB Bowman Jr., DB Longerbeam, LB Jamal Hill, ...) does not include him |
| HOU | **WR Tank Dell** | active | REPORTED (theScore active list) |
| HOU | **RB Jawhar Jordan** | active (elevated) | OFFICIAL (Texans elevation) |
| WAS | **QB Jayden Daniels** | active; emergency QB Athan Kaliakmanis inactive | OFFICIAL (Commanders list: WR Antonio Williams, QB Kaliakmanis, CB Moreau, RB Robert Henry Jr., G Togiai, T Pole, DE Omenihu) |
| CIN | Burrow, Tee Higgins | active | nobody on CIN's injury report |

### Out on the Friday report (inactive unless something unusual happened)
CLE **RB Quinshon Judkins**; ATL **WR Beaux Collins**; NO **QB Tyler Shough**, **RB CJ Donaldson** (IR),
**WR Barion Brown**, CB Martin Emerson, and **Taysom Hill** (reported); MIA **WR Jared Wayne**, **QB Malik Willis**
(backup); HOU **WR Kayshon Boutte**, OT Trent Brown, OT Aireontae Ersery, LB Jake Hansen; WAS **WR Luke
McCaffrey**; KC CB L'Jarius Sneed, DT Omarr Norman-Lott; NYJ OT Blake Freeland, OL Anez Cooper, LB McCrary-Ball;
TEN DE Truman Jones, OT Dan Moore Jr.; DET RT Penei Sewell, DL Tyler Lacy, LB Joe Bachie.

### QB starters (1:00 games)
ATL Dalton, NO Rattler, CLE Sanders, IND Richardson, MIA McCord, WAS Daniels; all other 1:00 teams unchanged.
No list seen showed a starter inactive.

### Lists not found in full
KC, CIN, DEN, NYJ, TEN, CLE, MIA, HOU full lists were not readable; none of those teams had a
questionable skill player left unresolved except as noted above.

## Game-day inactives, late games (sweep 3:00 PM ET)

| Game | Team | Player | Game day | Label |
|---|---|---|---|---|
| LAC @ LV | LAC | **WR Tre' Harris** | **INACTIVE** (back) | OFFICIAL (Chargers list: LB Daiyan Henley, WR Tre' Harris, QB Jake Browning (emergency 3rd QB), **RB Kimani Vidal**, **RB Jaleel McLaughlin**, OLB Bud Dupree, OL Alex Harkey) |
| | LAC | WR Theo Wease Jr. | active | NOT ON LIST |
| | LV | **TE Brock Bowers** | **ACTIVE** (ankle; first game since the Seattle game) | REPORTED (CBS Sports live tracker); full Raiders list not seen; CB Darrell Luter and DT JJ Pegues out on Friday's report |
| LAR @ SF | SF | **WR Mike Evans** (Achilles), **WR Deebo Samuel Sr.** (shoulder) | **both ACTIVE** | REPORTED (CBS Sports live tracker); SF list not seen |
| | LAR | RB Kyren Williams off the injury report, plays; WR Davante Adams ruled out; Puka Nacua still out | | REPORTED; Rams list not seen |
| NYG @ SEA | NYG | **RB Cam Skattebo** | plays (limited Thursday) | REPORTED (ESPN notes, Giants final report) |
| | NYG | **TE Isaiah Likely** | plays (no designation, full practice all week) | Giants final report |
| | NYG | **TE Theo Johnson**, DB Tavierre Thomas, OL Aaron Stinnie, OL J.C. Davis, DL C.J. Okoye | inactive | REPORTED (CBS tracker; layout ambiguous, unconfirmed) |
| | NYG | CB Korie Black, CB Colton Hood, RB Tyrone Tracy Jr. | questionable going in; no game-day word | |
| | SEA | RT Abraham Lucas, CB Nehemiah Pritchett out; DT Jarran Reed doubtful | | Friday report |

QB starters, late games: Herbert (LAC; Browning inactive as the emergency QB), Mendoza (LV),
Stafford (LAR), Purdy (SF), McCarthy (NYG), Darnold (SEA). No report has any of them out.

## Game-day inactives, Sunday night BUF @ GB (sweep 6:55 PM ET)

| Team | Player | Game day | Label |
|---|---|---|---|
| GB | **RB Josh Jacobs** (finger, ankle; questionable) | **ACTIVE** | INSIDER (Pelissero: "good to go"); one inactives post also lists him active |
| GB | WR Skyy Moore | out (rib) | Friday report |
| GB | G Aaron Banks, C Sean Rhyan, DT Jonathan Ford, OL Jacob Monk (questionable) | Rhyan and Ford reported active | REPORTED (one inactives post) |
| BUF | **WR Khalil Shakir** | not on the injury report; no report of him out | Bills list not seen |
| BUF | **WR Keon Coleman** | returns this week (game-day inactive in week 13), team says he plays | REPORTED: a returning WR in Shakir's room |
| BUF | DE Greg Rousseau | out (knee) | Friday report |

QBs: Josh Allen (BUF) and Jordan Love (GB); no report has either out.
Kickoff weather (NWS, this morning): 28 F, wind 3 mph, gusts 10, no rain.

## Game-day status, Monday night PIT @ JAX (sweep 6:52 PM ET)

The official lists posted about 6:45 PM ET but were not yet readable through search, so
these are final-report and pregame-report statuses, not confirmed inactives.

| Team | Player | Status | Label |
|---|---|---|---|
| PIT | **RB Rico Dowdle** | questionable, now listed for **illness**: cleared the concussion protocol, practiced fully Friday, missed Saturday; game-time decision | REPORTED (NBC Sports, Steelers report) |
| PIT | Edge Jack Sawyer, CB Brandin Echols, CB Donte Kent | out | Friday report |
| PIT | QB Mason Rudolph | starts; Drew Allar expected to dress as QB3 | REPORTED (Steelers Depot projection) |
| JAX | **RB Bhayshul Tuten** (ankle, foot) | questionable, **likely to play** | INSIDER (Garafolo) |
| JAX | **WR Parker Washington** | **out** (shoulder) | Friday report |
| JAX | **RB J.K. Dobbins** | newly signed, expected active | REPORTED |
| JAX | **QB Trevor Lawrence**, **WR Jakobi Meyers**, TE Brenton Strange | no designation, full practice | official report (one outlet listed Meyers with an ankle; the final report has no designation) |

**Kickoff forecast (NWS, refreshed 4:56 PM ET):** 68 F, **showers and thunderstorms likely, 59-71%
by hour**, wind 9-12 mph from the south, gusts to 16. (`data/research/weather/wk14_2026_mnf_nws.csv`)
