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

## Game-day inactives, 1:00 PM games (sweep at 11:35 AM ET)

Official lists posted at 11:30 AM ET; search indexes lag them, so most are not yet readable.
Labels: OFFICIAL = team inactive list; INSIDER = named national reporter citing a source;
REPORTED = one outlet, no official list seen; FRIDAY OUT = ruled out on the final injury report
(these players are inactive unless something unusual happens). Skill players in bold.

| Game | Team | Inactive / out | Questionable players: game-day word | Label |
|---|---|---|---|---|
| ATL @ CLE | ATL | DB Billy Bowman Jr., **WR Beaux Collins**, DL LaCale London (list partial) | **TE Kyle Pitts: expected to play** (Rapoport) | OFFICIAL partial; Pitts INSIDER |
| | CLE | **RB Quinshon Judkins** (concussion); RB Hassan Haskins and LB Krys Barnes elevated | | OFFICIAL / FRIDAY OUT |
| TB @ BAL | TB | S Antoine Winfield Jr., OT Justin Skule | **WR Chris Godwin Jr.: questionable**; one report says TB may "play it safe" after late soreness | FRIDAY OUT; Godwin UNRESOLVED |
| | BAL | OLB Trey Hendrickson | **WR Rashod Bateman: doubtful, unlikely** (illness, no practice) | FRIDAY OUT; Bateman REPORTED |
| NO @ CAR | NO | **QB Tyler Shough**, **RB CJ Donaldson** (IR), **WR Barion Brown**, CB Martin Emerson; **Taysom Hill** reported inactive | | FRIDAY OUT; Hill REPORTED (SI) |
| | CAR | OT Ikem Ekwonu, OLB Patrick Jones II | **TE Darren Waller** (no practice Wed or Fri), **TE Feleipe Franks**: no word | FRIDAY OUT; Waller UNRESOLVED |
| CHI @ MIA | CHI | **TE Colston Loveland**; **RB D'Andre Swift expected inactive** (Kyle Monangai to start) | | FRIDAY OUT; Swift INSIDER (Schefter, Rapoport) |
| | MIA | **QB Malik Willis** (backup), **WR Jared Wayne** | **RB Ollie Gordon II: doubtful**, Miami to use several backs; OT Austin Jackson doubtful | Dolphins report; Gordon REPORTED |
| KC @ CIN | KC | CB L'Jarius Sneed, DT Omarr Norman-Lott | | FRIDAY OUT |
| | CIN | nobody on the injury report; **Burrow and Tee Higgins play** | | REPORTED |
| DEN @ NYJ | NYJ | OT Blake Freeland, OL Anez Cooper, LB Marcelino McCrary-Ball | | FRIDAY OUT |
| | DEN | | DL Eyioma Uwazurike: questionable | |
| TEN @ DET | TEN | DE Truman Jones, OT Dan Moore Jr. (James Hudson III at LT) | | FRIDAY OUT |
| | DET | **RB Jahmyr Gibbs INACTIVE**; RT Penei Sewell, DL Tyler Lacy, LB Joe Bachie | **RB Isiah Pacheco: available**; Sione Vaki expected lead back | Gibbs INSIDER (Pelissero); others FRIDAY OUT |
| HOU @ WAS | HOU | **WR Kayshon Boutte**, OT Trent Brown, LB Jake Hansen | **WR Tank Dell: reported to play**; **RB Jawhar Jordan elevated** | FRIDAY OUT; Dell REPORTED |
| | WAS | **WR Luke McCaffrey**, **WR Antonio Williams**, DL Charles Omenihu | **QB Jayden Daniels: plays** (full practice, ankle) | FRIDAY OUT |
| IND @ PHI | IND | One outlet lists: **RB Seth McGowan**, **TE Will Mallory**, **QB Riley Leonard**, **QB Shane Buechele**, DL Jerry Tillery, CB Charvarius Ward, OT Jalen Travis, Trey Washington, OT Wanya Morris | **TE Andrew Ogletree: no word** | REPORTED (Legion Report; page may be a template, unconfirmed) |
| | PHI | **TE Dallas Goedert**, CB Riq Woolen, CB Jonathan Jones, CB Kelee Ringo, LB Jeremiah Trotter Jr. | **WR DeVonta Smith off the report, plays**; **RB Tank Bigsby: no word** | FRIDAY OUT |

Late games (LAC @ LV, LAR @ SF, NYG @ SEA: lists about 2:35-2:55 PM ET), Sunday night
(BUF @ GB, about 6:50 PM ET) and Monday (PIT @ JAX) are not out yet. Reported so far:
NYG RB Cam Skattebo expected to play.
