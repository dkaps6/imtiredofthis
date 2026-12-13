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
| WAS | Jayden Daniels? | Daniels played only 17% of snaps in week 13 (4 attempts), Mariota 83% (24 attempts). Daniels had no injury designation in week 13 or 14 and practiced fully | **UNRESOLVED: why he left week 13** |
| PIT (Mon) | Mason Rudolph | Rodgers was cut in week 12; Rudolph started weeks 12-13 | confirmed by roster |
| IND | Anthony Richardson | Daniel Jones was cut and is on the practice squad; Richardson started week 12 (IND bye week 13) | confirmed by roster |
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
- Why Jayden Daniels played 17% in week 13.
- Sunday-morning line moves: the paid pull for these games has not run yet.
