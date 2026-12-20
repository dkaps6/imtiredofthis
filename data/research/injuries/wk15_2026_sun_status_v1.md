# Week 15 Sunday: QB starters, injury report and roster moves (data only, no picks)

Built 2026-12-20 about 9:10 AM ET. Official injury report: nflverse `load_injuries(2026)` week 15,
all 24 Sunday teams in `wk15_2026_sun_official_report_v1.csv`. Board: paid run 50632172241,
re-gated as run 50632743548 (no new OddsAPI call), lines fetched about 8:38 AM ET, archived on
main (`8f3cca26`): `data/market_track_record/boards/2026_wk15.csv` (12 Sunday games; 422 FanDuel
player-markets, 183 players). OddsAPI credits left: 165.
Game-day inactives are NOT in this file yet (about 11:30 AM ET for the 1:00 games).

## Quarterbacks: changes from recent weeks
| Team | Starter | Why | Label |
|---|---|---|---|
| JAX | **Quinn Ewers** | **Trevor Lawrence OUT (concussion)**; FanDuel's passing line is on Ewers (179.5) | OFFICIAL report |
| MIA | **Malik Willis** | activated from IR (core muscle, missed five games); listed questionable (groin) but expected to start. Kyle McCord started the last five games | INSIDER (Pelissero, Rapoport); FanDuel line on Willis (175.5) |
| ARI | **Kedon Slovis** | named starter Wednesday; Carson Beck (back) is the backup | REPORTED (team announcement via PFT, Yahoo) |
| WAS | Jayden Daniels | no designation; threw only 17 passes in week 14 | FanDuel line on Daniels |

Every other Sunday team: same starter as their last two games, no designation, and FanDuel's line on him.

## Skill players OUT or DOUBTFUL (official report)
| Team | Player | Status | Note |
|---|---|---|---|
| JAX | **QB Trevor Lawrence** | Out | concussion |
| DET | **RB Isiah Pacheco** | Out | ankle |
| DET | **RB Sione Vaki** | Out | concussion; Jacob Saylors (RB4) now has a prop |
| TB | **RB Bucky Irving** | Out | ankle |
| CLE | **RB Quinshon Judkins** | Out | concussion, third week |
| NO | QB Tyler Shough, WR Barion Brown | Out | |
| NYG | **WR Darnell Mooney** | Out | knee |
| WAS | WR Dyami Brown | Out | knee |
| BAL | WR Devontez Walker | Out | knee |
| HOU | TE Marlin Klein | Out | concussion |
| IND | TE Andrew Ogletree, TE Will Mallory | Out | |
| CAR | TE Feleipe Franks | Out | wrist |
| CAR | **TE Darren Waller** | Doubtful | knee, no practice |

## Skill players QUESTIONABLE (check at inactives)
MIN **TE T.J. Hockenson** (chest); DAL **TE Jake Ferguson** (knee), WR KaVontae Turpin (toe);
ARI **RB Jeremiyah Love** (ankle; reported expected back), QB Carson Beck (backup), TE Teagan Quitoriano;
ATL RB Brian Robinson (hamstring); CIN RB Samaje Perine (hip, no practice); CLE WR Denzel Boston
(concussion); DET WR DeAndre Carter; GB WR Skyy Moore; LV WR Jack Bech (concussion, no practice);
MIA RB Ollie Gordon II (ankle; reported unlikely); WAS WR Antonio Williams (full practice).

## Roster moves
- **DAL RB Jashaun Corbin** elevated from the practice squad for this game (Cowboys, Dec 19).
- **DET RB Jacob Saylors** (active roster all season, small role) has a prop with Pacheco and Vaki out.
- Both were added to `data/manual_roster_overrides.csv` after the paid run fail-closed on them at
  the identity gate; the re-gate passed.

## Not yet checked
Game-day inactives; kickoff weather; individual dossier RED flags (dossiers building now).
