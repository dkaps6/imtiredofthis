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

## Game-day status, 1:00 PM games (sweep 11:40 AM ET)
Official lists posted about 11:30 AM ET but were not yet readable through search, so these are
pregame statuses, **not confirmed inactives**.

| Team | Player | Game day | Label |
|---|---|---|---|
| JAX | **QB Quinn Ewers** | starts (4th career start, 1st of 2026); Lawrence did not clear the concussion protocol | OFFICIAL report |
| MIA | **QB Malik Willis** | starts | INSIDER (Pelissero, Rapoport) |
| CIN | QB Joe Burrow | "good to go" | OFFICIAL (Bengals) |
| MIA | **RB Ollie Gordon II** | **not expected to play** (ankle); Miami elevated a practice-squad back | INSIDER (Rapoport) |
| GB | WR Skyy Moore | active, back from the rib injury | REPORTED (A to Z Sports) |
| WAS | **WR Antonio Williams** | **likely to play** (knee; full practice Friday) | INSIDER (Rapoport) |
| CAR | **TE Darren Waller** | doubtful, expected to sit | REPORTED |
| CIN | **RB Samaje Perine** | questionable (hip, no Friday practice); could be inactive | REPORTED; **unresolved** |
| CLE | WR Denzel Boston | cleared the concussion protocol Saturday; still questionable | REPORTED |
| ATL | RB Brian Robinson | **conflicting**: one report has him still on IR with his practice window open, another questionable | **unresolved** |
| CIN | LB Oren Burks | out (not activated from IR) | OFFICIAL (Bengals) |
| CAR | OLB Pat Jones, LB Devin Lloyd | out | OFFICIAL (Panthers) |

All other 1:00 QB starters: same as their last two games, no designation, FanDuel line on them
(Dalton, Daniels, Brissett, Rudolph, Burrow, Young, Sanders, McCarthy, Love, Stroud,
Richardson, Ward, Rattler, Mayfield).

### Dossier RED flags, 1:00 games: teammates returning (role facts, not checked further)
WAS Antonio Williams back (flags on Diggs, Burks, Van Jefferson); BAL Rashod Bateman back
(flags on Zay Flowers, Ja'Kobi Lane, Elijah Sarratt). Snap-drop flags for other players
(e.g. NYG Skattebo 48%, CLE Jeudy 41%, PIT Warren 54%) are listed in the flags files and
were not checked individually.

### Kickoff weather, 1:00 outdoor games (NWS, this morning)
| Game | Temp | Wind (max sustained) | Gusts | Precip |
|---|---|---|---|---|
| BAL @ PIT | 43 F | 12 mph | 21 | 3% |
| IND @ TEN | 55 F | 10 mph | 18 | 0% |
| CLE @ NYG | 42 F | 9 mph | 16 | 0% |
| MIA @ GB | 38 F | 8 mph | 22 | 23% |
| CIN @ CAR | 51 F | 8 mph | 16 | 0% |
| ATL @ WAS | 47 F | 7 mph | 13 | 1% |
| NO @ TB | 65 F | 6 mph | 10 | 0% |
No game reaches the 15 mph band. JAX @ HOU is under a retractable roof.

## Board refresh (paid run 50652785273, fetched 11:52 AM ET)
- Cost 136 OddsAPI credits (165 -> 29). Passed the identity gate with no unresolved players.
- **Only the 4 later games were priced** (NYJ @ ARI, DAL @ LAR, DEN @ LV, DET @ MIN). The 8 1:00
  games were fetched 67 minutes before kickoff; the availability timing gate requires official
  inactives for any game inside 75 minutes and fail-closed them (`REQUIRED_MISSING_FAIL_CLOSED`).
  Their lines on the board are still the 8:38 AM capture (run 50632743548).
- Later games, morning vs refresh (FanDuel main lines): 15 of 139 moved, none by more than 4
  yards. Largest: George Pickens rec yds 64.5 -> 60.5, Jordan Addison 41.5 -> 44.5,
  Isaac TeSlaa 13.5 -> 11.5, Trey McBride 62.5 -> 60.5. Model projections changed by under
  1 yard.
- Archived on main `1ce3b545`: board rows for those 4 events now come from the refresh;
  alt ladders in `alt_props/2026_wk15_sun2.csv`.

## Game-day status, late games (sweep 3:05 PM ET)
Official lists post about 2:35 PM (4:05 game) and 2:55 PM (4:25 games); most were not yet
readable through search.

| Game | Player | Game day | Label |
|---|---|---|---|
| NYJ @ ARI | QB **Kedon Slovis** | starts; Carson Beck active as the backup | REPORTED (Yahoo Sports inactives report) |
| NYJ @ ARI | RB **Jeremiyah Love** | **OUT**, not activated from IR | REPORTED (Yahoo Sports) |
| NYJ @ ARI | TE **Trey McBride** | active | REPORTED (live coverage) |
| NYJ @ ARI | S Wydett Williams | out (knee) | REPORTED |
| DAL @ LAR | TE **Jake Ferguson** | questionable; early-morning reports say he will **not** play | REPORTED; **unconfirmed** |
| DAL @ LAR | WR KaVontae Turpin | questionable (toe), practiced Friday only | **unresolved** |
| DAL @ LAR | WR **George Pickens** | not on the injury report | OFFICIAL report |
| DEN @ LV | WR **Pat Bryant**, WR **Tre Tucker** | not on the injury report; no report of either out | Broncos and Raiders lists **not seen** |
| DEN @ LV | TE Brock Bowers (ankle), WR Jack Bech (concussion) | questionable; no game-day word found | **unresolved** |

QB starters: Slovis, Geno Smith, Dak Prescott, Matthew Stafford, Bo Nix, Fernando Mendoza;
no report has any of them out. All three games are indoors (ARI and LV roofs, SoFi).

## Game-day status, Sunday night DET @ MIN (sweep 6:57 PM ET, indoors)
Official lists post about 6:50 PM ET; not yet readable through search.

| Team | Player | Game day | Label |
|---|---|---|---|
| DET | **RB Jahmyr Gibbs** | plays: no designation ("90-95% healthy"); carries the load with Pacheco and Vaki out | OFFICIAL report; REPORTED |
| DET | RBs Isiah Pacheco (ankle), Sione Vaki (concussion) | out | OFFICIAL report |
| DET | **WR Jameson Williams** | no designation, listed as a starter; **traveled to Minnesota separately for personal reasons**, expected to play | REPORTED (Lions travel update) |
| DET | WR DeAndre Carter, CB Ennis Rakestraw Jr. | questionable | OFFICIAL report |
| DET | OL Giovanni Manu (Achilles), Devin Cochran, Blake Miller, DL Tyler Lacy, Thomas Harper | out | OFFICIAL report |
| MIN | **TE T.J. Hockenson** (chest, illness) | questionable, **expected to play**; FB Max Bredeson would take TE snaps if not | REPORTED (Yahoo); unconfirmed |
| MIN | CB Isaiah Rodgers, WR Myles Price | returning | REPORTED |
| DET / MIN | QBs Jared Goff, Kirk Cousins | start | no designation |
