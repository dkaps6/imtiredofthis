# Week 15 Sunday early-window pre-inactive execution checkpoint (Dec 20, ~11:18 ET)

Not a final lock. Prior REV2 ranked board (23 provisional / 162 HOLD) remains controlling; 17 early nominees. No change to model/rules and no preset count. New run 50644852520 discovered in commit c8f0773a306e5f34821753e3c7eb299da34ea105. Workflow job succeeded, but live odds fetch, alternate archive, alt pricing, and main pricing steps all SKIPPED; it is football/availability refresh only. Main board at that commit still carries source_run_id 50632743548. Do not claim updated prices; archived FD 08:40 ET.

## Fresh status verification
- New availability trace retains all 17 names; Ourlads roster presence is **not** official active certification. No game-day injury designation on 17 named candidates. Diggs DNP is non-injury (Wednesday rest) per USA TODAY report; team final report names Cosmi/Williams Q, Dyami Brown Out. Verify actual official 11:30 list. https://www.commanders.com/news/game-status-commanders-falcons-week-15 ; https://sports.yahoo.com/nfl/articles/stefon-diggs-sits-wednesdays-practice-013835930.html
- ATL Brian Robinson Jr. activated from IR Sat and club explicitly reports no game designation despite the stale Friday Q label in model trace. Possible run-share impact on ATL; do not presume snap allocation. Keep Bijan HOLD, London/Dalton conditional. https://www.atlantafalcons.com/news/falcons-activate-brian-robinson-injured-reserve-daniel-jones
- CLE Denzel Boston cleared concussion protocol but remains Q: verify 11:30; Sanders role read depends on receivers. https://www.clevelandbrowns.com/news/browns-elevate-lb-krys-barnes-and-rb-hassan-haskins-week-15
- CAR Damien Lewis Q/Darren Waller doubtful; Cincinnati Perine Q; verify blockers and role. https://www.panthers.com/news/week-15-friday-injury-report-three-ruled-out-for-bengals-game-pat-jones-devin-lloyd-feleipe-franks ; https://amp.nfl.com/news/nfl-week-15-injury-report-2026-season
- IND official team depth chart lists Richardson QB1 and Taylor RB1, source https://www.colts.com/news/colts-release-unofficial-depth-chart-for-week-15 ; Taylor caught **3 and 4 passes in Richardson's two starts**, 2/2 at 2+, not "3/4 in two starts" (stale wording in REV2 reason column). Bernard 8/13, Otton 6/13 after correction; ignore stale initial fragments 8/12 and 6/12. QB overall game row denominator not role-comparable; current-role sample separately stated.

## Early exact FD quotes to refresh
| Player | Matchup | Line | 8:40 FD | Route |
|---|---|---|---|---|
| Stefon Diggs | WAS vs ATL | OVER 29.5 rec_yards | -360 | FLOOR |
| Devaughn Vele | NO vs TB | OVER 19.5 rec_yards | -230 | FLOOR |
| Anthony Richardson | IND vs TEN | OVER 174.5 pass_yards | -215 | ROLE_CHANGE |
| Drake London | ATL vs WAS | OVER 49.5 rec_yards | -420 | FLOOR |
| Isaiah Likely | NYG vs CLE | OVER 29.5 rec_yards | -390 | FLOOR |
| Bryce Young | CAR vs CIN | OVER 199.5 pass_yards | -500 | FLOOR |
| Mark Andrews | BAL vs PIT | OVER 9.5 rec_yards | -300 | FLOOR |
| Germie Bernard | PIT vs BAL | OVER 18.5 rec_yards | -113 | STANDARD_MAIN |
| Jonathan Taylor | IND vs TEN | OVER 1.5 receptions | -470 | FLOOR |
| Tetairoa McMillan | CAR vs CIN | OVER 39.5 rec_yards | -420 | FLOOR |
| Cade Otton | TB vs NO | OVER 30.5 rec_yards | -113 | STANDARD_MAIN |
| Jordyn Tyson | NO vs TB | OVER 24.5 rec_yards | -240 | FLOOR |
| Shedeur Sanders | CLE vs NYG | OVER 199.5 pass_yards | -200 | ROLE_CHANGE |
| Andy Dalton | ATL vs WAS | OVER 174.5 pass_yards | -280 | ROLE_CHANGE |
| Nico Collins | HOU vs JAX | OVER 49.5 rec_yards | -250 | FLOOR |
| Jaylen Warren | PIT vs BAL | UNDER 80.5 rush_rec_yards | -113 | UNDER_UNMEASURED |
| Austin Ekeler | WAS vs ATL | UNDER 2.5 receptions | -172 | UNDER_UNMEASURED |

At 11:30 ET: official inactive lists for all eight 1pm games, check remaining RED flags and revisit holds only on altered role/price. Then recheck these exact FanDuel rungs (and adjacent rungs where changed price warrants), timestamp, separate break-even from empirical rates and model probability, finalize ranked early plays by 12:45 ET. Do not spend odds credits unless authorized. Public search found only main-line snapshots or other books, no current exact FD alt quote verified. For late/SNF, repeat 90 minutes before their respective kickoff. No ATD/QB rush etc per frozen rules.
