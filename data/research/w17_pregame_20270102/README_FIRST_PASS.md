# Week 17 Sunday prospective player-first review — Jan 2, 2027

Evidence only; not a model update, calibrated forecast, final card or availability signoff. This branch starts at the verified archive commit `4077b6ef57acedb8781ea676b97a5fce20ea3448` (run 53224054239). Latest Friday snapshot: Jan 1 7:29 PM ET. No post-kickoff W17 Sunday evidence used. V87/V88 historical research remains frozen.

## Scope and QA

- 12 Sunday games, 24 offensive team contexts, 170 player/event listings, 387 FD mains (386 modeled), 2,959 FD alternates. 169 form rows linked; James Jordan remains unresolved. Historical profile matches: 160 exact, 8 suffix reconciliation, 2 unresolved. Drew Allar lacks matching historical profile. Keep Jameis Winston quarantine explicit.
- `named_recent_history_first_pass.csv`: 676 rows (up to the last four scheduled team games); 526 with observed historical snaps; 426 with native historical routes. Blank is not zero. Actual counts/yardage are official gamebook references (prior V86/V87, QB passing in V80); score-state subsets only from exact V88 sequence. 576 player-week rows have an exact team sequence, not necessarily complete named participation. Do not conflate team-game state with individual deployment. Unresolved past role/QB fields are not authority for current starters.
- Current archive has no named current CB, slot/wide rates or current route rates. Opponent man/zone values are TEAM-level context, not evidence of a player-specific matchup. 73 form and depth role strings differ (some legitimately historical vs current). Resolve material role conflicts, not blindly override. Player-specific opportunity mechanism and current individual deployment require independent verification.
- All weather archive kickoff timestamps disagree with actual kickoff (midnight UTC). Do not treat as accurate literal kickoff weather; refresh outdoor forecasts and confirm roof. No official Sunday inactives yet.
- Source hashes for archived inputs match replay manifest. Historical outputs unchanged. Reproduction script uses local verified CSV paths and frozen V80/V86/V87/V88 source tables; these are separate prospective joins, not projection adjustments.

## NO at ATL — first individual review, 15 unique names, 34 main lines, 266 alt rows

Archived context NO -2.5, total 44.5, Mercedes-Benz Stadium. NO offense true PROE -1.4%, ATL -6.5%; archived team opponent zone rates ATL 70.5%, NO 73.0%; no individual CB assertion. NO original OL intact the last 3 games, official team report. Team scoring is not a player projection. Week 4 Atlanta played ahead and ran 35 times; Atlanta's exact score state has 16 non-QB rush chances within eight, 17 while up by at least eight; NO's Week 4 score sequence blocked. Prior matchup therefore not a directly transferable mean.

**Atlanta current state**: team confirmed Bijan Robinson (knee) and Drake London (concussion) cleared for Sunday after Week 16 absences; Jones expected second start following 31 attempts/196 yards last week. Historical QB environments differ. Current team depth lists Bijan/Khalil Herbert at RB, no Brian Robinson Jr. listed; Brian's prior game usage and archived RB2 label do not resolve current roster status. Check official roster/inactives and actual rotation rather than presume he will play. Team depth has London and Dotson as starting WRs, Zaccheaus ahead of Branch in the other WR row. Current depth not a snap/route guarantee.

| Player | Actionable football evidence | Pending |
|---|---|---|
| NO Spencer Rattler | W13–16 official passing: 24/114, 35/327, 35/241, 27/293 (attempts/yards). Stable QB ownership in W14–16, varying conversion and pass opportunity. | Pressure/individual pass protection and scenario volumes. |
| NO Chris Olave | W14–16 11,6,5 targets on 86/91/90% snaps; 146/104/79 yards. W13 7 targets/9 yards despite absent snap record. Named role stable, yard conversion volatile, W16 lower target pool. | Current alignment vs coverage, do not infer sustainable per-target explosion. |
| NO Jordyn Tyson | 2,5,5,10 targets W13–16; 73/69/73% snaps W14–16. W16 10/25 team targets and 86 yards, prior 26/38 yards W14/15. | Distinguish target earning from stable route access; one surge not new baseline. |
| NO Devaughn Vele | 5,4,0,2 targets W13–16, 86/91/81% snaps W14–16. W15 zero targets on high snap participation. | Route earning vs playing time, receiver competition. |
| NO Juwan Johnson | W14–16 8,10,1 targets; snap share 62/62/34%; W16 42 yards on one catch despite role decline. | TE deployment change reason/current snap role. |
| NO Travis Etienne Jr. | 10/18,13/26,14/32 official carries W14–16, 22/46/55 yards; snaps 59/43/48%. | Estime illness scenario and current carry split; no automatic full backfield allocation. |
| NO Audric Estime | 4/18,5/26,15/32 carries W14–16; W15 57 yards on 5; W16 79 on 15; last week 45% snaps. Official Friday questionable illness (LP), missed by no-designation archive. Alt-only. | Inactives, health, RB workload contingency. |
| NO Alvin Kamara | W14–16 snaps 5/22/6%; 0/4/2 carries, 1/2/1 targets. Friday full practice after rest, no tag. | Not a historical name-based promotion; consider Estime contingency only with role evidence. |
| ATL Daniel Jones | 31 attempts/196 yards in W16, all ATL attempts, 100% snaps; expected starter per team, resolves archive QB3/QB1 discrepancy. | Returning weapons, only one ATL start, no assumption of previous QB's efficiency. |
| ATL Bijan Robinson | W13–15 15/20,8/8,23/36 team official rushes, 18/31/68 rush yds; 11/4/3 targets; 86/72/55% snaps. Week 14 role share intact while team rush opportunity collapsed. W15 injury; W16 out. W4 vs NO 19/145 while ATL led. | Return workload, game state, offensive line. |
| ATL Brian Robinson Jr. | W15 11/36 rushes; W16 8/10 and 45% snaps as Bijan absent. | Return-driven role compression and current depth/roster conflict unresolved. |
| ATL Drake London | W13/14 11/12 targets, 88/126 yards, 89/94% snaps, W15 28% and 1 target with injury; W16 out. W4 vs NO 6 targets/96 yards. | Full practice cleared but new QB connection and current route deployment. |
| ATL Jahan Dotson | W14–16 4/7/7 targets, 93/94/98% snaps; W15/16 80/77 yds while London injured/absent. | Reconcile London return; still listed starter, no automatic last-two-week earning. |
| ATL Zachariah Branch | W13–16 5,5,4,5 targets; 55/59/58/76% snaps; W16 30 routes. | London return and Zaccheaus first-string slot depth, role compression. |
| ATL Kyle Pitts | 6/7/8/6 targets W13–16, 74/78/60/86% snaps; 44/28/57/36 yards. | LP archive, no final injury designation; target share with full receiving group and Jones. |

Current official evidence:
- https://www.atlantafalcons.com/news/falcons-injury-report-bijan-robinson-drake-london-cleared-to-play-vs-saints
- https://www.atlantafalcons.com/news/falcons-sign-qb-daniel-jones-active-roster
- https://www.atlantafalcons.com/team/depth-chart
- https://www.neworleanssaints.com/news/injury-report-atlanta-falcons-vs-new-orleans-saints-2026-nfl-week-17-friday
- https://www.neworleanssaints.com/news/new-orleans-saints-starting-offensive-line-showing-capabilities-health-intact
- https://fantasy-www.nfl.com/news/nfl-week-17-injury-report-2026-season
- https://media.nfl.com/content/dam/communications/football-communications/2026/capsules/Week%2017%20Capsules.pdf

Next: continue individual game reviews for remaining 11 games, with team injury and starter sources, opponent personnel, alignment/coverage and route-access evidence. No ranking until this is done and unresolved case flags retained. Refresh prices and weather, reconcile official inactives at the appropriate window. No arbitrary list cap or positional mean adjustments.
