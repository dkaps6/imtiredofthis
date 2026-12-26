# Week 16 Christmas Day: status checks

Data only. Labels: **OFFICIAL** = the club's game-day inactive list or final injury report; **INSIDER** = a named beat reporter; **REPORTED** = media without a named source; **NOT ON LIST** = absent from the final injury report.

## GB @ CHI (1:00 PM ET), checked 11:45 AM ET

### Inactives (official)
- **GB:** CB Brandon Cisse, RB Kaleb Johnson, CB Kamal Hadden, OL Jager Burton, OL Donovan Jennings, OL Travis Glover. OFFICIAL (packers.com). DT Warren Brinson is active after coming off injured reserve.
- **CHI:** LB Buddy Johnson (hamstring), CB Kyler Gordon (hamstring), CB Clark Phillips (knee). OFFICIAL, as published by the Chicago Sun-Times. S Dillon Thieneman is active after clearing concussion protocol.

### Settled items
| Player | Team | Status | Label | Source |
|---|---|---|---|---|
| Colston Loveland (TE) | CHI | **Active**, back from a knee injury (missed 3 games); no designation | OFFICIAL | not on the inactive list; Bears announced Thursday he will play (ESPN, NBC Chicago) |
| Zavier Scott (RB) | CHI | **Not playing**: still on injured reserve, not activated | REPORTED + nflverse RES week 16 | reports say the Bears did not activate him; not on the board |
| Tucker Kraft (TE) | GB | **Not playing**: injured reserve | nflverse RES week 16 | not on the board |
| Kaleb Johnson (RB) | GB | **Inactive** | OFFICIAL | no FanDuel line |

- **Players with FanDuel lines who are inactive: none.** All 18 are active: Love, Jacobs, Brooks, Watson, Golden, Melton, Savion Williams, Redman and Jonnu Smith (GB); Caleb Williams, Swift, Monangai, Odunze, Burden III, Raymond, Zavion Thomas, Loveland and Roush (CHI).
- Dossier RED flags: Loveland's 9% of snaps last game was before his injury absence (first game back); Roush's flag (less work with Loveland back) applies. The Brooks and Monangai snap drops are unexplained by the injury news (UNRESOLVED_CONTEXT).
- Weather (NWS): Soldier Field 30 to 34 F, sunny, wind WSW 20 mph, gusts to 30 mph.

### Sources
- packers.com: "Packers-Bears Week 16 inactives, Dec. 25, 2026"
- Chicago Sun-Times: "Bears-Packers inactives: Secondary looking relatively solid for Christmas Day game"
- ESPN: "Bears' Colston Loveland set to return Christmas Day vs. Packers"; NBC Chicago Bears injury report
- nflreadpy load_rosters_weekly(2026) week 16 (Scott and Kraft RES)

## BUF @ DEN (4:30 PM ET), checked 3:15 PM ET

### Inactives (official)
Checked 3:45 PM ET.
- **BUF (6):** WR Skyler Bell, S Jalon Kilgore, OLB Mike Danna, OL Jude Bowry, TE Keleki Latu (thumb), DL Landon Jackson (concussion). OFFICIAL (buffalobills.com, Buffalo Rumblings). **Greg Rousseau is active** (Yahoo/PFT: "Greg Rousseau is active for the Bills against the Broncos").
- **DEN:** LB Alex Singleton, LB Jonathon Cooper, QB Sam Ehlinger, OL Kage Casey, TE Dallen Bentley, DT Tyler Onyedim. OFFICIAL (Yahoo: "Broncos vs. Bills gameday inactives for Week 16"). The tweet in CBS Sports' live blog adds **S Taylor Rapp** as a seventh name; the sources conflict on Rapp. **Mike McGlinchey and Malcolm Roach are active** (on neither list; reported "good to go").
- **Players with FanDuel lines who are inactive: none.** All 18 are active.

### Final injury report (OFFICIAL, nflreadpy load_injuries 2026 week 16)
- **BUF Out:** TE Keleki Latu (thumb), DT Greg Gaines (ankle), DE Landon Jackson (concussion), DE Zane Durant (neck). **Questionable:** OLB Greg Rousseau (knee, limited).
- **DEN Out:** LB Alex Singleton (ankle), LB Jonathon Cooper (ankle). **Questionable:** OT Mike McGlinchey (ankle; full practice Thursday), DT Malcolm Roach (illness). Denver elevated two practice-squad players in their place (Yahoo).
- **Players with FanDuel lines:** none of the 18 is on the injury report (NOT ON LIST): Allen, Cook, Ray Davis, Ty Johnson, DJ Moore, Shakir, Keon Coleman, Kincaid and Knox (BUF); Nix, Jonah Coleman, Harvey, Sutton, Waddle, Franklin, Bryant, Engram and Trautman (DEN). Yahoo's game-day 53-man roster lists Jonah Coleman and Trautman.
- **Dossier RED flags:** the snap drops for DJ Moore (56% vs 70%), Shakir (57% vs 71%), Shavers (26% vs 43%), Jonah Coleman (46% vs 56%) and Trautman (48% vs 59%) are **not explained** by the injury report or the news found (UNRESOLVED_CONTEXT).
- **Weather (NWS):** Denver 47 to 54 F, partly sunny, wind under 10 mph.

### Sources
- nflreadpy load_injuries(2026) week 16
- Yahoo Sports: "Broncos' 53-man roster for Friday's game vs. Bills"
- Buffalo Rumblings: Bills and Broncos injury report (Rousseau questionable, illness hits Denver)
- Sports Betting Dime: Bills vs Broncos final injury reports
- buffalobills.com: "Buffalo Bills inactives vs. Broncos"; Buffalo Rumblings: "Buffalo Bills Week 16 inactives at the Denver Broncos"
- Yahoo Sports: "Broncos vs. Bills gameday inactives for Week 16"; CBS Sports live blog

## LAR @ SEA (8:15 PM ET), checked 6:58 PM ET

### Inactives (official)
Checked 7:27 PM ET.
- **LA:** WR Davante Adams (hamstring), LB Omar Speights (knee), QB Ty Simpson (emergency third QB), DE Larrell Murchison, OLB Desjuan Johnson, S Maximus Pulley, WR Brennan Presley. OFFICIAL (therams.com). **Myles Garrett is active.**
- **SEA (7):** RB Zach Charbonnet (concussion), CB Josh Jobe (knee), **WR Irvin Charles (ribs)**, QB Nick Mullens (emergency third QB), OL Bobby Hart, OL Chase Lundt, DT Deven Eastern. OFFICIAL (seahawks.com; NBC Sports; Field Gulls).
- **Players with FanDuel lines who are inactive: none.** All 17 are active.
- **Joe Mixon (SEA RB): REPORTED, unconfirmed.** The headline of Yahoo's live-updates page says "Joe Mixon to start". nflverse has him on Seattle's practice squad (DEV) for weeks 14 to 16, so he would need an elevation; Macdonald said earlier in the week there were "chances" of a debut. He has **no FanDuel line** on this morning's board, and Emanuel Wilson was reported as the lead back. Not confirmed by the team or a named reporter.

### Final injury report (OFFICIAL, nflreadpy load_injuries 2026 week 16)
- **LA Out:** WR Davante Adams (hamstring; on injured reserve and not activated, nflverse RES), LB Omar Speights (knee). **Questionable:** OLB Myles Garrett (knee, limited; reported likely to play).
- **SEA Out:** RB Zach Charbonnet (concussion), CB Josh Jobe (knee), CB Julian Neal (hamstring, IR). **Questionable:** WR Irvin Charles (ribs, limited; special teamer).
- **Puka Nacua (LA WR):** on injured reserve (nflverse RES week 16); not playing, not on the board.
- **Players with FanDuel lines:** none of the 17 is on the injury report (NOT ON LIST): Stafford, Kyren Williams, Corum, Mumpfield, Atwell, Xavier Smith, CJ Daniels, Higbee, Parkinson and Klare (LAR); Darnold, Emanuel Wilson, Smith-Njigba, Kupp, Shaheed, Horton and Barner (SEA). Reports name Emanuel Wilson the lead back with Charbonnet out.
- **Dossier RED flags:** the snap drops for Kyren Williams (42% vs 59%), Tutu Atwell (15% vs 24%) and Xavier Smith (10% vs 35%) are not explained by the injury report or the news found (UNRESOLVED_CONTEXT). With Adams and Nacua out, reports say Konata Mumpfield may be the top receiver.
- **Weather (NWS):** Lumen Field 42 to 46 F, dry, wind 5 mph.

### Sources
- nflreadpy load_injuries(2026) and load_rosters_weekly(2026), week 16
- ESPN: "Rams rule star WR Davante Adams out for Christmas showdown vs. Seahawks"; "Seahawks rule out RB Charbonnet, CB Jobe for Christmas game against Rams"
- therams.com and seahawks.com Week 16 injury reports
- Yahoo Sports: Rams vs. Seahawks Christmas Day preview; Yahoo live updates ("Joe Mixon to start")
- therams.com: "Omar Speights and Larrell Murchison among Rams' inactives for Week 16 at Seahawks"; seahawks.com: "Seahawks vs. Rams Week 16 Inactives"; NBC Sports: "Zach Charbonnet (concussion) leads inactives vs. Rams"
- Heavy: "Seahawks HC Mike Macdonald Gives Telling Joe Mixon Update Before Rams Game"
