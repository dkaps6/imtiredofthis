# Week 16 Thursday HOU @ PHI (8:15 PM ET Dec 24): status check, 6:55 PM ET

Data only. Labels: **OFFICIAL** = the club's final injury report (nflreadpy `load_injuries(2026)` week 16, which carries the NFL report); **INSIDER** = a named beat reporter; **REPORTED** = media without a named source; **NOT ON LIST** = absent from the final report. The game-day inactive lists (posted about 6:45 PM ET) were **not yet published by any searchable source at 6:55 PM ET**. ESPN, NFL.com, Yahoo and team sites are blocked from this session.

## Update 7:10 PM ET: inactives
- **Tank Dell (HOU WR): INACTIVE** (abdomen). OFFICIAL inactive list, as reported by CBS Sports ("Texans' Tank Dell: Inactive Thursday night"), NBC Sports ("Tank Dell (abdomen) leads Texans' TNF inactives") and PFT ("Tank Dell is inactive on Thursday night"). FanDuel pulled his props by 7:08 PM ET.
- **PHI inactives include Grant Calcaterra (TE) and Jonathan Jones (CB)** (Bleeding Green Nation headline). Neither is on the board. Full lists to follow at the 7:25 recheck.

## Settled items
| Player | Team | Status | Label | Source |
|---|---|---|---|---|
| Tanner McKee (QB) | PHI | **Starts** | OFFICIAL + REPORTED | Sirianni announced on 94WIP Tuesday; Joe Milton III **Out** (ankle, DNP all week) on the final report |
| Tank Dell (WR) | HOU | **Questionable** (abdomen), limited all week; **expected to play** | OFFICIAL + INSIDER | Final report; Aaron Wilson (NBC Houston) via NBC Sports, Dec 24 |
| Dallas Goedert (TE) | PHI | **No designation**, full participation | NOT ON LIST (cleared) | Final report |
| Jawhar Jordan (RB) | HOU | **Practice squad**; no signing to the 53-man roster found | REPORTED (absence) | Searches at 6:55 PM ET; nflverse week-16 roster DEV. His offers stay quarantined. |

## Everyone else on the final report (skill players marked *)
**HOU Out:** Marlin Klein* (TE, concussion), Ed Ingram (G, ankle), Henry To'oTo'o (LB, hand), Tommy Togiai (DT, hip).
**HOU Questionable:** Tank Dell* (above).
**PHI Out:** Saquon Barkley* (RB, neck; reported done for the season), Joe Milton III* (QB, ankle), Will Shipley* (RB, abdomen), Darius Cooper* (WR, knee), Riq Woolen (CB, quadricep), Byron Young (DT, pectoral).
**PHI Questionable:** Jalen Carter (DT, neck, DNP), Jonathan Jones (CB, ankle), Kelee Ringo (CB, hamstring).
**Practised limited, no designation:** Eli Stowers* (TE), Landon Dickerson (G), Drew Kendall (C), Nolan Smith (LB).
**Board players not on the report:** Stroud, Collins, Harrison Jr., Hutchinson, Schultz, Marks (HOU); Bigsby, Dillon, Smith, Moore, Lemon (PHI).

## Dossier RED flags (data/research/dossiers/wk16_2026_HOU_at_PHI_flags_v1.csv)
- Tanner McKee, 13% of snaps last game: he was the backup then; he starts tonight.
- Dallas Goedert, first game back (15% of snaps last game): full practice, no designation.
- Eli Stowers / Zach Ertz, less work with Goedert back: Stowers limited in practice, no designation; Ertz not on the report.
- Tank Dell, questionable: see above.
- Marvin Harrison Jr., 52% of snaps last game vs 66% before: not on the injury report; cause not resolved here (UNRESOLVED_CONTEXT).

## Weather (NWS, Lincoln Financial Field, updated 5:56 PM ET)
Rain all game: 99% at 8 PM, 99% at 9, 98% at 10, 94% at 11. Temperature 59 to 51 F. Wind W 10 mph, then NW 15 mph; gusts to 24 mph in the game window. File: data/research/weather/wk16_2026_thu_nws.csv.

## Sources
- nflreadpy load_injuries(2026), week 16 (final report)
- Inquirer: McKee to start, Sirianni announces (Dec 22)
- NBC Sports: "Wilson: Tank Dell (abdomen) expected to play" (Dec 24)
- Lindy's Sports / Yahoo: Eagles vs. Texans injury report (Barkley done for the year)
- NWS hourly forecast via research-game-weather-nws-v1 run 51689296891
