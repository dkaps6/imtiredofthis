# W14 2026 SUN/MON — GPT phase-2 named-player football vetting
**Frozen checkpoint: Sun Dec 13 2026, ~09:57 ET; independent GPT lead; no wagers or odds credits used.**
This is **not** a final five-tier ticket card. The archived FD individual prices are from run `49117896197` ~8:50 ET; no genuine SGP payout quotes obtained. Official 1PM inactives publish ~11:30 ET. New injury reports are *pregame conditions*, not already-final INACTIVE.

## 1. Evidence and scope
- Full slate: 14 remaining matchups, **218 named players**, **500 FanDuel main player-market rows**, **3,792 FD alternate OVERs**. Filter `data/market_track_record/boards/2026_wk14.csv` by `source_run_id=49117896197` because old TNF rows share the file. Alts: `data/market_track_record/alt_props/2026_wk14_part2.csv`.
- Full same-run historical game logs through 2026 W13, PlayerForm, current Ourlads availability, team tendencies, and official Fri injury report retrieved from GitHub Actions run `49117896197`.
- Reconstructed Rule26: 646 of 3,742 matched FD alt OVER rungs passed *mechanically*; these are repeated rungs, NOT 646 vetted plays. Previous 218-player audit holds 33 initial high-priority player cases, 98 football-state holds, 74 with no passing alt, 13 availability holds. Phase 2 **expanded to 50 separately adjudicated priced player/rung cases for 49 unique players** (44 of the 50 are 1PM cases), not a fixed pool of eight.
- Last-week snap/route observations include source-specific Week12–13 stat/snap breakdowns, but **full same-week route shares are not verified for every player**; do not misrepresent all 218 as fully checked for routes.
- Frozen W13–W16 operator hard rules still apply; **Rule26 returns NOT_COVERED for UNDER**—do not silently recommend an UNDER based only on model magnitude. For plus-price OVERs rule requires model>=main, rung<=125% of mean; for price<=-150 requires player floor >=80% with >=5 games and >=4 last5, steady snap role. Never treat a passing check as an inferred positive EV. No QB rushing or WR/TE receptions, +500 caps, two non-lottery tickets/player.

## 2. Highest-football-quality early candidates (still conditional, not stake-certified)
| Named player, archived FD offer | Player-specific case | Why it can fail |
|---|---|---|
| **Harold Fannin Jr., CLE 40+ rec yards -122** | 8/12 season, 5/5 recent, 82% snaps and 9 targets W13 with new starter Shedeur; PRISM45.1 vs main40.5. Friday groin Q resolved/off final designation. | Atlanta high pressure and poor QB completion/drive sustainability; verify 11:30 active and unchanged offensive role. |
| **Cade Otton, TB 25+ rec yards -114** | 8/11 season, 3/5 recent; 83%/91% snaps W12/W13 with 8/4 targets and 60/58 rec yards. PRISM34.0 vs main24.5, BAL TE YPT allowed ~8.8. | 0 and 8 yard games on 1/3 targets, target fluctuation, Godwin Q creates personnel uncertainty. |
| **Bo Nix, DEN 200+ pass yards -128** | 7/12 season, 4/5 recent; last five222/237/225/169/258; PRISM241.4 vs main202.5. Plus-tier Rule26 passes. | One recent 169; Broncos pass volume only 27 attempts W13, DEN favored at NYJ; cannot call SAFE from 58% season floor. |
| **Emmett Johnson, KC 10+ rec yards -220** | 10/12 season, 4/5 recent; W13 **3/3 targets for 32 yards** despite just 1 carry, 42% snaps, ~69% of 3rd-down RB work. PRISM18.8 vs main15.5. | Chiefs can use Walker, TEs/WRs in quick passing; 42% snaps makes receiving floor nonautomatic. More coherent KC RB *passing* prop than Walker 2+ catches at -260. |

## 3. Credible but more vulnerable 1PM choices (investigate; not approved by default)
| Candidate | Prior evidence | Unresolved blocker |
|---|---|---|
| Drake London ATL 50+ rec **-158**, or separate 60+ **+100** | 10/12 50+, last5 4/5; 12/10/11 targets W10/12/13, 88 yards with Dalton W13; model61.3 vs main56.5. | CLE man43%, pressure40%, weather rain and 36.5 total; 60+ only upside, not SAFE. |
| Rome Odunze CHI 40+ rec **-210** | 11/12 and 5/5; seven targets W13; model56.6 vs main51.5. | 99%→72% snap change, MIA 18mph/gust31, CHI -16.5, Swift likely OUT might tilt run script. |
| Chase Brown CIN 3+ receptions **-260** | 10/12 and 4/5; recent 3/8/5/1/4 catches, targets 3/9/8/2/5. CIN pass lean65%, KC strong rush front. | Receptions depend on QB completion and Brown/Perine third downs; 1 catch W12; -260 needs72%. |
| Braelon Allen NYJ 30+ rush **-270** | 10/12 and 5/5; W12 13 carries/54 rush yards, 61% snaps (Breece Hall35%). | DEN difficult rush defense, Hall still active; 30 yards may be hard in losing script. |
| Pat Bryant DEN 30+ rec **-158** | 7/8 and 5/5; 7/8 targets and 59%/61% snaps W12/W13. | 115 W13 on **only 14 routes**, 8.2 yards/route: dramatic efficiency spike, crowded Waddle/Sutton hierarchy, NYJ limits WR volume. **Downgraded from initial top tier.** |
| Nico Collins HOU 50+ rec **-215** | 8/10 and 4/5; role83% snaps/7 targets W13, vs Washington leaky coverage. | **Both HOU starting offensive tackles OUT** vs WAS blitz42%; 15 yards on7 targets last week, PRISM47.3 BELOW main62.5. Not a SAFE anchor. |
| Derrick Henry BAL 50+ rush **-215** | 10/12 and 4/5, last five53/57/10/94/83, W12 20 carries. | Jacoby Brissett has increased pass volume, TB tough rush EPA; model52.7 below main60.5, role/efficiency vs opponent. |
| DeVonta Smith PHI 50+ rec **-280** | 6/7 and 4/5, targets 12/14/8 W11-13, Goedert OUT; PRISM70.0 vs69.5 main. | **Under Joe Milton W11–13** Smith41/200/60; 2/3 above50, price requires73.7%; QB pass yards141/331/155. No blind old-QB floor. |
| Caleb Douglas MIA 30+ rec **-300** | 8/9 and 5/5, targets last five8/8/10/9/6. | McCord 209/102/218/162 pass yards last4 and gust31mph, Ourlads WR3 vs PlayerForm WR1 role labeling. |
| Tony Pollard TEN 70+ rush **+100** | 7/12, last5 4/5, 37 carries/105 yards W13, model75 vs main66.5. | TEN +9.5 vs DET; pass-chasing script, tackle Dan Moore OUT. More MID/HIGH upside than stable floor. |
| Jacoby Brissett BAL 250+ passing **+104** | Current BAL starter verified; three current-team full starts 340/276/251, 49/37/27 attempts; TB Winfield OUT. | Model final245.4 slightly below rung and MC193.5 vs ML288.1 conflict; Bateman doubtful. Script-sensitive medium/upside only. |

## 4. Holds & rejections despite tempting numerical edges
- **Kenneth Walker KC 2+ receptions -260 HOLD:** 8/9 season and 5/5 recent, but returning W13 20 carries/3 targets, and Emmett Johnson played42% snaps / roughly69% third downs. The passing-down role is not Walker's monopoly. Do not stack both RBs uncritically.
- **Jahan Dotson ATL 10+ rec -245 HOLD:** official ATL Week12 inactives confirm hamstring absence; final pregame log last recorded productive week W10, no W13 stat row. Must verify routes after injury; 9/10 old floor could mislead.
- **Jonah Coleman DEN receiving HOLD:** W12 10 targets vs W13 **one target** after Harvey returned (25% snaps, 5 targets). Old rec floor cannot be carried forward; RB rushing role continues.
- **RJ Harvey DEN receiving HOLD:** 25% snaps, 5 targets on one post-injury game after five missed; not yet steady route share.
- **Kyle Monangai CHI UNDER 80.5 rushing NOT COVERED / NO BET:** model31.2 vs book80.5 is huge but **Swift reportedly unlikely, Monangai expected starter**; market prices new role, model may not. The Rule26 leg check has no measured UNDER pathway.
- **DET backfield NO PRE-INACTIVES BET:** Gibbs (ankle) reportedly unlikely, Vaki projected lead, Pacheco activated from IR; no confident snap allocation, Sewell also OUT.
- **Caleb Williams CHI 225+ pass -146 HOLD:** 7/9 and4/5 but MIA gust31mph, CHI favored16.5 and Swift likely OUT; pass attempts may fall.
- **Kyle McCord MIA 150+ pass -162 BLOCK:** only four meaningful 2026 starts, fails minus minimum 5 games; gust31mph.
- **Saints/Carolina passing-catcher floors HOLD:** Tyler Shough OUT, Rattler takes over; Panthers Waller Q and left tackle Ekwonu OUT; do not import old QB/TE roles.
- **Cleveland receiving depth:** KC Concepcion 20+ -330 had 84y on just3 targets W13; Jeudy 10+ -160 just2 targets W13; receiving target hierarchy changed with Sanders. Fannin is the clearer known-target player. Dylan Sampson rec3+ is explicit Judkins-OUT role change after only32% snaps W13.
- **Ravens Josh Cuevas 10+ rec -128:** depth TE3, recent just8 yards/3 targets; route participation unknown, HOLD even with 6/7 hits.
- **NYJ Mason Taylor 10+ rec -270:** 8/9 &5/5 but 2–5 targets and Geno 21/21/22 attempts recently against DEN 41% pressure; price demands73%.
- **IND Tyler Warren 40+ rec -108:** only5/10 and2/5, new QB Richardson with one substantial current-year passing game, HOLD. **Jonathan Taylor 2+ rec -360**: 11/12 but Richardson may run rather than check down, HOLD.
- **HOU Dalton Schultz 10+ rec -350:** 10/12,4/5 but 5y/2 targets W13, offensive tackles OUT; at -350 needs77.8%, HOLD.
- **ATL Bijan, TB Bucky, CAR Chuba, IND JT, DET Amon-Ra, CHI Monangai strong PRISM UNDER main-line gaps** are NOT automatically betting edges; prior predictive record for these specific mainline UNDERS is not established via frozen Rule26, and some reflect teammate role shifts.

## 5. Later kickoff provisional investigations
- **Khalil Shakir BUF 30+ rec -245, ADVANCE_LATE:** 10/12 and4/5, 64–70% recent snaps/6–7 targets, Josh Allen continuity; GB defense strong. SNF, no need in early tickets.
- **Ashton Jeanty LV 3+ catches -240, CONDITIONAL_LATE:** 12/12 and5/5, but new starting QB Fernando Mendoza, Bowers questionable. Need role/QB target transfer.
- **CMC SF 40+ rush -310, HOLD_LATE:** 10/12 and5/5, 13/15 carries W12/W13; LAR elite rush EPA -0.12 and PRISM51.7 below main55.5.
- **Isaiah Likely NYG 30+ rec -320, HOLD_LATE:** 10/12 and5/5, 11 W13 targets, SEA top passing defense; role and new Giants QB McCarthy context.
- **Brock Purdy SF 250+ passing -130, HOLD_LATE:** PRISM277 but player-specific MC236/ML237 BELOW250; 225+ at -245 fails MINUS floor. Do not use final mean alone.
- **Justin Herbert LAC 200+ pass -125, HOLD_LATE:** only4/11 and1/5 cleared despite model positive; not supported by player's current floor. 
- **MNF PIT @ JAX candidates restricted HIGH and LOTTERY under operator rule; no independent MNF analysis yet.**

## 6. What the next pregame gate actually decides
- Final 1PM inactives and changing teammates/role authority; next price check; rank every remaining candidate against whole slate rather than squeeze too many from one game.
- Written dossier and answer to every RED flag for each leg on actual constructed tickets.
- Real FanDuel combined SGP odds and tier payout floors, exposure/laddering checks. **No one has paid, no slips certified, no unsupported positive EV.**

**Sources:** [canonical GitHub full slate run](https://github.com/dkaps6/imtiredofthis/actions/runs/49117896197); [official Week14 injury report](https://www.nfl.com/news/nfl-week-14-injury-report-2026-season); [Week13 snap/routes](https://www.rotowire.com/football/article/nfl-box-score-breakdown-week-13-recap-usage-stats-150430); [Pat Bryant route spike](https://www.fantasypros.com/2026/12/beyond-the-waiver-wire-fantasy-football-moves-to-make-week-14-advice/); [Swift](https://www.cbssports.com/fantasy/football/news/bears-dandre-swift-not-expected-to-play-sunday/); [Gibbs](https://www.cbssports.com/fantasy/football/news/lions-jahmyr-gibbs-unlikely-to-play-sunday/); [Brissett current-team starts](https://www.baltimoreravens.com/team/players-roster/jacoby-brissett/); [Dotson injury](https://www.atlantafalcons.com/news/atlanta-falcons-week-12-inactives-vs-minnesota-vikings).
