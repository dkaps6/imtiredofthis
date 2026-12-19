# PRISM Week 15 Saturday pre-inactives player audit — 2026-12-19

**Status: PROVISIONAL.** This is a pregame operator ledger, not a new model, new betting rules, certified card, or guarantee of profit. No paid refresh, no tickets or wagers. User asked to evaluate the Saturday two-game slate using Week 14's player-first approach. Exact FanDuel prices are archived morning quotes, not current live quotes. Official inactive confirmations and reprice are mandatory before final lock.

## Intake
- Full Slate source run 50500956145; archive commit 69939c34a78bd4fba8df050c4546dbcae750b098.
- Saturday archive: `data/market_track_record/alt_props/2026_wk15_sat.csv`, `2026_wk15_sat_edges.csv`; main `data/market_track_record/boards/2026_wk15.csv` filtered to run and two event IDs; game odds `data/market_track_record/game_odds/2026_wk15_part2.csv`.
- SEA@PHI 5:00 ET (SEA -11.5, total 39.5); CHI@BUF 8:20 ET (BUF -3.5, total 55.5). Odds pull 09:51 ET, board archive 09:53 ET.
- 154 FanDuel main-side rows = 77 player-markets; 551 FanDuel alternate over quotes; 33 main-priced players + 1 alt-only player Zach Ertz = 34. Exactly 234 alt rows have unavailable generic clearance. Do not interpret alt-edge table generic ladder estimates as calibrated individual simulations. Model projection, rung cushion, own-record rate, and nominal break-even are distinct. No inferred true EV on alts.
- PlayerForm current roles, opportunity shares, archive availability and public early-week injury/participation reports inspected. Some roster role labels (e.g. Caleb Williams QB2) conflict with direct starter authority; official team preview confirms Williams starts. Do not treat all blank stat logs as DNP or assume all blank participation as zero; incomplete denominator cases remain conditional. All 34 priced names accounted for below. Unpriced depth players considered as role/competition context, not invented markets.

## Ranked provisional advancement board
Ordered by football case, role evidence, frozen price-band eligibility, cushion, and price. All must clear official inactive/current price and documentary review. No automatic quota or ticket assembly. Historical hit frequencies are descriptive, not calibrated probabilities.

| Rank | Player/team | Exact archived selection | Main | PRISM | Price | BE | Past / last 5 | Status |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | Rome Odunze CHI @ BUF | 40+ rec yd (O39.5) | 62.5 | 48.3 | -340 | 77.3% | 12/13; 5/5 | ADVANCE |
| 2 | James Cook BUF vs CHI | 70+ rush yd (O69.5) | 90.5 | 77.5 | -290 | 74.4% | 11/13; 4/5 | ADVANCE |
| 3 | Caleb Williams CHI @ BUF | 200+ pass yd (O199.5) | 248.5 | 247.5 | -400 | 80.0% | 8/10; 4/5 | ADVANCE |
| 4 | Luther Burden III CHI @ BUF | 30+ rec yd (O29.5) | 58.5 | 40.1 | -550 | 84.6% | 12/13; 4/5 | ADVANCE, PRICE CAUTION |
| 5 | Khalil Shakir BUF vs CHI | 30+ rec yd (O29.5) | 56.5 | 54.7 | -470 | 82.5% | 11/13; 4/5 | ADVANCE, PRICE CAUTION |
| 6 | Makai Lemon PHI vs SEA | O26.5 rec yd MAIN | 26.5 | 32.6 | -113 | 53.1% | 8/13; 3/5 | HOLD, matchup/QB |
| 7 | Zach Charbonnet SEA @ PHI | 50+ rush yd (O49.5) | 70.5 | 43.4 | -390 | 79.6% | 5/6; 5/5 | HOLD, knee and model conflict |
| 8 | DeVonta Smith PHI vs SEA | 40+ rec yd (O39.5) | 59.5 | 69.5 | -300 | 75.0% | 7/8; 4/5 | HOLD, Seattle coverage/QB |

### Individual reasons and downside
- Odunze: last five 63/129/87/45/60; W14 88% snaps (prior 72/99/92), 6 targets; season 19% target share. Healthy Williams, high total, reduced TE options, BUF 19th pass defense and vulnerable outside CB according to matchup analysis. 40+ comfortably under model though model under main. 50+ -210 has only 8/13 and cannot meet frozen minus floor. Risk: Buffalo weather gusts, CHI run-heavy in lead, concentration of passes to Burden. Not a main-line under merely because model leans under.
- Cook: last five rush 96/53/117/89/157; snap shares 60/66/62/53, well-established role with 63% season rushing share. BUF #2 rushing attack vs CHI #12 run defense; competitive spread supports sustained use, not guaranteed lead. 70+ beneath model, 80+ -182 fails season 80% floor; 90.5 under conflicts with player outcomes and known RB opportunity budget issue. Actual 70+ history margin 10.3 percentage points vs price; not EV. Risk: Allen takes carries, CHI competitive defense, BUF passing script, 53-yard game vs NE.
- Williams: last five 222/234/345/181/279; injury exit week 2 (138) kept in raw wager record; nine full starts 8/9 at 200, not a new denominator for rule 26. 181 came on 23 attempts in win. Buffalo gives up 225.7 net team pass yards per game; Chicago two young receivers and thinner TE group. Main 248.5 is close to model and no clean over lean. Price already demands 80%; weather and rush volume are downside.
- Burden: last five 61/35/44/10/97; 77/52/80/59 snap shares, W14 5 targets. More 11-personnel given TE injuries supports role; low 10-yard game must remain in denominator. 40+ -290 only 10/13 and 3/5 (not qualify). 30+ historical margin modest vs expensive quote; monitor. Do not stack correlated CHI passes blindly.
- Shakir: last five 68/90/33/101/26; 80/70/64/81 snap shares, 9 targets W14; slot volume and high total, but CHI coverage quality and QB low volume in some games. 30+ 11/13 only modest margin at -470; 25+ -700 12/13 is even more expensive though cushioned. 40+ -250 fails floor. Avoid fabricating current odds or EV.
- Lemon: 87/94/87/83 snaps; W14 5 targets, 47 yd. Last five 47/21/51/3/61. Cooper and Goedert out, likely more routes/short-area opportunity against a defense that may shade Smith. 26.5 main over is 59.25% nominal PRISM simulation vs 53.05% break-even, model EV about +11.7% if calibrated, NOT established edge. 25+ -136 has same historical clearance and worse price; not worth blindly buying tiny cushion. Seattle top pass defense, Milton efficiency and low team play volume are major reasons to HOLD.
- Charbonnet: 69/57/63/72 snaps; last five rushing 65/111/58/94/77; knee questionable, coach expects play. SEA large favorite, PHI #28 rush yards allowed, RT Lucas returning. 50+ exceeds PRISM projection (known RB allocation limitations not blanket permission to contradict model). Monitor official active, workload, updated price; Wilson workload would change significantly if limited/out. Historical floor passes raw but no clearance while uncertain. Main under 70.5 projected 90% yet 3/6 actual under, lead-back script counterargument. Don't take both.
- Smith: 76/87/73/81 snaps, 35% season target share in PlayerForm, seven of eight games at least 40 yards, but W14 shutout: 4 targets, 0 catches and starter pulled after 35 of 46 offensive snaps; double/cloud coverages, not a DNP. Cooper and Goedert absent further concentrate attention. Seattle #1 pass defense, Milton uncertain; not a clean floor despite 69.5 model. Final status HOLD unless new matchup/price evidence.

## All priced players: individual dispositions
| Team | Player | Main model / line (key market) | Disposition and reason |
|---|---|---|---|
| SEA | Sam Darnold | pass 225.7/210.5 | HOLD main O210.5 -113 (model 61.95%); 14 attempts/137 vs DAL, 18/234 vs NYG; wide spread/run-defense mismatch can choke attempts. 175+ -300 fails floor. Recent starter restored following Lock injury; don't call this safe. |
| SEA | Jaxon Smith-Njigba | rec 87.0/102.5 | PASS pricing: 1,548 yards /13, 37% target share, recent 32-yard DAL game was 3 targets on 14 team throws; PHI CB injuries strengthen but -11.5 script resembles DAL. 70+ -420 only 3/5; 50+ -1400 12/13, 4/5, BE93.3%; no value shown. Under 102.5 disagrees with established production. |
| SEA | Zach Charbonnet | rush 43.4/70.5 | HOLD flagged knee; see ranked board. |
| SEA | Emanuel Wilson | rush 39.3/37.5 | HOLD injury dependency only. Prior starting history inflated compared with current 27/32% snaps, last two 72/87 on 10/14 carries, large-favorite script helps but 25+ -250 fails raw floor and backup role. Role-change only if Charbonnet status changes. |
| SEA | AJ Barner | rec 25.1/19.5 | PASS: 10+ -330 11/13, 4/5 but role 75/90/100/84, latest 75 < 0.85*91.3=77.6; 2 targets W14. O19.5 4/13 despite model. |
| SEA | Cooper Kupp | rec 20.2/16.5 | PASS: 10+ -230 11/13, 4/5 but 47/37/81/61 snaps, latest 47 < 0.85*59.7=50.7; 1 target W14. |
| SEA | Rashid Shaheed | rec 21.9/17.5 | PASS: 17/22/0/8/1 recent recorded yards; unstable opportunities, ankle report cleared; 10+ not floor. |
| SEA | Tory Horton | rec 15.5/0.5 | PASS: return after multiple missing games; 27% snaps, zero targets/production W14; extreme model gap misleading. |
| PHI | Joe Milton | pass 182.0/167.5 | PASS: last 69/155/331/141/169, pulled late W14, Seattle #1 pass D and protection issues, 125+ -360 4/5 but one outlier and price ~78.3%. |
| PHI | DeVonta Smith | rec 69.5/59.5 | HOLD 40+ as above, no automatic removal of W14 zero. |
| PHI | Makai Lemon | rec 32.6/26.5 | HOLD main as above. |
| PHI | Saquon Barkley | rush 42.6/44.5 | PASS: 43/100/7/75/22 recent, W12 17% snaps, 59% W14, role and usage volatile, Seattle #3 rush D. 30+ fails season floor. Receiving low line not necessarily a floor. |
| PHI | Tank Bigsby | rush 23.3/9.5 | PASS: returned IR W14, 11 of 46 snaps mostly mop-up, 2 carries for 5; large modeled discrepancy not reliable. |
| PHI | Elijah Moore | rec 15.1/10.5 | PASS: 39% snaps W14, 0 targets, Cooper out may change role but no established receiving floor. |
| PHI | Eli Stowers | rec 17.0/13.5 | PASS: 37/23% recent snaps and shared TE usage, 0/17/0/53/0 recorded yards; no stable role. |
| PHI | Zach Ertz | alt only | PASS: absence of main-line model prevents certification of near-main rule; 5 catches/30 on W14 but four came in late mop-up with backup QB, 33% snaps, shared TE role. |
| CHI | Caleb Williams | pass 247.5/248.5 | ADVANCE 200+ as above. Starting authority team preview overrides PlayerForm QB2 label. |
| CHI | Rome Odunze | rec 48.3/62.5 | ADVANCE 40+ as above. |
| CHI | Luther Burden III | rec 40.1/58.5 | ADVANCE 30+ as above. |
| CHI | D'Andre Swift | rush 41.5/46.5 | HOLD-return: 30+ -350 12/12 (5/5), but prior 47/49/46% snap shares fail >=50% steady role; back from knee after missing W14, Monangai healthy. No silent exception. |
| CHI | Kyle Monangai | rush 39.3/38.5 | PASS: 82% snaps/21 carries W14 with Swift out, 38/36/38 prior; Swift expected back. 15+ -1100 historical 8/8 but steep price and role decline. |
| CHI | Kalif Raymond | rec 25.7/27.5 | PASS: 48/45/56/69 snaps; W14 7 targets, 55 yards, but 8/20/14/32 prior; unreliable role after personnel reconfiguration. |
| CHI | Sam Roush | rec 19.2/22.5 | HOLD role watch: Loveland out, Kmet IR, 93/78/91/46 snaps, just 1 target W14, role is partly blocking; 10+ -440 fails raw 80% floor, main over not model-backed. |
| CHI | Zavion Thomas | rec 16.0/8.5 | PASS: 28% snaps W14, no catch, prior variable, low threshold misleading. |
| BUF | Josh Allen | pass 256.2/252.5 | PASS price: model fair main O 49.94% vs 53.05% BE, recent 256/217/81/304/196; 200+ -470 only 3/5 despite season 11/13; 175+ -1200 12/13 exactly BE. No QB rush. |
| BUF | James Cook | rush 77.5/90.5 | ADVANCE 70+ as above; main under not validated. |
| BUF | Khalil Shakir | rec 54.7/56.5 | ADVANCE 30+ as above. |
| BUF | DJ Moore | rec 46.6/60.5 | PASS main/alt: limited practice, W14 74% snaps and 8 targets, big 98 yd but volatile 35/15/91/90. 40+ -310 not floor; model under not enough given revenge/active role. |
| BUF | Dalton Kincaid | rec 40.8/39.5 | PASS price: 62/61/38% snap return from injury; 25+ -290 9/12, no 80% floor, main model fair over <50%. 10+ -1600 demands 94.1% vs 10/12. |
| BUF | Keon Coleman | rec 27.0/17.5 | PASS: role fluctuates (78%, missed W13, 49%,81%), W14 4 targets/15 yd, six most recent 15/0/17/11/17/4; model over 69.3% main nominal unsupported by recent usage. |
| BUF | Dawson Knox | rec 17.7/9.5 | PASS: 5+ -235 11/13,4/5 but 49/66/71/60 snaps; latest 49 < 0.85*65.7=55.8, Kincaid returning. |
| BUF | Ty Johnson | rec 17.1/14.5 | PASS: 31/28/28/36 snaps, only 1 target W14, zero receiving yards; receptions apparent 11/11 excludes possible participation zeros. No role clearance. |
| BUF | Ray Davis | rush 10.4/2.5 | PASS: 8/3/10/12% snaps and one carry W14; simulated 87% over not credible as standalone evidence for 2.5. |
| BUF | Tyrell Shavers | rec 16.1/5.5 | PASS: 28% snaps W14 down from 62%, one target; incomplete 2026 participation denominator and limited role. |

## Sources (retrieved pregame, Dec 19)
- Official NFL logs for named players: https://www.nfl.com/players/ ; official team roster game logs also used. Raw recorded-stat floors are not silently promoted where active snaps are unresolved.
- Official team injury reports: https://www.seahawks.com/news/week-15-injury-report-seahawks-at-eagles ; https://www.philadelphiaeagles.com/news/seahawks-vs-eagles-injury-report-2026-week-15 ; https://www.buffalobills.com/news/buffalo-bills-injury-report-vs-bears-week-15 ; https://www.chicagobears.com/news/injury-update-4-players-out-for-saturday-night-s-game-in-buffalo
- Matchup official: https://www.chicagobears.com/news/game-preview-bears-at-bills-2026-week-15 ; https://www.buffalobills.com/news/top-storylines-for-bills-vs-bears-week-15 ; https://www.philadelphiaeagles.com/news/game-preview-vs-seahawks-six-storylines-to-follow-eagles-nfl-week-15-2026-jaxon-smith-njigba-jsn-devonta-smith-joe-milton-sam-darnold ; https://media.nfl.com/content/dam/communications/football-communications/2026/capsules/Week%2015%20Capsules.pdf
- Recent roles: https://www.gwttkb.com/snap-counts/chicago-bears.html ; https://www.gwttkb.com/snap-counts/buffalo-bills.html ; https://www.gwttkb.com/snap-counts/seattle-seahawks.html ; https://www.gwttkb.com/snap-counts/philadelphia-eagles.html ; https://balladex.com/nfl/snap-counts/2026/week-14
- Anomaly: https://www.phillyvoice.com/game-ball-three-stars-and-snap-count-analysis-week-14-eagles-vs-colts/ ; https://www.chicagobears.com/news/game-recap-bears-fall-to-1-1-with-loss-to-vikings ; https://www.reuters.com/sports/nfl/led-by-zach-charbonnet-seahawks-run-208-yards-rout-cowboys--flm-2026-12-08/ ; https://www.rotowire.com/football/headlines/kyle-monangai-news-set-to-move-into-secondary-role-in-week-15-653736
- Weather pregame https://mysportsweather.com/nfl ; low temps but modest wind, Buffalo possible higher gusts and flurries, recheck near kickoff.
- Model role rule code `scripts/research/leg_checks_v1.py`: non-QB last 3 snap average >=.50 and latest >=.85 x prior 3 mean. Actual simulator and validator haven't run here; our dossier/review uses retrieved participation snapshots, not a claim of completed repository validator. Current rules frozen through Week 16, no changes to rules or model.

## Resume
Recheck official inactives before first kickoff (3:30 ET target), Charbonnet's active/workload and SEA OL/PHI DB status; then Buffalo weather, Swift and coverage personnel before 8:20. Reprice exact candidate rungs using user-supplied FanDuel screen if needed, never invent a quote or pay for refresh without permission. Document any new HOLD/PASS/ADVANCE and grade frozen selections (including holds separately) postgame. No early-game play is fully certified at this checkpoint.
