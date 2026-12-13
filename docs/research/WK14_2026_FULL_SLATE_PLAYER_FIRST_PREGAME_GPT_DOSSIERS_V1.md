# PRISM Week 14 Sunday/Monday — GPT player-first pregame dossier shortlist V1
**Authored December 13, 2026, ~9:35 AM ET, pre-kickoff, conditional research.** Independent GPT lead. Do **not** mistake this for a five-tier betting card or a final authorization to place wagers. Hard user decision cutoff **12:45 PM ET** for 1 PM ET kickoffs. One-time automated official-inactives follow-up set for 11:45 AM ET. No new OddsAPI credits spent; no picks or model changed.

## Source discipline / rules
- Only **FanDuel** prices from 2026-W14 **paid run 49117896197**, archived on `main` at ~8:50–8:58 AM ET: `data/market_track_record/boards/2026_wk14.csv` filtered `source_run_id=49117896197`, and `data/market_track_record/alt_props/2026_wk14_part2.csv`. 14 Sunday/Monday games, 500 main player/market lines, 3792 FD alt OVER offers. Captured prices may move; no real SGP combination quotes have been supplied.
- Production `player_game_logs.csv` and `player_form.csv` recovered from GitHub Actions artifact for **run 49117896197** (data through completed Week 13). Current `roles_ourlads_active_v1.csv`, `current_player_availability.csv`, `injuries.csv`, `team_form.csv`, `wk14_2026_sun_nws.csv` same artifact. Exact original artifact is GitHub Actions run `49117896197`.
- **Actual weekly snap evidence** from `https://footballstatlab.com/snap-counts/week-12` and `https://footballstatlab.com/snap-counts/week-13`; outside source, cannot claim full route participation which is NOT in our production log. Official Friday injury status from `https://www.nfl.com/news/nfl-week-14-injury-report-2026-season`. All opponent scheme measurements below are from source `data/team_form.csv` and describe 2026 prior-to-W14 team tendencies, not confirmed future performance.
- Five frozen W13-W16 operator rule tiers, no QB rushing, no WR/TE receptions, no anytime TD, no individually priced overs > +500, no unverified/zero-role players; Rule26 reconstructed screening is necessary not sufficient; Rule23 negative historical leg-type ROI shown as caution only. Individual-game snap/route/health and opponent role always checked. This is **not** proof of positive EV; proprietary PRISM fair probabilities are not proven calibrated.

## PRIORITY candidate dossiers — 1 PM ET kickoffs (not yet approved)
**Priority means plausible at archived price, must still pass official inactives, current-role recheck, real FanDuel price and full card validator.**

### 1. Kenneth Walker III (KC @ CIN) — 2+ RECEPTIONS, FanDuel −260
- PRISM 2.3 receptions vs FD 2.5 main. **8/9 played this season; last-five 5/5** at 2+. W6–W9 receptions 2/4/4/4; after a three-game absence W13 **3 catches on 3 targets, 20 carries**. W13 **47/76 offensive snaps =62%**, 77% of RB carries. Real resumed role, unlike an inactive veteran. Rule26 minus floor mechanically PASS. −260 needs **72.2%** win rate to break even, not 88.9% certainty.
- Football: Chiefs' passing QB continuity, an experienced passing back whose targets are predominantly low air-yardage checkdowns. Bengals' 2026 RB-target opponent efficiency ~5.5 yards/target and defense 37% pressure; game total 48.5, narrow KC favorite. Recent returns support 2 catches, not 20+ rushing automatically.
- Risks: W13 return after missed W10-12; **Emmett Johnson remained 42% of offensive snaps**, so Walker is not monopolizing passing-down work. Snap/route usage versus target count is uncertain. Avoid modeling same-team receiving legs as independent.

### 2. Pat Bryant (DEN @ NYJ) — 30+ RECEIVING YARDS, FanDuel −158
- PRISM 34.2 vs FD main34.5 (**model lightly under main**), threshold floor 30+ **7/8 played, recent5/5** (47,56,32,42,115). W12 **59% snaps, 7 targets**; W13 **61% snaps, 8 targets**, 115 yards. Current Ourlads WR2 vs PlayerForm WR3 is a role-label disagreement but the continuous actual participation/target growth supports a material offensive role; not a fabricated OUT.
- Football: consistent short/intermediate role, Jets season WR ypt allowed ~7.3, pressure35.1%, game DEN -2.5/total43.5. −158 BE **61.2%**; season sample is small. Rule26 minus floor PASS.
- Risks: Week13's 115 yards is an efficiency outlier; WR volume might retrace toward ~3–5 targets, and the 59–61% snap share is not a full-time every-down role. Track Sutton/Waddle/Mims personnel. No assertion of +EV.

### 3. Harold Fannin Jr. (CLE vs ATL) — 40+ RECEIVING YARDS, FanDuel −122
- PRISM 45.1 vs FD main40.5; threshold 40+ **8/12, 5/5 recent** (154,42,91,52,61). W12 **85% snaps, 7 targets**; W13 **82% snaps, 9 targets (45% of CLE targets)**, receiving61. With Shedeur Sanders' new QB involvement he retained a major offensive role in W13, not merely a season-average illusion. Rule26 PLUS model agreement PASS, as −122 lies within −149..+500. −122 BE **54.95%**.
- Football: Cleveland missing lead RB Quinshon Judkins, potentially more designed passes/checkdowns to primary TE. ATL 2026 TE ypt allowed7.3, pressure41.2%. Under the QB rotation, short-yardage TE targets are plausible.
- Risks: CLE outdoor forecast **50°F, light rain likely, wind12mph gust21**; Shedeur's completion/accuracy/volume not proven stable, ATL generates pressure; Fannin had a groin listing earlier in the week but no final questionable designation in Friday list. Confirm actual current health and usage. NOT a sure thing just because of target share.

### 4. Nico Collins (HOU @ WAS) — 50+ RECEIVING YARDS, FanDuel −215
- PRISM 47.3 **under FD main62.5**; down-rung50+ cleared **8/10 played, 4/5 recent**. W12 **91% snaps /8 targets**; W13 **83% /7 targets**, only 15 yards versus PIT. Latest recent yardages 55,94,58,102,15. Rule26 minus own-floor PASS. −215 BE **68.3%**.
- Football: Washington 2026 pass defense allows ~7.47 pass yards per attempt and sends blitz ~42%; Hou's pass volume may increase against weak secondary. Opponent is materially easier in coverage than PIT; Kayshon Boutte is officially OUT. Tank Dell questionable, which influences target distribution.
- Risk: **both starting HOU offensive tackles Trent Brown and Aireontae Ersery are OUT**; WAS blitz versus makeshift protection could collapse efficiency, and Dell's late status can redistribute high-value targets. Do not use as SAFE without explicit offensive-line counterfactual.

### 5. Chase Brown (CIN vs KC) — 3+ RECEPTIONS, FanDuel −260
- PRISM 2.9 vs FD main3.5 catches; 3+ **10/12 season, 4/5 recent**. W12 **59% snaps /2 targets /1 catch**, W13 **64% /5 targets /4 catches**, with only **4 rush attempts** Week13. More promising receiving role than rushing-yard baseline. Rule26 minus PASS, −260 BE72.2%.
- Football: CIN ~65% offensive pass rate, against an exceptional KC rush defense (**−0.09 defensive rush EPA**), so short passing to the back is a plausible route around a tough front. KC allowed ~6.0 yards per target to backs. Brown is an actual passing participant despite Samaje Perine splitting rushing carries.
- Risks: W12 only **2 targets/1 catch**, KC can contain checkdowns and force throws elsewhere; 3 catches require multiple successful low-depth completions. Do not use Brown rush 25+ just because 10/12 past cleared—4 rushes Week13 + elite KC front warn role/efficiency.

### 6. Travis Kelce (KC @ CIN) — 30+ RECEIVING YARDS, FanDuel −350
- PRISM41.5 **under main48.5**; 30+ **10/12 season, 4/5 recent**. W12 79% snaps/7 targets/71 yards; W13 **91% snaps/7 targets but just 14 yards**: target presence maintained while target-to-yardage realization failed. Rule26 minus PASS. −350 BE **77.78%**.
- Football: Cincinnati ~8.3 allowed yards per TE target, 48.5 total, Mahomes throwing to veteran safety valve against a weaker defense. Robust week-to-week role.
- Risks: seven targets can still net 14 yards, as last week proved; minus price is expensive, don't confuse 91% snap usage with 78% calibrated cover probability; competing targets.

### 7. Mason Taylor (NYJ vs DEN) — 10+ RECEIVING YARDS, FanDuel −270
- PRISM24.1 vs FD main17.5; 10+ **8/9 played, last5 5/5**. W12 (last game before NYJ Week13 bye) **78% snaps, 3 targets, 50 yards**; 10+ floor survived two- and three-target weeks. Rule26 minus PASS, −270 BE73.0%.
- Football: Geno Smith starting, DEN defense 7.5 ypt allowed TEs, 41% pressure, which can raise short middle-of-field outlet usage.
- Risk: Jets limited passing opportunities possible against Denver favorite and man-pressure; three targets aren't a guaranteed 10 yards, and no Week13 stat is a BYE not injury. Do not infer target growth.

### 8. Cade Otton (TB @ BAL) — 25+ RECEIVING YARDS, FanDuel −114
- PRISM34.0 > main24.5; 25+ **8/11 season, 3/5 recent**. W12 **83% snaps/8 targets/60 yards**, W13 **91% snaps/4 targets/58 yards**. Rule26 PLUS model agreement PASS, −114 BE53.27%.
- Football: Ravens defense permits ~8.8 yards/TE target, TB is 2.5-point underdog in 43.5 total; Godwin QUESTIONABLE could increase TE work. Baker Mayfield stable QB.
- Risks: prior W11 8 yards on 3 targets, W7 zero on one; meaningful week-to-week target share variability. Do not classify as high survival SAFE; moderate/upside only.

## CONDITIONAL / HOLD 1 PM players — not eligible for immediate certification
- **Drake London ATL WR 50+ −158 or 60+ +100:** role real (W12/W13 **89% snaps, 10/11 targets**, with Dalton in W13 producing 88 yards); 50+ 10/12 and 4/5, 60+ 9/12 and 4/5, PRISM61.3 vs main56.5. But **CLE 43.4% man coverage, 39.7% pressure, stronger defense, low36.5 total, light rain gust21**. HOLD until Dalton pressure/game-script read; do not hide matchup behind hit rate.
- **Rome Odunze CHI WR 40+ −210:** season11/12 recent5/5, PRISM56.6 vs main51.5, Miami weak WR ypt9.8. But **snap 99% W12 -> 72% W13** (unexplained 27-point loss) and Miami wind ~18mph gust31.1; Loveland out and Swift questionable. Anomaly must be explained before the role trend is trusted. HOLD.
- **Braelon Allen NYJ RB 30+ rushing −270:** 10/12, recent5/5; W12 **61% snaps /13 carries /54 rush yards**, Breece Hall35% snaps. Denver defensive rush EPA−0.05, contact yardage0.7, strong front. HOLD until weather/committee/game-script context; shared RB backfield not automatically stable.
- **Denzel Boston CLE WR 15+ receiving −360:** 11/11 and last5 5/5, but W13 only **46% snaps and ONE target**; target opportunity appears to have declined. Opponent ATL pressure and rain; high BE78.3%, reserve/reject until role explanation, do not call SAFE.
- **Jonah Coleman DEN RB 2+ receptions −270 /15+ rec −102:** prior6/7 and last5 4/5, but W12 **66% snaps/10 targets**, W13 **55% snaps/ONE target**. Returning RJ Harvey saw **25% snaps/5 targets** and 49 receiving yards. HOLD/REJECT old catching floors until role-split proved sustainable. Current Coleman rushed 18 times; his *rushing* role persists, but receiving use is separate question.
- **RJ Harvey DEN RB 20+ receiving −174:** W13 return from injury, 25% snaps/5 targets/49 yards; previous missed five games. Do not declare steady role from one return. ROLE_CHANGE flag needed if explored.
- **Dylan Sampson CLE RB 3+ receptions −154:** old historical5/6, last5 4/5 but **Week13 32% snaps**. Quinshon Judkins **OUT** this week changes role materially. Raw old floors and PRISM means are stale for new lead-back use; **ROLE_CHANGE** only, no automatic approval.
- **Derrick Henry BAL RB 50+ rushing −215:** 10/12, last5 4/5; W12 20 carries/83 yards on **56% snaps**, but 10-carry/10-yard W10 must be explained. New QB Jacoby Brissett with altered offense; TB good run defense rush EPA−0.05 and blitz40%. HOLD despite mechanical floor.
- **Tee Higgins CIN WR 40+ −310:** 8/10, recent4/5 but **no stats W12–13 after hamstring injury**; return is changing WR hierarchy, so prior full-season floor cannot apply without role expectation. HOLD.
- **Kyle McCord MIA QB 150+ passing −162:** only four meaningful starts 209/102/218/162; fails the price-tier season history rule (needs >=5 played), while 175+ at +122 would need weather/role context. 31-mph Miami gust risk; do NOT promote.
- **Anthony Richardson IND QB:** only one substantive passing start this season, W8/W11 tiny relief appearances; role change must be flagged, avoid 1 PM SAFE until independently reviewed.
- **Jahmyr Gibbs / Lions backfield:** Gibbs questionable after Week13 ankle, Penei Sewell OUT, Isiah Pacheco questionable; don't price committee role off stale roles ahead of 11:30 inactive list.
- **Kyle Monangai CHI RB 80.5 rush main under:** D'Andre Swift QUESTIONABLE; if Swift out, Monangai's book line could be a role-adjusted starting-back market. Strong model UNDER may be invalidated by role change. NO automatic under despite extreme projection disagreement.
- **Jonathan Taylor IND RB rushing main under 77.5:** model52.7 vs line77.5, but Anthony Richardson now starts and Philly's 2026 run defense is not elite (def rush EPA~0). Model disagreement only; no certified over-style Rule26 pathway for UNDERS. HOLD.
- **Alvin Kamara NO RB:** last four games rush carries2/1/0/1; YPT/old volume cannot support rush props. HOLD for lost role.
- **Patrick Mahomes KC QB 300+ passing +182:** 5/12, last5 3/5, PRISM270 <main266? PRISM270 slightly above main266.5, but mean is far below300; PLUS mechanically allows within25%; not high-survival, upside only.

## LATER KICKOFF research priority — do not contaminate early bankroll builds
- **Khalil Shakir BUF WR 30+ receiving −245 (SNF)**: 10/12, last5 4/5; PRISM50.3 vs main41.5; snap64% W12 ->70% W13, targets6 ->7, continuity with Allen. Green Bay good pass defense with ypt WR7.2, 30°F light wind; conditional later-slate. 25+ at −340 11/12 and last5 5/5 also in archive. Need role/matchup before certification.
- **Ashton Jeanty LV RB 3+ receptions −240 (4 PM)**: 12/12, last5 5/5; Week12 64% snaps/3 targets/3 catches. New QB Fernando Mendoza, Brock Bowers questionable, passing target tree could change. Strong historical floor, hold QB change.
- **Christian McCaffrey SF RB 40+ rushing −310 (4 PM)**: 10/12, last5 5/5, W12/W13 snaps84%/81% and carries13/15, PRISM51.7 **below main55.5**. LAR top rush defense EPA−0.12; below-main alt permitted under minus floor but football matchup must not be waived. Mike Evans/Deebo Samuel Q may reshape offense.
- **Brock Purdy SF QB:** archived 225+ at −245 **FAILS minus R26 season floor** (8/11=72.7% despite last5 5/5). 200+ at −450 qualifies (too pricey for broad use). 250+ at −130 passes PLUS but only 7/11 and model components MC236.7, ML237.4 below rung despite final PRISM277.4 from synthesis. Do NOT label 225+ approved just because he has recent production.
- **Isaiah Likely NYG TE 30+ receiving −320**: 10/12 last5 5/5; W13 79% snaps/11 targets against SF, opponent SEA; QB JJ McCarthy, context and recent target spike need explanation.
- **MNF Pittsburgh @ Jacksonville**: eligible players only in HIGH/LOTTERY under operator's frozen MNF restriction. No forcing Sunday bankroll dependencies onto Monday.
  
## Process / timing hard stop
1. **Now:** freeze this candidate-only research checkpoint. No ticket/bet authorization, no OddsAPI spending. Confirm role change and route participation where available.
2. **11:30 AM ET or when official inactive lists publish:** reconcile every active/OUT/Q across nine 1 PM games. Exclude actual OUT. Treat surprise starter/teammate substitution as new role-state analysis, not minor disclaimer.
3. **11:45 AM ET:** scheduled one-off automated recheck of this slate has been created by GPT at user's hard deadline request, independent of Claude's 11 AM injury pass. No model changes.
4. **Before user's 12:45 PM ET cutoff:** independent five-ticket constructions only from surviving player-first evidence, operator payout floors; actual **FanDuel combined quotes** required before certification, screenshots if not retrievable. Genuine correlated pricing > arithmetic product, and no same-player overexposure. If constraints cannot be met, mark tickets UNSOLVED/PASS.
5. Keep Sunday full slate top priority. Thursday's 0/5 V2 SGP isn't representative of diversified slate; its player-specific lessons (QB pressure vs efficiency; RB receptions vs yards; concentrated player exposure) are warnings, not new rules.
