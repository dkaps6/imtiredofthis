# PRISM V7 — W12/W13 original screen vs final card audit (2026-12-22)

## Source provenance and scope
The operator relayed Claude's index (issue #535 comment 7972618569 through 7972667494): 18 pre-ticket/card files, original committed versions, no saved W12 Sunday candidate pool or W13 Thursday candidate pool. Issue comment pagination failed (transport closed); directly retrieved 18 complete working-branch blobs and eight graded board/card files from `claude/nice-cori-4qkwqs`. All 26 SHA-1 Git blob digests recomputed over exact UTF-8 contents and matched GitHub blob SHAs. Counts confirmed: W12 Wed 309 screened rungs, Thu 247; W12 Sunday card v1/v2/v3 30/32/32 ticket-leg rows; W13 Thu card 13 rows; W13 Sunday 3,469 candidate rows (492 PASS, 2,959 FAIL, 18 MISSING), 3,841 checklist rows (197 eligible, 3,644 not), 393 board audit rows, 47 supplemental role change rows, 29 final card rows. Claude reports the source files are pregame; GitHub per-file creation timestamp/issue comment bodies not independently verified. No separate manual-approved-but-unused list established. Candidate screen eligibility is mechanical evaluation, not original human rank. W12 Sunday and W13 Thursday cannot support selected-vs-unused comparisons.

## Method
All 96 ticket-leg rows in the five supplied final/initial cards exactly matched corresponding graded card records (ticket/tier/event/player/team/market/side/rung/quote, in both directions). Recomputed direction and outcome from archived market-board actuals keyed event/player/market across books/rungs with unanimous numeric actual; 126 of 130 graded card records (includes W13 superseded v1) matched exactly without discrepancy. The four unmatched Friday W12 read rows had blank event/team and were tagged not played; preserved unknown, not guessed. The card reports use statistical settlement (not verified sportsbook transactions). W12 Wednesday skipped, Friday not played; final cards not necessarily all entered. Deduplicate same event/player/market/side/threshold/price across tickets, exclude LOTTERY for non-lottery views; distinct alternate ladders are dependent.

W13 checklist lacks event ID: join exact player/team/market to candidate and main board event IDs; unique for every row. Join actual using event/player/market consensus across grade archive; verify FanDuel exact quote and rung against corresponding alt/main graded row. 3,786 of 3,841 rows exact quote + actual; remaining 55 no actual/quote, left UNKNOWN, none eligible. All 197 eligible rows exact quote and actual. Match chosen card by player/team/market/side/threshold/price, exact all 29 ticket-leg rows (26 unique). 50 overall duplicate exact price/rung records, including one eligible (Jonah Coleman 2.5 receptions OVER -130 listed as main and alternate, same loss); dedup exact line for combined comparisons. Source-type view keeps both when showing archive categories. Hit rate denominator wins+losses; no pushes in relevant cohorts. Price-implied break-even arithmetic only, not de-vigged probability or model probability. Historical hypothetical equal-unit returns at archived quotes (not actual returns) for audit. No prospective inference, no new gates or weights.

## Verified results — card vs construction
| Card | ticket-leg rows | exact unique non-lottery | W-L | observed | avg price-implied break-even | hypothetical per-line P/L |
|---|---:|---:|---:|---:|---:|---:|
| W12 Wed skipped | 4 | 4 | 3-1 | 75.0% | 86.1% | -0.479u |
| W12 Thu v6 | 18 | 9 | 7-2 | 77.8% | 78.1% | -0.337u |
| W12 Sun v3 | 32 | 19 | 15-4 | 78.9% | 78.8% | -0.034u |
| W13 Thu | 13 | 11 | 6-5 | 54.5% | 70.9% | -2.476u |
| W13 Sun v2 | 29 | 19 | 10-9 | 52.6% | 72.8% | -4.954u |

W12 Sunday five tickets: 5/6 SAFE, 3/5 MODERATE, 5/7 MEDIUM, 7/8 HIGH, 1/6 LOTTERY, all lost by stat grading. Four distinct non-lottery misses: Chase Brown 30+ rush (27; SAFE), Brown 3+ catches (1; MEDIUM), Breece Hall 2+ catches (0; MODERATE/HIGH), JJ McCarthy 10+ rush (-1; MODERATE/MEDIUM). Brown and Hall roles and environment concerns explicitly present in archive. Frozen no-QB-rush rules are not retroactively imposed on W12 (McCarthy existed in original card); understand evidence and exposure separately. W12 card 15/19 at expensive quotes was approximately its break-even rate, not evidence of edge. W13 Sunday superseded v1 non-lottery 10/22 (45.5%); final v2 10/19 (52.6%). All five final Sunday tickets lost (2/4, 3/6, 4/6, 3/6, 5/7). Final all unique 15/26 incl lottery; ticket counting and dedup differ.

W12 Wed 309 lines, 10 blank-gate (6/10; 2 of 10 on skipped card, 1/2); Thu 247 lines, three blank-gate (1/3; zero on final v6). All 4 and 18 respective card rows exist on exact original screen. Gate-blank not proof discretionary clearance, W12 earlier gate definitions not equivalent to W13 checklist. No claims of general screening superiority from 13 correlated rows.

## W13 Sunday pool vs subset
| cohort | rows after dedup | W-L | hit | break-even | hypothetical P/L per line | player-market groups |
|---|---:|---:|---:|---:|---:|---:|
| all eligible | 196 | 135-61 | 68.9% | 61.7% | +15.64% | 58 |
| eligible selected into final card (all tiers) | 25 | 14-11 | 56.0% | 64.8% | -3.66% | 17 |
| eligible not selected at same exact line/price | 171 | 121-50 | 70.8% | 61.3% | +18.46% | 58 |
| unused, same selected eligible player-market | 56 | 38-18 | 67.9% | 67.5% | -3.57% | 17 |
| unused, other player-market | 115 | 83-32 | 72.2% | 58.2% | +29.18% | 41 |

Separate types as reported: eligible alt 114/165 (69.1%, avg break-even 63.3%, +13.4% hypothetical ROI), main 21/32 (65.6%, 53.2%, +23.6%). Combined dedup avoids double count Jonah Coleman. Per-player-market group mean hypothetical ROI eligible +14.0%, selected -9.2%, unused +15.2%; unused same selected groups -8.4%, other groups +24.9%. Group averaging mitigates (does not eliminate) correlated ladders and overlapping games. This is descriptive same-slate data, not out-of-sample proof. Unused other groups were different price mix and market mix; no selection-causality claim. 19 final unique non-lottery: 18 eligible (9/18), one noneligible (Mack Hollins 20+ rec at -178, dossier RED; actual 42, won); all 26 final unique included 25 eligible and that one noneligible. Contradiction between checklist red flag and final card's all-pass documentation requires exact version reconciliation; not evidence player had to be rejected because he won. No need to invent a separate rank list.

Eligible selected market slice: 0/6 rush yards (4 player-market groups), 12/16 receiving yards, 2/3 passing yards. All six eligible selected rushing-yard outcomes failed, not six independent games. The unused eligible lines on other players cannot retroactively be called recommended plays. Historical comparison points to concentration in vulnerable player-opportunity profiles in this sample rather than exclusively ticket assembly.

## Named-player cases — pregame archived reason vs observed failure
W12:
- Chase Brown 30+ rush -280, model 47.60; 3+ catches -450, model 2.98. Actual 27 rush yards / one reception, 59% snaps. Archive explicitly warned about Perine carrying 40–50% of snaps and lead limiting pass attempts; report says role share had already fallen to 59% W11. Separate carry-share and target-share uncertainty, even with a correctly anticipated lead.
- Breece Hall 2+ catches -360, model 2.12, role improving by prior snaps but Allen split listed as concern. Actual zero catches, 35% snaps; role failure. Not a generic injury claim.
- J.J. McCarthy 10+ rush -250, model 11.06, actual -1, 95% snaps. Prior one-yard game documented. Game-specific opportunity not established by position opponent rate or nominal starting role; current rules exclude QB rush.

W13 final:
- James Cook 70+/80+ rush, model 79.2 vs main 89.5. Actual 53 yards on 15 carries (archived report), 66% snaps. Prior strong usage and favorite game script were conditional; projected margin above 70 only 9.7 at -280, 80 threshold exceeds model. Archived game result did not realize blowout script.
- Bijan Robinson 60+/70+ rush, model 62.7 vs main 86.5, actual 18 on 15 carries, 86% snaps. Archived pregame Penix uncertainty plus unsupported assertion backup Dalton would lean run; actual backup relief game had high pass volume, Robinson 11 targets. Role remains strong but opportunity allocated differently. 60 threshold only 3.2 below modeled 62.7 at -420. W13 Dalton full relief in V5 independently sourced.
- Jameson Williams 30+/40+ rec, model 53.6 vs main 54.5, actual 28, 72% snaps. 11/11 prior 30+ but pregame watch explicitly says two sub-40 games had two and four targets. Archived report records two targets in miss. Opportunity floor vs air-yard explosiveness distinct.
- Nico Collins 40+ rec, model 54.4 vs main 58.5, actual 15 on seven targets, 83% snaps. Watch was wind and previous floor; V5 established W12/W13 own targets 8→7, yards 102→15. Conversion failure cannot be diagnosed as absence of targets or proof of weather causation.
- Ollie Gordon II 40+ rush, model 45.2 vs main 49.5, actual 32, 34% snaps. Archived report describes in-game injury; distinct from pregame evaluation error. Not guaranteed to have cleared line healthy.
- Sam LaPorta 30+ rec, model 42.8 vs main 42.5, actual 23, 92% snaps; archived report seven targets, evidence supports conversion/share uncertainty rather than simply lost role.
Mechanisms distinguish pregame-known risks, realized game state, and postgame-only injury. Use individual cases for further research; no selection reordering or new production policy from results.

## Artifacts and next steps
Four CSVs on main under `data/research/ranking_audit/`: `2026_wk12_wk13_source_manifest_v7.csv`, `2026_wk13_sunday_full_checklist_grade_v7.csv` (all source rows incl UNKNOWN and duplicated categories), `2026_wk12_wed_thu_screen_grade_v7.csv`, `2026_wk12_wk13_card_leg_reconciliation_v7.csv`. V5 fixed W14-15 cohort remains intact and distinct. Next: join repeated named profiles from original W13 chosen and unused cohort across prior weeks using strictly prior inputs; distinguish opportunity path reliability and statistical line selection from assembly. For future weeks retain an immutable original identified pool and rank snapshot before outcome and keep issued cards separate. No changes to model, rules, tier gates or weights. Do not ask Claude to reconstruct nonexistent original pools.
