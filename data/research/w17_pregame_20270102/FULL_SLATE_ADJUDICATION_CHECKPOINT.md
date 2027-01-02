# Week 17 Sunday full-slate preliminary evidence grading — Jan 2, 2027

## Completed scope and lineage
Continues 5262b9e4ac505b2502b93214bde6aea2df382eb0. Friday Jan 1 7:29 PM ET FanDuel capture, run 53224054239 / 4077b6ef57acedb8781ea676b97a5fce20ea3448. No current odds refresh, no Sunday official inactives, no model or V88 changes. This is pregame evaluation of the existing archived board, not an approved card or probability/edge model.
- 12/12 games, 170/170 source player listings (169 distinct named cases including one unresolved feed label; Godwin suffix alias), 3,733/3,733 exact sides: 387 main × 2 + 2,959 alternate overs.
- All names have a named football mechanism/open question, exact threshold historical receipts when available, PRISM same-market baseline when available, game context, availability context and an explicit threshold judgment or hold/hard exclusion. 2,180 prior player-week receipts, 167 historically linked cases. Zero verification and missing-data semantics preserved.
- NO/ATL and BUF/MIA retain explicit grades per threshold. Ten subsequent games use manually written per-player/per-market support bands, explicitly chosen exact anchors, and explicit main-under judgments; every actual quote mapped to the applicable rule. These are NOT 3,136 independent manual write-ups; contiguous rungs inherit the individual market judgment. The D-range below/above bands is an evidence/price-support limitation, not a prediction of failure. A/B grades are exact chosen thresholds or main-side judgments. No position threshold/average formula, no raw hit-rate rule. Verified no unmatched markets, names, anchor typos, or duplicate raw quote keys; every raw key preserved. Same-player nested and duplicate book quotes are not independent opportunities.
- School grade scale A+, A, A-, B+, B, B-, C+, C, C-, D+, D, D-, F; HOLD ungraded for significant uncertainty. Grade is qualitative football-evidence confidence with exact line/archived price examined, not mathematically calibrated probability/EV; price and thresholds must be reconciled independently at refresh. No quota or forced play. F is 176 QB-rushing hard exclusions, not necessarily a losing outcome. Critical 23 non-QB-rush quarantine rows held.
- Totals: A- 2 (one unique threshold), B+ 14, B 18, B- 73, C+ 201, C 1331, C- 119, D+ 268, D 1049, D- 95, F 176, HOLD 387. A/B 107 displayed quotes, 94 distinct case-market-line-side directions, 54 distinct case IDs. Do not label as 107 picks or 54 final plays. No A or A+.
- Known limitations: Friday information, possible Week 17 rest/late relief, actual current named coverage assignment unavailable; no fabricated CB shadow or slot data. Incomplete official history for some players and changed QB/role contexts explicitly retained. Grade not a betting recommendation or outcome guarantee.

| Game | Listings | Exact sides | A/B quote rows | HOLD |
|---|---:|---:|---:|---:|
| NO@ATL | 15 | 334 | 6 | 49 |
| BUF@MIA | 12 | 263 | 13 | 0 |
| SEA@CAR | 15 | 333 | 15 | 0 |
| IND@CLE | 14 | 321 | 12 | 30 |
| NYG@DAL | 14 | 328 | 2 | 40 |
| LAR@TB | 17 | 345 | 19 | 0 |
| MIN@NYJ | 13 | 302 | 12 | 25 |
| PIT@TEN | 16 | 354 | 2 | 11 |
| LV@ARI | 12 | 301 | 6 | 36 |
| DET@CHI | 14 | 317 | 6 | 73 |
| PHI@SF | 10 | 171 | 0 | 76 |
| DEN@NE | 18 | 364 | 14 | 47 |

## Files and reproducibility
- FULL_SLATE_GRADE_BOARD_COMPACT.csv readable all lines, exact direction, captured price, grade, PRISM and observed denominator counts.
- FULL_SLATE_AB_EVIDENCE_ROWS.csv exact A/B quotes, all fields/observed outcomes, explicit support and disconfirming conditions. Multiple competing alternatives not independent.
- FULL_SLATE_DETAIL.csv.gz.b64 full unrounded detailed results. Decode base64 then gzip decompress to FULL_SLATE_DETAIL_LOCAL.csv. The SHA below verifies contents.
- remaining_manual_grades.psv + apply_remaining_grades.py reproduce ten remaining games from previously archived exact_line_evidence_reconciled.csv, named_review_completed.csv and the first two adjudications. Preserve these dependencies and first two individual rationale rules.
- game_review.md, named_review_completed.csv, threshold receipts, first-two checkpoint and archived source captures retain original evidence; current grading not refitting the model.

## Next prospective reconciliation (no need to rerun named work)
Resolve only material hold/current role items (especially PHI two-QB/backup workload, PIT debut QB, NYJ/NE QB changes, Judkins/Gibbs/Love/Stevenson, Giants Winston missing projection and SF feed identity). Refresh official team inactives, practice/role updates, weather/roof and actual available FanDuel quotes. Reassess exact thresholds when price, allocation or scenario changes, retain old grades and log why changes occurred; no arbitrary number of candidates. Separate football grade from implied price and avoid equating descriptive frequencies with probabilities. User requested full all-game work completed before issuing a consolidated response.
a5683d717e5517d04734d3c4add63421b081a68fa741b19d952da216df9c2e2a  FULL_SLATE_DETAIL_LOCAL.csv
ceed6e6f4e0aa627ddc88fb1b69239099eebac09f207c84a6c0ec7c955128a75  FULL_SLATE_GRADE_BOARD_COMPACT.csv
bc992096a70d5e83c042f9f2e0f10013ef0d3ec2322735b9326d6864d0c59d66  FULL_SLATE_AB_EVIDENCE_ROWS.csv
e5047e7b548237169924064cd6ca89b9ee19520079f5f3fd7c45dc52cab49480  remaining_manual_grades.psv
b35dbed85510bc1b202fa19d8dd24b1aab7034f34eab3acf588811bb6bc91304  apply_remaining_grades.py
