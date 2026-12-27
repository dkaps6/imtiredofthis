# V55 — Week 16 Sunday all-quote historical floor, role, and price evidence reconciliation
December 27, 2026, pre-inactive research. No production rule changes, ticket or bet advice; no use of outcomes from Sunday games. V54 19-name order is a provisional historical comparison, not a lock. Preserve all V49/V50/V51/V53 football and dependency notes. Latest official injury report rechecked, official game-day team lists still not authenticated; prior 9:24:58 ET price capture remains pinned. Main board blob d5a19b29a7e6995278d8ea36bce374c7539ff0d8 and alt blob 7f29f8f6222078549a269a8cab47b36a37fa7f47 unchanged. Latest archive run 52132955234 (commit cf6fd6c779b2e9cade8e5f834e3b49896fab1dcc) manifest blob cadba25ea27fff4273d32556c1cb8b612b3580f1 still incomplete, two same missing files, NOT fresh quote run.

## Methods and evidence scope
- All 138 union names now have NFL.com game-log retrieval for 2026 W1–15. All 32 Footballguys team snap tables retrieved, W16 excluded; 137 matched name/position; Howard absent from all team offensive snaps and NFL log has no prior production, consistent with first start. Aliases reconciled (Ken Walker III, Kyle Pitts Sr., Matt Hibner, Estimé). Multi-team active weeks joined, no coincident positive snap duplicates.
- Participation weeks = positive offensive snap weeks joined to nonzero recorded production weeks; blanks with positive snaps treated as zero; blank nonparticipation weeks excluded. This corrects the prior V54 conservative game-log denominator. Stats-versus-snap source discrepancy for Raheim Sanders W12 and Audric Estime W6; flag, not definitive denominator. No other positive stat without positive snap; all snap-positive weeks have NFL game-log entry. QB role as frozen implementation (at least one prior offensive snap). For other positions last3 mean >=50%, last >=85% of previous3 mean, or shorter sample as written. Counts + rounded percents uniquely identify 444 of 480 total team-week denominators (bye weeks excluded naturally); rounded percent bounds establish same pass/fail even where exact denominator ambiguous; 85 player roles pass, 53 fail, zero rounding-boundary ambiguity. Hubbard exact role fails narrowly (70.83% latest; previous3 average 83.65%, 85% threshold ~71.10%); does not mean he really lost role. No changes to rule thresholds.
- Full exact quote screen applies existing code order (UNDER not covered first after QB rush scope, >+500 and WR/TE catches blocked, then floor and role for minus and mean>=main/mean-to-rung>=.8 plus). For all quotes observed prior over rate and recent crossings are *descriptive*, not predicted probabilities or proof of expected value. Under rows display prior OVER counts for consistency only. Price math and same-threshold inferior archived quote flag (133 duplicate-source quotes, 82 with different prices per V53); no independent event count claim. Historical statistical comparison not proof of matchup eligibility. Actual prior source URLs in player ledger.
- All 3,047 quote rows have a recorded disposition, 262 numerical passes across 65 players (114 minus, 148 plus); 143 of 262 historical over frequencies above price break-even and 119 not, not predictive. 262 not all viable football situations or selections. 208? No: original V54 207; three Hubbard prior pass rows no longer pass; 58 newly numerical passes (262-204). Remaining 73 names without standard numerical pass do not mean automatically no athletic opportunity or no role-change research. Record independent role and opponent risk in named case table; no mechanical rank, no preset total. 
- Confirmed substantive fresh-role pathways Tucker, Robinson, Jones, Howard. 26 quotes meet conditional mathematical role-change exception pathway (21 outside 262 ordinary numerical passes); this is not permission to deploy old-role projections. Plus-side model-agreement requirement remains. Judkins return not automatic new role exception; Love capped, Godwin uncertain, McCaffrey game-script circumstance, Hubbard narrow rule failure not proof durable demotion. Preserve V51 dependencies and late availability as conditional.
- 90 formerly unverified floor rows now have history; 83 historical-floor players previously targeted, expanded to all 138. No claim all actual current route matchups or role changes are verified, price/probability calibration absent, numeric check doesn't override qualitative review. Individual coverage assignments cannot be known pregame.

## Archive
- [Quote part 1: TB–ATL, CLE–BAL, LAC–MIA](../../../data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part1.csv), 968 rows, commit 4110e72361ff8fde805b8d068b8db0f3bcb74e51.
- [Quote part 2: ARI–NO, NE–NYJ, CAR–PIT](../../../data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part2.csv), 1016 rows, commit 069461b1d80d074acef805dc4e1a80fc66f2342a.
- [Quote part 3: TEN–LV, SF–KC, JAX–DAL](../../../data/research/ranking_audit/2026_wk16_sunday_reconciled_quotes_v55_part3.csv), 1063 rows, commit abb5b38857ecd88ac198c0ef7c130de7bf804a07.
- [Named case ledger](../../../data/research/ranking_audit/2026_wk16_sunday_named_case_reconciliation_v55.csv), 138 players, all original role/matchup/adverse football notes, status dependencies, exact numerically qualifying quotes, source links, commit b7517819e1523b3c10dc27675e24ec19c20d6783.
- Numerical disposition counts: {"UNDER_NOT_COVERED":297,"PLUS_MODEL_FAIL":661,"QB_RUSH_EXCLUDED":162,"PLUS_NUMERICAL_PASS":148,"WR_TE_CATCH_BLOCK":446,"PLUS_ROLE_FAIL":135,"MINUS_FLOOR_FAIL":405,"PRICE_GT_500":634,"MINUS_ROLE_FAIL":37,"PLUS_MODEL_MISSING":8,"MINUS_NUMERICAL_PASS":114}.
| Game | Quotes | Numerical passes | Named players with passes |
|---|---:|---:|---:|
| DAL–JAX | 355 | 38 | 10 |
| ATL–TB | 317 | 13 | 5 |
| ARI–NO | 347 | 22 | 6 |
| KC–SF | 386 | 24 | 7 |
| LAC–MIA | 272 | 24 | 7 |
| BAL–CLE | 379 | 41 | 10 |
| LV–TEN | 322 | 26 | 4 |
| NE–NYJ | 359 | 46 | 9 |
| CAR–PIT | 310 | 28 | 7 |
## V54 exact-line comparison reopened (original order unchanged for audit only)
| V54 order | Player | Quote | Prior games crossed | last 5 | Price break-even | Numerical result |
|---:|---|---|---:|---:|---:|---|
| 1 | Cam Ward | pass_yards O224.5 (-136) | 7/14 | 5/5 | 57.63% | PLUS_NUMERICAL_PASS |
| 2 | Bryce Young | pass_yards O199.5 (-250) | 13/14 | 5/5 | 71.43% | MINUS_NUMERICAL_PASS |
| 3 | Ashton Jeanty | rec_yards O24.5 (-250) | 12/14 | 5/5 | 71.43% | MINUS_NUMERICAL_PASS |
| 4 | Cade Otton | rec_yards O22.5 (-113) | 10/14 | 4/5 | 53.05% | PLUS_NUMERICAL_PASS |
| 5 | Tetairoa McMillan | rec_yards O39.5 (-470) | 12/14 | 5/5 | 82.46% | MINUS_NUMERICAL_PASS |
| 6 | Hunter Henry | rec_yards O19.5 (-300) | 13/14 | 5/5 | 75.00% | MINUS_NUMERICAL_PASS |
| 7 | Trey McBride | rec_yards O39.5 (-400) | 12/14 | 4/5 | 80.00% | MINUS_NUMERICAL_PASS |
| 8 | Fernando Mendoza | pass_yards O224.5 (-132) | 1/6 | 1/5 | 56.90% | PLUS_NUMERICAL_PASS |
| 9 | Javonte Williams | rush_yards O39.5 (-260) | 12/14 | 4/5 | 72.22% | MINUS_NUMERICAL_PASS |
| 10 | Geno Smith | pass_yards O211.5 (-113) | 8/14 | 2/5 | 53.05% | PLUS_NUMERICAL_PASS |
| 11 | Trevor Lawrence | pass_yards O249.5 (-125) | 5/13 | 3/5 | 55.56% | PLUS_NUMERICAL_PASS |
| 12 | Chris Olave | rec_yards O39.5 (-500) | 12/14 | 4/5 | 83.33% | MINUS_NUMERICAL_PASS |
| 13 | DK Metcalf | rec_yards O39.5 (-144) | 8/14 | 3/5 | 59.02% | PLUS_NUMERICAL_PASS |
| 14 | Germie Bernard | rec_yards O24.5 (-132) | 9/14 | 4/5 | 56.90% | PLUS_NUMERICAL_PASS |
| 15 | Brock Purdy | pass_yards O199.5 (-490) | 12/13 | 5/5 | 83.05% | MINUS_NUMERICAL_PASS |
| 16 | Mason Taylor | rec_yards O19.5 (-128) | 8/12 | 5/5 | 56.14% | PLUS_NUMERICAL_PASS |
| 17 | Mark Andrews | rec_yards O9.5 (-450) | 13/14 | 5/5 | 81.82% | MINUS_NUMERICAL_PASS |
| 18 | Shedeur Sanders | pass_yards O209.5 (-113) | 2/7 | 2/5 | 53.05% | PLUS_NUMERICAL_PASS |
| 19 | Mack Hollins | rec_yards O24.5 (-194) | 8/10 | 4/5 | 65.99% | MINUS_NUMERICAL_PASS |
All 19 previous comparisons mechanically pass; that does not establish relative rank. Mendoza 1/6 at 225, Sanders 2/7 at 209.5, Lawrence 5/13 at 250 with return context, Geno 2/5 recent at main. Ward 7/14 overall and 5/5 recent at 225, so do not present the recent streak as season-wide proof. Young, Jeanty, Henry and Otton have better corroboration from current role/production and exact-line history, but no forecast probability. McMillan/Olave high price burden. Metcalf/Bernard Howard debut; Hunter Henry/Hollins DeVito availability; Purdy lineup; McBride Beck/NO coverage. Newly recovered Walker 60+ 9/11, Bowers 50+ 9/10, Flowers 40+ 11/13, Judkins return, Tyson 25+ 6/7, Caleb Douglas 30+ 9/11, Garrett Wilson 30+ 11/13, Romeo Doubs 15+ 8/9; each requires separate game/price and role context, not promotion by count. 
## Next
Do not restart slate or change model. Reconcile official inactives and new authenticated pricing via V51, then compare named opportunity/path evidence across all 65 standard screen cases and four role-change cases, not only previous 19. No confidence guarantee; number of valid comparisons driven by evidence rather than preset quota. No blanket claim of final validation or all coverage assignments known.
