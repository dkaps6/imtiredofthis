# PRISM ranking audit — Weeks 14 and 15 Sunday comparison (V1, 2026-12-22)

**Research only.** This is an outcome-known diagnostic, not a new ranking formula or production approval. V30 and frozen rules through Week 16 remain binding. No model, thresholds, operator rules, or ticket rules were changed. The user wants to retain individual-player football analysis and understand why the confidence ordering did not consistently reflect candidate quality.

## Provenance and reproduction

- Week 14: [recovered 18-row ranked-board grade](../../data/research/ranking_audit/2026_wk14_recovered_ranked_board_backtest.csv). Recovered from assistant postgame closeouts on Dec 14 and Dec 15, not an independently opened original pregame rank artifact. All 18 exact lines/prices agree with archived FanDuel main/alternate feeds (run 49117896197, 13:58:39Z main / 13:50:05Z alternate); results independently checked against official gamebooks linked per row. Rank 8 and 13 are Monday Lawrence/Meyers as reconciled from subsequent closeout messages; an earlier retrieved fragment conflicted at rank 8. Both Monday rows were HOLD in the earlier closeout; exclude them from Sunday comparison without renumbering. Original conversation pointer: https://chatgpt.com/c/6b1eba75-8a34-83ea-9443-a7a8eb3f7928?messageId=05a4d531-2f8a-46bf-a458-98c65a66630c. The aggregate recovers the previously reported 14–4, +7.02 diagnostic units across the 18 rows, not actual ticket profit.
- Week 15: [recovered ranked board grade](../../data/research/ranking_audit/2026_wk15_recovered_ranked_board_backtest.csv), 51 rows across windows/slates; this comparison isolates the final refreshed 24 Sunday rows. Do not count old versions or Thursday/Saturday/SNF/MNF as additional Sunday observations. [Entire main-market grade](../../data/research/ranking_audit/2026_wk15_main_market_backtest.csv) 571 rows of which 569 settled (275–294) is a separate denominator, not the selected alternate/main board.
- [Morning Week 15 REV2](PRISM_WK15_SUNDAY_PRE_INACTIVES_RANKED_BOARD_REV2_2026_12_20.csv) was pre-inactives, not a final lock. [Evidence join](../../data/research/ranking_audit/2026_wk15_sunday_pregame_evidence_join.csv) preserves the exact morning rung, archived notes, price, status, and model probability when present; does not assume morning data equivalent to final context. 22/24 final rows match the morning statistical threshold (integer threshold equivalence); Germie Bernard changed O18.5 to O20.5; Pat Freiermuth absent from morning board. Do not transfer probability/historical hit counts across changed rungs.
- Week 13: original comparable confidence ordering not recovered. The 21 frozen counterfactual selections across five tickets are not an original ranked slate; excluded. Do not replace missing board with an outcome-aware reranking.
- Reproduce from root: `python scripts/research/audit_recovered_rank_order_2026_w14_w15.py`. Tested in a clean temporary repository-shaped directory using the exact CSV inputs; checks and outputs passed. [Continuity and prior Week 15 closeout](PRISM_RANKING_AUDIT_CONTINUITY_2026_12_22.md).

## Like-window Sunday comparison

Historical grade at recorded prices, not actual wagers. A unit is a diagnostic flat one-unit assumption; no stake recommendation. Break-even = quoted American odds conversion, not no-vig or model estimate. "Wins minus quote BE" is observed wins minus sum of quoted break-even rates; merely a price-context comparison, not a proof of EV or a true expected-wins forecast.

| Sunday sample | W–L | Hit rate | Mean quoted BE | Observed wins minus sum BE | Diagnostic units |
|---|---:|---:|---:|---:|---:|
| W14 top seven | 7–0 | 100.0% | 56.79% | +3.025 | +5.466 |
| W14 remainder | 6–3 | 66.7% | 57.59% | +0.817 | +1.411 |
| W14 all | 13–3 | 81.25% | 57.24% | +3.842 | +6.877 |
| W15 top seven | 3–4 | 42.86% | 75.48% | -2.284 | -3.136 |
| W15 remainder | 15–2 | 88.24% | 71.28% | +2.883 | +4.531 |
| W15 all | 18–6 | 75.0% | 72.51% | +0.599 | +1.395 |

W14 seven included five main-equivalent quoted lines at -113 and two other alts; W15 seven all alternate overs with much heavier pricing. Hence comparing hit rate alone hides materially different market regimes. Week 15 top seven had more demanding quoted break-even despite worse realization. A more conservative threshold is not automatically a more reliable football projection or a better-priced proposition. Neither historical streaks nor low thresholds are calibrated probabilities.

## Does original order discriminate winners from losers?

For each settled winner × loser comparison, compute fraction of pairs where winning row had higher original rank; no ties in original rank. For separate descriptive price comparator, higher quoted break-even first; ties credit 0.5. This is an outcome-known ranking diagnostic, not a fit, independent sample, significance test, or endorsement of price-only order.

| Sample | Original rank concordance | Quoted-break-even concordance |
|---|---:|---:|
| W14 Sunday all 16 | 34/39 = 87.18% | 27.5/39 = 70.51% |
| W14 Sunday earliest rank only per player-market (12 rows) | 17/20 = 85% | 13/20 = 65% |
| W15 Sunday all 24 | 25/108 = 23.15% | 63/108 = 58.33% |

Week 14 includes four repeated player-market rungs (Otton, London, Shakir, Fannin); earliest-rung view is a sensitivity analysis, not a different original list. Week 15 rows unique on this key. Pairwise comparisons share outcomes, so pair count is not independent n. Both weeks outcome-known and not matching board sizes. The evidence supports a large ordering reversal, not a demonstrated long-run edge, statistical proof of a persistent defect, or a rule that lower ranks should be promoted. Candidate identification also imperfect: W15 selected board 75% but only +1.395 diagnostic units and +0.599 wins versus summed quoted break-even.

## Concrete player-level evidence (not new picks)

- **Devaughn Vele #2:** exact original morning rung, 11/13 historical and 4/5 recent; two Rattler starts 30/31 yards, 19% recent targets, 86% snap rate. Actual zero targets on 62/68 snaps. A role on the field is not the same as reliable target volume; historical hit rate and opponent positional splits were not sufficient to establish stable opportunity under the current quarterback. This is a mechanism to investigate, not proof a pregame prediction of zero targets was possible.
- **Anthony Richardson #3:** morning tagged ROLE_CHANGE; only two full-start comparisons (198/210 yards, 25/31 attempts). Model 234.24 vs main 196.5; morning note explicitly recognized small sample and lack of established floor. Actual 145 on 32 attempts (4.5 YPA). Opportunity was there but efficiency failed; the high rank did not reflect the stated uncertainty. Role change is not an automatic exclusion (Sanders and Dalton ranked #20/#21 with role-change tags and both cleared).
- **Drake London #5:** concussion/in-game exit and one target. Grade remains a loss; distinguish ordinary projection miss from realization of an unforecastable in-game event. Do not retroactively assign all injury-related misses to bad rankings.
- **Isaiah Likely #6:** morning 5/5 and 11 of 12 recent targets; low-total environment acknowledged. Actual 5 targets and 20 yards, NYG 18 pass attempts. Compare opportunity, total team volume and conversion separately; correct directional role read does not guarantee threshold.
- **Tre Tucker #8:** pregame historical 11/13, high aDOT/pressure risk noted; actual 2 targets. Separate route availability, target probability, and high-variance yardage conversion.
- **Jameson Williams #13:** 13/13 at 25+, 21% recent target share, but explicit pregame demotion for both starting tackles out, Week 13 two targets/one catch and MIN matchup. Clearance is not proof that the demotion was irrational; test if the relative magnitude was supported by consistently documented evidence.
- **Nico Collins #22:** miss, pregame explicitly lacked material cushion. Not all lower rows are strong; avoid inverse-rank hindsight.
- Only **three** of 24 have exact-rung archived morning model probabilities: Otton .603 at 30.5, Warren .789 at U80.5, Ekeler .71112 at U2.5. None of top seven have one in that archive. They are not final calibrated probabilities and missing does not prove a calculation never occurred elsewhere. Germie Bernard's old .83456 at 18.5 must not be copied to 20.5. Therefore cannot validate a claimed probabilistic confidence/order or rank against true estimated hit probability for most rows.

## Next checkpoint / design for observation (not production changes)

1. Maintain frozen player-first process and all scope/rules through Week 16. No quotas, replacement of football analysis by odds, automatic new vetoes, fitted scoring weights, or reverse-order strategy. The Week 14 process is the benchmark, not proof of durable performance.
2. For an observational research ledger, preserve original pregame rank and timestamp, exact directional market/rung and quote timestamp, historical numerator/denominator with context, projection/rung probability only if actually source-backed, role/QB/OL/defense and game-environment risks, concrete volume/efficiency floor evidence, rank-relative explanation, source and availability state. Record absence, not fabricated values. This is evidence retention, not a mandatory production gate.
3. Freeze that evidence before outcomes; separately grade after final results, preserving injury/participation context and all original versions. Test ordinal reliability and price-conditioned descriptive calibration without rewriting original ranks or using actuals to fill pregame fields.
4. Seek authentic Week 13 and original Week 14 pregame ranks; retain provenance flag until found. Expand sample across independent weekly slates. Separate ordinary misses, role/volume change, conversion misses, and in-game shocks. Test any candidate ranking modification on separate held-out prospective observations only after authorization and end-of-freeze review, not by fitting W15.
5. If handoff required, read AGENTS.md and root CURRENT_NFL_RESEARCH_HANDOFF.md first, then the continuity doc and this result, followed by CSV and script; continue from this checkpoint, not a model rebuild. See full frozen rules and issue 535 for governing process.

