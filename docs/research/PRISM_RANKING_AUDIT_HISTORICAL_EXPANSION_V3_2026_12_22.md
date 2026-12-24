# PRISM ranking research V3 — historical archive expansion and Week 14 review transitions (2026-12-22)

**Research only.** User requested expansion to historical slates and continual Git checkpointing. Preserve frozen rules through Week 16 and existing player-first selection/evaluation. No new ranking formula, wagers, gates, thresholds, weights or production changes. This extends [V1 W14/W15 study](PRISM_RANKING_AUDIT_W14_W15_RESULTS_V1_2026_12_22.md) and [V2 Week 15 evidence integrity](PRISM_RANKING_AUDIT_W15_EVIDENCE_INTEGRITY_V2_2026_12_22.md). All outcomes now known; no claim of held-out betting advantage.

## 1. Historical archive inventory — what is actually recoverable

[Inventory CSV](../../data/research/ranking_audit/2026_archive_inventory_v3.csv) validates named paths under `data/market_track_record/` on main. Checked base board, alt and replay-manifest paths in Weeks 1–15 plus known/likely split capture filenames in Weeks 9–15. Counts are raw rows (not distinct bets, not model-side ranks); no sum across overlapping captures, repeated market sides or books.

| Week | Main rows | Main FD games | Base alt FD games | Max FD games in any one verified alt snapshot | Replay manifest |
|---|---:|---:|---:|---:|---|
| 1 | 3,048 | 14 | — | — | not located |
| 2 | 3,178 | 16 | — | — | not located |
| 3–5 | — | — | — | — | not located |
| 6 | 2,528 | 14 | — | — | not located |
| 7 | 2,894 | 14 | — | — | not located |
| 8 | 2,820 | 14 | — | — | incomplete |
| 9 | 2,108 | 15 | 1 | 15 | incomplete |
| 10 | 1,956 | 13 | 14 | 14 | complete (manifest declaration) |
| 11 | 1,874 | 13 | 12 | 12 | complete (manifest declaration) |
| 12 | 2,436 | 16 | 11 | 11 | complete (manifest declaration) |
| 13 | 1,838 | 13 | 1 | 12 | complete (manifest declaration) |
| 14 | 2,158 | 15 | 1 | 14 | complete (manifest declaration) |
| 15 | 2,286 | 16 | 1 | 12 | complete (manifest declaration) |

12 of 15 canonical main board paths verified (W1/2, W6–15); W3–5 first paid archives explicitly lost per AGENTS.md retention history, no attempt to recreate. 7 base alternate paths + 32 additional named paths = 39 files with 24 unique blobs (alias filenames repeat same blob). No alternate boards located before Week 9. Max FD games in a single capture is not union/official schedule coverage. W9–15 multiple capture versions, e.g. W9 `_part3` and `_sun` same blob; W10 `_part4` and `_mon` same; W13 `_part3` 12 Sunday games, 3,118 FanDuel rungs; W14 `_part2` 14 remaining games, 3,792 FanDuel rungs; W15 `_part3` 12 Sunday games and separate `_part4` four late games, `_part5` MNF. W13 Monday alternate capture not located among names tested. W10 main capture missed the international game per historical grade doc, despite earlier odds snapshot of 14. Do not assume matching snapshot scopes.

Manifest files verified W8–15; W8/9 incomplete, W10–15 marked complete by producer. A complete replay *input set* is not proof of all games or proof of a contemporaneous pregame ranking. W15 manifest is Monday run 50859291915, not Sunday; earlier W15 board captures from multiple runs. Week 1/2 archive timestamps are retrospective capture timestamps, not independently verified pregame origin. Preserve timestamp and run before any prospective claim. Fixtures explicitly not denylist-stripped and reproduction-only; not prediction input. Source scan by known paths, not exhaustive across all branches/commit history; not-found paths not proof of global absence.

Original comparable pregame W13 final confidence ranks and W14 final rank message still not independently recovered. Targeted prior-conversation retrieval and Library search located W13 replay/counterfactual cards only (Issue #535 comments 7469849732, 7469875466), not original W13 ranks. Prior card studies cannot substitute for a missing ordered list. Week14 full pregame workbook recovered below; not final order. Keep provenance.

## 2. Week 14 authentic provisional review, not final approval

[PRISM_Week14_Full_Player_Audit.xlsx](https://chatgpt.com/library?file_id=libfile_2efdc4a8817881919027e658c4e98300&account_id=personal), saved Dec 13 2026 14:26:08Z (9:26 AM ET), tab RANKED REVIEW, rendered lines 38–65. Contains exactly 28 numbered rows, 6 PRIORITY, 17 HOLD, 5 REJECT; workbook explicitly NOT APPROVED, formal snap/route/matchup/inactive checks pending. Same source run 49117896197 as 500 unique main-market / 3,792 alt quote intake, 218 names, 646 initial mechanical rungs. Candidate Audit workbook created 14:22Z has same 28 displayed rows. The 28-player queue is not the full 218-player review or the later 18-row final recovered order.

[28-row as-recorded grade](../../data/research/ranking_audit/2026_wk14_pregame_provisional_board_grade_v3.csv) preserves source line, workbook timestamp and ID, original number/status/football case and risk text. All 27 alternate OVERs uniquely matched exact FD quote by normalized player / market / half-step line / price in `data/market_track_record/alt_props/2026_wk14_part2.csv`, capture 13:50:05Z. Event and exact team/player/market/rung/price matched to [reconciled alt grade](../../data/research/wk14_2026_boxscore_alt_reconciled_grade_v2.csv). Rank 26 main UNDER Monangai displayed 80, source notes main U80.5; two side representations of identical FD offer in `boards/2026_wk14.csv` at 13:58:39Z, collapse to one unique exact quote and use the explicit UNDER grade in [reconciled main grade](../../data/research/wk14_2026_boxscore_mainline_reconciled_grade_v2.csv). All 28 actuals uniquely match these saved reconciled grades (not new independent gamebook verification of all 28), all rounded worksheet model means within .051 of grade archive, no ungraded row. Keep active zeroes as recorded by previously reconciled grade; no injury inference from zero. All statuses retained as observations, not wagers.

| Original provisional category | All windows W–L | Sunday only W–L |
|---|---:|---:|
| PRIORITY | 5–1 | 5–1 |
| HOLD | 10–7 | 9–6 |
| REJECT | 3–2 | 3–2 |
| Entire 28-row research queue | 18–10 | 17–9 |

Monday rows Lawrence #20 and Freiermuth #28 excluded from Sunday. A HOLD/REJECT realization is not a bet or a failed selection decision; these states were unresolved or vetoed before kickoff.

## 3. What changed before the successful later Week 14 board?

Compare original provisional workbook numbers to [recovered 18-row final](../../data/research/ranking_audit/2026_wk14_recovered_ranked_board_backtest.csv). Final rank lineage remains postgame-recovered (V1), not independently opened contemporaneous rank artifact. Only 13/18 final rows correspond to same named player/team/market/direction in the 28-row queue, eight exact rung+price, five changed threshold/quote. Five final rows new to this *ranked review* (not necessarily new to player universe); repeated rungs retained. Same player different market is not same observation.

| Final row relationship to provisional queue | All windows | Sunday only |
|---|---:|---:|
| New to the 28-row review | 5–0 | 4–0 |
| Same player/market/direction, changed rung/quote | 4–1 | 4–1 |
| Exact same rung and price | 5–3 | 5–2 |
| All final rows | 14–4 | 13–3 |

Monday HOLDs in final are still HOLDs, not approved plays. Sunday new group contains four rows on three unique player-market keys (Otton two rungs, Richardson, Taylor); not four independent players. W14 top seven late ranks: Otton/Richardson/Mason Taylor absent from 28-row morning review; London and Nix formerly HOLD (Nix threshold changed), Shakir and Fannin formerly PRIORITY (Fannin rung changed). Morning PRIORITY Jeanty and Bryant moved to ranks 14 and 15; Henry remained in final at 18, but missed. McCaffrey morning priority did not appear in final 18. The later board differs in candidate identity/threshold as well as ordinal rank. Final relative rationales/time of specific changes not independently recovered, so cannot assert that any particular gate, injury check, or football heuristic caused the observed improvement. Same outcomes recur across versions, neither a clean treatment-control comparison nor a new independent slate. Compare to W15 where 23/24 final names were original REV2 names, 22 exact thresholds; the evidence suggests meaningful between-week differences in degree of board revision, not proof more revisions are inherently good.

Named cases: Morning Fannin 40+ cleared at 45, later main 40.5 cleared but higher rung lost, one actual underlying game; avoid attributing ladder duplication to independent accuracy. Morning Henry recent 10-carry collapse/QB change explicitly flagged even while PRIORITY and remains late lower rank; 26 actual rush yards. Original London one current Dalton start and weather flagged as HOLD, recovered final rank4 cleared at 126; prior uncertainty does not vanish just because outcome cleared. Morning REJECT Monangai U80.5 acknowledged Swift uncertainty, actual 82; narrow margin no proof rejection always sound. Historical game-log denominator was stat-row games only (not fully state-reconciled); never treat old counts as validated floor probabilities. Morning HOLD Odunze and PRIORITY McCaffrey had clearing outcomes even though absent from final; no conclusion that final removal was wrong.

## 4. Additional historical evidence: W9 and W10

[129-row historical clearance observation](../../data/research/ranking_audit/2026_wk09_wk10_historical_clearance_observation_v3.csv) uses two **different historical procedures**, not reconstructed PRISM W14–15 rankings.

- W9: all 76 FanDuel cohort rows as archived in [graded gate survivors](../../data/market_track_record/graded/w9_2026_gated_survivors_graded_v1.csv). Crucial: [W9 complete grade](PRISM_W9_COMPLETE_GRADING_V1.md) explicitly states gate as then written had never run live and was a retrospective fit-check on W9; not a prospective independent test, and no original confidence rank. Retain as outcome-known background only. 53 receiving-yards, 23 rushing-yards rows; 76 unique event-player-market groups.
- W10: original [11:53 ET pregame v2 check file](../../data/research/sun_2026_wk10_leg_checks_v2.csv) has 3,016 FD candidate rungs; retain 53 rows already marked pass at least one original tier (one or more archived fails_* fields blank, no new gate). 53/53 unique exact event/player/market/book/line/price matched to Sunday rows of [settled W10 alt grade](../../data/market_track_record/graded/w10_2026_alt_board_graded_complete_v1.csv). 22 distinct event-player-market groups, 21 players; these checks are not final original confidence order nor actual card legs. See [original pregame v2 card record](SUN_2026_WK10_CARD_V2.md) and [W10 grade](PRISM_W10_COMPLETE_GRADING_V1.md) for source, missing-event scope and different historic rules. No additional source eligibility inferred.
- Every row's actual outcome matches exact OVER half-step line. Equal weight per event-player-market (mean all its already-existing rungs, then average groups) avoids heavily weighting one player's ladder; raw row averages also retained via summary. Groups still dependent by player/team/game and repeated week. Do not conflate history rate with model probability or price.

| Archived cohort | Rungs | Event-player-market groups | Mean archived individual historical clearance (group weighted) | Realized clearance (group weighted) |
|---|---:|---:|---:|---:|
| W9 retrospective survivor fit-check | 76 | 76 | 81.74% | 88.16% |
| W10 pregame original tier-pass cohort | 53 | 22 | 82.57% | 72.42% |
| W9 receiving yards only (fit-check) | 53 | 53 | 81.37% | 88.68% |
| W10 receiving yards only (pregame checks) | 30 | 13 | 86.79% | 80.51% |

W10 context-filtered historical mean across same group weighting 81.65% all (vs 82.57% raw), receiving-yards 86.30% (vs 86.79% raw); these are still archived historical frequencies, not forecast probabilities. Realized 72.42% / 80.51% respectively. W10 raw row realized 38/53 = 71.7%, W9 67/76 = 88.2%. Similar archived frequencies had very different realizations across these cohorts, and context-filtering alone did not close W10's gap. Selection methods, price/threshold and game environment differed, W9 fit-check cannot validate W10 or W14/W15 process; no causal or significance claim. Consistent with need to distinguish history from role and opportunity/efficiency stability, not evidence to promote any betting rule.

## 5. Reproduction and next research

Run `python scripts/research/audit_historical_evidence_v3.py` from repo root. Summary and integrity checks tested on clean temporary repository-shaped copy of original derived CSVs; original W14 source extraction/joins validated by exact quote and archive-grade keys in this turn, W9/W10 source join keys preserved per row. Script independently verifies unique joins as recorded, grade direction, original rank coverage, source-rounded means and group-weighted summaries; it does not download Library or rerun production.

Next seek authentic prior ranked artifacts narrowly (W13 remains unavailable, don't keep claiming rank reconstruction; earlier ticket records separate). For historical mechanism investigation, leverage already-graded W10/W11 main markets and archived W12/W13 pregame replay snapshots with verified actual opportunity/participation sources. Need a source-audited named-player chronology of stable role, role change and prior anomaly dispositions; before using a fixture validate scope, timestamp and actuals, don't treat replays as blind data. Earlier production findings V30 remain active and avoid repeating failed positional-average/market-filter hunts. Freeze new prospective observation Week 16 per V2 §5, not new algorithm or card. Add independent slates when genuinely supported, with missing source clearly labeled. Continue checkpoint maintenance per AGENTS.md.
