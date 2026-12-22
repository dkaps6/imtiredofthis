# PRISM ranking research V4 — named-player opportunity chronology (2026-12-22)

Research-only follow-on to V1–V3, not a model change, new rule/checklist, probability fit, rerank, or ticket instruction. Preserve the frozen Week 13–16 rules, V30, and player-first football read. The original ranked rows remain unchanged. The purpose is to document where the football evidence did and did not describe the realized player path, and retain the contemporaneous evidence for prospective observation.

## 1. Scope, lineage and coverage

- Cohort fixed from unique player/team/market keys on the recovered Week 14 **Sunday** final list (16 rows / 12 distinct keys) and recovered Week 15 **Sunday** refreshed final list (24 distinct keys). Union 31; intersection 5. Repeated Week 14 ladder rungs are not independent players. Original final W14 ordering remains a postgame recovery, not independently authenticated contemporaneous rank. Neither list is an independent holdout: known outcomes selected the research question.
- Six `player_form_consensus.csv.gz` files under `data/market_track_record/replay_inputs/2026_wk{NN}/` verified against manifest uncompressed SHA256; unique exact name/team rows per snapshot. Source raw hashes and run identifiers retained in chronology. W10/W15 latest replays contain only Monday's two teams, not full Sunday. W10 two same-run Monday cohort records may be used as such; W15 Monday form is explicitly not attached to Sunday dossier. A missing team, player, historical grade or field is not a zero or a bye/inactive diagnosis.
- W10 and W11 source grades: `data/market_track_record/graded/w10_2026_mainline_board_graded_v1.csv` (blob f55584998e880d0447ba4d40b34b391e9f9d55c5) and `w11_2026_mainline_board_graded_complete_v1.csv` (blob b3b030a709d4cb07546476abbd3f3186a203e303). Join on exact player/team/market, ensure unique event and actual across all duplicate book/side rows; not separate observations, no historical rank inference. W10 Fannin not played (actual left blank). W11 source snap share belongs to postgame grade; not a pregame observation. Source run equality recorded separately.
- W12/13 grade totals not authenticated in this pass. No inferred actuals included there. W14/15 actuals from previously reconciled final Sunday rows only (not full market-grade search); W15 exact source gamebook in previous V2 evidence CSV. Do not claim 186 independent outcome cases.

| Week | Form rows / teams | Cohort form matches | Joined played/recovered actuals | Matching form/grade run |
|---|---:|---:|---:|---:|
| 10 | 36 / 2 (Monday only) | 2 | 23 (+1 not played) | 2 |
| 11 | 421 / 24 | 24 | 24 | 22 |
| 12 | 374 / 22 | 23 | not joined | n/a |
| 13 | 430 / 26 | 24 | not joined | n/a |
| 14 | 495 / 28 | 28 | 12 | 12 |
| 15 | 36 / 2 (Monday only) | 0 Sunday | 24 | n/a |

[186-row chronology](../../data/research/ranking_audit/2026_wk10_wk15_named_player_state_chronology_v4.csv) (31 keys × six weeks). Form historical cumulative-share fields are as archived, not guaranteed validated denominators or present-starter role estimates. Preserve distinct raw `role`, `depth_role`, stable identity, `current_games`, shares, conversion, and independent W15 dossier fields. A blank recency field can simply be absent from source schema. W15 dossier percentages and labels retained as originally recorded; not presumed authoritative and not substituted for replay measures.

## 2. What the paired cases actually show

[Exact five unique overlaps and source-backed opportunity panel](../../data/research/ranking_audit/2026_wk14_wk15_paired_opportunity_v4.csv). Official gamebook receiving tables supply targets, catches, yards and team **recorded targets** (not total pass attempts). Richardson QB official NFL game log supplies attempts, completions and yards. W14 rank is original recovered rank including repeated rungs; W15 rank as recorded. Raw values from gamebooks override impressions (Otton W14 nine targets, not twelve). Every pair reported, not cherry-picked failures.

| Player | Week 14 targets/attempts → yards | Week 15 targets/attempts → yards | Observed difference |
|---|---|---|---|
| Cade Otton | 9 targets, 9 catches, 65 | 2 targets, 2 catches, 32 | team targets 43→30; player share 20.9%→6.7%; efficiency recovered some yards (7.22→16.00 Y/T). |
| Anthony Richardson | 31 attempts, 19 completions, 210 | 32 attempts, 18 completions, 145 | similar passing volume; 6.77→4.53 Y/A. |
| Drake London | 12 targets, 8 catches, 126 | 1 target, 0 catches, 0 | documented in-game concussion forced early exit (Falcons Dec 20 status); not normal role/efficiency comparison. |
| Pat Bryant | 6 targets, 4 catches, 79 | 9 targets, 7 catches, 84 | team targets 33→39; share 18.2%→23.1%; Y/T 13.17→9.33; volume increased even as per-target yield fell. |
| Isaiah Likely | 12 targets, 7 catches, 66 | 5 targets, 2 catches, 20 | team targets 30→18; player share 40.0%→27.8%; Y/T 5.50→4.00. |

For eligible numeric comparisons, define V=realized targets or pass attempts, E=actual yards/V. Exact symmetric additive identity: change in yards = (V15−V14)×mean(E14,E15) + (E15−E14)×mean(V14,V15). Otton −81.28/+48.28 = −33; Richardson +5.65/−70.65=−65; Bryant +33.75/−28.75=+5; Likely −33.25/−12.75=−46. London decomposition intentionally blank given exposure truncated. These are descriptive allocations of an interaction term, NOT causal estimates, variance explained, forecasting parameters, or a test of new confidence rules.

Earlier actual context where verified: W11 Otton 8 yards/97% snaps, Likely 35 yards/76%, Bryant 32 yards/55%; W10 Likely 127 yards (different run from Monday replay). W14 and W15 repeated individuals therefore illustrate significant variation not captured by a fixed identity label. Those observations alone do not prove what was foreseeable or what belongs in a new ordering.

## 3. Archived source-state lessons (observations, not new rules)

- Richardson W12 and W14 raw role QB3 but depth_role QB1; Bo Nix W14 raw QB2 but depth_role QB1. Their W14 actual pass volumes, and official starting evidence documented in prior dossiers, differ from raw role implication. This is a source-field distinction, not a declaration that either raw field always wins.
- Vele raw WR3/depth WR2 W11–14 with cumulative target share 16.5→16.6→17.0→17.3%; W15 dossier WR2/19% last-three share; actual zero targets. Stable cumulative share does not imply a stable single-game opportunity.
- Bryant archived raw WR3/depth WR2 and cumulative share 10.7% W11, 12.1% W13, 14.0% W14; W12 not covered. W15 dossier WR1/22% last-three, which uses different time horizon and possibly denominator; do not subtract these as comparable statistics. Realized paired W14→15 opportunities 6→9.
- Likely raw TE1/depth TE1 W11–14; cumulative target share 27.2→25.0→24.0→24.7%. W15 dossier 27% last-three; team and individual allocation both declined in actual W15. Otton TE1/TE1 and relatively stable cumulative shares 16.7→15.8→16.1→16.1%, yet 9→2 targets.
- Diggs raw WR1/depth WR2 in W11–14, cumulative target share around 22–23%; W15 dossier WR1, W15 actual 6 targets/74 yards. Tyson raw WR1→WR2, depth WR3; cumulative share 27.7→19.2→19.0→17.7% with only 2→5 current sample games. Season share, recent share and today's verified role are separate evidence, not interchangeable.
- Dossier W15 Cousins >100% attempt-share remains flagged-invalid per V2; no arbitrary clipping or reconstruction of unknown denominator. Never promote archival labels or shares merely because they are available.

## 4. Week 16 observation record (NOT a player-evaluation checklist)

Preserve existing natural football analysis and all binding instructions. The two optional, header-only ledgers are **storage formats** for evidence already being reviewed, not a scoring template, new process, gate, list-size rule, or instruction to conduct the same analysis for every game. A narrative can be as detailed and game-specific as necessary; irrelevant columns remain blank. They do not create or change selections.

- [Pregame record](../../data/research/ranking_audit/2026_wk16_observational_pregame_template_v4.csv): versioned as-of record, original references if already recorded, contemporaneous role/availability evidence with time and source, role-specific sample scope and opportunity/efficiency observations, matchups/environment, contradictions, football narrative. Separate raw archive role and depth role. If information changes during inactives or weather/news check, append new version; retain previous record and source times. No hindsight backfill, no fabricated counts or probability. Original relative rationale is archived as written, only if actually recorded; not recomputed here.
- [Postgame record](../../data/research/ranking_audit/2026_wk16_observational_postgame_template_v4.csv): keyed to exact pregame record/version, participation, team and individual opportunity, conversions and sourced in-game event notes; unknown numeric fields stay blank, actual zeros are actual zeros, void and early-exit distinct. Preserve arithmetic and source conflict notes without editing pregame facts. Do not remove misses or shocks from full reporting.

Next: recover dated W12/W13 actual grades/official participation for this fixed cohort without reconstructing rank, and original W14 final order evidence if available. Expand coverage beyond recovered names only using documented cohorts, dedup and preserve pre/post versions. Prospective Week 16 records must stand alone as pregame observations; only after games can they be compared with actuals. A continued empirical change to rankings needs authorization after freeze, preregistration and untouched holdout; V4 supplies no new rank formula or edge.

## 5. Reproduction and limits

`python scripts/research/prism_player_opportunity_v4.py` from canonical repository root. Reads original archive inputs, verified raw gzip SHA256 and exact Git blobs W10/11, outputs the chronology and paired panel. Locally tested with the exact decompressed SHA-verified source forms, full fetched W10/11 grades filtered to original cohort columns, and original V1/V2 row CSVs; main repo execution not performed here. Official paired facts transcribed in script and source URLs retained; grade joins asserted. No production file edits. This exploratory selected cohort reuses Week 14/15 known outcomes; not proof of causality, edge or improved future accuracy.
