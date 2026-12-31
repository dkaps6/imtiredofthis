# V76 — Named-player route / opportunity mechanisms: Week 13 retrospective

**Status:** 2026-12-28. Research only, no change to PRISM production projections, ranking, or ticket rules. Builds on V75; the objective is individual-player opportunity in context, not optimizing position aggregate error. Historical outcomes already existed; not a blinded test or demonstrated forecast improvement.

## What changed

V75 could decompose team opportunity and player share, but not determine if a target change reflected routes run or targets earned on those routes. Acquired actual provider charted route and snap counts, personnel, dropbacks, aDOT, pass/rush and receiving tables for Weeks 9–13 from RotoWire. Preserved source URL, displayed update date, table line numbers, team and identity in the two provider files. Weeks 10–13 cover the actual games of the 28 Week 13 teams; Week 9 has 26 provider team sections and was not independently schedule-completeness checked. Scope is 128 team tables (26/24/22/28/28) and 1,581 player-game rows (322/302/265/341/351). Displayed historical provider article dates precede Week 13 kickoff for W9–12, but original immutable archived versions have not been proven. This is a retrospective reconstruction, not prospective evidence.

Official V72 named target/receiving totals and team totals for W11–13 were used as independent reconciliation. V73 unique official receiving tokens and team budget for W9–10 supplement earlier evidence, only exact unique normalized token plus matching numeric target. 69/78 W11–13 team totals agreed on both yards and targets; nine had mismatches, eight yards-only, Detroit W12 targets 35 vs 36. Yard disagreements flagged separately; target mismatched team blocks strict target reconciliation. Never replace an official target with a vendor target. Route counts are vendor-charted, not independently authenticated on the whole slate. Keep the same provider denominator for routes/dropbacks; e.g. CAR club 58 snaps vs vendor 54 plays is a genuine scope discrepancy. Blanks are unknown, except official recorded zero targets plus positive provider routes qualifies as zero. No zero imputation for absent route count. A player row does not establish a full healthy game.

982 exact target/usable route pairs (W9 101, W10 108, W11 215, W12 269, W13 289). Full identity field 515 (all 509 prior V75 identities plus six provider-only); same display token such as J.Ford retained separately by identity. Every identity's availability/validation status explicit. **189 strict current vs latest two actual prior team games** (87 WR, 58 TE, 41 RB, 3 FB); 24 use W10 due to bye. 100 prior pairs unverified, 164 current provider rows absent (not necessarily inactive), 62 current target/route unverified. A secondary three-game vendor-only sensitivity exists for 128 names with three explicit numeric route/target rows; not an independently validated comparison or promotion criterion.

## Mechanism and measured outcome

Targets = team dropbacks × player route participation (routes/dropbacks) × targets per route. Pool latest two actual prior games, using aggregate denominators rather than averaging percentages. Symmetric three-factor Shapley decomposition uses all six factor orders and exactly reconstructs changed target count (maximum absolute residual 1.78e-15). Largest absolute component: targets per route (117/189), route participation (39/189), team dropbacks (33/189). These are descriptive identities, not causal effects or proof of pregame predictability. All 60 anomaly dimensions across 56 named identities retained, provider snaps for each. Of 31 target flags, 30 strict comparisons: 24 largest rate, five participation, one dropbacks; Jameson Williams blocked by DET W12. Remaining 26 rushing and three passing flags use receiving evidence only as context for role, never as causal explanation for their rush/pass metric. All numeric anomaly statuses remain context-unresolved unless separately supported by the companion qualitative ledger.

### Primary case studies (prior two actual games → W13)

| Player | Routes | TPRR | Targets | Decomposition: dropbacks / route share / TPRR |
|---|---:|---:|---:|---:|
| Tetairoa McMillan CAR | 26 → 34 | 28.85% → 29.41% | 7.5 → 10 | +2.289 / +0.041 / +0.170 |
| Tommy Tremble CAR | 20 → 25 | 7.50% → 20.00% | 1.5 → 5 | +0.810 / −0.128 / +2.817 |
| Jalen Coker CAR | 25.5 → 37 | 27.45% → 13.51% | 7 → 5 | +1.655 / +0.680 / −4.335 |
| George Pickens DAL | 31.5 → 29 | 30.16% → 17.24% | 9.5 → 5 | −0.319 / −0.275 / −3.906 |
| CeeDee Lamb DAL | 32 → 27 | 34.38% → 33.33% | 11 → 9 | predominantly route participation |
| Ryan Flournoy DAL | 22 → 30 | 2.27% → 16.67% | 0.5 → 5 | −0.115 / +0.863 / +3.752 |
| Justin Jefferson MIN | 33 → 40 | 33.33% → 47.50% | 11 → 19 | +2.879 / −0.050 / +5.171 |
| T.J. Hockenson MIN | 25 → 31 | 26.00% → 12.90% | 6.5 → 4 | target rate dominates |
| Tai Felton MIN | 26 → 21 | 25.00% → 14.29% | 6.5 → 3 | route and rate loss |

**Carolina:** Dropbacks 31.5→41; 12 personnel 31%, 47%, 54% W11–13; team aDOT 7.1, 8.4, 4.7. The Dec 6 pregame club report specifically identified pressure-beating in-breakers involving McMillan and an RPO with Tremble as a flat option. Postgame Canales reported Minnesota blitzed on 58.5% of dropbacks; Young 16/21, 192 yards against blitz as reported by team. Tremble gained 36 of his 40 yards after catch per opponent team report, provider recorded four total air yards across five targets. McMillan's target gain predominantly team volume with stable rate. Tremble's increase predominantly target rate, despite near-stable route share; Coker ran more routes but sharply lost rate. This is a plausible, specifically pregame-articulated short-pass opportunity mechanism, with pressure adaptation corroborated afterward. **No exact RPO or in-breaker target counts available**, so do not assert those specific calls caused each target.

**Dallas:** Dec 4 pregame club preview prescribed quick throws including slants against Seattle. Team passing depth was 12.4/11.3/7.3/12.6/5.4 W9–13 and dropbacks 34.5→33; W13 PROE −14.6%, starters removed for final drive. Pickens target rate collapsed, Lamb rate stayed near flat but route participation fell, Flournoy's route and rate rose; the latter had seven targets on 45 routes W10 and three on 37 W9, so five targets is not unprecedented. Quick passing consistent with shorter depth; slant distribution and read progressions not obtained. Do not infer permanent takeover or identical environmental effects across WRs.

**Minnesota:** Dropbacks 37→45; W9–13 aDOT 9.5/5.6/8.4/6.3/7.0. Jefferson target rate increased meaningfully; Cousins QB context distinct from W9 Wentz/Brosmer and W11 mixed Cousins/Wentz. Film analysis described an open middle-field post after outside leverage and an unbracketed explosive when nickel dropped into flat; separate Hockenson play-action example. Club cited NGS 10/19 Jefferson targets with 3+ yards separation versus season 40%; not proof Addison alone created space. Addison returned from thumb injury (31 snaps, 21 routes, five targets); Cody White 28 routes and zero official targets. Hockenson ran more routes but took fewer targets, caught all four for 68; Felton lost routes and rate. Named target entitlement is not snap/route access; no complete chart of exact coverage or play-action targets.

### Further player-state cases, not limited to original ranked players

- KC Emmett Johnson: 20→1 carries; Kenneth Walker returned from three-game vacancy, with postgame PFF describing resumption of normal early-down/receiving split. Emmett still 29 snaps/16 routes/3 targets. Earlier workload only appropriate for vacancy state; scope rushing vs receiving separately.
- IND Josh Downs: 12→21 routes, 37.5→47.6% TPRR, 4.5→10 targets; participation plus rate; no fully authenticated opponent coverage or cause.
- WAS Jayden Daniels: confirmed in-game ankle injury/exit, nine snaps, four pass attempts, one rush. Exclude full-game role interpretation; not predictably pregame.
- ARI Josh Johnson: pregame Dec 4 NFL announcement named Kedon Slovis starter. Four snaps, one pass attempt. Distinguish projected starter from actual replacement. McBride 28→24 routes and 41.07→16.67% TPRR; Harrison Wallace 19→27 routes, 31.58→37.04%. QB change pregame known, transfer of target entitlement not proven causally.
- TEN Xavier Restrepo: 5.5→14 routes, 27.27→50% TPRR, 1.5→7 targets despite dropback contraction. Official Dike out on Friday report gives pregame vacancy evidence; postgame alignment evidence supports slot hypothesis. Ridley played 24 snaps/11 routes and zero targets; never label DNP. Replacement beneficiary and persistence remain separate questions.
- DEN Sutton: 29→13 routes, 17.24→0% TPRR, five→zero targets despite 37 snaps; Evan Engram 24.5→15 routes, 20.4→0%, 28 snaps. Payton cited flow, journalist noted returned competition; no definitive sole cause.
- PIT Rico Dowdle: eight→two carries, seven snaps; local report of in-game injury exit. Partial game reported, not independently club-confirmed here.
- TB Bucky Irving: 16.5→30 carries, 53 snaps; Gainwell IR and no other RB carries per postgame snap review. Receiver competition/return context also recorded; no unnecessary inference of healthy complete future entitlement.
- HOU David Montgomery: pregame report available after foot issue, but no proof reduced attempts due to injury; separate availability from usage.
- BAL Isaiah Likely, CIN Ja'Marr Chase: large rate jumps (Likely 9.1→39.3%, Chase 20.9→48.9%), remain open mechanism cases, not assumed scheme explanations.

See qualitative ledger for direct URLs, timing, supported scope and limitations; 23 evidence records, not 23 newly verified causal claims. Many more names have quantitative evidence than causal sources. Current health/availability and causal route/coverage attribution remain unresolved for much of field.

## Actionable next stage — no model change
1. For each named player's strictly prior eligible state, estimate team dropback range, player route participation range and TPRR range separately. Track QB, teammate availability, injury exits, personnel, formation and situation. Preserve prior actual windows, not calendar weeks, and explicit zero vs absent. Role change invalidates pooling across states without justification.
2. Record a dated opponent mechanism and a named player path **before** the historical target game's answer is accessed in future replays: e.g. pressure rate + route/concept + relevant alignment/source + competing receivers. Distinguish actual opponent film/chart data from article prescriptions.
3. Validate repeatability across independent W14–16 historical slates in chronological frozen predictions, on all covered names, including nonselected cohort, and compare static prior team-share baseline to component baseline and to any source-backed state-conditioned alternative. Historical knowledge remains a leakage caveat; freeze inputs and predictions before joining outcomes; evaluate reliability per named player. No automatic multipliers or promotions from this result.
4. Obtain source-qualified actual concept × player targets and route counts if accessible. If not, mark blocked (not substitute aDOT for slants, or zone percentages for a named player's route). Resolve remaining V75 flagged state cases with dated official injury reports and actual partial-game/rotation evidence; carry all 60 dimensions forward.

## Artifacts (read-back exact on main)
- `data/research/ranking_audit/2026_wk09_wk13_route_provider_team_sources_v76.csv`
- `data/research/ranking_audit/2026_wk09_wk13_route_provider_player_rows_v76.csv`
- `scripts/research/prism_route_mechanism_replay_v76.js`
- `data/research/ranking_audit/2026_wk09_wk13_route_target_reconciliation_v76.csv`
- `data/research/ranking_audit/2026_wk13_full_field_route_mechanism_replay_v76.csv`
- `data/research/ranking_audit/2026_wk13_anomaly_route_overlay_v76.csv`
- `data/research/ranking_audit/2026_wk13_route_concept_state_evidence_v76.csv`

Replay script is research-only; first header comments inherited from earlier scaffold (V74), not the actual version or freeze claim. The V76 logic and output names are canonical. Seven artifact texts were fetched after commit and matched original bytes; numeric checks performed on original computed objects. Not a clean independent rerun from checkout. No production code or outputs modified.
