# AGENTS.md — 2026 Production Operating Contract

**Repository:** `dkaps6/imtiredofthis`

**Purpose:** end-to-end NFL player-prop research and production pipeline.

This file defines how automation should operate the repository after the 2026 production overhaul began. Historical migrations and backtests remain available for research lineage, but they are **not** alternate production entry points.

> **Active research continuity:** before doing new NFL research or resuming a prior chat, read root `CURRENT_NFL_RESEARCH_HANDOFF.md` first. It is the canonical cross-chat ledger of current QB/RB/WR/TE status, exact runs/artifacts, failed-lineage stopping rules, the active opportunity/entitlement architecture, and authorized next steps. After every substantive research milestone, update that handoff on `main` so a future session can resume without relying on chat memory.

> **Continuity maintenance rule:** root `CURRENT_NFL_RESEARCH_HANDOFF.md` must contain exactly **one active TOP checkpoint**. Supersede that checkpoint in place; **do not prepend another TOP checkpoint**. Preserve displaced checkpoint history under `docs/handoffs/` as an archive/deep handoff. A future session must never have to infer which of multiple “TOP” sections is newest.

---

## PLAYER PROJECTION FIRST PRINCIPLE — NON-NEGOTIABLE

This repository builds **individual-player projections**. The named player in his current football situation is the primary scientific unit.

The model must reason in this order:

1. **Player identity** — what this specific player has shown he is: role, usage, trajectory, situational opportunity, efficiency tendencies, role elasticity and projection reliability.
2. **Current role/state** — what is true now: starter status, current-season usage, teammate availability, coaching/QB context, recent role changes and current opportunity trajectory.
3. **Opportunity allocation** — how much of the team's opportunity belongs to this player versus teammates, including high-value opportunity such as goal-line, red-zone, third-down, two-minute and other market-relevant situations.
4. **Opponent/environment** — what obstacle this player faces this week: defensive strength, matchup, game environment and other source-qualified context. The environment can make the path easier or harder; it does **not** define the player.
5. **Market-specific outcome** — carries, targets, receptions, yards, touchdowns and other markets ask different football questions. A player can be a weak yards candidate and a strong touchdown candidate without contradiction.
6. **Reliability** — how much confidence should be placed in the named-player projection given his own historical difficulty/state.

Historical position aggregates remain useful as priors, shrinkage, sparse-player fallback, calibration context and QA guardrails. They are **not the primary object of optimization**.

**Position-level average MAE/RMSE is a downstream diagnostic, not the modeling objective.** Individual players generate those aggregate errors. Reducing aggregate error by improving named-player projections is valid; chasing a lower position average without understanding which players/situations drive it is not sufficient evidence of progress.

A research result must therefore be interpreted at the player level whenever the hypothesis is player-specific:
- stable player identity and strictly-prior player evidence;
- per-player heterogeneity / named-player diagnostics;
- current role and teammate competition;
- market-specific opportunity quality;
- player- and game/team-dependent inference where applicable;
- position aggregate metrics only as guardrails.

Do not declare a position "solved" merely because its average metric is acceptable. Do not erase meaningful player differences to make a position-wide number look cleaner.

Canonical architecture note:
`docs/research/PLAYER_IDENTITY_ROLE_STATE_ARCHITECTURE_V1.md`

This principle is additive to the validated production stack. Do not kill or rewrite prior promoted science merely to satisfy it; use it to drive the next level of player individualization.

---


## PLAYER-STATE ANOMALY INVESTIGATION GATE — NON-NEGOTIABLE

**Anomalies are questions, not trends.**

Before any recent game, streak, split, or box-score sequence is allowed to become evidence of a named player's role, trajectory, efficiency, reliability, or market-specific expectation, explain materially abnormal observations first.

A mandatory investigation is triggered by things such as:
- abrupt stat/usage discontinuity versus the player's baseline or adjacent games;
- zeroes or near-zeroes after normal production;
- missed games / DNPs / inactive states;
- sudden snap, route, carry, target or opportunity changes;
- partial games / early exits;
- return from injury;
- quarterback, starter, coaching or teammate-context changes;
- other obvious game-state/context discontinuities that could explain the observation.

At minimum reconcile, when source-valid:
- injury/practice/game designation and whether the player was limited;
- active/inactive/DNP status;
- snaps, routes, carries, targets and participation;
- early exit / partial-game state;
- QB/starter and meaningful teammate availability changes;
- return-from-injury state;
- relevant game environment when it plausibly caused the anomaly.

Every abnormal observation should be state-labeled before it enters trajectory logic, e.g.:
`HEALTHY_FULL`, `INJURY_LIMITED`, `PARTIAL_GAME`, `DNP_INACTIVE`, `RETURN_FROM_INJURY`, or `UNRESOLVED_CONTEXT`.

Do **not** turn a contaminated observation into a recent-trend signal merely because it appears in a game log.

If the cause cannot be resolved, fail closed: mark the player-state/trajectory inference uncertain and do not use that observation as affirmative evidence for a bet, model adjustment, or role-decline/role-growth claim.

The required question is not only **"what happened?"** but **"why did this look different?"** before PRISM learns from it.

---

## 0) Canonical production authority

The only canonical production orchestration path is:

`.github/workflows/full-slate.yml`

The old `engine/engine.py` path is retired and intentionally fails closed. Do not recreate or invoke a second production pipeline from legacy scripts.

Current production order:

1. resolve `SEASON`, `PRIOR_SEASON`, slate date and authoritative NFL week;
2. build current Ourlads roster/roles;
3. build authoritative team/week schedule map;
4. optionally fetch current player props/game odds;
5. build team context with explicit active/prior provenance;
6. build promoted M89/M90 QB context;
7. build weather and injuries;
8. build coverage/WR-CB context;
9. optionally build current-season PBP enrichments;
10. build PlayerForm prior/current evidence;
11. build canonical context, Bayesian, ML, State and rule components;
12. materialize promoted ensemble calibration status;
13. build the promoted football-only RB P3 Week-1 rushing context;
14. assemble deterministic sportsbook pricing rows when live props are available;
15. run joint simulation/pricing;
16. for QB passing yards, apply the promoted M89/M90 football-only synthesis before sportsbook comparison;
17. for 2026 Week-1 RB rushing yards, apply the promoted `RB_P3_SYNTHESIS_V1` football-only mean before sportsbook comparison;
18. run strict audits and upload artifacts.

Do not bypass this order when producing live 2026 projections.

---

## 1) Runtime season contract

Production defaults are:

- `SEASON=2026`
- `PRIOR_SEASON=2025`

The authoritative values come from `scripts/config.py` / `scripts/runtime_context.py` and workflow inputs. The NFL week must come from `data/team_week_map.csv` / schedule authority, never ISO week arithmetic or a hard-coded opening date.

A reference to 2025 is legitimate only when it is explicitly a **prior-season** source, historical validation lineage, or backtest season. A live/current-season field must never silently relabel 2025 data as 2026.

Every important provider/context artifact should eventually expose:

- active season;
- target week;
- source season;
- source/provider name;
- freshness/fetched-at state;
- fallback state (`current`, `prior`, `unavailable`, `stale`).

Use `python scripts/audit_2026_production_readiness.py` during the overhaul. Once its P0/P1 findings are closed it should become a required gate.

---

## 2) Research-to-production rule

Do **not** integrate every migration.

Only validated/promoted winners and the exact artifacts/parameters required to reproduce them belong in production. Failed, source-blocked, forensic and diagnostic migrations remain research evidence only.

Promoted production concepts currently include:

- joint Monte Carlo game environment and finite opportunity allocation;
- empirical-Bayesian player baselines;
- fixed pass/rush opportunity framework;
- gentle pressure adjustment;
- top-five rushing opportunity pool;
- WR hierarchy target-share sharpening while preserving team WR target mass;
- supervised ML v2 and State v2 component models;
- M89 corrected QB stat/context semantics;
- M89/M90 football-only QB passing-yards residual synthesis;
- frozen STACK1 RB ensemble calibration for `rush_att` and `rush_yards`;
- `RB_P3_SYNTHESIS_V1` for **2026 Week-1 RB rushing yards only**, using the exact STACK3 Week-1 route `WEEK1_STACK_OVERRIDE`.
- `RB_CARRY_SHARE_RECENCY_V2` (2026-11-24, replaced V1 the same day): an RB/FB with >= 3 current games feeds Bayes `0.15 x season-to-date + 0.85 x last-3 snap games` carry share, only when all three window games are state-labelled `HEALTHY_FULL` from snap counts and the injury report; otherwise season-to-date is kept (`scripts/modeling/rb_carry_recency_v2.py`, shared by `scripts/player_form_v2.py` and its validation);
- `RB_RECEPTIONS_OPPONENT_ADJ_V1` (2026-11-24): non-Week-1 RB receptions mean x `(1 + 0.1932 x D)`, D = shrunk opponent RB-receptions-allowed ratio, strictly prior (`scripts/modeling/rb_receptions_opponent_adj_v1.py`). Record: `docs/production/RB_MODEL_FIXES_PROMOTION_2026_11_24.md`.

A model is not fully integrated merely because its Python module runs. Its **validated calibration/weights, feature semantics and provenance** must also survive a clean production checkout.

Broad QB mean-projection research is frozen after M90. Production fixes are allowed; a new generic QB feature hunt is not.

The RB P3 Week-1 promotion is also frozen. Its historical high-end ceiling-compression limitation remains documented and must be tracked prospectively. **Weeks 2–18 P3 enriched allocation is not promoted by the Week-1 decision** because its historical availability/injury source-timestamp contract remains unresolved. Production must fail closed rather than silently route future weeks through the Week-1 parent or an unqualified W2–18 implementation.

Authoritative RB promotion lineage is documented in `docs/production/RB_P3_WEEK1_PROMOTION_2026_09_05.md`.

---

## 3) Sportsbook separation contract

Sportsbook player lines/odds are comparison/decision information unless a model is explicitly labeled market-assisted.

For the independent football projection:

- sportsbook variables must not construct QB synthesis features;
- sportsbook variables must not construct RB P3 context, carries, efficiency or synthesis means;
- sportsbook variables must not train MC/ML/State ensemble weights;
- postgame forensic/casebook variables must never enter pregame prediction;
- market-assisted outputs must remain separately labeled and must not silently replace the football model.

For promoted Week-1 RB rushing yards, `data/rb_rush_synthesis_context.csv` must be built and validated before sportsbook comparison. Final sportsbook lines/odds may grade and price the already-frozen football distribution but may not alter `rb_synthesis_proj`.

Audit other markets during the 2026 overhaul because legacy game-odds context may still influence some non-QB simulation paths.

---

## 4) Provider behavior

Provider failures should be handled according to the importance of the data, not with one blanket rule.

**Required identity/core inputs** (schedule, roster/slate identity, required production model artifacts) should fail closed if missing or internally inconsistent.

**Optional enrichments** may fail softly, but the failure must be visible and the artifact must be labeled unavailable rather than silently reusing stale cached data.

Never treat file existence alone as proof that an artifact is valid. Validate schema, rows, season/week and provenance.

Current key source families include:

- nflreadpy/nflverse — schedules, weekly player stats, PBP;
- Ourlads — current roster/depth roles;
- Sharp Football — team tendencies/context enrichment;
- ESPN/NFL.com/nflverse — injury context depending on builder;
- NWS + authoritative schedule/stadium map — weather;
- FantasyPoints/other WR-CB sources — optional coverage enrichment;
- The Odds API — live sportsbook props/game odds when explicitly enabled.

Do not reactivate legacy GSIS/API-Sports/MySportsFeeds paths merely because credentials or old files exist. They require an explicit 2026 source/semantic audit before use.

---

## 5) Canonical artifacts

Protect these schemas/meanings unless a migration explicitly versions them:

- `data/team_week_map.csv` — authoritative schedule/team/opponent/week map;
- `data/roles_ourlads.csv` — current roster/depth roles;
- `data/team_form.csv` — active-slate team context with provenance;
- `data/qb_promoted_team_context.csv` — M89/M90 corrected QB team context;
- `data/rb_rush_synthesis_context.csv` — promoted football-only P3 RB rushing context for the qualified target week;
- `data/player_game_logs.csv` — historical weekly player evidence;
- `data/player_form.csv` / `data/player_form_consensus.csv` — current pregame player evidence;
- `data/model_ml_diagnostics.csv` / `data/model_state_diagnostics.csv` — current component diagnostics;
- `data/model_ensemble_weights.csv` — **promoted/frozen** production ensemble calibration by market;
- `data/model_ensemble_diagnostics.csv` — current production calibration status;
- `data/metrics_ready.csv` — canonical pricing input rows;
- `outputs/props_raw.csv` / `outputs/odds_game.csv` — sportsbook inputs when live odds enabled;
- `outputs/props_priced_clean.csv` — final priced projection output;
- `model/qb_pass_synthesis_v1.json` — transparent M89/M90 deployment fit.

Do not silently rename/drop required columns. Add explicit versioned migrations when semantics change.

### 5a) Artifact durability — an artifact is transport, not storage

GitHub Actions artifacts expire. For a public repository the maximum
`retention-days` is **90**; there is no value that means "keep forever". Every
upload in this repository is therefore pinned at 90, but that is a ceiling, not
a solution.

**Anything that must survive the season belongs in git.** A result that only
exists as an artifact is a result with an expiry date on it.

This is not hypothetical. The Weeks 3-5 2026 priced boards are **permanently
lost**: `full-slate.yml` uploaded them with `retention-days: 7` while a
research capture in the same job used 90, and the durable archive was not
added until after those artifacts had already expired. Those slates can never
be graded at row level again, and the sportsbook lines in them came from a
one-time paid OddsAPI acquisition that cannot be refetched at any price.

Rules:

- a workflow that produces a result worth citing later must **commit** that
  result, not merely upload it;
- paid sportsbook boundaries (`outputs/props_raw.csv`, `outputs/odds_game.csv`,
  `outputs/props_priced_clean.csv`) are unrepeatable and must be archived to
  `data/market_track_record/` on every live-odds run;
- research conclusions belong in `docs/research/` with the supporting rows in
  `data/`, so a future season can reuse the finding without re-running the
  study;
- cite a run id for provenance, never as the place the evidence lives.

If an output is genuinely too large to commit, say so explicitly in the
handoff and record what regenerating it would cost. Do not leave the decision
implicit in a retention setting.

---

## 6) Current Full Slate usage

The workflow is manually dispatchable. Inputs include:

- `season` (default 2026)
- `prior_season` (default 2025)
- `date`
- `fetch_live_odds`

Prefer a **no-live-odds dry run** first during production changes so provider/context/model plumbing can be checked without Odds API credits. Then run a controlled live-odds slate.

When live odds are disabled, PlayerForm should build its universe from Ourlads + authoritative schedule and must not consume stale props placeholders. The promoted RB P3 Week-1 context must still build successfully in no-odds mode.

---

## 7) Production validation requirements

A production run should fail rather than claim success when:

- active season/week identity is unresolved;
- team/opponent identity is ambiguous;
- required roster/schedule artifacts are empty;
- promoted QB synthesis exists but the calibrated pass-yards ensemble base is unavailable;
- promoted QB context cannot be built for all required teams;
- an official-attempt conversion is missing/out of range;
- a priced QB pass-yards row bypasses the promoted synthesis;
- Week-1 RB P3 context is missing, empty, duplicated, contains identity/opponent mismatch, or reports sportsbook input use;
- a Week-1 `rush_yards` row does not have a calibrated generic STACK1 ensemble diagnostic;
- a priced Week-1 `rush_yards` row bypasses `RB_P3_SYNTHESIS_V1` or uses a route other than `WEEK1_STACK_OVERRIDE`;
- `run_pricing_v2.py` is asked to price promoted RB rushing yards outside Week 1 before a separate W2–18 promotion exists;
- a source is labeled current while its source season is actually prior/stale.

Expected QB pricing audit columns include:

- `mc_proj`
- `ml_proj`
- `state_proj`
- `ensemble_proj`
- `qb_synthesis_proj`
- `qb_synthesis_correction`
- `qb_synthesis_version`
- `qb_attempt_conversion`
- `qb_pred_attempts`
- `qb_pred_ypa`

The final QB `model_proj` must equal the promoted synthesis mean within numerical tolerance.

Expected promoted RB Week-1 pricing audit columns include:

- `mc_proj`
- `ml_proj`
- `state_proj`
- `ensemble_proj`
- `rb_synthesis_applied`
- `rb_synthesis_proj`
- `rb_synthesis_version`
- `rb_synthesis_route`
- `rb_stack_implied_ypc`
- `rb_ypc_fallback_used`

The final Week-1 RB `model_proj` for `rush_yards` must equal `rb_synthesis_proj` within numerical tolerance. MC/ML/State/ensemble values remain visible as diagnostics; P3 is the authoritative final football mean for this market/week.

---

## 8) Testing and audits

Before merging production changes:

```bash
python -m compileall scripts engine tests
python scripts/utils/audit_repo.py --strict
pytest -q
```

During the 2026 overhaul also run:

```bash
python scripts/audit_2026_production_readiness.py
```

Do not weaken a truth/integrity gate to make a run green. Fix the data/source/semantic mismatch or label the source unavailable.

---

## 9) Overhaul priorities

The authoritative roadmap is `docs/production/2026_MAIN_BRANCH_AUDIT.md`.

Current order:

1. P0 correctness blockers;
2. Team Context v3 / provenance cleanup;
3. provider 2026 readiness matrix;
4. roster/player Week 1 readiness;
5. research-to-production promotion ledger;
6. 2026 dry run + controlled live run;
7. resume RB, WR and TE model refinement on the corrected production foundation.

Do not spend production-overhaul time rewriting historical/backtest code simply because it contains 2025. Historical years are expected there. Focus on code that is executed by, imported into, or supplies artifacts to Full Slate.

---

## 10) Weekly ticket cards — the operator's rules, not a session's

**Before anything else, read `docs/research/OPERATOR_LEDGER_V1.md`**: every instruction the operator has
given, every lesson that was lost and re-taught, and what the record shows (written 2026-12-04
after a full review of the saved session and the repo; long chats are compressed and lose his
corrections, so this file is the memory). Add to it after every slate.

**Before building any card, read `docs/research/YOUR_RULES_PLAIN_ENGLISH.md`
(the CURRENT RULES block), `docs/research/MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1.md`
and `docs/research/PRISM_ALT_CUSHION_STRATEGY_2026_W9.md`.** Those are the
operator's rules with his words and dates. Do not rebuild them from a chat
summary.

On 2026-11-15 a session working from a compressed summary rebuilt the Sunday card
five times and reapplied rules the operator had removed (one leg per game) or never
gave ("model probability must beat the price" as a hard filter, tier minimums of
+500/+1200/+3000). Never do that again: if a rule is not in the CURRENT RULES
block, it is not a rule.

Tooling that implements checks: `scripts/research/build_slate_alt_legs_v1.py`
(candidate rungs), `scripts/research/build_alt_cards_v1.py` (the nine gates),
`scripts/research/audit_card_legs_v1.py` (per-leg checklist incl. team change and
teammate context), `scripts/research/validate_ticket_card_v1.py` (ticket rules).
`scripts/research/build_weekly_alt_card_v1.py` was written on 2026-11-15 and
still enforces one leg per game; do not use its ticket assembly until that is
removed. Same-day news (inactives, trades, IR) is applied as a quarantine and the
check is re-run; never hand-pick a replacement and never relax a gate to fill a
ticket.
