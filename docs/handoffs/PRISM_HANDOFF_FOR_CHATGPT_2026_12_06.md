# PRISM — handoff for a new assistant (written 2026-12-06)

This is everything needed to pick up the PRISM NFL player-prop project without the previous chat.
The owner built PRISM; this file describes his system, his rules and where everything lives.
His rules are his. Do not add, drop or soften any of them unless he asks.

## 1. What PRISM is

- A public GitHub repo, `dkaps6/imtiredofthis`. The working branch is `claude/nice-cori-4qkwqs`;
  `main` receives the archived sportsbook data.
- It is an end-to-end NFL player-prop pipeline. It projects individual players: role, usage,
  teammates, opponent and game environment. It prices FanDuel props and builds parlay "cards"
  each week.
- Production runs only through `.github/workflows/full-slate.yml`, a manual GitHub Actions dispatch.
  - Inputs: `season`, `prior_season`, `date`, `fetch_live_odds`, `fetch_alt_lines`,
    `event_window_start`/`end`, `odds_capture_label`.
  - Live odds come from The Odds API, which is paid. **Never pull odds without the owner's OK.**
  - 334 credits were left on 2026-12-06. A full Sunday pull costs about 150; one game costs about 10.
  - If a paid pull fails a data gate, re-gate the saved capture instead of paying again: set
    `reuse_paid_odds_run_id`, `reuse_paid_odds_artifact_id`, `reuse_paid_odds_artifact_digest`
    and `reuse_paid_odds_regate=true`.
- Archiving the paid data:
  - Dispatch `.github/workflows/archive-market-track-record-v1.yml` on `main` with
    `source_run_id`.
  - Boards land in `data/market_track_record/boards/`, alt lines in `alt_props/`, game lines in
    `game_odds/`.
  - GitHub artifacts expire after 90 days, so anything worth keeping is committed to git.
- Read these first, in the repo:
  - `AGENTS.md`;
  - `docs/research/OPERATOR_LEDGER_V1.md` (every instruction he gave and every lesson);
  - `docs/research/YOUR_RULES_PLAIN_ENGLISH.md` (the CURRENT RULES block);
  - `CURRENT_NFL_RESEARCH_HANDOFF.md`.

## 2. His card format

- Five tickets: **SAFE, MODERATE, MEDIUM, HIGH, LOTTERY**. FanDuel only.
  - **SAFE** must be strictly over **+150** (his decision, Dec 5: "Not sacrificing the safe
    odds... The point of the parlay is to get + juice on great easy plays").
  - **HIGH and LOTTERY** over +600.
  - **LOTTERY** at least +24,900: "plausible if everything goes to plan".
- What the tickets are for:
  - SAFE and MODERATE return the bankroll.
  - MEDIUM, HIGH and LOTTERY are the paydays. His people want big payouts from small stakes,
    built by stacking well-validated minus-money legs.
- Every leg carries the player's **team, position and game**, plus a written **football reason**.
- Wording: say "receiving yards", "rushing yards", "passing yards" and "receptions"; **never
  "rec"**. "6+" means 6 or more.
- Single-game slates (TNF, SNF, MNF) are built around one game script, differently from Sunday.

## 3. His hard rules (frozen through week 16; a leg that fails one is off)

1. The player is active and his role this week is real: inactives, injuries, trades and role
   changes all checked.
2. No leg over +500. No WR or TE catch counts.
3. A player can be on at most 2 tickets; the lottery doesn't count toward that.
4. Every leg has a written football reason.
5. Rule 26, the price check for every leg:
   - **−150 or shorter:** he cleared that number in 80%+ of his games this season (5+ games),
     4 of his last 5, with a steady snap share.
   - **−149 to +500:** the model has him over the book's main line, and the rung is no more than
     25% above the projection.
   - Role-change exception (starter ahead of him out, promotion, new QB): allowed, but always
     flagged.
6. **No QB rushing yards, over or under.**
7. A deep-dive dossier on every player, with every RED flag answered.
   - RED flags are role and availability facts: snap drop, teammate returning, first game back,
     injury designation.
8. The safer ticket holds the safer number. Same player on two tickets: SAFE gets the lower
   OVER line.
9. No anytime touchdowns.

**Not his rules — never apply them:**
- one leg per game;
- "model probability must beat the price" as a hard filter;
- tier minimums like +500, +1200 or +3000;
- limiting legs to QB lines.

The game itself is not capped; a different validated player from the same game is fine.

**Information shown on every leg, never a block:** the model's lean, matchup ranks, the floor,
the G-gates, and the leg-type record.

Two proposals are still his to decide:
- (1) return to a "week 7" build for SAFE and MODERATE: QB passing yards and WR/TE receiving-yards
  alts at about −130 to −300, 3–4 legs;
- (2) price discipline: take the rung that pays fairly, not the deepest one.

## 4. What the record shows (measured, not opinion)

- **His week-7 era was the best documented.**
  - Legs were QB passing alts at 175+/200+ and WR/TE receiving alts at 20–40+, priced −130 to
    −300.
  - Receiving yards returned +10%; passing yards +18%; SAFE won 3 of 4.
  - Later builds used deeper rungs (around −340) and lost (−9%).
- **Our legs hit at about their implied price.**
  - Own-record floors alone are not an edge.
  - Weeks 9–12: the rule-26 checks ran about break-even, −2.5% to 0%.
- **Wind is measured.** In 2022–25 games at 15–19 mph:
  - receivers ran a median 77% of their own normal yards (n=180);
  - QBs ran 85%;
  - RBs were unaffected;
  - at 20+ mph, receivers ran 71%;
  - cold under 35°F with calm wind had no effect.
- **"Defense vs this role" does not predict.** Tested walk-forward on weeks 5–12, correlation was
  about 0. The exception: QBs facing the five toughest pass defenses ran about 11 yards under
  their own average.
- **+500 legs** hit 7.1% where 10.5% was needed, a −36% return.
- **Known model defects:**
  - it projects star RBs and WRs too low (Gibbs projected 67 against a 103.5 main line);
  - it is overconfident by 12–30 points;
  - pass share is constant at 0.57;
  - targets vacated by injured players are not redistributed;
  - the weather step reads midnight kickoffs.

## 5. Lessons paid for (do not repeat)

- A floor built on the whole season hides a role change. Check games since the change: new QB,
  receivers out, teammate back.
  - Stafford's yards collapsed after Nacua and Adams went on IR.
  - Lawrence lost 31% of his team's targets this week.
- **Do not let a player's own record override the model when the model says no on the same leg.**
  On Dec 6, Bijan was given 50% against the 81% his price needed, with Detroit's run defense
  flagged toughest. He ran for 18.
- A yards floor built on few, explosive targets is fragile. Jameson Williams had 5 of 11 games
  with 4 or fewer targets, then got 2 targets and 28 yards.
- Never present a guess about a backup QB as a read. "Dalton would lean on the run" was wrong;
  he threw 40 times.
- Check the current roster (trades, cuts), returners from long IR stints, and name suffixes
  across sources ("Joe Milton III" vs "Joe Milton").
- Verify by running every line through the same printed checklist, not by re-reading. Show what
  was not covered: unders, main lines, role changes.

## 6. Tools in the repo (all research-only; run from the repo root with `PYTHONPATH=.`)

- `scripts/research/player_dossier_v1.py --all --week N --board <board.csv>`: dossiers and RED
  flags into `data/research/dossiers/`.
- `scripts/research/leg_checks_v1.py`: the rule-26 check.
- `scripts/research/validate_ticket_card_v1.py <card.csv>`: the hard rules, including rules
  25–29, the player cap and the tier floors.
- `scripts/research/build_slate_alt_legs_v1.py` then `scripts/research/audit_card_legs_v1.py`:
  the per-leg audit (model, matchup, G-gates, teammate-context record).
- `data/research/cards/work/final_checklist_wk13_sun_v1.py`: a 14-point checklist per card leg.
- `data/research/cards/work/full_board_checklist_wk13_sun_v1.py`: every FanDuel line through the
  same checks, plus a role-change search.
- Weather: push `data/research/weather/<wk>_games.csv` to trigger the NWS workflow.
- Live box scores: push `data/research/live/trigger.txt` containing the date.

## 7. Where things stand (Dec 6, week 13)

- **Thursday KC @ LA:** SAFE 3 of 5. Kelce had 14 receiving yards and Stafford 126 passing.
- **Sunday:** card `data/research/cards/wk13_2026_sun_card_v2.csv`. All five tickets lost in the
  1:00 games:
  - Bijan 18 rushing yards;
  - J. Williams 28 receiving yards;
  - LaPorta 23 receiving yards;
  - Goff 258 passing yards;
  - Odunze hit (129).
- Still to do:
  - grade the rest of Sunday from nflverse;
  - MNF (DAL @ SEA);
  - week 14.
- Rules stay frozen through week 16. The leg checks are being tracked forward for weeks 13–16.
