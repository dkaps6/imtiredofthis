# Alt window test, floor + football logic: results V1 (2026-12-02)

**Preregistration:** `ALT_WINDOW_FLOOR_FOOTBALL_PREREGISTRATION_V1.md`, committed before the run
(commit c1e91854).
**Script:** `scripts/research/alt_window_floor_football_v1.py`.
**Rows:** `data/market_track_record/graded/wk09_12_2026_alt_window_layers_v1.csv` (12,962 FanDuel
alt overs with every layer's value).
**Scan:** `wk09_12_2026_alt_window_scan_v1.csv`.

## Verdict

**The window candidate fails the preregistered bar, so rule 25's window exception stays closed.**

The candidate (E) is floor + role + script on players the model has under the main line:

| test | needed | got |
|---|---|---|
| ROI | above 0 | **-2.2%** |
| weeks positive | 3 of 4 | **2 of 4** (w9 -12.7%, w10 -11.8%, w11 +2.2%, w12 +8.8%) |
| bets | at least 40 | 359 |

Per the preregistration, the layers are not re-tuned on these weeks.

## Every combination (pooled ROI per rung, flat 1 unit)

| combo | n | hit | breakeven | ROI | weeks + | -150 to -400 band |
|---|---|---|---|---|---|---|
| A: every alt over | 12,962 | 38.4% | 42.7% | -16.3% | 0/4 | -9.0% (n=2,274) |
| B: FLOOR | 1,481 | 77.8% | 81.7% | -4.6% | 0/4 | -4.7% |
| C: FLOOR + ROLE | 1,067 | 80.3% | 82.7% | -2.8% | 1/4 | -2.1% |
| D: FLOOR + ROLE + SCRIPT | 693 | 78.8% | 82.7% | -5.0% | 1/4 | -5.5% |
| **E: D, conflict (window)** | **359** | **82.5%** | **84.6%** | **-2.2%** | **2/4** | -1.5% (n=90) |
| F: D, agreeing | 334 | 74.9% | 80.8% | -8.1% | 1/4 | -8.9% |
| G: FLOOR alone, conflict | 778 | 79.9% | 84.0% | -4.9% | 0/4 | -5.9% |

## What it says, in football terms

1. **The floor finds safe rungs, but the book has already priced them.**
   - Floor rungs hit 78%; their prices needed 82%.
   - They lose at every price from -150 to -5000 (post-hoc table below).
   - The player's game log is public, and FanDuel sets deep rungs from it. A player's own record
     tells us what the book already knows.
2. **The role check helped.** Requiring a steady snap share (no fresh drop, the Brown and Hall
   lesson) took the floor from -4.6% to -2.8%.
3. **The script check, as written, hurt** (-2.8% to -5.0%). The football idea was "receivers
   catch less when their team is a big favorite." On floor rungs it ran the other way:
   - receiving yards on big favorites: +4.3% (n=207); on the rest: -3.9%;
   - receptions on big favorites: -1.6%; on the rest: -9.7%.

   Good offenses are favored, and their receivers still reach their floors. The spread is a poor
   stand-in for the hand football read. It is not evidence against football logic, only against
   this one shortcut.
4. **Conflict versus agreement does not matter at floor rungs.** Counted once per player-game, the
   window set lost 6.7% (199 player-games) and the agreeing set 7.3% (165).
   - Rule 25's finding (conflict alt overs -18.9% vs -12.7%) comes from the whole board.
   - At deep rungs the player usually clears whatever the model says, and the price reflects that.
   - So rule 25 costs nothing measurable at these rungs: the agreeing deep rungs it leaves are no
     better.
5. **The hand football reads have met the price, not beaten it.** The week-12 Sunday card legs,
   each with a written football read, hit 79% against 79% implied (`WK12_2026_BACKTEST_V1.md`).
   - The football layer is what keeps a leg from being a coin flip at a bad price (Brown's snap
     drop, Hall losing work).
   - On its own it has not yet found prices the book got wrong.

## Post-hoc diagnostics (after the run; not part of the bar)

**One bet per player-game.** Several rungs on one player-game are one outcome, not separate bets.
Keeping the highest rung that passed:

| set | player-games | hit | breakeven | ROI | weeks + |
|---|---|---|---|---|---|
| E window | 199 | 76.4% | 82.3% | -6.7% | 2/4 |
| F agreeing | 165 | 72.1% | 77.4% | -7.3% | 1/4 |

**FLOOR rows by price:**

| price | n | hit | breakeven | ROI |
|---|---|---|---|---|
| -1000 to -5000 | 391 | 89.5% | 92.8% | -3.6% |
| -600 to -1000 | 303 | 81.2% | 88.0% | -7.8% |
| -400 to -600 | 286 | 80.1% | 82.7% | -3.1% |
| -150 to -400 | 416 | 68.3% | 72.1% | -5.2% |
| plus money to -150 | 85 | 50.6% | 51.7% | +0.2% |

**Subgroups inside E, NOT a finding** (picked after seeing the data):
- RB +7.8% (n=87);
- receiving yards +4.6% (n=148).

They are recorded here only so a future test can preregister them and run them forward. They cannot
open anything on these weeks.

## Fix during the run (data join, not a layer)

The first run crashed on name collisions. Defensive players share a name key with each other (Byron
Murphy CB and DT, Byron Young DT and LB). The script now keeps QB, RB, FB, WR and TE stat and snap
rows only. No offensive player collides, so no layer definition changed.

## Forward

- **Nothing opens.** E failed in-sample, so the forward step that could have opened the exception is
  not triggered.
- **The frozen scan will be re-run as weeks are graded** (add the week to the sources in
  `alt_over_vs_model_side_v1.py` and the main-line script), to see whether weeks 11-12's turn holds.
  Any new window measure (for example the RB and receiving-yards subgroups) needs its own
  preregistration first.

## Superseded the same day (Dec 2)

The operator narrowed rule 25 to plus-money legs ("It's causing issues"). A minus-money rung on a
model-under player is now judged by rule 26's floor + role check and the football read, without
the spread condition that hurt here. Those legs ran +1.0% in weeks 9-12 and are tracked forward from
week 13 (`LEG_CHECKS_V1_PREREGISTRATION.md`).

## What stays the operator's to decide

- **Rule 25 is his rule, and it stands as written.** This test only shows that no tested
  measure finds window bets that beat the price.
- Whether rule 25 applies to the LOTTERY is still his call; it is still only warned there.
