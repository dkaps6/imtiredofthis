# Leg checks V1 (rule 26): preregistration for the forward test (2026-12-02)

Frozen **before week 13 kicks off** (Thursday Dec 3, KC @ LA). The operator approved the checks
on Dec 2 ("I agree with all of this"). They are written in `YOUR_RULES_PLAIN_ENGLISH.md` as rule
26 and enforced by `scripts/research/validate_ticket_card_v1.py`.

## Why a forward test

The checks were found by slicing 2026 weeks 9-12 after the fact. That is how the week-9 shortlist
band fooled us (+11.3%, then -15.6%, -3.8%, -10.8%). Weeks 13 and later are the first data the
checks have not seen.

## The checks (code: `scripts/research/leg_checks_v1.py`, function `check`)

| price | check |
|---|---|
| -150 or shorter (MINUS) | he cleared the rung in 80%+ of his games this season (5+ games) and in 4 of the last 5; his snap role is steady |
| -149 to +500 (PLUS) | model_proj >= main line; model_proj / rung >= 0.80; his snap role is steady |
| every price | not a WR or TE catch count |
| over +500 | fails |

Floor and role use only weeks before the leg, as frozen in
`ALT_WINDOW_FLOOR_FOOTBALL_PREREGISTRATION_V1.md`.

## In-sample numbers (weeks 9-12, the baseline to beat; `--backtest`)

| check | rungs | hit | breakeven | per rung | per player-game | weeks + |
|---|---|---|---|---|---|---|
| MINUS | 796 | 82.9% | 83.9% | -1.1% | -2.2% to -2.5% | 2/4 |
| PLUS | 773 | 43.1% | 42.7% | -0.2% | -0.9% to 0.0% | 3/4 |
| our hand-picked card minus legs, weeks 10-12 | 143 | 72% | 79% | -9.2% | | |
| every FanDuel alt over | 12,962 | 38.4% | 42.7% | -16.3% | | 0/4 |

"Per player-game" counts one rung per player and market: the lowest rung and the highest rung
that passed are both reported.

## Forward test, weeks 13-16

**Population:** every FanDuel alt OVER on each week's latest board, graded the way weeks 9-12
were. Each week, after grading:

    python -m scripts.research.leg_checks_v1 --legs <week N graded alt overs with pos, model_proj,
        main_line, threshold, price_american, hit, pnl> --week N
        --out data/research/leg_checks_forward/wkNN_2026_leg_checks_v1.csv

**Also tracked:** every leg actually placed on a card, against the 72%-vs-79% baseline above.
Also each MINUS pass split by the model's side.

**Addendum, Dec 2 (same day, before week 13):** the operator narrowed rule 25 to plus-money legs.
MINUS passes on players the model has under (weeks 9-12: +1.0% per rung, -1.3% per player-game) are
therefore allowed on cards. If that subgroup runs below -3% per player-game over weeks 13-16, the
rule 25 question goes back to him. No check threshold changed.

**Bars, judged after week 16, per check, counted once per player-game:**

| result | meaning |
|---|---|
| ROI > 0 and positive in 3+ of 4 weeks | an edge; say so |
| ROI from -3% to 0 | holds at the price (his "not necessarily negative"); keep as the leg standard |
| ROI below -3% | fails; back to the operator before the check is used again |

No threshold (80%, 4 of 5, 0.80, +500, the snap cut-offs) changes during weeks 13-16. A change
needs the operator, and the clock restarts.

**Addendum, Dec 2 (before week 13): role-change exception.** The operator added it: "if there is
truly role just changed... we need to adjust... we should flag it when it does pop up." A leg with
a named `role_change` skips the floor and snap-role parts. It returns ROLE_CHANGE, not PASS, and is
graded as its own group, never pooled with PASS legs. There is no in-sample data for it.
