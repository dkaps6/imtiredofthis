# Which model picks win, and the alt-over conflict (2026-12-02)

**The operator's question, in his words:** "we need to be identifying the 52.3% of the bets we
are winning and using those player indications as our parlay plays... If we project a player
as an under and we are hitting those, then we shouldn't be taking their alt line 'over'.
That's a conflict of interest, correct?"

**Scripts:**
- `scripts/research/alt_over_vs_model_side_v1.py`, the conflict test;
- `scripts/research/mainline_winner_filters_v1.py`, which picks win.

Rows are in `data/market_track_record/graded/wk09_12_2026_alt_over_vs_model_side_v1.csv` and
`wk01_12_2026_mainline_filter_*`.

## 1. The conflict is real

Every graded FanDuel alt OVER from weeks 9-12, split by the model's side on the same player's
main line:

| alt overs | model on the OVER | model on the UNDER |
|---|---|---|
| all (12,962) | -12.7% (n=5,556) | **-18.9%** (n=7,406) |
| shortlist band (1.5-3.0x, -150..-400) | -4.8% (n=523) | **-8.6%** (n=176) |
| **QB rushing, all rungs** | **+42.3%** (n=146) | **-30.4%** (n=455) |
| QB rushing, shortlist band | +14.9% (n=18) | -5.9% (n=10) |
| RB | -8.4% | -13.6% |
| TE | -17.0% | -40.5% |
| WR | -14.9% | -18.1% |

- **The under side is worse in every cushion band and at every position except QB passing.** In
  the shortlist band it was worse in 3 of 4 weeks.
- **Why:** when the model is on the under, it is saying the book's number is too high. Every alt
  price for that player is built from that number, so by the model's own view every over rung is
  overpriced, including rungs below the projection. The cushion rule compared the rung with the
  projection and ignored that the price comes from a number the model disagrees with.
- **On the week-12 Sunday card, 14 of the 17 player-stats were conflicts.** That includes all
  four QB rushing players (McCarthy, Shough, Watson, Daniels): the model was under every one of
  their main lines, and the card bet alt overs.
- **Alt overs lose even when the model agrees** (-12.7%). Removing conflicts makes the card less
  bad; it does not make alt overs profitable on its own. QB rushing is the exception.

## 2. Which model picks win (FanDuel main lines, weeks 1, 2, 6-12)

These 14 filters were written down before any result was looked at. The data has 3,926 lines
over nine weeks. Weeks 11-12 are held out: no filter was chosen on them.

| filter | n | hit | ROI | weeks positive | weeks 1-10 | **holdout 11-12** |
|---|---|---|---|---|---|---|
| all model picks | 3,926 | 52.1% | -3.5% | 1/9 | -4.0% | -2.2% |
| model UNDER | 2,199 | 53.6% | -1.3% | 2/9 | -1.2% | -1.7% |
| model OVER | 1,727 | 50.3% | -6.4% | 1/9 | -7.7% | -2.8% |
| all four components agree | 1,808 | 52.3% | -3.5% | 4/9 | -2.7% | -6.0% |
| all four agree + UNDER | 890 | 53.8% | -0.9% | 5/9 | +0.8% | **-7.1%** |
| **QB** | **490** | **55.1%** | **+4.0%** | **7/9** | **+4.4%** | **+2.9%** |
| TE | 691 | 52.2% | -4.4% | 3/9 | -7.0% | +3.2% |
| TE receptions | 345 | 56.5% | +0.8% | 6/9 | -3.8% | +14.3% |
| receptions | 1,356 | 54.2% | -2.8% | 3/9 | -3.9% | +0.1% |
| gap 20% or more | 1,827 | 52.8% | -3.1% | 2/9 | -4.8% | +1.4% |
| gap under 10% | 1,165 | 52.1% | -2.6% | 3/9 | -3.2% | -0.9% |
| UNDER + gap 20% or more | 949 | 53.7% | -1.9% | 4/9 | -4.5% | +5.2% |
| RB rushing UNDER | 255 | 51.0% | -4.1% | 3/9 | -0.2% | -16.6% |
| WR (control) | 1,424 | 52.4% | -3.5% | 3/9 | -3.2% | -4.4% |

**Only one filter is positive in most weeks and in the holdout: QB lines.** Inside QB:

| QB | n | hit | ROI | weeks positive | holdout |
|---|---|---|---|---|---|
| **rushing, model UNDER** | 132 | **61.4%** | **+15.5%** | **7/9** | +3.8% (n=40) |
| rushing, model OVER | 106 | 50.0% | -4.1% | 4/9 | +7.9% |
| passing, model OVER | 161 | 55.3% | +4.0% | 5/9 | +6.0% |
| passing, model UNDER | 91 | 51.6% | -2.9% | 4/9 | -24.7% |

- **QB rushing UNDER (main line, model on the under):** weeks 1 / 2 / 6 / 7 / 8 / 9 / 10 / 11 / 12 =
  -28 / +30 / +4 / +59 / +72 / +13 / 0 / +5 / +3%.
  - It lost in week 1.
  - The weeks 6-10 reverse-engineering study had flagged it and then seen it fail in weeks 1-2.
  - With weeks 9-12 added it is positive in 7 of 9.
- **This is also where the model has the most validated science** (M89/M90 QB synthesis, the
  QB-norm study). The finding fits where the work has been done.
- **Fourteen filters on nine weeks will throw up a lucky one.** The QB result survives the week
  count and the holdout, but n is small (490 lines, 116 in the holdout).

## 3. What it means for the cards

1. **The conflict rule (the operator's):** no alt OVER on a player whose model projection is
   below his main line. The data supports it at every position, most of all QB rushing (+42%
   agreeing vs -30% conflicting).
2. **The model's main-line picks are not, as a whole, a winning set** (52.1%, positive in 1 of 9
   weeks). The parlay legs should come from the few places that held up, not from every pick.
   - QB rushing in the model's direction: main-line UNDER when the model is under, alt OVER only
     when the model is over.
   - QB passing OVER when the model is over.
   - TE receptions is a maybe, not yet consistent.
3. **Most of last Sunday's card would not have been built** under rule 1 (14 of 17 player-stats).

**Not decided here:** both rules change how cards are built, so they are the operator's to adopt.
Nothing in production or in `YOUR_RULES_PLAIN_ENGLISH.md` has changed.

## 4. The operator's window caveat (added the same day)

**His caveat:** a player's main line is 50, the model likes the under, and the card takes his alt
over at 20. If he goes 45, both the alt over and the under win. That window is real; the question
is how to find the bets in it that pay.

**Script:** `scripts/research/alt_window_model_prob_v1.py`. **Rows:**
`data/market_track_record/graded/wk09_12_2026_alt_over_model_prob_v1.csv`.

1. **Using the model's own probability of clearing the rung** (gamma from model_proj and
   model_sd, as the alt builder does), on players the model has under the main line:
   - Only 211 of 7,406 alt overs had the model's probability above the price's breakeven.
   - They hit 84-93% and still lost about 4%, in 3 of 4 weeks.
   - The one bright spot is RB rushing: 34 for 34, +15.6%. That is too few to trust.
2. **The model is overconfident:**
   - it said 90%, and those bets hit 85%;
   - at its biggest edges it said 79%, and they hit 46%.
   - Its spread is too narrow.
3. **Recalibrating** (an isotonic fit on earlier weeks, tested on the next) makes the stated chances
   match reality out of sample.
   - **But betting the recalibrated edges still loses:** -30% on model-under players, -15% on
     model-over players.
   - The global recalibration mostly lifts long shots, so the "edges" it finds are plus-money
     rungs that do not pay.

**Conclusion so far:** the window exists, but **the book already charges for it.** The deep rungs
on these players cost -500 to -1000, and nothing tested here picks the ones that beat that price.

**Tested the same day** (`ALT_WINDOW_FLOOR_FOOTBALL_RESULTS_V1.md`, preregistered first): the
player's own record + snap role + spread script on conflict legs lost 2.2% per rung and 6.7% per
player-game, positive in 2 of 4 weeks. **It failed the bar; the exception stays closed.** The floor
finds rungs players clear about 80% of the time, but the book prices them at about 82-85%.

**The measures that were queued for that test:**
- the player's own record at the rung (how often he has cleared 20 this season, strictly prior);
- a spread calibrated per market and position rather than one global fit;
- snap-share stability, given week 12's Brown and Hall misses.
