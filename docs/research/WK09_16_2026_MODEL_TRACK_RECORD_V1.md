# PRISM main-line track record, weeks 9-16 2026 (graded 2026-12-28)

**Question (operator, 2026-12-28):** how has the model done as a whole over the last few weeks, and has it
actually been backtested?

**Answer:**
- **The record:** on FanDuel main lines the model has **not beaten the market** in weeks 9-16.
  - Its side won 51.7% of 4,132 bets against the 54.3% needed to break even at the quoted prices. That is **−4.8% ROI**, or about −199 units at 1 unit per bet.
  - Weeks 13-16 were worse than weeks 9-12: −6.1% against −3.5%.
- **Versus random:** the model is slightly better than picking sides at random, which returned −6.2% on the same bets. The difference is far too small to overcome the juice.
- **Versus FanDuel's line:** FanDuel's line has been a more accurate predictor than the model's number every week except week 9.
- **Probabilities:** the model's probabilities are badly overconfident. When it says 80% or more, its side has won 50.7% of the time.

**Is this a real backtest?** Yes, for this population:
- Every row is a pregame board archived before kickoff by the paid Full Slate run (`data/market_track_record/boards/2026_wkNN.csv`).
- Each was graded against final nflverse stats.
- Nothing was tuned after seeing the results.

It is a prospective, out-of-sample record. What it does **not** cover is listed at the end.

## Method
- Scripts:
  - `scripts/research/mainline_model_side_wk09_16_v1.py` reuses the weeks 9-12 method unchanged.
  - `scripts/research/mainline_model_prob_wk09_16_v1.py` covers probabilities, calibration and baselines.
- What counts as a bet:
  - Each game's latest archived capture.
  - FanDuel main lines with prices on both sides.
  - One bet per player and stat.
  - Markets: passing, rushing, receiving and rush + receiving yards, and receptions.
- The model's side: OVER if `model_proj` > line, else UNDER. It is also reported by `fair_prob`; the two disagree on about 30% of OVER rows because the simulated distributions are skewed.
- Grading:
  - A player who took snaps but has no stat row is graded at 0.
  - No snaps = void.
  - Landing exactly on the line = push.
  - Week 16 is final for every game on the boards; NYG @ DET (Monday) was never on a board.
- Rows: `data/market_track_record/graded/wk09_16_2026_mainline_model_side_v1.csv`.
- Summaries: `..._summary_v1.csv` and `wk09_16_2026_mainline_model_prob_summary_v1.csv`.

## 1. Betting the model's side

| Week | Bets | Model side won | Breakeven | ROI | Units | Model closer than line |
|---|---|---|---|---|---|---|
| 9 | 503 | 55.3% | 54.1% | +2.8% | +13.9 | 51.9% |
| 10 | 482 | 47.5% | 54.5% | −12.9% | −62.1 | 41.9% |
| 11 | 453 | 53.0% | 54.3% | −2.2% | −10.2 | 48.1% |
| 12 | 586 | 53.2% | 54.2% | −2.1% | −12.4 | 48.1% |
| 13 | 451 | 55.0% | 54.4% | +1.3% | +5.7 | 49.9% |
| 14 | 532 | 52.3% | 54.5% | −4.2% | −22.1 | 45.7% |
| 15 | 568 | 48.4% | 54.1% | −10.9% | −62.2 | 43.1% |
| 16 | 557 | 49.6% | 54.3% | −9.0% | −50.1 | 45.6% |
| **9-12** | 2,024 | 52.3% | 54.2% | −3.5% | −70.7 | 47.6% |
| **13-16** | 2,108 | 51.1% | 54.3% | −6.1% | −128.7 | 45.9% |
| **9-16** | 4,132 | 51.7% | 54.3% | **−4.8%** | **−199.4** | 46.7% |

Two weeks of eight were profitable. Over 4,132 bets the shortfall below breakeven is about 3 standard errors, so the losses are not bad luck.

## 2. Against doing nothing clever (same 4,132 bets)

| Strategy | Won | ROI |
|---|---|---|
| Every OVER | 49.2% | −6.8% |
| Every UNDER | 50.8% | −5.6% |
| Random side | 50.0% | −6.2% |
| **Model side (by number)** | **51.7%** | **−4.8%** |
| Model side (by probability) | 51.7% | −4.9% |
| Model, only bets it rates +EV at the price | 50.9% | −5.0% |

The model is about 1.5 points better than a coin flip. That is a real but small signal, and nowhere near the ~4.3 points of juice. Restricting to bets the model itself rates +EV does not help.

## 3. Accuracy: model number vs FanDuel line (absolute error to the final result)

| Market | Bets | Model error | Line error | Model closer | Model bias | Line bias |
|---|---|---|---|---|---|---|
| Passing yards | 231 | 56.7 | 55.6 | 50.2% | +8.7 | −3.0 |
| Receiving yards | 1,451 | 20.4 | 19.5 | 45.1% | −5.3 | −5.3 |
| Receptions | 1,443 | 1.49 | 1.46 | 50.4% | −0.35 | −0.10 |
| Rushing yards | 662 | 19.9 | 17.8 | 43.4% | −8.7 | −3.8 |
| Rush + rec yards | 345 | 30.5 | 27.4 | 42.0% | **−16.4** | −5.6 |
| **All** | 4,132 | 16.6 | 15.6 | **46.7%** | −4.3 | −3.1 |

(Bias = projection − actual. Negative means the number came in below what happened.)

- **Running backs are the clearest weakness.** The model sits about 11 yards below the line on rush + receiving yards (almost all RBs) and about 5 below on rushing yards. It therefore leans UNDER on RBs, and those unders lose. The RB group ROI is −5.5% over 1,431 bets.
- **When the model disagrees most with the line, the line is usually right.**
  - Where the model's number is 50%+ away from the line (605 bets), the model was closer only 38.8% of the time.
  - Its side won 50.2% there, for −8.0% ROI.
  - A bigger disagreement is not a bigger edge.

## 4. Calibration: what the model says vs what happened (its chosen side)

| Model says | Bets | Avg stated | Actually won |
|---|---|---|---|
| 50-55% | 840 | 52.4% | 49.4% |
| 55-60% | 782 | 57.5% | 51.4% |
| 60-65% | 665 | 62.5% | 52.0% |
| 65-70% | 543 | 67.3% | 53.2% |
| 70-80% | 831 | 74.4% | 53.4% |
| 80-100% | 471 | 86.8% | **50.7%** |

The model's stated probability averages 65%; the real rate is 52%. Above 70% the extra confidence carries no information at all. This matters for alternate lines: a ladder rung the model calls 85% should not be read as 85%.

## 5. The one positive cell (not proven)
- **QB passing yards, weeks 13-16:** 117 bets, won 59.8%, **+12.8%** (+14.9 units). Weeks 9-12 were −4.1%. All of weeks 9-16 is 231 bets at 55.4% against a 53.1% breakeven, +4.4%.
- Passing yards is the market carrying the promoted M89/M90 synthesis. It is the only market whose record is positive, but 231 bets is well short of proof: the margin is under one standard error.
- Watch it prospectively; don't build on it yet.

## What has NOT been graded here
- **Weeks 1-8:**
  - Weeks 3-5 boards are permanently lost (AGENTS.md §5a).
  - Weeks 1-2 hold only the model's selected side, a different population.
  - Weeks 6-8 boards exist and could be graded the same way.
- **Alternate lines for weeks 13-16.** Weeks 9-12 alt overs were graded in `wk09_12_2026_alt_over_*`.
- **The tickets actually placed in weeks 14-16.** Those are ChatGPT's and the operator's, and this record does not include them.
- **DraftKings lines.** Only FanDuel was graded.
