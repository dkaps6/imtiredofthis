# PRISM alternate-line track record, weeks 9-16 2026 (graded 2026-12-28)

**Question (operator, 2026-12-28):** after the main-line grading
(`WK09_16_2026_MODEL_TRACK_RECORD_V1.md`), how have the alternate lines done?

## Answer in plain English
- **The ladders as a whole lose.** Every FanDuel alternate OVER on the boards, 31,153 rungs over 117 games, lost money in all eight weeks.
  - Weeks 9-12: −17.9%. Weeks 13-16: −12.5%.
  - Long shots lose the most: +400 to +999 rungs returned −23% to −28%; +1000 and longer returned −40% to −51%.
  - Short-priced rungs lose about 5-10% before Week 13 and about 3-6% after.
- **The model does sort the board, but its picks still lose.** Take only the rungs the football model rates +EV at the price.
  - Weeks 13-16: 2,867 rungs, 55.2% won against 57.7% needed, **−4.9%**.
  - Weeks 9-12: **−8.0%**.
  - The rungs it does not like returned −14% and −20%, so its choices lose about a third as much as the rest.
  - Weeks 13 and 14 were profitable (+3.8%, +5.7%). Week 16 was the worst week of the eight (−25.3%).
- **A bigger stated edge is not a better bet.**
  - Where the model says it beats the price by 20-30 points, it lost 11% and 23%.
  - Above 30 points it lost 38% and 56%.
- **The model's spread is too narrow at both ends.**
  - Rungs it calls nearly certain clear less often than it says: stated 97%, actually cleared 83-87%.
  - Rungs it calls nearly impossible clear more often than it says: stated 3.6%, actually cleared 11-12%.
  - A rung at a third of the model's number (cushion 3x+) is called 89% and actually cleared 77%.
- **This is the main thing for tickets.** Four legs the model calls 89% each look like a 62% ticket. At the real 77% per leg it is a 35% ticket.

## Is this a real backtest?
Yes, for this population:
- Every rung was archived before kickoff by the paid Full Slate run (`data/market_track_record/alt_props/`).
- Each was graded on final nflverse stats under the main-line rule:
  - snaps but no stat row = 0;
  - no snaps = void.
- Weeks 11-13 agree with the earlier graded files (`w11_`, `w12_` and `w13_2026_alt_board_graded_v1.csv`) on every rung the files share. All rungs are shared for weeks 12 and 13; for week 11 it is 3,373 of 3,436.
- Nothing was tuned on these results.

**Caveat on sample size.** Rungs on one player in one game are decided by the same result, so they are not independent.
- The 2,867 +EV rungs in weeks 13-16 are 855 player-stat-games.
- Resampled by player-game, the 90% range for their ROI is **−11.3% to +1.6%**: not distinguishable from break-even, but not a demonstrated edge either.
- Weeks 9-12 give **−13.7% to −2.4%**, a demonstrated loss.
- Taking only the model's single best-edge rung per player-stat lost **−3.9%** (weeks 9-12) and **−5.9%** (weeks 13-16).

## Method
- Script: `scripts/research/alt_over_record_wk09_16_v1.py`.
- What was graded:
  - FanDuel alternate OVERs, four markets: passing yards, rushing yards, receiving yards and receptions. FanDuel posts no rush + receiving yards ladder.
  - For each game, the latest archived capture.
  - The Week 16 Sunday 11:50 refresh was prices-only and is not in the alt archive, so Week 16 Sunday is graded at the 9:25 AM ET capture.
- Football model probability:
  - P(stat > rung) from the board's `model_proj` and `model_sd`.
  - A gamma distribution for yards; negative binomial or Poisson for receptions.
  - This is the same family `build_slate_alt_legs_v1.py` attaches to card candidates.
- Clearance table:
  - `p_side` from `scripts/price_alt_line_offers_v1.py`. This is market-assisted, not the football model.
  - It is joined from the capture's `*_edges` file where one exists.
- Outputs:
  - Rows: `data/market_track_record/graded/wk09_16_2026_alt_over_graded_v1.csv`.
  - All tables: `wk09_16_2026_alt_over_summary_v1.csv`.

## 1. Every rung, by price

| FanDuel price | Wk 9-12 rungs | Won | Breakeven | ROI | Wk 13-16 rungs | Won | Breakeven | ROI |
|---|---|---|---|---|---|---|---|---|
| −500 or shorter | 1,635 | 84.3% | 89.5% | −5.9% | 1,673 | 84.0% | 89.4% | −6.0% |
| −499 to −251 | 1,630 | 69.9% | 77.3% | −9.7% | 1,631 | 72.7% | 77.3% | −6.1% |
| −250 to −151 | 1,330 | 59.6% | 65.6% | −9.2% | 1,338 | 62.3% | 65.7% | −5.2% |
| −150 to +99 | 1,139 | 48.9% | 54.7% | −10.4% | 1,191 | 53.2% | 54.8% | −3.0% |
| +100 to +199 | 2,302 | 37.5% | 40.9% | −8.1% | 2,387 | 39.1% | 40.9% | −4.4% |
| +200 to +399 | 2,445 | 22.0% | 25.8% | −15.4% | 2,494 | 24.1% | 25.9% | −6.7% |
| +400 to +999 | 3,501 | 10.0% | 13.4% | −28.2% | 3,614 | 10.6% | 13.4% | −22.6% |
| +1000 or longer | 1,388 | 3.5% | 7.0% | −51.2% | 1,455 | 4.3% | 7.0% | −39.7% |
| **All** | 15,370 | 36.9% | 41.4% | **−17.9%** | 15,783 | 38.3% | 41.2% | **−12.5%** |

By week, all rungs: wk9 −21.7%, wk10 −11.3%, wk11 −21.9%, wk12 −17.1%, wk13 −2.3%, wk14 −10.9%, wk15 −12.5%, wk16 −22.6%.

## 2. Only the rungs the football model rates +EV

| | Wk 9-12 | Wk 13-16 |
|---|---|---|
| Rungs (player-stat-games) | 3,051 (887) | 2,867 (855) |
| Model said | 66.5% | 65.9% |
| Won | 55.0% | 55.2% |
| Breakeven | 58.2% | 57.7% |
| ROI | **−8.0%** | **−4.9%** |
| Rungs the model does not rate +EV | −20.4% | −14.2% |

By week: wk9 −5.4%, wk10 −14.6%, wk11 −10.7%, wk12 −3.8%, wk13 **+3.8%**, wk14 **+5.7%**, wk15 −5.6%, wk16 −25.3%.

By the size of the model's stated edge:

| Edge | Wk 9-12 ROI (n) | Wk 13-16 ROI (n) |
|---|---|---|
| 0-5 pts | −11.0% (1,257) | −9.3% (1,191) |
| 5-10 pts | −2.0% (843) | −0.1% (808) |
| 10-20 pts | −3.8% (714) | +3.0% (650) |
| 20-30 pts | −23.4% (189) | −11.1% (167) |
| 30+ pts | −38.3% (48) | −56.0% (51) |

By market:
- **Passing yards** was +4.1% in weeks 13-16 (509 rungs), the same period the main-line passing yards were positive. It was −15.1% in weeks 9-12, so it is not stable.
- **Receiving yards** is the closest to break-even: −4.2% and then −1.6%.
- **Receptions** and **rushing yards** lost 9-19% in both periods.

## 3. Calibration: what the model says vs what cleared

| Model says | Wk 9-12: said / cleared (n) | Wk 13-16: said / cleared (n) |
|---|---|---|
| under 10% | 3.6% / 10.8% (5,304) | 3.6% / 12.2% (5,529) |
| 10-20% | 14.7% / 24.4% | 14.6% / 25.1% |
| 40-50% | 44.8% / 49.7% | 45.1% / 52.7% |
| 60-70% | 65.0% / 61.8% | 65.0% / 67.6% |
| 80-90% | 84.7% / 74.8% | 84.8% / 76.6% |
| 90-95% | 92.5% / 81.9% | 92.5% / 80.4% |
| 95%+ | 97.5% / 87.3% (416) | 97.4% / 82.7% (365) |

The pattern is the same in both periods:
- The model is fairly right in the middle.
- It is too sure at the top: rungs it calls 95%+ failed 13-17% of the time, not 2-3%.
- It is too dismissive at the bottom.

That is the signature of a distribution that is **too narrow** (`model_sd` too small for the variance of real games), not of a mean that is off.

Read by cushion (the model's number divided by the rung):

| Cushion | Wk 9-12 said / cleared | Wk 13-16 said / cleared |
|---|---|---|
| 1.5-2.0x | 75.5% / 72.6% | 74.7% / 74.6% |
| 2.0-3.0x | 82.6% / 73.1% | 81.1% / 76.6% |
| 3.0x+ | 89.2% / 78.7% | 88.8% / 77.2% |

Above about 2x the cushion buys almost nothing: real clearance stays in the mid-70s however big the model's number is compared with the rung.

## 4. Parlay arithmetic (no new rule; arithmetic only)
- A parlay's expected return is the product of each leg's (1 + ROI), when the legs are independent.
- Legs that each return −5% (the model's +EV short-priced rungs) make a four-leg ticket worth about **−18.5%**.
- At the all-rung short-price rate of about −6%, a four-leg ticket is worth about **−22%**.
- Combined with the calibration gap above, the stated hit probability of a multi-leg alt ticket built from model probabilities will be well above the real one.

## 5. The weeks 9-12 conflict finding did not repeat
- The weeks 9-12 study (`alt_over_vs_model_side_v1.py`) found that inside the shortlist band, alt OVERs on players the model had UNDER their main line lost −11.1%. The band is cushion 1.5-3.0x at prices of −400 to −150.
- Weeks 13-16, same band:

| Model's side on the main line | Wk 9-12 | Wk 13-16 |
|---|---|---|
| model UNDER | −11.1% (184 rungs) | **+3.9%** (215 rungs, 213 player-games) |
| model OVER | −6.4% (557) | −3.1% (542) |

- Both UNDER cells are about 200 player-games, well inside noise for each other.
- This is reported for the record only. Whether it changes the alt conflict rule is the operator's and ChatGPT's call; nothing here changes a rule.

## 6. The market-assisted clearance table is no better
- The clearance-table probability (`price_alt_line_offers_v1.py`) covers 12,882 of the 31,153 rungs. It is missing where a capture had no `*_edges` file or the rung sat outside the table.
- Its own +EV rungs lost in every price band except one five-rung cell. For example, +100 to +199 lost −16.1% (weeks 13-16) and −8.7% (weeks 9-12).

## What has NOT been graded here
- The tickets actually played in weeks 14-16, which are ChatGPT's and the operator's.
- DraftKings ladders.
- Alternate UNDERs.
- Weeks 1-8 (weeks 3-5 are permanently lost).
- Prices nearer kickoff than the last archived capture.
