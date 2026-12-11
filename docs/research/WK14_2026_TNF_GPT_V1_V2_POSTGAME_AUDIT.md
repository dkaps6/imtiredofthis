# PRISM independent pregame Week 14 TNF GPT card postgame audit (2026-12-11)

## Governance and evidence
- **Frozen pregame V1:** GitHub issue #535 [7598602647](https://github.com/dkaps6/imtiredofthis/issues/535#issuecomment-7598602647), CSV `data/research/cards/wk14_2026_tnf_gpt_conditional_shadow_v1.csv`.
- **Frozen pregame V2:** issue #535 [7600296304](https://github.com/dkaps6/imtiredofthis/issues/535#issuecomment-7600296304), CSV `data/research/cards/wk14_2026_tnf_gpt_conditional_shadow_v2.csv`.
- **V2 actual FanDuel SGP quote screenshots, pregame:** SAFE **+205**, MODERATE **+298**, both exactly matched the frozen V2 legs. Screenshots submitted by operator; no stake was placed. Documented [here](https://github.com/dkaps6/imtiredofthis/issues/535#issuecomment-7604956765).
- **Final box score:** Minnesota 10 — New England 9 (December 10, 2026); [box score](https://redzoneiq.app/games/20261210_MIN@NE?gameWeek=Week+14&propGame=20261210_MIN@NE&scheduleSeason=2026&section=box-score&statsSeason=2026&week=14); corroborated by [Reuters recap](https://www.reuters.com/sports/nfl/vikings-lean-defense-edge-patriots-3rd-straight-win--flm-2026-12-11/). Passing **gross** yards, not net-of-sacks; full receiving box score. This is postgame grading, **never retroactively re-label historical frozen picks**.
- **Machine-readable all-leg grade:** `data/research/cards/wk14_2026_tnf_gpt_v1_v2_independent_postgame_grade_v1.csv`. Every row matches the original unmodified frozen card. No archived market lines or player model means rewritten.

## Final player results
| Player | Market | PRISM W14 projection | Actual | Error, actual minus model |
|---|---|---:|---:|---:|
| Kirk Cousins | passing yards | 271.8 | 266 | -5.8 |
| Tommy DeVito | passing yards | 219.9 | 163 | -56.9 |
| Hunter Henry | receiving yards | 30.0 | 43 | +13.0 |
| Mack Hollins | receiving yards | 31.8 | 14 | -17.8 |
| T.J. Hockenson | receiving yards | 37.8 | 48 | +10.2 |
| DeMario Douglas | receiving yards | 30.5 | 51 | +20.5 |
| Rhamondre Stevenson | receiving yards | 19.0 | 1 | -18.0 |
| Eli Raridon | receiving yards | 26.6 | 0 | -26.6 |

Patriots received yardage: Doubs 54 (7 targets, 4 receptions), Douglas 51 (4 targets, 3), Henry 43 (6 targets, 3), Hollins 14 (9 targets, 2), Stevenson 1 (5 targets, 4); Raridon 0. NE had just 163 gross passing yards, 16 completions on 33 attempts (48.5% completion). **Hollins had the most NE targets (9), yet 2 catches and 14 receiving yards: a target-to-yardage realization failure, not a lack of opportunities.** DeVito had 2 interceptions, 3 sacks. The game total **19** was 20.5 below archived ~39.5 line.

## Exact outcomes, all tickets
| Frozen ticket | V1 | V2 |
|---|---|---|
| SAFE | 2/3 **LOSS**, Hollins 25+ | 2/3 **LOSS**, Hollins 20+ |
| MODERATE | 3/3 **WIN**, Cousins 200+, Douglas 15+, Henry 25+ | 2/3 **LOSS**, Hollins 25+ |
| MEDIUM | 1/3 **LOSS**, DeVito 175+ and Hollins 40+ | 1/3 **LOSS**, DeVito 175+ and Stevenson 20+ receiving |
| HIGH | 2/5 **LOSS**, DeVito 175+, Stevenson 20+, Raridon 20+ | 3/4 **LOSS**, DeVito 200+ |
| LOTTERY | 3/8 **LOSS**, Cousins 275+, DeVito 225+, Hollins 40+, Raridon 30+, Stevenson 20+ | 3/7 **LOSS**, Cousins 275+, DeVito 225+, Hollins 40+, Stevenson 20+ |

V1 **1/5 winning tickets**, **11/22 winning leg appearances** (50.0%); V2 **0/5 winning tickets**, **11/20 winning leg appearances** (55.0%). Counting repeated player/market ladders as separate leg appearances **is not independent observation**. These are **counterfactual research results**, not realized wins or losses: **operator confirmed he did not place any wager**.

**Important betting price restriction:** V1 MODERATE was a mathematically winning set of 3 frozen lines, but the operator **never submitted the exact V1 combination to FanDuel for a real same-game combined quote**. Never claim a verified +263 payout/ROI based on naive multiplying individual prices. V2 SAFE +205 and MOD +298 were actual quoted losing tickets, but **no actual money was wagered**, so realized P&L = $0. Unquoted MEDIUM, HIGH, LOTTERY cannot be represented as executable quoted products.

## Root cause and hypothesis, not posthoc rules
1. **Most actionable failure: ticket construction and two-bankroll-ticket concentration.** V2 put Hollins in both SAFE and MODERATE, and Hollins missed despite 9 targets. Allowing a player on 2 tickets is consistent with frozen rule 18 but still concentrates capital risk. V1 placed Hollins SAFE/MEDIUM, while MOD used DeMario Douglas instead; V1 MOD won. The switch eliminated the winning ticket.
2. **Model/football projection gap for DeVito.** Final PRISM mean **219.9** overstated actual by ~57 and depended on a uniform State ~228 and +12 synthesis; player-specific MC/ML at 188.6/183.2 were closer and each **below 200**, supporting the pregame concern. Formal rule26 alone did not prevent HIGH DeVito 200+ or MEDIUM 175+. W10 meaningful relief 81 showed a wider downside. This is a **mechanism hypothesis** warranting walk-forward pressure-context study, not a new threshold invented after seeing a loss.
3. **Receiving-yard floor is not guaranteed by target count.** Hollins 9 targets (most of NE), 2 catches, 14 yards. DeVito faced severe coverage/pressure and team offense went for 193 total yards. Need conditional completion/yardage outcomes for this quarterback, route type, depth and defense; do not assume 3/3 historical thresholds prevent tail losses. Do not falsely state drops by Hollins without watching/validating play film.
4. **Stevenson checkdown narrative failed.** 5 targets/4 receptions produced just 1 yard. Target volume can be nonproductive when catches are behind the line and defense tackles quickly. Revisit RB route/target depth and protection instead of equating targets to yards.
5. **Hockenson/returning Addison warning did NOT become a loss.** Hockenson finished 48 on 8 targets, while Addison produced 60 on 5 targets; the two coexisted. Avoid retrospective claim that the warning made Hock a wrong pick. Henry and Douglas also cleared thresholds.
6. **The pregame PASS recommendation protected actual funds.** The operator did not bet, so actual P&L was zero. The final conditional advice flagged MEDIUM/HIGH/LOTTERY as do-not-stake and required genuine FanDuel quotes for bankroll tickets; both quoted bankroll tickets were still losing. This does not prove a general ability to time passes: one Thursday sample is insufficient.
7. **Research protocol:** retain original frozen W13–W16 hard rules and continue forward grading. Record exploratory football-read and concentration hypotheses separately; do not modify thresholds based on one game's results. Compare pregame V1 vs V2 selection changes using future blind weeks to test whether independent audits improve returns before betting.

## Scorecard
- Player state/inactives: PASS (all active).
- FanDuel quoted SGP thresholds: SAFE +205 PASS; MOD +298 verified; other tiers UNSOLVED.
- Reconstructed rule26 and exposure/laddering: PASS by documented pregame audit. **Full automated 14-point validator was NOT confirmed run on V2.**
- On-field joint bet construction: **FAILED** V2 0/5; V1 1/5. This is the key separate quality dimension.
- Actual operator realized loss: **$0**, as no tickets were placed.
