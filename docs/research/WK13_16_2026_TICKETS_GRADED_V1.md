# Tickets and ranked plays, weeks 13-16 2026, graded on final stats (2026-12-28)

**Question (operator, 2026-12-28):** grade the tickets. (Clarified the same day: from week 15 they are ranking lists; he builds the slips himself.)

## What is on record
- **From week 15 the deliverable is a ranking list, not tickets.** The operator, 2026-12-28: "we didnt create slips. We created rankings. We cant figure out ticket constrution so i changed it to just a ranking list and i would make the slips myself". The slips he builds from the list are his own and are not part of this record.
- **ChatGPT's ranked plays (section 3) are therefore the main grade.** There are 91 of them, graded as single legs at 1 unit each:
  - week 14 Sunday and MNF;
  - week 15 TNF, Saturday, Sunday and MNF;
  - week 16 TNF top five;
  - the week 16 Sunday updated research board (17 players, 11:50 ET prices).
- **Before week 15, tickets were still built.** 18 multi-leg tickets were written down before kickoff (section 2):
  - week 13 Thursday and Sunday, built by Claude before the change of lead;
  - week 14 TNF V2 and the week 14 Sunday interim card, built by ChatGPT.
- **One slip of his own is in the record (section 1).** The operator sent the week 14 Sunday slip in chat on 2026-12-13.
- **Not graded.** Week 16 Christmas and Saturday went through several revised lists with no single final one, so they are left out.

## Method
- Script: `scripts/research/grade_tickets_wk13_16_v1.py`.
- Rows:
  - `data/market_track_record/graded/wk13_16_2026_tickets_and_ranked_plays_legs_v1.csv`;
  - `..._tickets_v1.csv`;
  - `..._summary_v1.csv`.
- Grading:
  - Results are from nflverse final stats under the same rule as the main-line and alt records: snaps but no stat row = 0; no snaps = void.
  - "40+" means over 39.5.
- Cross-check: 74 of 74 legs that carry a recorded result in ChatGPT's files agree with this grading.
- Ticket payouts:
  - For the placed slip, the payout is FanDuel's own.
  - For proposed tickets, it is the naive product of leg prices. FanDuel pays less than that on same-game legs.

## 1. The placed slip: WON

| Leg | Price | Final | Result |
|---|---|---|---|
| Mason Taylor 15+ receiving yards | (not visible) | 54 | ✅ |
| Bo Nix 200+ passing yards | (not visible) | 314 | ✅ |
| Cade Otton 25+ receiving yards | −132 | 65 | ✅ |
| Anthony Richardson over 171.5 passing yards | +103 | 210 | ✅ |
| Drake London 50+ receiving yards | −132 | 126 | ✅ |

**$25 returned $521.34, a profit of $496.34.**
- Four of the legs are on ChatGPT's week 14 Sunday interim card.
- The operator chose his own thresholds on two of them:
  - Taylor 15+ instead of over 17.5;
  - Nix 200+ instead of Claude's suggested switch to over 202.5.

## 2. Proposed tickets: 2 of 18 won

| Slate | Built by | Tickets | Won | Net at $1 a ticket | Legs won |
|---|---|---|---|---|---|
| Wk 13 Thursday | Claude | 3 | 0 | −3.00 | 6 of 13 |
| Wk 13 Sunday | Claude | 5 | 0 | −5.00 | 17 of 29 |
| Wk 14 TNF (V2) | ChatGPT | 5 | 0 | −5.00 | 11 of 20 |
| Wk 14 Sunday | ChatGPT | 5 | **2** (SAFE 4.36x, MODERATE 4.56x) | **+3.92** | 14 of 18 |
| **All** | | 18 | 2 | **−9.08** | 48 of 80 |

- **Claude's eight tickets all lost.** Week 13's misses were mostly running backs well short:
  - James Cook 53 against 70+;
  - Bijan Robinson 18 against 60+;
  - Ollie Gordon 32 against 40+.
  - Kelce also finished at 14 against 40+.
- **ChatGPT's week 14 Sunday card was the only profitable one.** Its two winning tickets are the same week as the placed slip.

## 3. ChatGPT's ranked plays as single legs (1 unit each)

| Slate | Plays | Won-Lost | Hit | Breakeven | Units | ROI |
|---|---|---|---|---|---|---|
| Wk 14 Sunday | 16 | 13-3 | 81% | 57% | +6.88 | +43% |
| Wk 14 MNF | 2 | 1-1 | 50% | 52% | +0.14 | +7% |
| Wk 15 TNF | 15 | 7-8 | 47% | 67% | −4.97 | −33% |
| Wk 15 Saturday | 7 | 7-0 | 100% | 79% | +1.90 | +27% |
| Wk 15 Sunday | 24 | 18-6 | 75% | 73% | +1.40 | +6% |
| Wk 15 MNF | 5 | 2-3 | 40% | 65% | −2.06 | −41% |
| Wk 16 TNF (top 5) | 5 | 2-3 | 40% | 67% | −1.95 | −39% |
| Wk 16 Sunday board | 17 | 10-7 | 59% | 68% | −2.30 | −14% |
| **Week 14** | 18 | 14-4 | 78% | 57% | **+7.02** | +39% |
| **Week 15** | 51 | 34-17 | 67% | 71% | **−3.74** | −7% |
| **Week 16** | 22 | 12-10 | 55% | 68% | **−4.24** | −19% |
| **All** | 91 | 60-31 | 65.9% | 67.5% | **−0.97** | **−1.1%** |

- **Top of the list vs the rest.** Ranks 1-5 went 21-14 (−3.80 units). Ranks 6 and lower went 39-17 (+2.84 units). The top of the list has done worse than the rest, the same reversal ChatGPT found in week 15 alone.
- **Week 16 Sunday board by ChatGPT's evidence class:**

| Class | Plays | Won-Lost | Units |
|---|---|---|---|
| Corroborated | 3 | 2-1 | −0.33 |
| Mixed | 8 | 5-3 | −1.20 |
| Conditional | 5 | 2-3 | −1.53 |
| Thin | 1 | 1-0 | +0.77 |

- **Notable week 16 Sunday results:**
  - #1 Bryce Young was 172 against 200+.
  - #5 Trey McBride was 22 against 40+.
  - #13 Trevor Lawrence was 141 against 250+.
  - #16 Mack Hollins had 0 on 85% of snaps.
- **Geno Smith (35 yards) left early.** He played 12% of snaps and was reported out with a knee injury in-game. The bet stands as a loss, but under the anomaly gate this is a `PARTIAL_GAME` observation, not evidence about his projection.

## Reading it together
- **The placed ticket won big.** One win at 20.85x is real money, but it is one ticket.
- **The selections themselves are break-even over 91 plays** (−1.1%), with a very strong week 14 and losing weeks 15 and 16.
- **The ranking is not separating winners from losers yet.** The top five has done worse than the rest.
- **The hit rate looks better than the profit.** Most plays are heavily priced alternates (average breakeven 67.5%), so 66% hit is about break-even.
- **Parlays multiply each leg's price.** Five legs at week 15 Sunday's 75% hit rate (18 of 24) make a 24% ticket. That is why most proposed tickets lost even in weeks when most legs won.
- **Sample size.** These are small samples with correlated legs (same games, same quarterbacks). Nothing here is proof of an edge or of a leak, and no rule is changed by it.
