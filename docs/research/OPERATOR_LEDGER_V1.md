# Operator ledger V1: everything he has told us, everything we got wrong, what the record shows

**Read this before any card, before any research, before answering him about the past.**
Written 2026-12-04 after he said: "Go through eveything. Every record. Every message. Every log.
Every fucking thing." It exists because the assistant does not remember: long chats are compressed
into summaries that keep headlines and drop his corrections, so the same lessons were lost and
re-taught. **This file is the memory. Add to it every week; never rebuild it from a summary.**

## 0. What was reviewed

- All 194 of his messages in the saved session record (2026-11-15 to 2026-12-04), word for word.
- All 6 compressed summaries of the same session (they reach back to week 10 and carry his
  earlier quotes).
- The repo's archives back to 2026-09-10: 156 handoff and next-chat files in `docs/handoffs/`,
  `CURRENT_NFL_RESEARCH_HANDOFF.md`, `YOUR_RULES_PLAIN_ENGLISH.md`,
  `MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1.md`, the week 7 and week 8 ticket evidence
  (`docs/research/evidence/`), every graded card file, the weekly backtests, and
  `WHAT_WE_KNOW_2026_W11.md`.
- Before 2026-11-15 the only record is those summaries and files; the raw messages are not on
  this machine.

---

## 1. What the record shows (measured, not remembered)

### 1a. ChatGPT-era tickets vs mine, leg by leg

Same grading for both (rows: `data/research/operator_ledger/eras_card_legs_v1.csv`). ChatGPT era =
weeks 7-8 (built in the GPT chat, `evidence/2026-10-25_week7_ticket_ledger/`, `2026-11-01_week8`);
mine = weeks 10-12 graded card legs.

| | ChatGPT wk 7-8 | Mine wk 10-12 |
|---|---|---|
| legs, hit rate | 210, 58.1% | 402, 61.2% |
| **receiving-yards legs** | 40% of legs; hit 71%, price needed 65%, **+10%** | 48% of legs; hit 69%, price needed **77%**, **-9%** |
| **passing-yards legs** | 26% of legs, **+18%** | 17% of legs |
| rushing-yards legs | 8%, lost | **24%**, -13% |
| catch-count legs | 8%, lost | 11%, -37% |
| anytime TD | 18%, 42% hit (a trap) | none |
| 4-leg tickets | **won 4 of 10** | won 1 of 10 |

**The difference is not that the players hit more often. It is what was bought and at what price.**
The winning week 7 card was QB passing yards 175+/200+ and WR/TE receiving yards 20+ to 40+ at
about -130 to -300, SAFE at 3-4 legs (week 7 SAFE legs hit 93%; SAFE won 3 of 4). I bought deeper
rungs at about -340 that needed 77%, and moved a third of the card into rushing and catch counts,
which lost for both of us. **Caveat:** week 8 (also ChatGPT) was a bad week (legs 31.9%), and two
weeks is a small sample. Week 7 is the best documented week of the season, and its style is
recorded in `MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1.md` and the Nov 1 binding override
("Restore the user's proven style from Oct19 2026 successful MNF ticket construction").

### 1b. Lessons he taught that were lost and re-taught

| lesson | first | lost again |
|---|---|---|
| **No QB rushing yards.** "Since when do we ever play rushing yards for fucking qbs" (Purdy) | Nov 23 | the response was a matchup-code fix, not a stop; QB rushing then became "rule-23 eligible" (+15%), four QB rushing legs on the week-12 card, Mahomes on Dec 3. Rule 27 only on Dec 3. |
| **Never judge a leg only by how often he cleared the number.** | Nov 15 (three times that day) | Nov 16 SNF built on hit history; Dec 2 "I just didn't want us solely relying on how many times a player has crossed a certain treshold" |
| **Alt OVER on a player the model has UNDER = pass.** | October contract: "Alt direction conflicting with canonical main-line direction => PASS" | rediscovered as "rule 25" on Dec 2 |
| **Cushion is not safety; never call ~41% "Safe".** | October contract | the cushion rule (1.5-3.0x) drove deep, expensive rungs; SAFE legs went 93% then 25% (wk 7 to 8) |
| **Don't stack one player or game across tickets.** | Oct contract; Nov 1 override | wk 10 SNF 0/14 (Rodgers on every ticket); wk 12 NO@CIN on 4 tickets; wk 13 Kelce on two tickets with the riskier number on SAFE (rule 29) |
| **Single games are built differently (game script).** | Nov 13; Nov 16; Nov 23; Dec 2 | re-explained four times |
| **Don't invent defense-vs-position boosts after seeing results.** | Oct 8 method doc | Dec 4 dossier flag built from one Kelce loss; tested walk-forward: not predictive (section 4) |
| **Role changes drive the biggest misses.** | wk 10 Emmett Johnson (model 6, book 73, actual 101) | wk 11 Johnson missed again; wk 13 the reverse (Walker back) |
| **Don't keep re-teaching the project.** | October handoffs ("NO RETEACH", "same assistant continuing") | Nov 15, Nov 29, Dec 4 |

### 1c. Model problems documented and still open

| defect | first documented | status |
|---|---|---|
| Team pass/run split is a constant 0.57 for every team; leading/trailing does not change it | Oct 26 handoff | open (team tendency beat it 9-13%, Nov 19) |
| Backups get the group-mean share until they play (Emmett Johnson) | wk 10 | fix (D1 allocative prior) in a frozen forward test; interim after week 14 |
| Vacated targets of an absent player are not redistributed | Nov 26 | open |
| Stars projected too low (compression) | wk 10-11 | open |
| Stated probabilities 12-30 points too confident | wk 10-12 | open |
| Opponent run-defense / explosive-play data collected but never used | Oct | open; opponent position adjustments tested null except RB receptions (shipped) |
| Weather builder asks NWS for midnight (date-only kickoff) | Nov 29 | open; research workflow is the workaround |
| Joe Milton rushing broken (no history) | Nov 26 | open |

He said on Nov 23: "We haven't changed a thing all fucking season." For these items, that is true.
Shipped this season: RB carry-share recency, RB receptions opponent adjustment (Nov 24).

---

## 2. His standing instructions, by topic (his words, dated)

### How to judge a player and a leg
- "Blend everything... model + the Vegas line + football knowledge + the individual player +
  matchup + environment. They all need to logically be applied together." (Nov 9, 12)
- "we cannot and absolutely cannot ONLY determine if it's a good play based on JUST [hit
  history]." (Nov 16) "It shouldn't be the deciding factor, but it def can be a portion." (Dec 2)
- "FOOTBALL DECISIONS ARE DIFFERENT FROM A MATH PROBLEM... I used football logic first then
  asked what the model thought." (Nov 23) "It's not a rule. Every game is different. It's
  fluid." (Nov 24)
- "No nothing should be a guess... things that could absolutely happen backed by true logic. We
  aren't playing roulette here." (Nov 22)
- "In season metrics are incredibly important." (Nov 13) Verify QB, depth chart, injuries,
  trades, teammates: "don't fire from the hip" (Nov 12-15). Keenan Allen's first game on a new
  team "def worries me" (Nov 15).
- "Weather. That's important too." (Nov 29)
- Role changes: "if there is truly role just changed... we need to adjust... flag it" (Dec 2).
  His own role calls override the model ("He is the lead back tonight", Johnson, Nov 26).
- "massive deep dive research before making plays... look at everything for every player no
  matter how long it takes." (Dec 4)
- "If a guy does not have an active line tonight then that's indication he shouldn't be
  playing." (Nov 12-15)

### What the cards are for
- "say I have $100 bankroll... the safe and moderate parlays, if they hit, should give me my
  money back or more... medium, high, and lottery become free." (Nov 22)
- "People like the safe ones for like a 'bankroll builder' But the population of people i
  support really really want sharp parlays... good money off little dollar amounts." (Dec 2)
- "make really really sharp parlays with '-' money legs which add up to being substantial '+'
  money parlays... if we independently verify each line before adding it." (Dec 2)
- Lottery: "Something fun but still could be plausible... if everything goes to plan perfectly
  it hits." (Nov 26) "I only feel comfortable having 2 100 yard+ rushers." (Nov 26)
- HIGH/LOTTERY: "smart football decisions... not just random shots." (Nov 13)
- "we just need to identity this % of bets before game time so we can Capitalize on those
  players." (Nov 19) "how do we cherry pick the right players out of those other categories."
  (Nov 22)

### How to build tickets
- **Since week 15, the deliverable is a ranking list; he builds the slips himself (Dec 28):** "we
  didnt create slips. We created rankings. We cant figure out ticket constrution so i changed it to
  just a ranking list and i would make the slips myself". The ticket rules below apply only if he
  asks for tickets again. Grade the ranking (single legs, rank order), not tickets; his own slips
  are his. Record: `docs/research/WK13_16_2026_TICKETS_GRADED_V1.md`.
- Five tiers; don't skip tiers ("Confused why we skip medium and moderate", Nov 16); always
  produce a lottery when asked (Nov 15).
- SAFE strictly over +150 (Nov 13); HIGH/LOTTERY over +600; LOTTERY at least 250x or UNSOLVED.
- No hard-coded leg count (Nov 1); "Are you limiting yourself to 6 legs on purpose?" (Nov 26).
- A player on at most two tickets; the game is not capped (Dec 2); the lottery may break it
  (Nov 26). Don't put the same fragile leg everywhere (Nov 1; "all 3 lines we played were in all
  bets in some capacity", Nov 29).
- The safer ticket holds the safer number (Dec 4).
- Main lines and alt lines both allowed, especially on MEDIUM/HIGH/LOTTERY (Nov 22).
- Single games: "constructed differently... trying to get game script right" (Nov 16, Dec 2). He
  liked the Dec 3 single-game construction as built.
- Don't build cards from rules alone: "this is where we get in to trouble, having rules decide
  which plays stay and which ones don't." (Dec 2)

### Markets
- FanDuel only. No anytime TDs. No legs over +500 ("It doesn't even make sense", Dec 2). No QB
  rushing yards, over or under (Dec 3). Every market otherwise fair game; "not one entire parlay
  full of just alt reception lines" (Nov 13).
- "6+ means 6 or more." (Nov 27) Say "receiving yards" or "receptions", never "rec" (Nov 15).

### Research and the model
- "If you're going to do more research, make sure we haven't done it already, and if we have,
  dissect it and make sure it was a valid research test." (Nov 19)
- "Only do something if it's going to help. Improve my model. You're not allowed to just make
  shit up and then bury it... Never give up." (Nov 23)
- "I want a full backtest here and validation from everything.. not half way done." (Nov 24)
- Find the winners: "how do we identify those 49% of lines before the game?" (Nov 20) "we need to
  be indentfying the 52.3% of the bets we are winning and using those... as our parlay plays."
  (Dec 2)
- He does not want PRISM thrown away or rebuilt; player-first; position MAE is a diagnostic, not
  the goal (October handoffs, AGENTS.md).

### Presentation
- Team, position and game next to every leg; clean, shareable layout (Nov 22). Football reason
  under each leg (Nov 26, Nov 29). Broadcast PDF, navy Crest, triangle, no rainbow (Nov 26).

### Operations
- No paid odds pull without his explicit go; tell him credits and cost first. Archive every paid
  pull to git (AGENTS.md 5a). Check inactives ~90 minutes before each window. Re-pull Sunday
  morning when midweek injury reports were empty. Lines that move are information.

---

## 3. My mistakes and the lesson from each

| date | what happened | lesson | enforced by |
|---|---|---|---|
| Nov 15 | card rebuilt five times; rules he removed reapplied; invented filters (13 players) | work from the written rules, never from a summary | rules doc + AGENTS.md 10 |
| Nov 15 | Keenan Allen's trade missed | check team changes, not only QBs | `team_change_state`, validator refuses UNRESOLVED |
| Nov 16 | SNF built on hit history | hit history is a portion, never the decider | rule 26 + rule 28 |
| Nov 22-23 | Purdy rushing on two tickets; "fixed" the matchup code instead of stopping | when he says stop, stop | rule 27 (Dec 3) |
| Nov 23 | turned his football read into a checklist | reads are fluid, not templates | rule 24 |
| Nov 23 | opened research and left it unfinished | finish, ship or close every problem | handoff open-items list |
| Nov 29 | Bowers questionable but passed the gate (status field missing) | check every card player's status directly | open: builder injury field |
| Nov 29 | NO@CIN on four tickets; Brown and Hall everywhere | concentration kills cards | player cap; dossier first |
| Dec 2 | proposed QB-only focus five minutes after he rejected it | re-read his last message before proposing | this ledger |
| Dec 2 | stated +7.4% for the plus check, true figure about 0% | report the version that does not flatter | ledger + forward test |
| Dec 3 | Kelce read: a story (KC's line) never tested; Kelce on two tickets, 40+ on SAFE and 30+ on MODERATE | dossier first; safer number on safer ticket | rules 28-29 |
| Dec 3 | Higbee under played despite the written risk (KC allows TE yards) | a written risk must be answered, not noted | rule 28 (role/availability flags) |
| Dec 4 | told him the dossier "would have caught Kelce"; the defense-vs-role flag tested walk-forward is not predictive | test a new signal before trusting it; one game is not evidence | dossier demoted it to information |
| Dec 4 | never told him the chat is compressed and lessons fade | build the memory in files, not in the chat | this ledger + AGENTS.md pointer |
| Dec 6 | Thursday final (nflverse): SAFE 3/5, MODERATE 1/4, HIGH 2/4. Kelce 14 yds on 7 targets (Josh Downs took 10 for 86). **Stafford 126 pass yds also missed SAFE 149.5**: his attempts had fallen to 23 and 22 since Nacua and Adams went on IR (140 yds in wk 12), and his season floor (10 of 12 over) hid that. Mahomes rushed for 26 (HIGH under 9.5 lost). Higbee 33 (under 29.5 lost) | a floor must come from the games since the role or teammate change, not the whole season | Sunday wk 13 floors read from post-change games; dossier snap/volume trend |
| Dec 6 | the dossier named Tanner McKee PHI QB1 ("first game back") while Joe Milton III had started the last 3 games, kept Jacoby Brissett on ARI after his trade to BAL, and missed "Joe Milton III" in snap counts (spelled "Joe Milton") | a returning QB does not get his job back by being healthy; check the current roster; match names across sources | dossier: QBs ranked on the team's last 3 games, "starting QB unresolved" RED flag, current weekly roster, suffix-free name key (`tests/test_player_dossier_qb_role_v1.py`) |
| Dec 6 | the dossier never saw a starter back from a long IR stint (Romeo Doubs, NE: last played week 6, practicing in full, roster still "reserve"), so Mack Hollins, a Sunday candidate, showed no RED flag; and the validator matched RED flags by exact name, so "Joe Milton" would have missed flags filed under "Joe Milton III" | a returning teammate can be five or more weeks away; flags must match across name spellings | dossier: anyone practicing on this week's report who has played for the team this season is expected; validator rule 28 matches a suffix-free name key (tests added) |
| Dec 6 | shipped the Sunday card v1 after the validator and dossiers but WITHOUT the per-leg audit (`audit_card_legs_v1.py`), anomaly labels for only 5 of 17 players, and risks noted instead of answered. He asked "have these gone through all our rules and checks?" The audit then found Trevor Lawrence with receivers holding 31% of JAX targets out (the Stafford lesson I had written down two hours earlier), Hockenson and Olave with key teammates back, and the leg builder blanking Ollie Gordon II's snaps (name suffix) | no card ships until every leg has: the per-leg audit, every game state-labelled, every miss explained, every risk answered with data (weather was measured: receivers 77% of normal in 15-19 mph wind), and the information items shown | card v2 + `wk13_2026_sun_leg_diagnosis_v2.md`; builder name key fixed |
| Dec 6 (10 AM) | he asked again whether anything was missed. The sweep of all 488 legal lines found: the card said Tua backs up Penix (Tua was cut in week 12; Andy Dalton is the backup); the Bryce Young rejection quoted "173 in big losses", which mixed in 2025 (2026: 361, 163, 209); `audit_card_legs_v1.py` had the same IR-return blind spot as the dossier (Doubs); the PDF said "REC YDS" (L20: never "rec"); Herbert and Purdy were cleared overnight, so those games had to be re-audited (still no legs) | re-check every stated fact against this week's roster and season, not a two-season split; sweep the whole board, not only the card; re-run on game-day news | audit tool IR fix; `wk13_2026_sun_board_audit_v1.csv`; diagnosis lists alternates and rejections |
| Dec 6 (10:30 AM) | third time he asked. A fixed 14-point checklist run on every leg (`data/research/cards/work/final_checklist_wk13_sun_v1.py`) failed three legs the reads had passed: Gibbs 70+ at -500 (his record 82% vs 83% the price needs) on two tickets, and Diggs 30+ (his low games scaled by the measured wind effect fall under 30). Also checked for the first time: injured defensive starters on every opponent (none hurt a leg), cold weather (no effect at 33F calm), the morning NWS update | a read is not a check: every card is run through the same printed checklist, and a card is final only at zero fails | checklist script; card v2 final with zero fails |
| Dec 6 (11 AM) | he asked whether every available line was checked or only the picks. Honest answer: all 3,118 FanDuel alt overs had been screened by rule 26, but the deep audit covered only the 393 that passed, the 14-point checklist only the 29 card legs, and main-line overs, main-line unders, role-change promotions and 4 no-data players were never examined (and I had misstated 393 as 488). A full-board checker then ran every FanDuel line (3,097 alt overs, 372 main overs, 372 unders) through the same checks: 3 lottery legs (LaPorta 50+, McCord 175+, Dulcich 30+) failed their teammate-context record and were replaced; the board's strongest model edge (Kolar 15+, 72%) was rejected because his role had collapsed to 1 target | coverage means every line, every check, written down; a model edge is not a role | `full_board_checklist_wk13_sun_v1.py` + `wk13_2026_sun_full_board_checklist_v1.csv` |
| Dec 6 (4:15 PM) | all five Sunday tickets died in the 1:00 games (ESPN box scores, `data/research/live/20261206/`): Bijan 18 rushing yards on 15 carries (MOD 60+, MED 70+), Jameson Williams 28 on 2 targets (SAFE 30+, MED 40+), LaPorta 23 on 7 targets (HIGH 30+, lottery 50+), Goff 258 (lottery 275+); Odunze 129 hit. Pre-game warnings I overrode: Bijan - the model gave 60+ only 50% against the 81% the price needed and Detroit's run defense was flagged toughest (G7), and I wrote that backup Andy Dalton "would lean on the run" (Penix left after one throw; Dalton threw 40 times and Bijan was used as a receiver, 11 targets); LaPorta - model 69% vs 73% needed. Williams' 11-of-11 floor hid that 5 of his 11 games had 4 or fewer targets: his yards depended on one long catch | an own-record floor must not override a model that says no on the same leg; a yards floor built on few, explosive targets is fragile; a story about what a backup QB "would" do is a guess | open: for him to decide after week 16 (rules frozen) |
| Dec 6 (final, nflverse) | Sunday card v2 graded (`data/research/cards/wk13_2026_sun_card_v2_results.csv`): all five tickets lost. 14 of 24 graded legs hit (58%); as 1-unit singles at the prices taken, -2.0%. Misses: Cook 53 rushing (SAFE 70+, HIGH 80+), J. Williams 28 (SAFE 30+, MED 40+), Bijan 18 (MOD 60+, MED 70+), Gordon 32 (MOD 40+, HIGH 40+), LaPorta 23 (HIGH 30+), Goff 258 and Hubbard 51 (lottery). Collins and Stroud (SNF) pending. Legs removed during the day: 7 of 11 would have missed (Gibbs 34, Lawrence 149, Olave 9, LaPorta 23, McCord 162, Dulcich 20, Kolar 6); 4 would have hit (Diggs 30, Hockenson 68, Likely 57, Bryce Young 255) | the legs again hit at roughly their price; SAFE needed two -280/-420 legs that both missed | grading only |
| Dec 8 | week-13 backtest from the play-by-play (`docs/research/WK13_2026_BACKTEST_V1.md`): placed minus legs the model was UNDER hit 33% (n=15, implied 74%); those it agreed with hit 80% (n=10, implied 78%). On the whole board, rule-26 MINUS passes with the model under ran -11.3% per player-game: the preregistered rule-25 trigger (-3% over weeks 13-16) after one week. The full-board "all checks pass" pool won (+13% alt, +24% main); the card picked from it hit 52% vs 76% | the model's NO on a minus leg should carry more weight than his record - his decision (preregistered trigger) | open: put to the operator |
| Dec 20 (11:50 AM) | he approved a full Sunday refresh pull (136 credits; 165 -> 29) and I told him the new 1:00 lines would be ready around noon. The run fetched at 11:52 AM, 67 minutes before the 1:00 kickoffs. `validate_current_player_availability_timing_v1.py` requires official inactives for any game inside 75 minutes of kickoff and fail-closed the 8 early games (`REQUIRED_MISSING_FAIL_CLOSED`); only the 4 later games were priced (run 50652785273, 15 of 139 lines moved). About two thirds of the spend bought nothing usable, and I hadn't checked that gate before quoting him a time | a refresh pull must start more than 75 minutes before the earliest kickoff it is meant to price, or be scoped to the games that clear that bar; check the timing gate before quoting cost or readiness | open: none, operational |

---

## 4. Settled facts (held across weeks, seasons or independent tests)

- **Blind overs lose 7-12% in every market, every season (2024-2026).** Unders lose about the vig;
  rushing unders were the best blind main-line family in 2026.
- **Role repeats (snap, target, carry share r 0.8-0.9); efficiency does not (r 0.2-0.3).**
- **The book's yardage lines beat every projection we have**, except passing yards, where PRISM
  matches the line.
- **Our hand-picked legs hit at their price-implied rate** (week 12 Sunday 79% vs 79%): no edge,
  so every extra leg costs money.
- **Legs over +500 hit 7.1% vs 10.5% needed (-36%)**; no pregame signal fixed it.
- **The score sets the game plan; defenses do not dictate it (r 0.00).**
- **How a defense treated a role in past games does not predict the next player in that role**
  (walk-forward 2026 weeks 5-12, r -0.10 to +0.07;
  `data/research/dossiers/def_vs_role_walkforward_wk05_12_2026_v1.csv`).
- **Week-7 style legs (QB passing 175-200+, WR/TE receiving 20-40+ at -130 to -300) are the best
  documented card legs of the season** (section 1a); deep rungs at -300 to -1000 hit as often but
  pay too little.
- Lines moving toward the model: +9.7% (wk 11), +19.6% (wk 12). Two weeks; earlier capture helped.

---

## 5. For his decision (not adopted; the rules box is frozen until he says otherwise)

1. **Go back to the week-7 build** for SAFE and MODERATE: QB passing-yards and WR/TE
   receiving-yards alts at about -130 to -300 on real roles, 3-4 legs, with the dossier and the
   football read. Fewer rushing and catch-count legs.
2. **Price discipline:** prefer the rung where the hit rate is high enough at a fair price over
   the deepest rung; the deep rungs hit as often as the shallow ones relative to their price.
3. **SAFE tension: DECIDED Dec 5, SAFE stays strictly over +150 (rule 13 unchanged).** His words:
   "Not sacrificing the safe odds. At that point I would just play a straight line. The point of
   the parlay is to get + juice on great easy plays." Proposals 1 and 2 are still with him ("Let me
   tank manny the 1 and 2"); until he decides, they are not rules.

---

## 6. How to keep this file true

- After every slate: add what happened, his words, any new correction, and the lesson's
  enforcement (code, reading, or open).
- A lesson that can be checked by code goes into `validate_ticket_card_v1.py` or the dossier.
- Never delete a row; mark it superseded with the date and his words.
- Machine-readable copy of the lessons: `data/research/operator_ledger/lessons_v1.csv`.
