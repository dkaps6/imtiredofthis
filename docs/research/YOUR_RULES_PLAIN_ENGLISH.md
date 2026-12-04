# The rules, in plain English — written down so they can be checked without reading code

> ## CURRENT RULES (re-read from the full transcript 2026-11-15). READ THIS FIRST.
>
> ### THE SHORT LIST, FROZEN THROUGH WEEK 16 (operator, 2026-12-02). This box wins.
> After a day of new rules he said: "See this is where we get in to trouble, having
> rules decide which plays stay and which ones don't... I keep getting burned." He
> approved ("Sure") keeping only blocks for mistakes we have actually paid for, and
> making everything else information for his read.
>
> **Hard blocks (a leg that fails one is off the card):**
> 1. The player is active and his role this week is real. Inactives, injuries,
>    trades and role changes are checked (rule 7; the role-change flag of rule 26).
> 2. Nothing over +500; no WR or TE catch counts (rule 26).
> 3. No player on more than two tickets; the lottery does not count (rule 18).
> 4. Every leg has a written football reason (rule 24).
> 5. Rule 26's check for the leg's price (rule 25 lives inside it for plus money),
>    with the flagged role-change exception.
> 6. **No QB rushing yards, over or under** (rule 27, added at his request Dec 3).
> 7. **A deep-dive dossier on every player before any play, and every RED flag in it
>    answered on the card** (rule 28, Dec 4).
>
> **Information only, shown on every leg, never a block:** rule 23's leg-type record,
> the model's lean, matchup ranks, the player's floor, the nine G-gates.
>
> **Frozen:** no rule is added, removed or changed after a loss before week 16 is
> graded. The list is then judged on its four-week record (weeks 13-16), not one
> night. A change before then needs him to ask for it.
>
> On 2026-11-15 the Sunday card was rebuilt five times in one morning because the
> session worked from a compressed summary instead of these rules. Every rule
> below is the operator's, with the date and his words. Where an older section
> further down conflicts, THIS block wins. Method doc:
> `MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1.md`; binding override:
> `evidence/2026-11-01_week8_sunday_tickets/WEEK8_USER_BINDING_TICKET_PAYOUT_AND_CONSTRUCTION_OVERRIDE_20261101.md`;
> strongest measured result: `PRISM_ALT_CUSHION_STRATEGY_2026_W9.md`.
>
> ### What a leg is
> 1. **The right side of the line.** Start from the model's projection for the
>    named player against the book's main line. "The point is to hit more bets...
>    we were on the right side of the market." (Oct 19)
> 2. **Alt lines buy cushion under that projection.** "Isn't there value in
>    stacking alt lines under their projections?" (Nov 9). Measured: rungs where
>    the projection is 1.5-3.0x the rung, priced -150 to -400, were the profitable
>    band in week 9 (+13.5% singles, parlays positive). Never bet a rung above
>    our own projection (Egbuka).
> 3. **Blend everything, leave nothing out:** model + the Vegas line + football
>    knowledge + the individual player + matchup + environment. "They all need to
>    logically be applied together." (Nov 9, Nov 12). Hit-rate history alone is
>    not validation: "seems like no math or football logic was actually used."
>    (Nov 8)
> 4. **In-season usage and role matter most.** "In season metrics are
>    incredibly important. It's what's telling the story THIS season." (Nov 13)
> 5. **On the field and a real role.** >= 30% snaps (Roschon, "He's 3rd string");
>    a tiny book line means no role ("alt line of 4.5 rec yards? ... nobody thinks
>    his production warrants that"). (Nov 9)
> 6. **Matchup matters** (toughest defenses excluded). (Nov 9)
> 7. **Verify the state before picking — don't fire from the hip:** injuries and
>    returns from injury (Egbuka), the actual starting QB ("JJ McCarthy is the
>    QB not Winston"), Ourlads depth chart, trades/new team (Keenan Allen),
>    teammates back or out (Breece Hall back; Nacua/Adams on IR). "If a guy does
>    not have an active line tonight then that's indication he shouldn't be
>    playing." (Nov 12-15)
> 8. **Use the players the model has been on the right side of.** (Nov 1)
> 9. **FanDuel only**, prices he can take, capture time stated. (Nov 9)
> 10. **No anytime TD props.** (Nov 4)
> 11. **Every market is fair game** — rec yards, rush yards, pass yards,
>     receptions; main and alt lines mixed. "I never said receptions were bad
>     with alt lines, I just didn't want one entire parlay full of just alt
>     reception lines. It should be a true blend of everything, but the best
>     plays." (Nov 13). "That's where we are making our money" = yardage alts
>     on real roles (Nov 9).
>
> ### How tickets are built
> 12. **Five tickets: SAFE, MODERATE, MEDIUM, HIGH, LOTTERY.**
> 13. **SAFE strictly over +150** ("+250 can be reevaluated. As long as it's
>     over +150", Nov 13).
> 14. **HIGH and LOTTERY over +600** ("everything above medium should have odds
>     greater than +600", Nov 8). **LOTTERY at least 250x (+24,900)** or labeled
>     UNSOLVED. An optional "million-dollar" exhibition is allowed, built from
>     validated legs, never random shots. (Nov 1)
>     **What a LOTTERY is, in his words (Nov 26):** "A lottery ticket. Something
>     fun but still could be plausible. Literally like buying a lottery ticket.
>     Really big payout but if everything goes to plan perfectly it hits."
>     - **How it was applied on Nov 26:** each leg is what happens if that game's
>       football read plays out perfectly, and the player has done it before.
>     - **By that definition, the legs sit above the model's projection** and
>       outside the high-survival gates: rule 2, G3, G4 near-main, G6 own
>       hit rate, and the +130 price cap.
>     - **Still applied:**
>       - graded leg types only (rule 23);
>       - no anytime TDs (rule 10);
>       - on the field (G1), a real role (G2), matchup (G7) and injury
>         state (G8).
>     - **The two-ticket limit (rule 18) does not apply to the lottery.** "I am ok
>       breaking the multiple player rule for the lottery." (Nov 26)
>     - Lottery legs were chosen on recent form at the rung (the last five
>       games), so players whose story is the game's story can carry it.
> 15. **No hard-coded leg count.** Stacking many high-survival alt lines is the
>     preferred way to earn the odds. (Nov 1)
> 16. **NO one-leg-per-game rule.** "Ok what if we didn't use one player per
>     game? I don't remember making that rule... Doesn't have to be uniform, just
>     the best plays. We are putting ourselves in a box." (Nov 9)
> 17. **Same-game legs are allowed; the real FanDuel quote is the price** — no
>     invented per-leg pricing or false independence. (Nov 1)
> 18. **No player on more than two tickets**; don't copy the same fragile legs
>     onto every ticket — "we are over covered and over exposed." (Nov 1)
>     - **The game is not capped** (Dec 2): "I'm fine with the game, maybe not the
>       player. The player shouldn't be stacked on anymore that 2 parlays. That's it.
>       But if we have another guy we like in that same game, I'm ok using a
>       different player from that game as long as it's validated."
>     - The lottery still does not count toward the two (Nov 26 waiver, rule 14).
> 19. **HIGH/LOTTERY are less likely, not worse legs.** "A parlay that still
>     has an edge but is way less likely to hit... smart football decisions...
>     not just random shots." (Nov 13)
> 20. **Best plays of the whole day**, any kickoff time. (Nov 1)
> 21. **Single-game slates (TNF/SNF/MNF) are built differently** from the full
>     slate; the Sunday full slate comes first. (Nov 13)
> 22. **His ideas get tested, not just acknowledged** (see bottom of this file).
> 23. **(INFORMATION ONLY since Dec 2, see the short list.)** **Nothing goes in a parlay unless that kind of leg has been graded before.**
>     "Stop putting shit in parlays that haven't been fucking graded before."
>     (Nov 22, SNF). A leg type is market x side x line type (alt / main) x
>     position, e.g. "QB rushing alt over" or "RB rushing main-line under, all
>     six screens".
>     - It is eligible only if our graded record for that type, taken from the
>       committed graded boards, is **positive at the price actually paid** and
>       has **at least 10 graded bets**.
>     - Every week's grading is added to the record, so the pool can grow or
>       shrink.
>     - First application (weeks 9-10 alt grading, band 1.5-3.0x cushion, -150
>       to -400):
>       - QB rushing alt over: 12/13, +35%;
>       - RB receptions alt: +8% (n=10);
>       - TE receptions alt: +7% (n=12).
>     - These were **negative** and are not eligible until they turn positive:
>       - WR receiving-yards alt: -6.6% (n=100);
>       - TE receiving-yards alt: -4.2% (n=55);
>       - RB receiving-yards alt: -4.3% (n=34);
>       - WR receptions alt: -22.7% (n=20);
>       - RB rushing alt: -0.9% (n=39).
>     - Main-line screened RB rushing unders are eligible (2026: 43 bets,
>       +31%; 2024-25: 246 bets, +2.2%). First forward week (wk 11): 1-3.
>     - **Current record:**
>       `data/market_track_record/graded/w9_w11_2026_leg_type_record_v1.csv`,
>       updated every week. After week 11 the eligible types are:
>       - TE receptions alt: +11%, n=23;
>       - QB rushing alt: +15%, n=19;
>       - RB receptions alt: +2%, n=17;
>       - RB rushing alt: +1%, n=62.
>     - Every receiving-yards alt type and WR receptions alts are still
>       negative.
> 24. **Think about each game like a football person first; the model comes
>     second. This is NOT a rule or a checklist.** (Nov 23, after his MNF
>     CIN @ WAS ticket went 6/6 at about +511, while the gated card missed.)
>     "I used football logic first then asked what the model thought.
>     FOOTBALL DECISIONS ARE DIFFERENT FROM A MATH PROBLEM." And, when it was
>     first written down as a four-question method: "It's not a rule. Every
>     game is different. It's fluid. So not every rule is going to fit every
>     game."
>
>     **Do not turn this into a template, a gate or a fixed list of
>     questions.** Each game has its own story, and what matters changes from
>     game to game. His CIN @ WAS read is one example of that thinking, not a
>     formula:
>     - CIN's two star receivers would draw double coverage, so Burrow's safe
>       throws go to the tight ends and backs;
>     - the defense keys on Chase, which leaves Higgins some shots;
>     - WAS had to throw to keep up, and Daniels spreads it around.
>
>     The next game might turn on something else entirely: a weather game, a
>     backup QB, a coach's tendency, an injured line. The model's projection
>     and the guardrails are there to check and size a read, never to stand in
>     for one.
>
>     **Context from testing his Monday read (2026-11-26,
>     `MNF_READS_SINGLE_GAME_TEST_RESULTS_V1.md`). This is information for his
>     reads, not a rule:**
>     - A high total or a missing top receiver is, on average, already in the
>       book's line. Pass-catchers' overs still lost about 3% in shootouts, and
>       backs' and tight ends' overs did no better when the top receiver sat.
>     - So the edge is in reading the specific game: who the defense keys on,
>       and who is forced to throw. The situation alone is not enough.
>     - In primetime single games, rungs near the projection came out about even
>       (-2%, 6 games). On Sunday afternoons the same rungs lost 13%.
> 25. **On plus-money legs (-149 to +500), the model must have him over his main
>     line. Minus-money legs (-150 and shorter) are judged by his own record.**
>     - **Made Dec 2:** "If we project a player as an under and we are hitting those,
>       then we shouldnt be taking their alt line 'over' thats a conflict of interest
>       correct?"
>     - **Narrowed the same day:** "sounds like rule 25 is something we need to
>       address then here. It's causing issues."
>     - **Why it was narrowed (weeks 9-12, FanDuel alt overs):**
>       - Plus money: model agrees -7%, model under -14%. The rule helps; it stays.
>       - Minus money, legs that pass rule 26's floor check: the model-under ones
>         went +1.0%, the agreeing ones -3.8%. The rule was blocking the better half.
>         Deep rungs get cleared whatever the model's lean on the main line, and the
>         player's own record says more about them than the model does.
>       - Whole board (`MAINLINE_WINNERS_AND_ALT_CONFLICT_V1.md`): conflict alt overs
>         -18.9% vs -12.7%; QB rushing -30% vs +42%. Most of that came from
>         plus-money and near-the-line rungs, which the rule still covers.
>     - **This settles the lottery question:** a plus-money lottery leg needs the model
>       to agree like every other tier; a minus-money lottery leg follows the floor
>       check.
>     - **His window caveat is now allowed through the player's own record:** "if we
>       have an alt line of lets say 20 receiving yards for a player and we make that
>       play but the model likes their under (say their line is 50 yards) but the
>       player actually goes for 45, we hit the alt rung and the under.. thats in
>       between gap that we can capilize on, but we need to find a way to determine
>       that."
>       - How: the 20 is a minus-money rung. It is allowed when he has cleared 20 in
>         80%+ of his games (4 of the last 5) with a steady snap share (rule 26), and
>         the football read backs it. In his words: "Geting a floor is important but
>         we cant just rely on the floor, we have to use fotball logic when evelauating
>         plahs like we have been doing too. Its the layer of importance that validates
>         what our math says too."
>       - The earlier window test (`ALT_WINDOW_FLOOR_FOOTBALL_RESULTS_V1.md`) used a
>         spread condition that hurt; without it, the floor + role legs on model-under
>         players ran +1.0%. **Not yet an edge.** These legs are tracked separately in
>         the week 13-16 forward test (`LEG_CHECKS_V1_PREREGISTRATION.md`); if they run
>         below -3%, this comes back to him.
>     - **Enforced** by `validate_ticket_card_v1.py`, through rule 26's plus check.
>       Every leg still carries `main_line` and `model_proj`. An `operator_override`
>       naming "rule 25" or "rule 26" records his own call as a warning.
> 26. **Every leg, on every ticket, is validated on its own; stacking good legs is
>     what builds the payout.** (Dec 2) "make really really sharp parlays with '-'
>     money legs which add up to being substaintial '+' money parlays... if we
>     independently verify each line before adding it, we may have like 7 or 8 legs
>     that were independently validated as an edge or not necessarily negative...
>     they should still be really well vetted and validated probable things that can
>     happen. And that comes with our football logic as well when we build those."
>     - **Why:** his people want big payouts from small stakes; SAFE is the bankroll
>       builder. Sunday weeks 9-12: SAFE won 3 of 4; every bigger ticket 0 for 16.
>       Our hand-picked minus legs (weeks 10-12) hit 72% where the price needed 79%.
>       Eight legs that are each 9% short leave a ticket worth about half its stake.
>     - **The check for each leg's price** (`scripts/research/leg_checks_v1.py`):
>       - **-150 or shorter:** he has cleared that number in 80%+ of his games this
>         season (5+ games) and in 4 of his last 5, and his snap share is steady.
>       - **-149 to +500:** the model has him over his main line, the rung is no more
>         than 25% above the projection, and his snap share is steady.
>       - **Never:** WR or TE catch counts (they lost 4-31% at every price), or legs
>         over +500 (nothing there held its price). Dec 2, after the +500 study
>         (`PLUS500_ALT_HITS_WK09_12_V1.md`): "Agreed, we cannot use these long shot
>         legs that are +500 or more. It doesn't even make sense to do so."
>       - Weeks 9-12, both checks ran about at the price: -2.5% to 0% counted once
>         per player-game (unchecked legs -8% to -10%). That is "not necessarily
>         negative", **not yet an edge**, and the checks were found on those same
>         weeks, so they are tracked forward from week 13
>         (`LEG_CHECKS_V1_PREREGISTRATION.md`).
>     - **Then the football read** on every leg (rule 24): it confirms the numbers or
>       overrules them. The check alone is never enough. In his words: "I just didn't
>       want us solely relying on how many times a player has crossed a certain
>       treshold. It shouldn't be the deciding factor, but it def can be a portion of
>       what goes into being decided."
>     - **Role-change exception, always flagged** (Dec 2): "if there is truly role just
>       changed: the starter ahead of him is out, he got promoted, or there's a new QB
>       or something like this, then yes we need to adjust. But this doesn't happen
>       often and we should flag it when it does pop up for a player."
>       - The card's `role_change` column names the change. His season record and snap
>         history describe his old job, so they are not used for that leg.
>       - Everything else still applies: on plus money the model must agree; no WR/TE
>         catch counts; nothing over +500; the football read.
>       - The card shows it as a FLAG. It is tracked separately because there is no
>         data on these legs yet.
>     - Tiers differ in how many legs and the mix of minus and plus prices, never
>       in leg quality (rule 19).
>     - **Enforced** by `validate_ticket_card_v1.py` on every tier. An
>       `operator_override` naming "rule 26" records his own call as a warning.
>       UNDER legs have no measured check yet and are warned.
>
> 27. **No QB rushing yards legs, over or under.** (Dec 3, during KC @ LA, as
>     Mahomes passed his 11.5 rushing line before halftime) "New rule. We have to
>     stay away from rush yards for qbs... We have to stop playing qb rush yards."
>     - Enforced by `validate_ticket_card_v1.py`: any leg with `pos` QB and market
>       `rush_yards` is refused on every tier. His own `operator_override` naming
>       "rule 27" is recorded as a warning, never silent.
>     - Context, not a reason to bend it: across weeks 1-12 QB rushing unders on
>       main lines had been the steadiest model pick (+15.5%, 7 of 9 weeks), and QB
>       rushing alt overs the best rule-23 record. QB rushing lines keep being graded
>       (never bet) so he can see whether this rule costs or saves money (rule 22).
>
> 28. **Massive deep-dive research on every player before making plays.** (Dec 4, after
>     Kelce went for 6 yards on SAFE and MODERATE) "From here on out you need to do
>     massive deep dive research before making plays. Unacceptable. This isn't some pony
>     show. This is real. You need to look at everything for every player no matter how
>     long it takes to do and evaluate. You're surface level right now."
>     - **What was missed:** the Kelce leg rested on one story (KC's line is hurt, so
>       Kelce is the outlet) that was never tested. The same night a "how this defense
>       treated TE1s" measure was built from that loss (Rams #1-2). **Tested walk-forward
>       on 2026 weeks 5-12 it does not predict** (r about 0; TE1s facing the "toughest 5"
>       did +5.8 yds vs their own average), so it is information only, not a flag. The
>       honest finding: nothing validated would have stopped the Kelce leg; the lesson
>       is the untested story and the two-ticket concentration (rule 29).
>     - **The dossier** (`scripts/research/player_dossier_v1.py`, one file per game,
>       `--all` for a whole week) covers, for every expected player: role now (recent
>       usage, a returning starter re-ranks his position), snaps, target / carry and
>       red-zone share, Next Gen separation and air yards, practice and game status,
>       games missed, teammates out or back, linemen out, how THIS defense treats THIS
>       role against each player's own average (ranked 1-32 with named examples), the
>       defense's blitz and box rates, his history against this opponent, his numbers
>       by game script, and the market line vs the model. RED flags are role and
>       availability facts only (they carry over week to week); the defense measure
>       and linemen-out are shown as information because they are not shown to predict.
>     - **Enforced** by `validate_ticket_card_v1.py`: every leg names its `dossier`,
>       and every RED flag for that player must be answered in `red_flag_answer`
>       (how the read gets past it). An unanswered RED flag refuses the card.
>     - The dossier is information; the football read still decides (rule 24). It
>       exists so the read starts from everything, not from one fact.
>
> 29. **The safer ticket holds the safer number.** (Dec 4) "why the fuck did we have
>     kelce at 40 yards in the safe one but had his 30 yards in the moderate one?
>     That's ass backwards." The week-13 Thursday card put Kelce 40+ (-194) on SAFE to
>     push SAFE over +150, and the deeper 30+ (-380) on MODERATE.
>     - When the same player, market and side are on two tickets, the safer tier
>       (SAFE < MODERATE < MEDIUM < HIGH < LOTTERY) must hold the safer number: a
>       lower OVER, a higher UNDER. Payout floors are met by adding or changing legs,
>       never by moving a safe ticket onto a riskier rung.
>     - Enforced by `validate_ticket_card_v1.py`.
>
> ### Rules a session invented that are NOT his (do not reapply)
> * one leg per game per ticket (removed Nov 9; reapplied by mistake Nov 15);
> * "model probability must beat the price" as a hard filter (Nov 15) — it
>   removed every star the model under-projects; the method uses the model as
>   the projection the rung must sit under (rule 2);
> * MODERATE >= +500 / MEDIUM >= +1200 / HIGH >= +3000 minimums (Nov 15);
> * an all-teammates exact-match context check (Nov 15) — the anomaly gate is
>   his, that implementation was not.
> * parlay legs limited to QB rushing and passing (proposed Dec 2 after the
>   main-line scan, **declined by him**): "QB rushinh and passing yards limit us on
>   the whole board for making parlays, i dont like that."
> * the construction limits proposed Nov 29: **no game on more than two tickets
>   was declined Dec 2** (rule 18). The player limit was already his (rule 18).
>   "SAFE shares no player" and "a leg that missed last week stays off" are still
>   **held, not adopted**: "Let's hold first" (Nov 29).
> * "short tickets by default; build fewer HIGH/LOTTERY" (proposed Dec 2,
>   **declined**): his people want big payouts; the answer is sharper legs
>   (rule 26), not fewer big tickets.
>
> ---


This file exists because the person directing this work cannot read the Python
and should not have to. Every rule below came from him, usually after a bad
card. Each entry says what he said, what it means operationally, and where it
is enforced. **If any line here misrepresents his intent, the code is wrong,
not the idea.**

Enforced in `scripts/research/build_alt_cards_v1.py`, tested in
`tests/test_build_alt_cards_gates_v1.py`.

---

### 1. "He's third string. I know what his usage is."
*About Roschon Johnson, CHI, who I had on a card at +294.*

**Rule:** if a player isn't meaningfully on the field, nothing else about him
matters. Before any projection, price or ratio is considered, he must be
playing — at least 30% of his team's offensive snaps.

**Gate G1.** Roschon was 15.6%. Rejected.

---

### 2. "An alt line of 4.5 rec yards? That's literally telling us nobody thinks his production warrants that."

**Rule:** the book's main line is a statement about the player's role. A tiny
line means the book doesn't think he's part of the offense, and it's usually
right. A big ratio against a tiny line is not an edge — it's a bet that a
bench player gets involved.

**Gate G2.** Receiving lines under 18 yards and rushing lines under 15 are
excluded outright. In week 9, players with sub-10 receiving lines failed to
record a single yard 29.4% of the time.

---

### 3. "Everything else hit but Egbuka."
*He was on four of five cards. Cushion 0.92.*

**Rule A:** never bet a number higher than our own projection. If the model
says 4.1 receptions and the rung needs 5, that is betting against ourselves.

**Gate G3,** with the rejection printed as `BETTING AGAINST OUR OWN
PROJECTION`. 174 of week 9's legs failed this.

**Rule B (superseded Nov 1 by "no player on more than two tickets"):** the same leg must never appear on more than one card. Five cards
sharing legs aren't five bets, they're one bet five times — which is why a
single miss took out 80% of the board.

**Enforced in card construction.** Tested by
`test_cards_never_share_a_leg`.

---

### 4. "We are putting ourselves in a box. I just want to play the best plays each week. Not uniform."

**Rule:** no quotas. No "one per game". Take the best qualifying legs wherever
they are — three from one game and one from another is fine.

**Removed.** The one-leg-per-game rule was mine, not his, and it was dropped
once it was shown to cost real options.

---

### 5. "There's something similar there. All of those guys were super low projected by the books, and their usage backs it up."

**Rule:** own-record evidence must come from games the player actually played,
not games where he happened to record a stat. A 12-snap cameo with one catch
should not count as proof he clears a number.

**Gate G6.** Minimum 5 games played, 60% own hit rate, denominator from snap
counts.

---

### 6. "You're forgetting football logic and matchup logic. It all needs to be evaluated together. Nothing left out."

**Rule:** who he's playing matters as much as what he's priced at.

**Gate G7.** Legs against the toughest quarter of defenses are excluded. In
week 9 those returned −1.8% — no edge at all — while the softest quarter
returned +16.9%.

---

### 7. "I'm only using FanDuel."

**Rule:** only show lines that exist on his book, at prices he can actually
take.

**Gate G9.** One book, price range enforced. Three times I showed him
DraftKings rows he couldn't bet.

---

### 8. Not his words — the repository's, and I ignored them

`AGENTS.md` makes the **player-state anomaly gate non-negotiable**: a player
returning from injury, or coming off missed games, must be labelled before his
past production is used as evidence.

Emeka Egbuka was **Out** in week 7 (concussion), **Out** in week 8 (foot), and
**Questionable** in week 9 (foot). His 4/6 record was from weeks 1–6, before
the injury. I applied it to a player returning from a two-game absence, on four
cards.

**Gate G8.** Out, Doubtful and Questionable are all disqualifying.

---

## What he is owed going forward

1. **Every card comes from the script**, with its rejection log attached. No
   improvised picks, no "three methods clear this" from reading a table.
2. **If the script returns nothing, he is told nothing.** An empty slate is a
   real answer. A relaxed card is not.
3. **Prices are checked against his book before they are shown**, and the
   capture time is stated so he knows how stale they are.
4. **His ideas get tested, not acknowledged.** The pattern he correctly
   identified — agreeing and then exploring something else — is the failure
   underneath every other failure in this project.
