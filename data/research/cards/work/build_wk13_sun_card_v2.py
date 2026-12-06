"""Assemble the week-13 Sunday card from the candidate file (rule-26 inputs come from it).

usage: PYTHONPATH=. python build_card.py CANDS_CSV OUT_CSV
"""
import math
import sys

import pandas as pd

cands_f, out_f = sys.argv[1:3]
C = pd.read_csv(cands_f)
CAP = "2026-12-06T00:20Z"
DOS = {"ARI": "PHI_at_ARI", "PHI": "PHI_at_ARI", "BUF": "BUF_at_NE", "NE": "BUF_at_NE", "DET": "DET_at_ATL",
       "ATL": "DET_at_ATL", "MIA": "MIA_at_DEN", "DEN": "MIA_at_DEN", "CHI": "JAX_at_CHI", "JAX": "JAX_at_CHI",
       "HOU": "HOU_at_PIT", "PIT": "HOU_at_PIT", "NO": "GB_at_NO", "GB": "GB_at_NO", "WAS": "WAS_at_TEN",
       "TEN": "WAS_at_TEN", "MIN": "CAR_at_MIN", "CAR": "CAR_at_MIN"}
GAME = {k: v.replace("_at_", " @ ") for k, v in DOS.items()}

R = {  # football reasons (rule 24), one per player-market; the number is filled in per rung
    ("Trey McBride", "rec_yards"): (
        "Arizona starts its fifth QB, Kedon Slovis, in his first NFL start. A first-start QB throws short, and "
        "McBride (6-yard average depth, 30-36% of Arizona's targets) is the short option. He has cleared 30 in "
        "all 12 games this season with four different QBs, 40 in 10 of 12. Philadelphia's defense faces 66 "
        "plays a game, the most of any defense on the card. Indoors.",
        "The comparable game is Carson Beck's first start (week 10): 5 targets, 37 yards, a 28-point loss. That still clears 30 and misses 40, which is why 30+ is on SAFE and 40+ only on Medium. Kendrick Bourne and Michael Wilson are inactive, so fewer receivers compete for Slovis's throws."),
    ("James Cook", "rush_yards"): (
        "Buffalo is a 9.5-point favorite in a dry, calm game; New England starts backup Tommy DeVito (Maye out). "
        "When Buffalo wins by 8+, Cook averages 116 rushing yards (13 games). He has 71% of Buffalo's carries over "
        "the last three and 80, 107, 157, 89, 117 in his last five.",
        "Blowouts help him: in Buffalo wins by 17+ he ran for 80, 107, 157, 89. His one miss (57, week 1) came on 13 carries in a 5-point game."),
    ("Jameson Williams", "rec_yards"): (
        "Detroit is a 6.5-point favorite indoors in the slate's highest total (53.5). Williams takes 42% of "
        "Detroit's air yards on 78-93% of snaps; he has cleared 30 in all 11 games, 40 in 9.",
        "In Detroit wins by 10+ he had 47, 31, 50, 93: all over 30, three of four over 40. His two sub-40 games came on 2 and 4 targets."),
    ("Caleb Douglas", "rec_yards"): (
        "Miami is a 16.5-point underdog in Denver, so Kyle McCord has to throw; Douglas is his top target "
        "(8, 10 and 9 targets in McCord's three starts: 71, 30, 49 yds). Cleared 25 in 7 of 8 games. Light snow "
        "possible at 33F, wind about 3 mph.",
        "He missed weeks 3-5 with an ankle injury and has been healthy for six straight games since (70, 43, 70, 71, 30, 49). In Miami losses by 10+ he went over 25 four times in five; the miss (19, week 2) was on 3 targets with Willis at QB."),
    ("Jahmyr Gibbs", "rush_yards"): (
        "Detroit is favored by 6.5 in a dome. Gibbs gets 20-23 carries a week (77% of Detroit's carries) and ran "
        "for 153, 74, 153, 98, 205 in his last five; he averages 96-100 when Detroit wins or stays close.",
        "Both misses (52, 46) came in losses in weeks 2 and 4; he has cleared 70 in all 7 games since, and backup Isiah Pacheco is out."),
    ("Bijan Robinson", "rush_yards"): (
        "Bijan has cleared 60 in all 11 games on 16-27 carries (77% of Atlanta's carries over the last three); "
        "even in losses by 8+ he averages 75. Penix (back, MRI) is a game-time call; backup "
        "Andy Dalton would lean on the run.",
        "Detroit's run defense is among the toughest (information only). He still cleared 60 in all five losses by 8+ (72, 76, 100, 71, 151) and with a backup QB (83, 72)."),
    ("Khalil Shakir", "rec_yards"): (
        "Buffalo's WR2 (22% of targets over the last three) works the short middle (6-yard depth). Cleared 25 in "
        "10 of 11 and 30 in 9 of 11 (64, 58, 26, 101, 33 in the last five). Dry, calm weather.",
        "His one miss (6, week 3) came on 3 targets; with DJ Moore playing he is 8 of 9 over 25 and 7 of 9 over 30. In Buffalo wins by 17+: 64, 58, 26, 101, so the 30+ rung carries the blowout risk."),
    ("Rome Odunze", "rec_yards"): (
        "Chicago's WR1 on 84-99% of snaps; cleared 30 in all 11 games and 40 in 10 (69, 87, 60, 45, 87 in the "
        "last five). Jacksonville is a 3-point dog, so the game should stay close, where he averages 52.",
        "Wind 15 mph: receivers in 15-19 mph wind ran a median 77% of normal (2022-25). His worst game (39) scaled that way is 30, so 30+ holds and 40+ is off the card. TE Colston Loveland is out: more targets for him."),
    ("Trevor Lawrence", "pass_yards"): (
        "Jacksonville is a 3-point underdog in Chicago and has to throw. Lawrence cleared 175 in all 11 games and "
        "200 in 9 (210, 242, 352, 301, 258 in the last five); Chicago's pass defense has given up yards to QBs.",
        "Rain and two Jacksonville linemen out (Walker Little, Wyatt Milum): more pressure. This is a weather leg."),
    ("Nico Collins", "rec_yards"): (
        "Houston's WR1: 28% of targets over the last three on 85-91% of snaps. Cleared 40 in 8 of 9; the one miss "
        "(6 yds, week 7) came in a week he was limited in practice. Pittsburgh starts Mason Rudolph and the total "
        "is 37.5, so Houston's passing game carries its offense.",
        "Wind 16 mph, gusts 30. Scaled by the measured wind effect, his healthy games since week 9 (55, 94, 58, 102) become 42-79: all over 40. 50+ did not survive that. Moderate only."),
    ("Chris Olave", "rec_yards"): (
        "New Orleans starts Spencer Rattler (Shough out, shoulder) and trails Green Bay by 6.5. Olave is the WR1 "
        "(27% of targets, 49% of air yards). With Rattler as the starter in 2025 he had 6-14 targets a game and "
        "cleared 40 in 6 of 7 (54, 54, 57, 20, 59, 98, 98).",
        "QB change: Rattler's first start this season. Indoors."),
    ("Stefon Diggs", "rec_yards"): (
        "Washington's WR1 (24% of targets over the last three) works short (8-yard depth), which holds up best in "
        "bad weather. Cleared 30 in all 10 games (38, 51, 83, 45, 66 in the last five).",
        "He also skipped Friday practice before weeks 9, 11 and 12 and went 51, 45, 66: it is a rest pattern, not an injury. The storm (15 mph, gusts 29) is the real risk: scaled by the measured wind effect his average (50) becomes about 38, roughly even with the price. Medium only."),
    ("Sam LaPorta", "rec_yards"): (
        "Detroit's TE1 on 79-94% of snaps (16-17% of targets), indoors in the slate's highest total. Cleared 30 "
        "in 9 of 11 (33, 32, 16, 62, 44 in the last five); when Detroit wins by 8+ he averages 46.",
        "His two misses (18 on 2 targets, 16 on 4) were both healthy games; the 16 came in a 25-point win. A Detroit blowout is the risk."),
    ("T.J. Hockenson", "rec_yards"): (
        "Minnesota's TE1 (20% of targets) at home in a dome, 7-point favorite. Jordan Addison (thumb) is "
        "questionable and Jefferson was limited, so the short targets lean his way. Cleared 25 in 8 of 10 and all of "
        "his last five (35, 58, 33, 55, 73).",
        "His snaps were 51% and 64% in the last two games."),
    ("Ollie Gordon II", "rush_yards"): (
        "Miami's lead back since week 3 (72-84% of snaps, 69% of carries over the last three). He cleared 40 in "
        "all 9 games since taking the job, including every loss by 10 or more (41, 55, 69, 65). Under McCord, "
        "Miami keeps the same 64% pass / 36% run mix even when down 10+, and Denver faces 65 plays a game. Denver is calm (3 mph wind); weather does not move rushing yards.",
        "Week 2 (7 yards) came before he had the job (19% of snaps)."),
    ("Tetairoa McMillan", "rec_yards"): (
        "Carolina's WR1 (25% of targets) in a dome. Minnesota blitzes on 72% of dropbacks, the most in the league, "
        "which forces quick throws to the top receiver. Cleared 40 in 9 of 11, and even in Carolina's two blowout "
        "losses he had 75 and 40.",
        "The two misses were 17 (week 3) and 35 (week 10), both healthy games; Young's passing falls off in blowouts."),
    ("Chuba Hubbard", "rush_yards"): (
        "If Carolina keeps it close, Hubbard carries the offense: 79+ in every game since week 8 (81, 79, 92, 120, "
        "198) on 85% of the carries over the last three. Model 72.3 is above the main line 68.5.",
        "Both of his misses (49, 33) came in Carolina blowout losses."),
    ("Josh Allen", "pass_yards"): (
        "Buffalo is a 9.5-point favorite in a dry, calm game against backup Tommy DeVito; New England is "
        "without CB Carlton Davis and DT Christian Barmore. Allen cleared 175 in 10 of 11, and in Buffalo wins "
        "by 8+ he threw for 248, 204, 289, 234, 196, 304.",
        "His one miss (81, week 12) was a run-first plan (Cook 32 carries), so Allen and Cook never share a ticket."),
    ("Mack Hollins", "rec_yards"): (
        "New England's lead receiver by snaps (77-92% since his return) and air yards (28%), trailing Buffalo "
        "by 9.5 with DeVito throwing. Healthy games: 51, 18, 87, 48, 32 (4 of 5 over 20), plus 53 in a partial "
        "week 4 and 36 in his first game back from IR; with DeVito 48 and 32.",
        "Romeo Doubs returns from IR, but he averaged 4 targets a game; with Doubs playing (weeks 1-4) Hollins "
        "had 51, 18, 87, 53. His one healthy miss (18, week 2) came on 2 targets."),
    ("C.J. Stroud", "pass_yards"): (
        "Houston's passing game carries its offense against a Rudolph-led Pittsburgh team (total 37.5); Stroud "
        "cleared 225 in 7 of 11 (353, 347, 312, 384, 346 among them). Pittsburgh's wind fell to 13 mph this "
        "morning. Model 248.6 vs main line 215.5.",
        "Rain (82% at kickoff); his four misses (167, 153, 211, 194) were all healthy games."),
    ("Pat Bryant", "rec_yards"): (
        "Denver's WR2 (15% of targets over the last three, 55-70% of snaps) cleared 30 in 6 of 7 (42, 44, 47, "
        "56, 32, 42); the miss was 1 target in week 2. If Denver builds its lead through the air, he gets his.",
        "In Denver's big wins his volume can shrink as they run the clock."),
    ("Mitchell Evans", "rec_yards"): (
        "Carolina's TE2, with targets rising (5 and 4 in the last two: 44 and 19 yards). Minnesota blitzes 72%, "
        "which forces quick throws to the tight ends. Model 18.2 vs main line 10.5.",
        "6 of 11 over 15 for the season; low-volume role (1-5 targets)."),
    ("Jared Goff", "pass_yards"): (
        "If Detroit's offense runs as it should in a dome with a 53.5 total, Goff throws for 291 a game when the "
        "score stays within 7. Model 258.",
        "Detroit leading big turns this into a Gibbs day."),
    ("Kyle McCord", "pass_yards"): (
        "Miami trails Denver by 16.5 on paper and has to throw all day: McCord threw 32, 33 and 40 times in his "
        "three starts (209, 102, 218 yds). Model 195.",
        "The 102-yard game was against Buffalo; a fast Denver lead and a stalled offense sinks it."),
    ("Greg Dulcich", "rec_yards"): (
        "Miami's TE1 (16% of targets, 6-8 targets in two of the last three). Chasing points in Denver, the tight "
        "end gets the underneath work. Model 32.7.",
        "Volatile: 43, 14, 0, 12, 48 in his last five."),
}

T = [  # ticket, player, market, threshold, role_change   (v2: after the full per-leg audit)
    ("SAFE", "Trey McBride", "rec_yards", 29.5, "Kedon Slovis's first NFL start (Arizona's 5th QB)"),
    ("SAFE", "James Cook", "rush_yards", 69.5, ""),
    ("SAFE", "Jameson Williams", "rec_yards", 29.5, ""),
    ("SAFE", "Caleb Douglas", "rec_yards", 24.5, ""),
    ("MODERATE", "Josh Allen", "pass_yards", 174.5, ""),
    ("MODERATE", "Bijan Robinson", "rush_yards", 59.5, ""),
    ("MODERATE", "Khalil Shakir", "rec_yards", 24.5, ""),
    ("MODERATE", "Rome Odunze", "rec_yards", 29.5, ""),
    ("MODERATE", "Nico Collins", "rec_yards", 39.5, ""),
    ("MODERATE", "Ollie Gordon II", "rush_yards", 39.5, ""),
    ("MEDIUM", "Trey McBride", "rec_yards", 39.5, "Kedon Slovis's first NFL start (Arizona's 5th QB)"),
    ("MEDIUM", "Jameson Williams", "rec_yards", 39.5, ""),
    ("MEDIUM", "Bijan Robinson", "rush_yards", 69.5, ""),
    ("MEDIUM", "Khalil Shakir", "rec_yards", 29.5, ""),
    ("MEDIUM", "Mack Hollins", "rec_yards", 19.5, ""),
    ("MEDIUM", "Tetairoa McMillan", "rec_yards", 39.5, ""),
    ("HIGH", "James Cook", "rush_yards", 79.5, ""),
    ("HIGH", "Caleb Douglas", "rec_yards", 39.5, ""),
    ("HIGH", "Mack Hollins", "rec_yards", 19.5, ""),
    ("HIGH", "Sam LaPorta", "rec_yards", 29.5, ""),
    ("HIGH", "Tetairoa McMillan", "rec_yards", 39.5, ""),
    ("HIGH", "Ollie Gordon II", "rush_yards", 39.5, ""),
    ("LOTTERY", "Khalil Shakir", "rec_yards", 49.5, ""),
    ("LOTTERY", "Caleb Douglas", "rec_yards", 49.5, ""),
    ("LOTTERY", "Jared Goff", "pass_yards", 274.5, ""),
    ("LOTTERY", "C.J. Stroud", "pass_yards", 224.5, ""),
    ("LOTTERY", "Pat Bryant", "rec_yards", 29.5, ""),
    ("LOTTERY", "Mitchell Evans", "rec_yards", 14.5, ""),
    ("LOTTERY", "Chuba Hubbard", "rush_yards", 79.5, ""),
]

RFA = {"Mack Hollins": "Doubs averaged 4 targets a game (not a key competitor by the audit); with Doubs playing in weeks 1-4 Hollins had 51, 18, 87, 53, over 20 in 3 of 4, and A.J. Brown is on IR."}
rows = []
for tier, p, m, th, rc in T:
    x = C[(C.player == p) & (C.market == m) & (C.threshold == th) & (C.line_type == "alt")]
    assert len(x) == 1, (p, m, th, len(x))
    x = x.iloc[0]
    reason, watch = R[(p, m)]
    rows.append(dict(
        ticket=tier, tier=tier, player=p, team=x.team, pos=x.pos, game=GAME[x.team], market=m, side="OVER",
        threshold=th, price_american=int(x.price_american), book="fanduel", price_basis="",
        main_line=x.main_line, model_proj=round(float(x.model_proj), 1), own_n=int(x.own_n), own_rate=round(float(x.own_rate), 3),
        own_last5=int(x.own_last5), role_ok=bool(x.role_ok), role_change=rc, leg_check=x.leg_check,
        football_reason=reason, watch=watch, state_label="HEALTHY_FULL", event_id=x.event_id, captured_at=CAP,
        dossier=f"data/research/dossiers/wk13_2026_{DOS[x.team]}_dossier_v1.md", red_flag_answer=RFA.get(p, ""),
        last5=x.last5))
d = pd.DataFrame(rows)


def dec(a):
    return 1 + a / 100 if a > 0 else 1 + 100 / -a


for t, g in d.groupby("ticket", sort=False):
    same = g.event_id.duplicated(keep=False).any()
    d.loc[g.index, "price_basis"] = "naive_product_same_game_legs" if same else "parlay_product_all_different_games"
    p = math.prod(dec(a) for a in g.price_american)
    print(f"{t:9s} {len(g)} legs  {'+' if p >= 2 else ''}{(p - 1) * 100:,.0f}  {'(same-game legs: FanDuel reprices)' if same else '(all different games)'}")
d.drop(columns=["leg_check"]).to_csv(out_f, index=False)
print(d.groupby("player").ticket.apply(lambda s: ",".join(s)).to_string())
