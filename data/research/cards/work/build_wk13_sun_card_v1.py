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
        "all 12 games this season with four different QBs, 40 in 10 of 12. Indoors.",
        "Beck's first start gave McBride only 5 targets (37 yds). If Slovis cannot move the ball at all, this wobbles."),
    ("James Cook", "rush_yards"): (
        "Buffalo is a 9.5-point favorite in a dry, calm game; New England starts backup Tommy DeVito (Maye out). "
        "When Buffalo wins by 8+, Cook averages 116 rushing yards (13 games). He has 71% of Buffalo's carries over "
        "the last three and 80, 107, 157, 89, 117 in his last five.",
        "A blowout can hand the fourth quarter to the backups."),
    ("Jameson Williams", "rec_yards"): (
        "Detroit is a 6.5-point favorite indoors in the slate's highest total (53.5). Williams takes 42% of "
        "Detroit's air yards on 78-93% of snaps; he has cleared 30 in all 11 games, 40 in 9.",
        "If Detroit leads early and leans on Gibbs, the deep shots dry up."),
    ("Caleb Douglas", "rec_yards"): (
        "Miami is a 16.5-point underdog in Denver, so Kyle McCord has to throw; Douglas is his top target "
        "(8, 10 and 9 targets in McCord's three starts: 71, 30, 49 yds). Cleared 25 in 7 of 8 games. Light snow "
        "possible at 33F, wind about 3 mph.",
        "Denver's defense is good and the total is 36.5: a Miami offense that cannot stay on the field is the risk."),
    ("Jahmyr Gibbs", "rush_yards"): (
        "Detroit is favored by 6.5 in a dome. Gibbs gets 20-23 carries a week (77% of Detroit's carries) and ran "
        "for 153, 74, 153, 98, 205 in his last five; he averages 96-100 when Detroit wins or stays close.",
        "His only low games came in losses by 8+ (average 44)."),
    ("Bijan Robinson", "rush_yards"): (
        "Bijan has cleared 60 in all 11 games on 16-27 carries (77% of Atlanta's carries over the last three); "
        "even in losses by 8+ he averages 75. Penix (back) is a game-time decision; if Tua Tagovailoa starts, "
        "Atlanta leans on the run.",
        "Detroit's run defense is one of the tougher ones on lead backs, and a fast Detroit lead cuts his carries."),
    ("Khalil Shakir", "rec_yards"): (
        "Buffalo's WR2 (22% of targets over the last three) works the short middle (6-yard depth). Cleared 25 in "
        "10 of 11 and 30 in 9 of 11 (64, 58, 26, 101, 33 in the last five). Dry, calm weather.",
        "In big Buffalo wins he averages 42; if Buffalo runs the clock, his volume drops."),
    ("Rome Odunze", "rec_yards"): (
        "Chicago's WR1 on 84-99% of snaps; cleared 30 in all 11 games and 40 in 10 (69, 87, 60, 45, 87 in the "
        "last five). Jacksonville is a 3-point dog, so the game should stay close, where he averages 52.",
        "Rain (95%) and 15 mph wind: he is a deep target (15.6-yard depth), so a wet ball hurts him most."),
    ("Trevor Lawrence", "pass_yards"): (
        "Jacksonville is a 3-point underdog in Chicago and has to throw. Lawrence cleared 175 in all 11 games and "
        "200 in 9 (210, 242, 352, 301, 258 in the last five); Chicago's pass defense has given up yards to QBs.",
        "Rain and two Jacksonville linemen out (Walker Little, Wyatt Milum): more pressure. This is a weather leg."),
    ("Nico Collins", "rec_yards"): (
        "Houston's WR1: 28% of targets over the last three on 85-91% of snaps. Cleared 40 in 8 of 9; the one miss "
        "(6 yds, week 7) came in a week he was limited in practice. Pittsburgh starts Mason Rudolph and the total "
        "is 37.5, so Houston's passing game carries its offense.",
        "Sunday night rain (88% at kickoff) and gusts to 30 mph."),
    ("Chris Olave", "rec_yards"): (
        "New Orleans starts Spencer Rattler (Shough out, shoulder) and trails Green Bay by 6.5. Olave is the WR1 "
        "(27% of targets, 49% of air yards). With Rattler as the starter in 2025 he had 6-14 targets a game and "
        "cleared 40 in 6 of 7 (54, 54, 57, 20, 59, 98, 98).",
        "QB change: Rattler's first start this season. Indoors."),
    ("Stefon Diggs", "rec_yards"): (
        "Washington's WR1 (24% of targets over the last three) works short (8-yard depth), which holds up best in "
        "bad weather. Cleared 30 in all 10 games (38, 51, 83, 45, 66 in the last five).",
        "Thunderstorms in Nashville (gusts to 29 mph), and he did not practice Friday with no game designation."),
    ("Sam LaPorta", "rec_yards"): (
        "Detroit's TE1 on 79-94% of snaps (16-17% of targets), indoors in the slate's highest total. Cleared 30 "
        "in 9 of 11 (33, 32, 16, 62, 44 in the last five); when Detroit wins by 8+ he averages 46.",
        "The 16-yard game was week 10; Gibbs and Williams can soak up the volume."),
    ("T.J. Hockenson", "rec_yards"): (
        "Minnesota's TE1 (20% of targets) at home in a dome, 7-point favorite. Jordan Addison (thumb) is "
        "questionable and Jefferson was limited, so the short targets lean his way. Cleared 25 in 8 of 10 and all of "
        "his last five (35, 58, 33, 55, 73).",
        "His snaps were 51% and 64% in the last two games."),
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

T = [  # ticket, player, market, threshold, role_change
    ("SAFE", "Trey McBride", "rec_yards", 29.5, "Kedon Slovis's first NFL start (Arizona's 5th QB)"),
    ("SAFE", "James Cook", "rush_yards", 69.5, ""),
    ("SAFE", "Jameson Williams", "rec_yards", 29.5, ""),
    ("SAFE", "Caleb Douglas", "rec_yards", 24.5, ""),
    ("MODERATE", "Jahmyr Gibbs", "rush_yards", 69.5, ""),
    ("MODERATE", "Bijan Robinson", "rush_yards", 59.5, ""),
    ("MODERATE", "Khalil Shakir", "rec_yards", 24.5, ""),
    ("MODERATE", "Rome Odunze", "rec_yards", 29.5, ""),
    ("MODERATE", "Trevor Lawrence", "pass_yards", 174.5, ""),
    ("MODERATE", "Nico Collins", "rec_yards", 39.5, ""),
    ("MEDIUM", "Trey McBride", "rec_yards", 39.5, "Kedon Slovis's first NFL start (Arizona's 5th QB)"),
    ("MEDIUM", "Jameson Williams", "rec_yards", 39.5, ""),
    ("MEDIUM", "Bijan Robinson", "rush_yards", 69.5, ""),
    ("MEDIUM", "Khalil Shakir", "rec_yards", 29.5, ""),
    ("MEDIUM", "Chris Olave", "rec_yards", 39.5, "Spencer Rattler's first start of 2026 (Shough out)"),
    ("MEDIUM", "Stefon Diggs", "rec_yards", 29.5, ""),
    ("HIGH", "James Cook", "rush_yards", 79.5, ""),
    ("HIGH", "Caleb Douglas", "rec_yards", 29.5, ""),
    ("HIGH", "Jahmyr Gibbs", "rush_yards", 69.5, ""),
    ("HIGH", "Rome Odunze", "rec_yards", 39.5, ""),
    ("HIGH", "Nico Collins", "rec_yards", 49.5, ""),
    ("HIGH", "Sam LaPorta", "rec_yards", 29.5, ""),
    ("HIGH", "T.J. Hockenson", "rec_yards", 24.5, ""),
    ("LOTTERY", "Khalil Shakir", "rec_yards", 49.5, ""),
    ("LOTTERY", "Caleb Douglas", "rec_yards", 49.5, ""),
    ("LOTTERY", "Rome Odunze", "rec_yards", 59.5, ""),
    ("LOTTERY", "Jared Goff", "pass_yards", 274.5, ""),
    ("LOTTERY", "Trevor Lawrence", "pass_yards", 249.5, ""),
    ("LOTTERY", "Kyle McCord", "pass_yards", 174.5, ""),
    ("LOTTERY", "Greg Dulcich", "rec_yards", 29.5, ""),
]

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
        dossier=f"data/research/dossiers/wk13_2026_{DOS[x.team]}_dossier_v1.md", red_flag_answer="",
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
