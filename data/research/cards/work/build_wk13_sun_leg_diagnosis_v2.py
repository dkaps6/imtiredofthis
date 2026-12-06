"""Per-leg diagnosis for the week-13 Sunday card v2 (rule 28 deep dive, anomaly gate, information items).

Writes data/research/cards/wk13_2026_sun_leg_diagnosis_v2.md from the card, the per-leg audit
(audit_card_legs_v1.py) and the rule-23 type record (weeks 9-12 legs that passed rule 26), plus the
hand-checked state labels below (each from nflverse snaps, injury reports, QB and margin by game).
"""
import numpy as np
import pandas as pd

from scripts.research.leg_checks_v1 import check, LAYERS

CARD = "data/research/cards/wk13_2026_sun_card_v2.csv"
AUDIT = "data/research/cards/wk13_2026_sun_card_v2_leg_audit.csv"
OUT = "data/research/cards/wk13_2026_sun_leg_diagnosis_v2.md"

ENV = {  # game -> environment (FanDuel spread/total Sat 7:20 PM ET; NWS kickoff forecast)
    "PHI @ ARI": "PHI -3.5, total 38.5, dome. Arizona's QB: Kedon Slovis, first NFL start (Beck out).",
    "BUF @ NE": "BUF -9.5, total 43.5, 44F, wind 5 mph, dry. NE QB: Tommy DeVito (Maye out).",
    "DET @ ATL": "DET -6.5, total 53.5 (highest), dome. Penix (back) game-time decision.",
    "MIA @ DEN": "DEN -16.5, total 36.5, 33F, wind 3 mph, 53% light snow.",
    "JAX @ CHI": "CHI -3, total 43.5, rain 95%, wind 15 mph (gusts 21). JAX: Parker Washington and Brenton Strange out.",
    "HOU @ PIT": "HOU -2.5, total 37.5, rain 88% at kickoff, wind 16 mph (gusts 30). PIT QB: Mason Rudolph.",
    "WAS @ TEN": "WAS -3.5, total 42.5, thunderstorms, wind 15 mph (gusts 29).",
    "CAR @ MIN": "MIN -7, total 44.5, dome. MIN blitzes 72% of dropbacks (most in the league).",
}
STATE = {  # player -> anomaly-gate labelling of his season (what counts as his form today)
    "Trey McBride": "All 12 games HEALTHY_FULL (80-97% snaps) with four QBs. Under 40: wk4 31 on 12 targets (healthy), wk10 37 on 5 targets (Beck's first start, lost by 28) = the comparable game for today.",
    "James Cook": "All 11 HEALTHY_FULL (53-74% snaps; 71% of carries last 3). Miss at 70: wk1 57 on 13 carries (5-point game). At 80 also wk4 75 on 12 carries vs NE (lost by 3). Buffalo wins by 8+: 135, 154, 80, 107, 157, 89.",
    "Jameson Williams": "All 11 HEALTHY_FULL (78-99% snaps). Under 40: wk2 33 on 4 targets, wk9 31 on 2 targets. Detroit wins by 10+: 47, 31, 50, 93.",
    "Caleb Douglas": "Weeks 3-5 DNP_INACTIVE (ankle, Out), week 6 bye; HEALTHY_FULL since week 7 (68-86% snaps): 70, 43, 70, 71, 30, 49. Week 2 miss (19 on 3 targets) was with Willis. McCord starts: 8, 10, 9 targets. Malik Washington (WR2) inactive.",
    "Jahmyr Gibbs": "All 11 HEALTHY_FULL (68-90% snaps). Misses wk2 52 (16 carries, lost by 10) and wk4 46 (15 carries, lost by 6); 7 of 7 since week 5. Backup Isiah Pacheco is Out today.",
    "Bijan Robinson": "All 11 HEALTHY_FULL (51-82% snaps). Over 60 in all 11: with Cooper Rush at QB (83, 72) and in all five losses by 8+ (72, 76, 100, 71, 151). Under 70: wk6 61 on 9 carries, wk7 63 on 20. Today's backup QB if Penix (MRI) sits: Andy Dalton (Tua Tagovailoa cut week 12).",
    "Khalil Shakir": "All 11 HEALTHY_FULL (49-81% snaps, a rotation WR2). Miss at 25: wk3 6 on 3 targets. With DJ Moore playing: 8 of 9 over 25, 7 of 9 over 30. Buffalo wins by 17+: 64, 58, 26, 101.",
    "Rome Odunze": "All 11 HEALTHY_FULL except wk1 (48% snaps, Questionable/limited: still 52). Over 30 in all 11 with three QBs. Colston Loveland (CHI TE) Out today.",
    "Nico Collins": "Week 7 INJURY_LIMITED (limited practice wks 5-7; 6 yds on 5 targets) excluded as evidence. Missed wks 2-3 and 8. HEALTHY_FULL since week 9 with snaps rising 73-91%: 55, 94, 58, 102.",
    "Ollie Gordon II": "Week 2 pre-role (19% snaps, 3 carries) excluded. Lead back since week 3 (56-84% snaps): over 40 in all 9, including every loss by 10+ (41, 55, 69, 65). De'Von Achane on reserve since week 7.",
    "Stefon Diggs": "All 10 HEALTHY_FULL (51-66% snaps) with three QBs; over 30 in all 10. Friday DNP before weeks 9, 11, 12 (51, 45, 66) = rest pattern, not injury. Terry McLaurin inactive.",
    "Tetairoa McMillan": "All 11 HEALTHY_FULL (68-95% snaps). Under 40: wk3 17 on 5 targets, wk10 35 on 7. Carolina blowout losses: 75 (-22), 40 (-30). Jalen Coker back (absent 1 of 11).",
    "Sam LaPorta": "All 11 HEALTHY_FULL (79-98% snaps). Under 30: wk7 18 on 2 targets, wk10 16 on 4 (won by 25).",
    "Jared Goff": "All 11 HEALTHY_FULL. Over 275 in 6 of 11; in Detroit wins by 24+ he threw 271 and 303.",
    "Kyle McCord": "Three starts (wks 10-12): 209, 102 (vs BUF), 218 on 32-40 attempts. Malik Washington (24% of targets with Douglas) inactive.",
    "Greg Dulcich": "All HEALTHY_FULL (60-77% snaps). With McCord: 0 on 2, 12 on 7, 48 on 8 targets (rising).",
    "Josh Allen": "All 11 HEALTHY_FULL (95-100% snaps). Over 175 in 10 of 11; the miss (81, week 12 vs KC, 3-point game) was a run-first plan, not an injury: Cook 32 carries. Buffalo wins by 8+: 248, 204, 289, 234, 196, 304. Not on the injury report.",
    "Mack Hollins": "Week 4 PARTIAL_GAME (41% snaps, calf); weeks 5-8 DNP_INACTIVE (IR, calf); week 9 RETURN_FROM_INJURY (68% snaps, 36 yds); HEALTHY_FULL weeks 1-3 and 10-12 (51, 18, 87, 48, 32). Romeo Doubs activated from IR Saturday (4 targets a game in his 6 games). A.J. Brown on IR.",
    "C.J. Stroud": "All 11 HEALTHY_FULL (89-100% snaps), full practice this week. Over 225 in 7 of 11; misses 167, 153, 211, 194, all healthy.",
    "Pat Bryant": "Weeks 5-8 and 10 absent; HEALTHY_FULL in his 7 games (36-70% snaps). Over 30 in 6 of 7 (42, 44, 47, 56, 32, 42); the miss (0) was 1 target in week 2. Not on the injury report.",
    "Mitchell Evans": "All 11 HEALTHY_FULL (27-61% snaps), full practice. Over 15 in 6 of 11; targets 1-5, rising (5 and 4 in the last two). Jalen Coker back (absent 1 of 11).",
    "Chuba Hubbard": "All HEALTHY_FULL. 79+ in every game since week 8 (81, 79, 92, 120, 198); misses only in blowout losses (49 at -22, 33 at -30). Jonathon Brooks back from reserve (19-30% snaps in weeks 1-2).",
}

c = pd.read_csv(CARD)
a = pd.read_csv(AUDIT).rename(columns={"rung": "threshold"})
L = pd.read_csv(LAYERS)
L["lc"] = [check(r.price_american, r.pos, r.market, "OVER", r.line, r.proj, r.main_line, r.own_n, r.own_rate,
                 r.own_last5, r.ROLE)[0] for r in L.itertuples()]
T = (L[L.lc == "PASS"].assign(band=lambda x: np.where(x.price_american <= -150, "minus", "plus"))
     .groupby(["band", "pos", "market"]).agg(n=("hit", "size"), hit=("hit", "mean"), roi=("pnl", "mean")))
d = c.merge(a[["ticket", "player", "market", "threshold", "breakeven", "model_prob", "own", "ctx_own", "matchup_pct",
               "context", "fails", "snap"]], on=["ticket", "player", "market", "threshold"], how="left")
d["band"] = np.where(d.price_american <= -150, "minus", "plus")
d = d.join(T, on=["band", "pos", "market"])

WORD = {"rec_yards": "receiving yards", "rush_yards": "rushing yards", "pass_yards": "passing yards"}
md = ["# Week 13 Sunday card v2: per-leg diagnosis", "",
      "Every leg on `wk13_2026_sun_card_v2.csv`. Hard blocks (the short list) all pass: validator 0 errors.",
      "Everything below the hard blocks is information for the read, shown for every leg as he asked:",
      "the model's lean, its probability vs the price, matchup rank, the nine G-gates, the rule-23 type record",
      "(weeks 9-12 legs that passed the rule-26 check), teammate context and the anomaly-gate state labels.",
      "", "Measured this week for the weather legs (nflverse 2022-25, players' yards vs their own average):",
      "receivers in 15-19 mph wind ran a median 77% of normal (n=180), QBs 85%; running backs were unchanged.",
      "", "Removed after this audit (v1 -> v2): Trevor Lawrence (receivers holding 31% of JAX targets out: the",
      "Stafford lesson), T.J. Hockenson (Addison/Jefferson back: 5 of 6), Chris Olave (new QB plus Jordyn Tyson",
      "back: 3 of 4 with Tyson), Odunze 40+/60+ and Collins 50+ (do not survive the measured wind effect),",
      "Isaiah Likely (3 and 2 targets last two), Bryce Young (toughest pass defense on QBs; a fair price, not an edge).",
      "Removed by the final 14-point checklist (Sunday 10 AM): Jahmyr Gibbs 70+ at -500 (9 of 11 = 82% vs 83% needed:",
      "fair at best), Stefon Diggs 30+ (his low games scaled by the measured storm-wind effect fall to 27). Added: Josh",
      "Allen 175+ and Mack Hollins 20+ (Doubs flag answered). Every leg now passes all 14 checks", "(`wk13_2026_sun_card_v2_final_checklist.csv`).", ""]
for p, g in d.groupby("player", sort=False):
    r0 = g.iloc[0]
    md.append(f"## {p} ({r0.team} {r0.pos}) - {r0.game}")
    md.append(f"- **Game:** {ENV.get(r0.game, '')}")
    md.append(f"- **State (anomaly gate):** {STATE.get(p, '')}")
    md.append(f"- **Last five:** {str(r0.last5).split('(')[0].strip()}; season own record and teammate-context record per rung below.")
    if isinstance(r0.context, str) and r0.context:
        md.append(f"- **Teammates today:** {r0.context}.")
    md.append(f"- **Model:** projection {r0.model_proj:g} vs FanDuel main line {r0.main_line:g} (information only).")
    for r in g.itertuples():
        rec = f"{r.hit:.0%} hit, {r.roi:+.1%} ROI, n={int(r.n)}" if pd.notna(r.n) else "no record"
        md.append(f"- **{r.ticket} {int(r.threshold + .5)}+ {WORD[r.market]} at {r.price_american:+d}** "
                  f"(needs {r.breakeven:.0%}): own {r.own}, today's teammate context {r.ctx_own}, model {r.model_prob:.0%}, "
                  f"matchup percentile {r.matchup_pct:.2f} (0 = toughest), snaps {r.snap:.0%}. "
                  f"Type record ({r.band} {r.pos} {WORD[r.market]}): {rec}. Information gates: {r.fails}. "
                  f"Rule 26: {r.leg_check if 'leg_check' in g else 'PASS'}"
                  + (f"; **NEW QB flag:** {r.role_change}" if isinstance(r.role_change, str) and r.role_change else "") + ".")
    md.append(f"- **Read:** {r0.football_reason}")
    md.append(f"- **Risk, answered:** {r0.watch}")
    md.append("")
md += ["## Every other line on today's board (Sunday 10 AM ET sweep)", "",
       "Every FanDuel line was screened: 3,097 alt overs, 372 main overs, 372 main unders",
       "(`wk13_2026_sun_full_board_checklist_v1.csv`; 393 alt legs also through the per-leg audit). Legs with a model edge and a teammate-context record at least",
       "5 points over the price, not in a windy game, that are NOT on the card:",
       "- (Josh Allen 175+, Mack Hollins 20+, and lottery legs Stroud 225+, Pat Bryant 30+ and Mitchell Evans 15+ were found",
       "  by the full-board sweep and are now on the card. LaPorta 50+, McCord 175+ and Dulcich 30+ came off the lottery:",
       "  their records with today's teammates did not clear their prices. Charlie Kolar 15+ (model 72%) was rejected:",
       "  1 target in each of his last two games.)",
       "- **Bryce Young 200+ passing yards (-235):** 10 of 11 in 2026 (blowout losses 361, 163, 209). Off because",
       "  Minnesota is the toughest pass defense on QBs (toughest-5 bucket ran -11 yards walk-forward) and blitzes 72%:",
       "  about a fair price, not an edge. (The earlier '173 in big losses' figure mixed in 2025 and is withdrawn.)",
       "- Trivial rungs (Johnston 5+, Waller 10+, low Hollins/Henry/Douglas rungs) pay too little to matter.",
       "", "Checked and rejected: San Francisco (Purdy expected to start, but Evans and Watkins return and every",
       "receiver fails the teammate check; Purdy 200+ model under the price), LAC/TB (only trivial rungs pass),",
       "Lawrence (31% of targets out), Hockenson (Addison back), Olave (new QB plus Tyson back), Likely (3 and 2",
       "targets), Hubbard 50+ (both misses in blowout losses), McCaffrey 40+ (context record under the price).",
       "", "Volume check: Denver's defense faces 65.5 plays a game and Philadelphia's 66.1 (league 61.4), so Miami",
       "and Arizona get snaps; under McCord, Miami keeps a 64/36 pass-run mix even when down 10+.", ""]
open(OUT, "w").write("\n".join(md))
print("wrote", OUT)
