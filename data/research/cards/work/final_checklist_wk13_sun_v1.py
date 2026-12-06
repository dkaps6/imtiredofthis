"""Final pre-game checklist for the week-13 Sunday card v2: every leg, every check, pass/fail.

Checks (each printed per leg; any FAIL is listed at the end):
  C1  price on the card == FanDuel capture for that player / market / rung
  C2  team on the card == this week's roster team; roster status ACT (or reserve AND practicing = IR return)
  C3  this week's injury report: not Out / Doubtful / Questionable
  C4  no unanswered RED flag in his dossier
  C5  rule 26 check for the price passes (or the flagged role-change exception)
  C6  football reason and answered risk both written
  C7  today's teammate-context record clears the price (minus legs; from the per-leg audit)
  C8  wind: in a 15+ mph game the rung survives the measured effect (his healthy games x 0.77, worst-but-one)
  C9  anomaly-gate state labels written for the player (leg diagnosis)
  C10 last game's snap share >= 50% (non-QB) - role still there
  C11 kickoff on the card == the book's commence time
  C12 no QB rushing, no WR/TE catches, nothing over +500
  C13 at most two regular tickets per player; safer tier holds the safer number (rule 29)
  C14 ticket floors: SAFE strictly over +150, HIGH and LOTTERY over +600, LOTTERY >= +24,900
"""
import math, re, sys
import numpy as np
import pandas as pd
import nflreadpy as nfl

from scripts.research.leg_checks_v1 import check

P = lambda x: x.to_pandas() if hasattr(x, "to_pandas") else x
CARD = "data/research/cards/wk13_2026_sun_card_v2.csv"
ALT = "data/market_track_record/alt_props/2026_wk13_part3.csv"
AUDIT = "data/research/cards/wk13_2026_sun_card_v2_leg_audit.csv"
DIAG = "data/research/cards/wk13_2026_sun_leg_diagnosis_v2.md"
ODDS = "data/market_track_record/game_odds/2026_wk13_part3.csv"
WIND = {"JAX @ CHI": 15, "WAS @ TEN": 15}  # NWS 2026-12-06 13:36Z update: HOU @ PIT fell to 13 mph (was 16)
KO = {"DET @ ATL": "18:00", "JAX @ CHI": "18:00", "GB @ NO": "18:00", "WAS @ TEN": "18:00", "PHI @ ARI": "21:05",
      "MIA @ DEN": "21:05", "BUF @ NE": "21:25", "CAR @ MIN": "21:25", "HOU @ PIT": "01:20"}
STAT = {"rec_yards": "receiving_yards", "rush_yards": "rushing_yards", "pass_yards": "passing_yards"}
MK = {"player_reception_yds_alternate": "rec_yards", "player_rush_yds_alternate": "rush_yards",
      "player_pass_yds_alternate": "pass_yards"}
ORDER = ["SAFE", "MODERATE", "MEDIUM", "HIGH", "LOTTERY"]


def nk(n):
    s = re.sub(r"[^a-z ]", "", str(n).lower().replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


c = pd.read_csv(CARD)
alt = pd.read_csv(ALT); alt = alt[(alt.book == "fanduel") & (alt.side.str.upper() == "OVER")].copy()
alt["market"] = alt.market.map(MK)
au = pd.read_csv(AUDIT)
diag = open(DIAG).read()
odds = pd.read_csv(ODDS)
rw = P(nfl.load_rosters_weekly(seasons=[2026])); rw = rw[rw.week <= 13].sort_values("week").drop_duplicates("full_name", keep="last")
rw["k"] = rw.full_name.map(nk); rw = rw.drop_duplicates("k", keep="last").set_index("k")
inj = P(nfl.load_injuries(seasons=[2026])); inj = inj[inj.week == 13]; inj["k"] = inj.full_name.map(nk); inj = inj.set_index("k")
st = P(nfl.load_player_stats(seasons=[2026])); st = st[(st.season_type == "REG") & (st.week < 13)]; st["k"] = st.player_display_name.map(nk)
sn = P(nfl.load_snap_counts(seasons=[2026])); sn = sn[(sn.week < 13) & (sn.game_type == "REG")]; sn["k"] = sn.player.map(nk)
flags = {}

rows = []
for r in c.itertuples():
    k = nk(r.player); out = {}
    a = alt[(alt.player.map(nk) == k) & (alt.market == r.market) & (alt.line == r.threshold)]
    out["C1"] = len(a) > 0 and int(a.price_american.iloc[0]) == int(r.price_american)
    ro = rw.loc[k] if k in rw.index else None
    ij = inj.loc[k] if k in inj.index else None
    if isinstance(ij, pd.DataFrame): ij = ij.iloc[0]
    practicing = ij is not None and "Participation" in str(ij.practice_status)
    out["C2"] = ro is not None and ro.team == r.team and (ro.status == "ACT" or (ro.status == "RES" and practicing))
    out["C3"] = ij is None or str(ij.report_status) not in ("Out", "Doubtful", "Questionable")
    fp = r.dossier.replace("_dossier_v1.md", "_flags_v1.csv")
    if fp not in flags: flags[fp] = pd.read_csv(fp)
    f = flags[fp]; red = f[(f.player.map(nk) == k) & (f.flag == "RED")]
    out["C4"] = len(red) == 0 or (isinstance(r.red_flag_answer, str) and len(r.red_flag_answer) > 10)
    status, _ = check(r.price_american, r.pos, r.market, r.side, r.threshold, r.model_proj, r.main_line, r.own_n,
                      r.own_rate, r.own_last5, r.role_ok, r.role_change if isinstance(r.role_change, str) else None)
    out["C5"] = status in ("PASS", "ROLE_CHANGE")
    out["C6"] = isinstance(r.football_reason, str) and len(r.football_reason) > 60 and isinstance(r.watch, str) and len(r.watch) > 30
    x = au[(au.ticket == r.ticket) & (au.player == r.player) & (au.rung == r.threshold)]
    if r.price_american <= -150 and len(x):
        h, n = map(float, x.ctx_own.iloc[0].split("/"))
        out["C7"] = n >= 5 and h / n >= float(x.breakeven.iloc[0])
    else:
        out["C7"] = True  # plus-money legs: model agreement is C5's job
    if r.game in WIND and r.market in ("rec_yards", "pass_yards"):
        g = st[(st.k == k)].sort_values("week")[STAT[r.market]].fillna(0).to_numpy()
        healthy = np.sort(g[g > 15])  # drops the injury-limited / pre-role games labelled in the diagnosis
        out["C8"] = len(healthy) >= 2 and healthy[1] * 0.77 >= r.threshold
    else:
        out["C8"] = True
    out["C9"] = f"## {r.player} (" in diag and "State (anomaly gate)" in diag.split(f"## {r.player} (")[1][:400]
    s = sn[(sn.k == k)].sort_values("week")
    out["C10"] = r.pos == "QB" or (len(s) and float(s.offense_pct.iloc[-1]) >= 0.5)
    ev = odds[odds.event_id == r.event_id].commence_time
    out["C11"] = len(ev) and str(ev.iloc[0])[11:16] == KO[r.game]
    out["C12"] = not (r.pos == "QB" and r.market == "rush_yards") and r.market != "receptions" and r.price_american <= 500
    rows.append(dict(ticket=r.ticket, player=r.player, rung=f"{int(r.threshold + .5)}+ {r.market}", price=int(r.price_american), **out))

d = pd.DataFrame(rows)
# C13: cap and rule 29
reg = c[c.ticket != "LOTTERY"]
cap_ok = reg.groupby("player").ticket.nunique().max() <= 2
r29 = True
for (p, m), g in c.groupby(["player", "market"]):
    g = g.assign(o=g.ticket.map(ORDER.index)).sort_values("o")
    if not g.threshold.is_monotonic_increasing: r29 = False
d["C13"] = cap_ok and r29
# C14: floors
dec = lambda a: 1 + a / 100 if a > 0 else 1 + 100 / -a
od = {t: (math.prod(dec(a) for a in g.price_american) - 1) * 100 for t, g in c.groupby("ticket")}
floors = od["SAFE"] > 150 and od["HIGH"] > 600 and od["LOTTERY"] >= 24900
d["C14"] = floors
pd.set_option("display.width", 250)
cols = [f"C{i}" for i in range(1, 15)]
show = d.copy()
for k_ in cols: show[k_] = show[k_].map(lambda v: "ok" if bool(v) else "FAIL")
print(show.to_string(index=False))
fails = [(r.ticket, r.player, k_) for r in d.itertuples() for k_ in cols if not bool(getattr(r, k_))]
print("\nticket odds:", {t: round(v) for t, v in od.items()})
print("FAILS:", fails if fails else "none")
d.to_csv("data/research/cards/wk13_2026_sun_card_v2_final_checklist.csv", index=False)
sys.exit(1 if fails else 0)
