"""Week 13 Sunday: every FanDuel alt OVER rung (plus main lines) with the rule-26 check, the
player's recent values, QB attempt trend and his dossier RED flags. Research scratch only.

usage: PYTHONPATH=. python <this> ALT_CSV BOARD_CSV OUT_CSV
"""
import glob
import sys

import numpy as np
import pandas as pd
import nflreadpy as nfl

from scripts.research.leg_checks_v1 import annotate
import scripts.research.grade_week11_2026_v1 as G

alt_f, board_f, out_f = sys.argv[1:4]
WEEK = 13
MK = {"player_reception_yds_alternate": "rec_yards", "player_receptions_alternate": "receptions",
      "player_rush_yds_alternate": "rush_yards", "player_pass_yds_alternate": "pass_yards"}
a = pd.read_csv(alt_f)
a = a[(a.book == "fanduel") & (a.side.str.upper() == "OVER") & a.market.isin(MK)].copy()
a["market"] = a.market.map(MK)
a["line_type"] = "alt"
b = pd.read_csv(board_f)
b = b[(b.book == "fanduel") & b.event_id.isin(a.event_id.unique())]
m = b[b.side == "OVER"][["player", "market", "vegas_line", "model_proj", "model_sd", "team", "opponent",
                         "vegas_over_odds", "vegas_under_odds"]]
m = m.rename(columns={"vegas_line": "main_line"}).drop_duplicates(["player", "market"])
a = a.merge(m, on=["player", "market"], how="left")

# main lines as legs too (over at the over price)
ml = m[m.market.isin(MK.values())].copy()
ml["line"] = ml.main_line
ml["price_american"] = ml.vegas_over_odds
ml["line_type"] = "main"
ml["side"] = "OVER"
ml["event_id"] = ml.player.map(b.drop_duplicates("player").set_index("player").event_id)
a = pd.concat([a, ml], ignore_index=True)

st = nfl.load_player_stats(seasons=[2026])
st = st.to_pandas() if hasattr(st, "to_pandas") else st
st = st[(st.season_type == "REG") & (st.week < WEEK) & st.position.isin(["QB", "RB", "FB", "WR", "TE"])].copy()
st["k"] = st.player_display_name.map(G.key)
pos = st.sort_values("week").groupby("k").position.last()
a["pos"] = a.player.map(G.key).map(pos)
a = a[a.pos.notna()]
a["threshold"] = a.line
d = annotate(a, WEEK)

STAT = {"rec_yards": "receiving_yards", "receptions": "receptions", "rush_yards": "rushing_yards",
        "pass_yards": "passing_yards"}
logs = {k: g.sort_values("week") for k, g in st.groupby("k")}


def recent(p, mk, th):
    g = logs.get(G.key(p))
    if g is None:
        return "", np.nan, ""
    v = g[STAT[mk]].fillna(0).to_numpy()
    wk = g.week.to_numpy()
    last5 = " ".join(f"{int(x)}" for x in v[-5:])
    r3 = float((v[-3:] > th).mean()) if len(v) else np.nan
    extra = ""
    if mk == "pass_yards":
        extra = "att " + " ".join(f"{int(x)}" for x in g.attempts.fillna(0).to_numpy()[-5:])
    elif mk in ("rec_yards", "receptions"):
        extra = "tgt " + " ".join(f"{int(x)}" for x in g.targets.fillna(0).to_numpy()[-5:])
    elif mk == "rush_yards":
        extra = "car " + " ".join(f"{int(x)}" for x in g.carries.fillna(0).to_numpy()[-5:])
    return last5 + f"  (wks {wk[-5:].min()}-{wk[-5:].max()})", r3, extra


rr = [recent(p, mk, th) for p, mk, th in zip(d.player, d.market, d.threshold)]
d["last5"], d["last3_rate"], d["volume5"] = zip(*rr)

F = pd.concat([pd.read_csv(f).assign(dossier=f.replace("_flags_v1.csv", "_dossier_v1.md"))
               for f in glob.glob(f"data/research/dossiers/wk{WEEK}_2026_*_flags_v1.csv")], ignore_index=True)
F["k"] = F.player.map(G.key)
red = F[F.flag == "RED"].groupby("k").detail.apply(lambda s: " | ".join(s))
note = F[F.flag != "RED"].groupby("k").detail.apply(lambda s: " | ".join(s))
dos = F.drop_duplicates("k").set_index("k").dossier
d["k"] = d.player.map(G.key)
d["red_flags"] = d.k.map(red).fillna("")
d["notes"] = d.k.map(note).fillna("")
d["dossier"] = d.k.map(dos).fillna("")
d["cushion"] = d.model_proj / d.threshold
cols = ["event_id", "team", "opponent", "player", "pos", "market", "line_type", "threshold", "price_american",
        "main_line", "model_proj", "cushion", "own_n", "own_rate", "own_last5", "last3_rate", "last5", "volume5",
        "role_ok", "leg_check", "leg_check_reason", "red_flags", "notes", "dossier"]
d[cols].sort_values(["team", "player", "market", "threshold"]).to_csv(out_f, index=False)
print(d.leg_check.value_counts().to_string())
