"""Full-board coverage for week-13 Sunday: every FanDuel line (alt overs, main overs, main unders) through the
same data checks the card legs passed, plus a search for role-change promotions.

For every line:
  roster    on this week's roster for that team (ACT, or reserve-and-practicing = IR return)
  injury    not Out / Doubtful / Questionable
  red       no RED flag in his dossier
  rule      rule 26 status for the price (UNDER: not covered by a measured check - reported, never assumed)
  ctx       his record in games matching today's teammate availability clears the price (>= 5 games)
  wind      in a 15+ mph game, his second-worst healthy game x 0.77 still clears an OVER rung
  snaps     last game's snap share >= 50% (non-QB)
  market    no QB rushing, no WR/TE catches, nothing over +500
  model     model probability (normal, model_proj and model_sd) vs the price's breakeven - information only
A line is ELIGIBLE when every check passes. Role-change search: minus-priced OVER lines that fail only the
floor, where a same-position teammate who held >= 15% of targets / 25% of carries is Out today; his record is
recomputed on games that teammate missed (that is the job he has today).

usage: PYTHONPATH=. python <this> CANDS_CSV OUT_CSV
"""
import re, sys
import numpy as np
import pandas as pd
import nflreadpy as nfl
from scipy.stats import norm

from scripts.research.leg_checks_v1 import check
from scripts.research.audit_card_legs_v1 import teammate_context_values, OUT_STATES
from scripts.research.build_slate_alt_legs_v1 import NFL_TEAM

cands_f, out_f = sys.argv[1:3]
P = lambda x: x.to_pandas() if hasattr(x, "to_pandas") else x
WEEK = 13
WIND_TEAMS = {"CHI", "JAX", "WAS", "TEN", "CIN", "CLE"}          # 15+ mph at kickoff (NWS 8:36 AM ET)
STAT = {"rec_yards": "receiving_yards", "rush_yards": "rushing_yards", "pass_yards": "passing_yards",
        "receptions": "receptions"}
DOS = "data/research/dossiers/wk13_2026_{}_flags_v1.csv"
GAMES = ["DET_at_ATL", "JAX_at_CHI", "CIN_at_CLE", "GB_at_NO", "SF_at_NYG", "LAC_at_TB", "WAS_at_TEN", "PHI_at_ARI",
         "MIA_at_DEN", "CAR_at_MIN", "BUF_at_NE", "HOU_at_PIT"]


def nk(n):
    s = re.sub(r"[^a-z ]", "", str(n).lower().replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def be(a):
    a = float(a); return -a / (-a + 100) if a < 0 else 100 / (a + 100)


C = pd.read_csv(cands_f)
board = pd.read_csv("data/market_track_record/boards/2026_wk13.csv", low_memory=False)
board = board[(board.book == "fanduel") & board.event_id.isin(set(C.event_id))]
sd = board.drop_duplicates(["player", "market"]).set_index(["player", "market"]).model_sd
C["side"] = "OVER"
und = board[(board.side == "UNDER") & board.market.isin(STAT)].copy()
und = und.assign(threshold=und.vegas_line, price_american=und.vegas_under_odds, main_line=und.vegas_line, line_type="main")
pos = C.drop_duplicates("player").set_index("player").pos
und["pos"] = und.player.map(pos)
und = und[und.pos.notna()][["event_id", "team", "opponent", "player", "pos", "market", "line_type", "threshold",
                            "price_american", "main_line", "model_proj", "side"]]
L = pd.concat([C, und], ignore_index=True)
L = L[L.market.isin(STAT)]

st = P(nfl.load_player_stats(seasons=[2026])); st = st[(st.season_type == "REG") & (st.week < WEEK)].copy()
sn = P(nfl.load_snap_counts(seasons=[2026])); sn = sn[(sn.week < WEEK) & (sn.game_type == "REG")].copy()
sn["k"] = sn.player.map(nk); st["k"] = st.player_display_name.map(nk)
played = sn[sn.offense_snaps.fillna(0) > 0].groupby("player").week.apply(set).to_dict()
ro = P(nfl.load_rosters_weekly(seasons=[2026])); ro = ro[ro.week == ro.week.max()]
team_now = ro[ro.status == "ACT"].drop_duplicates("full_name").set_index("full_name").team.to_dict()
ij = P(nfl.load_injuries(seasons=[2026])); ij = ij[ij.week == WEEK]
status = {nk(p): str(s) for p, s in zip(ij.full_name, ij.report_status)}
inj_out = {p for p, s in zip(ij.full_name, ij.report_status.astype(str).str.lower()) if s in OUT_STATES}
back = ij[ij.practice_status.astype(str).str.contains("Participation") & ~ij.report_status.astype(str).str.lower().isin(OUT_STATES)]
res = ro[ro.status == "RES"].drop_duplicates("full_name").set_index("full_name").team.to_dict()
for p_, t_ in zip(back.full_name, back.team):
    if p_ not in team_now and res.get(p_) == NFL_TEAM.get(t_, t_):
        team_now[p_] = res[p_]
rk = {nk(k): v for k, v in team_now.items()}
red = pd.concat([pd.read_csv(DOS.format(g)) for g in GAMES], ignore_index=True)
red = set(red[red.flag == "RED"].player.map(nk))
last_snap = sn.sort_values("week").groupby("k").offense_pct.last().to_dict()

rows = []
for r in L.itertuples():
    k = nk(r.player); team = NFL_TEAM.get(r.team, r.team)
    vals, notes = teammate_context_values(st, played, team_now, inj_out, r.player, r.team, r.market)
    if not len(vals):  # stat-name fallback (suffixes)
        vals = st[st.k == k].sort_values("week")[STAT[r.market]].fillna(0).to_numpy(float)
    over = r.side == "OVER"
    hits = (vals > r.threshold) if over else (vals < r.threshold)
    ctx_rate = hits.mean() if len(vals) else np.nan
    b = be(r.price_american)
    status26, why = check(r.price_american, r.pos, r.market, r.side, r.threshold, r.model_proj, r.main_line,
                          getattr(r, "own_n", None), getattr(r, "own_rate", None), getattr(r, "own_last5", None),
                          getattr(r, "role_ok", None))
    s = sd.get((r.player, r.market), np.nan)
    mp = np.nan
    if pd.notna(s) and s > 0 and pd.notna(r.model_proj):
        z = (r.threshold - r.model_proj) / s
        mp = 1 - norm.cdf(z) if over else norm.cdf(z)
    allv = np.sort(st[st.k == k][STAT[r.market]].fillna(0).to_numpy(float))
    healthy = allv[allv > (15 if r.market != "receptions" else 0)]
    windy = r.team in WIND_TEAMS and r.market in ("rec_yards", "pass_yards") and over
    chk = dict(
        roster=rk.get(k) == team,
        injury=status.get(k, "None") not in ("Out", "Doubtful", "Questionable"),
        red=k not in red,
        rule=status26 in ("PASS", "ROLE_CHANGE"),
        ctx=len(vals) >= 5 and ctx_rate >= b,
        wind=(not windy) or (len(healthy) >= 2 and healthy[1] * 0.77 >= r.threshold),
        snaps=r.pos == "QB" or last_snap.get(k, 0) >= 0.5,
        mkt_ok=not (r.pos == "QB" and r.market == "rush_yards") and not (r.pos in ("WR", "TE") and r.market == "receptions")
               and r.price_american <= 500)
    rows.append(dict(player=r.player, team=r.team, pos=r.pos, market=r.market, side=r.side, line_type=r.line_type,
                     threshold=r.threshold, price=int(r.price_american), breakeven=round(b, 3),
                     ctx_record=f"{int(hits.sum())}/{len(vals)}", ctx_rate=round(ctx_rate, 3) if len(vals) else np.nan,
                     model_prob=round(mp, 3) if pd.notna(mp) else np.nan, rule26=status26, context=notes, **chk))
d = pd.DataFrame(rows)
CH = ["roster", "injury", "red", "rule", "ctx", "wind", "snaps", "mkt_ok"]
d["eligible"] = d[CH].all(axis=1)
d["fails"] = d[CH].apply(lambda x: ",".join(c for c in CH if not x[c]), axis=1)
d.to_csv(out_f, index=False)

# role-change promotions: minus OVER lines failing only the floor, with a key same-position teammate Out today
promo = []
for r in d[(d.side == "OVER") & (d.price <= -150) & d.fails.isin(["rule,ctx", "rule"])].itertuples():
    T = NFL_TEAM.get(r.team, r.team)
    use = {"rush_yards": "carries"}.get(r.market, "targets")
    grp = ["RB"] if r.market == "rush_yards" else ["WR", "TE"]
    tg = st[(st.team == T) & st.position.isin(grp)]
    tot = tg.groupby("week")[use].sum()
    outs = []
    for q, g in tg.groupby("player_display_name"):
        if q == r.player or q not in inj_out:
            continue
        share = float((g.set_index("week")[use] / tot.reindex(g.week).values).mean())
        if share >= (0.25 if use == "carries" else 0.15):
            outs.append(q)
    if not outs:
        continue
    me = st[(st.k == nk(r.player)) & (st.team == T)]
    absent = set(st[(st.team == T)].week) - set().union(*[set(tg[tg.player_display_name == q].week) for q in outs])
    v = me[me.week.isin(absent)][STAT[r.market]].fillna(0).to_numpy(float)
    promo.append(dict(player=r.player, team=r.team, market=r.market, threshold=r.threshold, price=r.price,
                      breakeven=r.breakeven, teammate_out=", ".join(outs),
                      games_without=len(v), hits_without=int((v > r.threshold).sum()), values=" ".join(f"{x:.0f}" for x in v)))
pr = pd.DataFrame(promo)
pr.to_csv(out_f.replace(".csv", "_role_change.csv"), index=False)
print(d.groupby(["line_type", "side"]).eligible.agg(["size", "sum"]).to_string())
print("role-change candidates:", len(pr))
