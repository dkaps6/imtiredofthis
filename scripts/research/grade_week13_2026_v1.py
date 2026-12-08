#!/usr/bin/env python3
"""Week 13 2026 complete backtest: every card, the whole board, alt rungs, the forward test of the
rule-26 leg checks, the full-board checklist, wind, QB rushing (rule 27 shadow) and the legs removed.

Same method as weeks 11-12 (grade_week11_2026_v1 / grade_week12_2026_v1) so the weeks compare,
with one change the operator asked for: **actuals come from the play-by-play** (nflverse pbp,
regular plays, two-point tries excluded), cross-checked against nflverse player stats; every
disagreement is printed. A leg is VOID only if the player took no offensive snap; a player who took
snaps with no touches is graded at 0 (week-12 rule).

The board is graded from each game's latest capture: Thursday KC @ LA (run 47199416095), the twelve
Sunday games (re-gate run 47587456987, captured Sat Dec 5 7:20 PM ET). DAL @ SEA (MNF) was never
priced. Writes data/market_track_record/graded/w13_2026_*.csv and prints the summaries used in
docs/research/WK13_2026_BACKTEST_V1.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

import scripts.research.grade_week11_2026_v1 as G
import scripts.research.grade_week12_2026_v1 as W  # installs the zero-touch grader rule on G

G.WEEK = 13
OUT = Path("data/market_track_record/graded")
CARDS = Path("data/research/cards")
P = lambda x: x.to_pandas() if hasattr(x, "to_pandas") else x


# ---------------------------------------------------------------- actuals from the play-by-play
def pbp_week() -> pd.DataFrame:
    p = P(nfl.load_pbp(seasons=[2026]))
    p = p[(p.season_type == "REG") & (p.week == 13)].copy()
    return p[p.two_point_attempt.fillna(0) == 0]


def actuals_from_pbp(p: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = {}
    def add(ids, col, vals):
        for i, v in zip(ids, vals):
            if isinstance(i, str):
                agg.setdefault(i, dict(passing_yards=0.0, rushing_yards=0.0, receiving_yards=0.0, receptions=0.0))[col] += float(v)
    add(p.passer_player_id, "passing_yards", p.passing_yards.fillna(0))
    add(p.rusher_player_id, "rushing_yards", p.rushing_yards.fillna(0))
    add(p.receiver_player_id, "receiving_yards", p.receiving_yards.fillna(0))
    add(p.receiver_player_id, "receptions", p.complete_pass.fillna(0))
    st = P(nfl.load_player_stats(seasons=[2026]))
    st = st[(st.season_type == "REG") & (st.week == 13) & st.position.isin(["QB", "RB", "FB", "WR", "TE"])].copy()
    rows, act = [], {}
    for r in st.itertuples():
        a = agg.get(r.player_id, dict(passing_yards=0.0, rushing_yards=0.0, receiving_yards=0.0, receptions=0.0))
        a = {**a, "rush_rec_yards": a["rushing_yards"] + a["receiving_yards"]}
        act[G.key(r.player_display_name)] = a
        for c in ["passing_yards", "rushing_yards", "receiving_yards", "receptions"]:
            ps = float(getattr(r, c) if pd.notna(getattr(r, c)) else 0)
            if abs(ps - a[c]) > 0.5:
                rows.append(dict(player=r.player_display_name, team=r.team, stat=c, pbp=a[c], player_stats=ps))
    return act, pd.DataFrame(rows)


# ---------------------------------------------------------------- inputs
def latest_board() -> pd.DataFrame:
    b = pd.read_csv("data/market_track_record/boards/2026_wk13.csv", low_memory=False)
    b = b[b.market.isin(list(G.STAT)) & b.vegas_odds.notna()].copy()
    last = b.groupby("event_id").source_run_id.max()
    return b[b.source_run_id == b.event_id.map(last)].copy()


def kickoffs() -> dict:
    go = pd.concat([pd.read_csv(f) for f in sorted(Path("data/market_track_record/game_odds").glob("2026_wk13*.csv"))])
    return go.drop_duplicates("event_id").set_index("event_id").commence_time.to_dict()


def alt_rows(board: pd.DataFrame) -> pd.DataFrame:
    fs = [f for f in sorted(Path("data/market_track_record/alt_props").glob("2026_wk13*.csv")) if "edges" not in f.name]
    a = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    a = a[(a.book == "fanduel") & (a.side.str.upper() == "OVER")].copy()
    a["market"] = a.market.map(G.ALT_MK); a = a[a.market.notna()]
    last = a.groupby("event_id").fetched_at.max()
    a = a[a.fetched_at == a.event_id.map(last)]
    a = a.sort_values("price_american", ascending=False).drop_duplicates(["event_id", "player", "market", "line"])
    fd = board[(board.book == "fanduel") & (board.side == "OVER")].drop_duplicates(["event_id", "player", "market"]).set_index(["event_id", "player", "market"])
    a["model_proj"] = [fd.model_proj.get((e, p, m), np.nan) for e, p, m in zip(a.event_id, a.player, a.market)]
    a["main_line"] = [fd.vegas_line.get((e, p, m), np.nan) for e, p, m in zip(a.event_id, a.player, a.market)]
    g = a.apply(lambda r: G.grade(r.player, r.market, "OVER", float(r.line)), axis=1, result_type="expand")
    a[["actual", "result", "snap"]] = g
    a = a[a.result.isin(["WIN", "LOSS"])].copy()
    a["hit"] = (a.result == "WIN").astype(int); a["pnl"] = np.where(a.hit == 1, G.dec(a.price_american), -1.0)
    a["be"] = np.where(a.price_american < 0, -a.price_american / (-a.price_american + 100), 100 / (a.price_american + 100))
    a["cushion"] = a.model_proj / a.line
    a["pos"] = a.player.map(lambda n: W.POSG.get(G.POS.get(G.key(n), ""), "?"))
    return a


def cards() -> list[tuple[pd.DataFrame, str]]:
    return [(pd.read_csv(CARDS / "wk13_2026_thu_kc_lar_card_v1.csv"), "THU_KC_LA_V1"),
            (pd.read_csv(CARDS / "wk13_2026_sun_card_v1.csv"), "SUN_CARD_V1 (superseded Sat night)"),
            (pd.read_csv(CARDS / "wk13_2026_sun_card_v2.csv"), "SUN_CARD_V2 (final)")]


# ---------------------------------------------------------------- play-by-play story of a miss
def miss_story(p: pd.DataFrame, player: str, team: str, market: str) -> dict:
    T = {"LAR": "LA"}.get(team, team)
    g = p[(p.posteam == T) | (p.defteam == T)]
    if not len(g):
        return {}
    k = G.key(player)
    sel = {"rec_yards": "receiver_player_name", "receptions": "receiver_player_name",
           "rush_yards": "rusher_player_name", "pass_yards": "passer_player_name"}[market]
    off = g[g.posteam == T]
    mine = off[off[sel].map(lambda n: isinstance(n, str) and G.key(n.split(".")[-1]) in k)]
    q = off.groupby("qtr").agg(plays=("play_id", "size"), passes=("pass", "sum"), runs=("rush", "sum"))
    score = g.groupby("qtr").apply(lambda x: f"{int(x.posteam_score_post.dropna().iloc[-1]) if len(x.posteam_score_post.dropna()) else 0}")
    last = g.dropna(subset=["total_home_score"]).iloc[-1]
    return dict(team_passes=int(off["pass"].sum()), team_runs=int(off.rush.sum()),
                player_touches_by_qtr=" ".join(f"Q{int(a)}:{int(b)}" for a, b in mine.groupby("qtr").size().items()),
                final=f"{last.away_team} {int(last.total_away_score)}-{int(last.total_home_score)} {last.home_team}",
                longest=float(mine[["yards_gained"]].max().iloc[0]) if len(mine) else 0.0)


def main() -> int:
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 200)
    _, G.SNAP, G.POS = G.actuals()           # snaps and positions (player stats used only for those)
    p = pbp_week()
    G.ACT, diff = actuals_from_pbp(p)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"== ACTUALS from play-by-play: {p.game_id.nunique()} games, {len(G.ACT)} players")
    print(f"pbp vs nflverse player stats: {len(diff)} disagreements (> 0.5)")
    if len(diff):
        print(diff.to_string(index=False))
    diff.to_csv(OUT / "w13_2026_pbp_vs_player_stats_v1.csv", index=False)

    # ---- cards
    L, T = [], []
    for df, name in cards():
        l, t = G.grade_card(df, name); L.append(l); T.append(t)
    legs, tickets = pd.concat(L, ignore_index=True), pd.concat(T, ignore_index=True)
    legs.to_csv(OUT / "w13_2026_card_legs_graded_v1.csv", index=False); tickets.to_csv(OUT / "w13_2026_card_tickets_graded_v1.csv", index=False)
    print("\n== TICKETS"); print(tickets[["card", "ticket", "legs", "hit", "void", "result", "naive_payout_x", "missed"]].to_string(index=False))
    u = legs.drop_duplicates(["card", "player", "market", "threshold", "side"]).copy()
    u["be"] = np.where(u.price_american < 0, -u.price_american / (-u.price_american + 100), 100 / (u.price_american + 100))
    u["pnl"] = np.where(u.result == "WIN", G.dec(u.price_american), np.where(u.result == "LOSS", -1.0, 0.0))
    print("\n== UNIQUE LEGS per card: hit rate vs the price's implied rate, and as 1-unit singles")
    for c, d in u[u.result.isin(["WIN", "LOSS"])].groupby("card", sort=False):
        nl = d[d.ticket.map(lambda t: str(t).upper() != "LOTTERY")]
        print(f"  {c:38s} legs {len(d):2d} hit {(d.result == 'WIN').mean():.0%} implied {d.be.mean():.0%} singles {d.pnl.mean():+.1%}"
              f" | non-lottery {len(nl)} hit {(nl.result == 'WIN').mean():.0%} implied {nl.be.mean():.0%} singles {nl.pnl.mean():+.1%}")

    # ---- why each card leg missed (pbp)
    miss = u[u.result == "LOSS"].copy()
    stories = []
    for r in miss.itertuples():
        team = r.team if isinstance(getattr(r, "team", None), str) else ""
        s = miss_story(p, r.player, team, r.market) if team else {}
        stories.append(dict(card=r.card, player=r.player, market=r.market, side=r.side, threshold=r.threshold,
                            actual=r.actual, snap=r.snap_pct, **s))
    S = pd.DataFrame(stories); S.to_csv(OUT / "w13_2026_card_misses_pbp_v1.csv", index=False)
    print("\n== MISSES (play-by-play)"); print(S.to_string(index=False))

    # ---- whole board (latest capture per game)
    kick = kickoffs()
    b = W.side_rows(latest_board(), kick)
    b.to_csv(OUT / "w13_2026_board_sides_graded_v1.csv", index=False)
    mlb = W.mainline(b); mlb.to_csv(OUT / "w13_2026_mainline_board_graded_v1.csv", index=False)
    print(f"\nCOVERAGE: {len(mlb)} main lines | games {mlb.event_id.nunique()} | players {mlb.player.nunique()} | books {mlb.book.value_counts().to_dict()}")
    rows = []
    for mk, d in list(mlb.groupby("market")) + [("ALL", mlb)]:
        rows.append(dict(market=mk, n=len(d), over_roi=d.o_pnl.mean(), under_roi=d.u_pnl.mean(),
                         model_over_n=int((d.pick == "OVER").sum()), model_over_roi=d[d.pick == "OVER"].pick_pnl.mean(),
                         model_under_n=int((d.pick == "UNDER").sum()), model_under_roi=d[d.pick == "UNDER"].pick_pnl.mean()))
    print("\n== MAIN LINES, blind sides and model picks"); print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nmodel picks by window:"); print(mlb.groupby("window").agg(n=("pick_win", "size"), hit=("pick_win", "mean"), roi=("pick_pnl", "mean")).round(3).to_string())
    print("\nmodel picks by position:"); print(mlb.groupby("pos").agg(n=("pick_win", "size"), hit=("pick_win", "mean"), roi=("pick_pnl", "mean")).round(3).to_string())

    side = b[b.edge_pct > 0].copy(); side.to_csv(OUT / "w13_2026_prism_side_graded_v1.csv", index=False)
    side["pb"] = pd.cut(side.fair_prob, [0, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0])
    print(f"\n== PRISM SIDE (edge_pct > 0): n={len(side)} hit={side.win.mean():.3f} roi={side.pnl.mean():+.3f}")
    print("calibration:"); print(side.groupby("pb", observed=True).agg(bets=("win", "size"), stated=("fair_prob", "mean"), actual=("win", "mean"), roi=("pnl", "mean")).round(3).to_string())

    # ---- QB rushing (rule 27: never bet, still graded)
    q = mlb[(mlb.market == "rush_yards") & (mlb.pos == "QB") & (mlb.book == "fanduel")]
    print(f"\n== QB RUSHING main lines (rule 27 shadow, FanDuel): n={len(q)} over {q.o_pnl.mean():+.3f} under {q.u_pnl.mean():+.3f} model side {q.pick_pnl.mean():+.3f}")

    # ---- projection accuracy, each component vs the line
    f = b[(b.book == "fanduel") & (b.side == "OVER")].drop_duplicates(["event_id", "player", "market"]).copy()
    for c in ["model_proj", "mc_proj", "ml_proj", "state_proj", "ensemble_proj", "vegas_line"]:
        f[f"err_{c}"] = (f[c] - f.actual).abs()
    A = []
    for mk, d in f.groupby("market"):
        A.append(dict(market=mk, n=len(d), **{c: d[f"err_{c}"].mean() for c in ["mc_proj", "ml_proj", "state_proj", "ensemble_proj", "model_proj", "vegas_line"]},
                      model_bias=(d.model_proj - d.actual).mean(), line_bias=(d.vegas_line - d.actual).mean(),
                      model_closer=(d.err_model_proj < d.err_vegas_line).mean()))
    A = pd.DataFrame(A); A.to_csv(OUT / "w13_2026_projection_accuracy_v1.csv", index=False)
    print("\n== PROJECTION MAE by component vs the FanDuel line"); print(A.round(2).to_string(index=False))
    f["miss"] = f.actual - f.model_proj
    cols = ["player", "pos", "team", "market", "model_proj", "vegas_line", "actual", "snap"]
    print("\nactual far ABOVE the model:"); print(f.sort_values("miss", ascending=False).head(8)[cols].round(1).to_string(index=False))
    print("actual far BELOW the model:"); print(f.sort_values("miss").head(8)[cols].round(1).to_string(index=False))

    # ---- alt rungs
    a = alt_rows(b); a.to_csv(OUT / "w13_2026_alt_board_graded_v1.csv", index=False)
    a["cb"] = pd.cut(a.cushion, [0, 1.0, 1.25, 1.5, 2.0, 3.0, 99], labels=["<1.0", "1.0-1.25", "1.25-1.5", "1.5-2.0", "2.0-3.0", ">3.0"])
    print(f"\n== ALT RUNGS (FanDuel overs, latest capture): n={len(a)}")
    print(a.groupby("cb", observed=True).agg(n=("hit", "size"), hit=("hit", "mean"), be=("be", "mean"), roi=("pnl", "mean")).round(3).to_string())
    band = a[a.cushion.between(1.5, 3.0) & a.price_american.between(-400, -150)]
    print(f"shortlist band (1.5-3.0x, -150..-400): n={len(band)} hit={band.hit.mean():.3f} be={band.be.mean():.3f} roi={band.pnl.mean():+.3f}")
    prev = pd.read_csv(OUT / "w9_w12_2026_leg_type_record_v1.csv")
    w = band.groupby(["market", "pos"]).agg(n13=("hit", "size"), hit13=("hit", "mean"), be13=("be", "mean"), w13=("pnl", "mean")).reset_index()
    r = prev.merge(w, on=["market", "pos"], how="outer")
    for c in ["n", "n13"]:
        r[c] = r[c].fillna(0)
    tot = r.n + r.n13
    for c, c13 in [("hit", "hit13"), ("be", "be13"), ("roi", "w13")]:
        r[c] = (r[c].fillna(0) * r.n + r[c13].fillna(0) * r.n13) / tot.where(tot > 0)
    r["n"] = tot; r["eligible_rule23"] = (r.n >= 10) & (r.roi > 0)
    r = r[["market", "pos", "n", "hit", "be", "roi", "w9", "w10", "w11", "w12", "w13", "n13", "eligible_rule23"]].sort_values("roi", ascending=False)
    r.to_csv(OUT / "w9_w13_2026_leg_type_record_v1.csv", index=False)
    print("\n== LEG-TYPE RECORD, weeks 9-13 (information only since Dec 2)"); print(r.round(3).to_string(index=False))

    # graded alt overs for the preregistered forward test of the leg checks
    a.rename(columns={"line": "threshold"}).assign(line=a.line)[["event_id", "player", "market", "pos", "threshold", "line", "price_american",
                                                                "model_proj", "main_line", "actual", "hit", "pnl", "be"]].to_csv(
        OUT / "w13_2026_alt_overs_for_leg_checks_v1.csv", index=False)

    # ---- the full-board checklist (Sunday): did "every check passes" win?
    fb = pd.read_csv(CARDS / "wk13_2026_sun_full_board_checklist_v1.csv")
    g = fb.apply(lambda r: G.grade(r.player, r.market, r.side, float(r.threshold)), axis=1, result_type="expand")
    fb[["actual", "result", "snap"]] = g
    fb = fb[fb.result.isin(["WIN", "LOSS"])].copy()
    fb["pnl"] = np.where(fb.result == "WIN", G.dec(fb.price), -1.0); fb["hit"] = (fb.result == "WIN").astype(int)
    fb.to_csv(OUT / "w13_2026_full_board_checklist_graded_v1.csv", index=False)
    print("\n== FULL-BOARD CHECKLIST graded (Sunday, every FanDuel line)")
    for (lt, sd), d in fb.groupby(["line_type", "side"]):
        for el, e in d.groupby("eligible"):
            pg = e.sort_values("threshold").groupby(["player", "market"]).head(1)
            print(f"  {lt:4s} {sd:5s} eligible={el!s:5s} n={len(e):4d} hit={e.hit.mean():.3f} be={e.breakeven.mean():.3f} roi={e.pnl.mean():+.3f}"
                  f" | per player-game n={len(pg)} roi={pg.pnl.mean():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
