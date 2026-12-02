#!/usr/bin/env python3
"""Who hits FanDuel alt OVERs priced +500 or longer, and why (operator's question, 2026-12-02).

Descriptive study, not a rule. Every FanDuel alt OVER rung priced +500 or longer, 2026 weeks 9-12
(the only graded alt boards). For each player-game with a +500 hit: what the model said on his
main line, and the football context from nflverse (usage vs his prior average, snaps, longest
play, score, spread, a same-position teammate out, a QB change).

Outputs (data/research/longshots/):
  wk09_12_2026_plus500_rungs_v1.csv          every +500 rung, graded
  wk09_12_2026_plus500_player_games_v1.csv   one row per player-game offered a +500 rung
  wk09_12_2026_plus500_hits_context_v1.csv   one row per player-game that hit, with the why
  wk09_12_2026_plus500_players_v1.csv        per player: hits, chances, season repeat count
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

import scripts.research.grade_week11_2026_v1 as G
from scripts.research.alt_window_floor_football_v1 import spreads

GR = Path("data/market_track_record/graded")
OUT = Path("data/research/longshots")
SRC = {9: ("w9_2026_alt_board_graded_complete_v1.csv", {"alt_threshold": "line", "offered_american": "price_american"}),
       10: ("w10_2026_alt_board_graded_complete_v1.csv", {}),
       11: ("w11_2026_alt_board_graded_v1.csv", {}),
       12: ("w12_2026_alt_board_graded_v1.csv", {})}
LONG = 500
OFF = {"QB", "RB", "FB", "WR", "TE"}
CANON = {"LA": "LAR"}
STAT = {"rec_yards": "receiving_yards", "receptions": "receptions", "rush_yards": "rushing_yards",
        "pass_yards": "passing_yards"}
USE = {"rec_yards": "targets", "receptions": "targets", "rush_yards": "carries", "pass_yards": "attempts"}


def _pd(x):
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def board() -> pd.DataFrame:
    A = []
    for w, (f, ren) in SRC.items():
        a = pd.read_csv(GR / f, low_memory=False).rename(columns=ren)
        a = a[(a.book.str.lower() == "fanduel") & (a.side.str.upper() == "OVER")]
        A.append(a[["event_id", "player", "market", "line", "price_american", "actual", "hit"]].assign(week=w))
    A = pd.concat(A, ignore_index=True).dropna(subset=["hit"])
    A = A.drop_duplicates(["week", "player", "market", "line"], keep="last")
    A["k"] = A.player.map(G.key)
    A["be"] = 100 / (A.price_american + 100)
    A["pnl"] = np.where(A.hit == 1, A.price_american / 100, -1.0)
    return A


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    A = board()
    st = _pd(nfl.load_player_stats(seasons=[2026]))
    st = st[(st.season_type == "REG") & st.position.isin(OFF)].copy()
    st["k"] = st.player_display_name.map(G.key)
    for c in ["receiving_yards", "receptions", "rushing_yards", "passing_yards", "targets", "carries", "attempts"]:
        st[c] = st[c].fillna(0)
    sn = _pd(nfl.load_snap_counts(seasons=[2026]))
    sn = sn[(sn.game_type == "REG") & sn.position.isin(OFF)].copy()
    sn["k"] = sn.player.map(G.key)
    sn["team"] = sn.team.replace(CANON)
    st["team"] = st.team.replace(CANON)
    ident = st.sort_values("week").groupby("k").agg(pos=("position", "last"), pid=("player_id", "last"), team=("team", "last"))

    # ---- the model's side on the main line (same capture)
    M = pd.read_csv(GR / "wk09_12_2026_mainline_model_side_v1.csv")[
        ["week", "player", "market", "line", "model_proj", "pick", "team"]].rename(
        columns={"line": "main_line", "team": "m_team"})
    A = A.merge(M, on=["week", "player", "market"], how="left").join(ident, on="k")
    A["team"] = A.m_team.fillna(A.team).replace(CANON)
    A["model_side"] = A.pick.fillna("NO MAIN LINE")
    A["model_over_rung"] = A.model_proj >= A.line
    X = A[A.price_american >= LONG].copy()
    X.to_csv(OUT / "wk09_12_2026_plus500_rungs_v1.csv", index=False)

    # ---- one row per player-game offered a +500 rung
    gk = ["week", "player", "market"]
    X = X.sort_values("price_american")
    PG = X.groupby(gk).agg(k=("k", "first"), pos=("pos", "first"), team=("team", "first"), event_id=("event_id", "first"),
                           actual=("actual", "first"), first_500_rung=("line", "min"), first_500_price=("price_american", "min"),
                           hit_any=("hit", "max"), rungs_offered=("hit", "size"), rungs_hit=("hit", "sum"),
                           main_line=("main_line", "first"), model_proj=("model_proj", "first"),
                           model_side=("model_side", "first")).reset_index()
    best = X[X.hit == 1].sort_values("price_american").groupby(gk).tail(1)[gk + ["line", "price_american"]].rename(
        columns={"line": "longest_rung_hit", "price_american": "longest_price_hit"})
    PG = PG.merge(best, on=gk, how="left")
    PG.to_csv(OUT / "wk09_12_2026_plus500_player_games_v1.csv", index=False)

    # ---- football context for every hit
    pbp = _pd(nfl.load_pbp(seasons=[2026]))
    pbp = pbp[pbp.season_type == "REG"]
    rec = pbp[pbp.complete_pass == 1].groupby(["week", "receiver_player_id"]).yards_gained.max()
    rush = pbp[pbp.rush_attempt == 1].groupby(["week", "rusher_player_id"]).yards_gained.max()
    pas = pbp[pbp.complete_pass == 1].groupby(["week", "passer_player_id"]).yards_gained.max()
    sch = _pd(nfl.load_schedules(seasons=[2026]))
    sch = sch[sch.game_type == "REG"]
    score = {}
    for r in sch.itertuples():
        h, a = CANON.get(r.home_team, r.home_team), CANON.get(r.away_team, r.away_team)
        score[(r.week, h)] = (r.home_score - r.away_score, r.home_score + r.away_score, a)
        score[(r.week, a)] = (r.away_score - r.home_score, r.home_score + r.away_score, h)
    spr = spreads()
    qb_week = st[st.position == "QB"].sort_values("attempts").groupby(["team", "week"]).tail(1).set_index(["team", "week"]).k.sort_index()
    played = sn[sn.offense_pct > 0].groupby(["k", "week"]).size()
    def team_context(team, pos, k, w):
        """Knowable before kickoff: a same-position teammate out, and a new starting QB."""
        tm = sn[(sn.team == team) & (sn.position == pos) & (sn.k != k) & (sn.week < w) & (sn.offense_pct > 0)]
        out = []
        for tk, g in tm.groupby("k"):
            g = g.sort_values("week")
            if g.offense_pct.tail(3).mean() >= 0.5 and g.week.max() >= w - 3 and (tk, w) not in played.index:
                out.append(g.player.iloc[-1])
        qb_now = qb_week.get((team, w))
        prev = qb_week[(qb_week.index.get_level_values(0) == team) & (qb_week.index.get_level_values(1) < w)].tail(2)
        return out, bool(qb_now is not None and len(prev) and (prev != qb_now).all())

    totals = {}
    for f in sorted(Path("data/market_track_record/game_odds").glob("2026_wk*.csv")):
        g = pd.read_csv(f)
        g = g[(g.market == "totals") & (g.book == "fanduel") & (g.name == "Over")]
        totals.update(dict(zip(g.event_id, g.point.astype(float))))
    flags = [team_context(r.team, r.pos, r.k, r.week) for r in PG.itertuples()]
    PG["teammate_out"] = [bool(o) for o, _ in flags]
    PG["qb_change"] = [q for _, q in flags]
    PG["pregame_total"] = PG.event_id.map(totals)
    PG["spread"] = [spr.get((e, t), np.nan) for e, t in zip(PG.event_id, PG.team)]
    # Rising role, knowable before kickoff: his last 3 games' usage vs his season average so far.
    trend = []
    for r in PG.itertuples():
        u = USE.get(r.market)
        g = st[(st.k == r.k) & (st.week < r.week)].sort_values("week")
        if u is None or len(g) < 4:
            trend.append((np.nan, np.nan)); continue
        trend.append((g[u].tail(3).mean(), g[u].mean()))
    PG["usage_last3"], PG["usage_season"] = zip(*trend)
    PG["role_trend"] = PG.usage_last3 / PG.usage_season
    PG["rising_role"] = PG.role_trend >= 1.3
    PG.to_csv(OUT / "wk09_12_2026_plus500_player_games_v1.csv", index=False)

    ctx = []
    for r in PG[PG.hit_any == 1].itertuples():
        w, k, mk = r.week, r.k, r.market
        me = st[st.k == k].set_index("week")
        prior = me[me.index < w]
        use_c = USE.get(mk)
        use_now = float(me[use_c].get(w, np.nan)) if use_c else np.nan
        use_prior = float(prior[use_c].mean()) if use_c and len(prior) else np.nan
        stat_prior = float(prior[STAT[mk]].mean()) if mk in STAT and len(prior) else np.nan
        ms = sn[sn.k == k].groupby("week").offense_pct.max().sort_index()
        snap_now, snap_prior = ms.get(w, np.nan), ms[ms.index < w].tail(3).mean()
        pid = ident.pid.get(k)
        longest = {"rec_yards": rec, "rush_yards": rush, "pass_yards": pas}.get(mk)
        lp = float(longest.get((w, pid), np.nan)) if longest is not None else np.nan
        margin, total, opp = score.get((w, r.team), (np.nan, np.nan, None))
        sp = spr.get((r.event_id, r.team), np.nan)
        # teammate: 50%+ snaps in his last 3 games, played in the 3 weeks before, no snap anywhere now
        out, qb_change = team_context(r.team, r.pos, k, w)
        need = r.longest_rung_hit
        reasons = []
        if use_c and use_prior > 0 and use_now >= 1.5 * use_prior:
            reasons.append(f"usage spike ({use_c} {use_now:.0f} vs {use_prior:.1f} avg)")
        if not np.isnan(snap_now) and not np.isnan(snap_prior) and snap_now >= snap_prior + 0.15:
            reasons.append(f"snap jump ({snap_now:.0%} vs {snap_prior:.0%})")
        if out:
            reasons.append("teammate out: " + ", ".join(out))
        if qb_change:
            reasons.append("QB change")
        if not np.isnan(lp) and lp >= 40 and mk != "receptions" and (r.actual - lp) <= r.first_500_rung:
            reasons.append(f"one long play ({lp:.0f} yds, without it {r.actual - lp:.0f})")
        if not np.isnan(margin):
            if mk in ("rec_yards", "receptions", "pass_yards") and margin <= -10:
                reasons.append(f"trailed, threw late (lost by {-margin:.0f})")
            if mk == "rush_yards" and margin >= 10:
                reasons.append(f"won big, ran late (won by {margin:.0f})")
            if total >= 55:
                reasons.append(f"shootout ({total:.0f} total points)")
        if not reasons:
            reasons.append("normal usage, efficient day")
        ctx.append(dict(week=w, player=r.player, market=mk, pos=r.pos, team=r.team, opp=opp, actual=r.actual,
                        prior_avg=stat_prior, longest_rung_hit=need, longest_price_hit=r.longest_price_hit,
                        first_500_rung=r.first_500_rung, main_line=r.main_line, model_proj=r.model_proj,
                        model_side=r.model_side, usage_now=use_now, usage_prior=use_prior, snap_now=snap_now,
                        snap_prior=snap_prior, longest_play=lp, margin=margin, total=total, spread=sp,
                        teammates_out="; ".join(out), qb_change=qb_change, why="; ".join(reasons)))
    C = pd.DataFrame(ctx)
    C.to_csv(OUT / "wk09_12_2026_plus500_hits_context_v1.csv", index=False)

    # ---- per player: repeat or one time; and the season record at his first +500 number
    P = PG.groupby(["player", "market"]).agg(pos=("pos", "first"), k=("k", "first"), chances=("hit_any", "size"),
                                              hits=("hit_any", "sum"), rung=("first_500_rung", "median")).reset_index()
    season = []
    for r in P.itertuples():
        if r.market not in STAT:
            season.append((np.nan, np.nan)); continue
        v = st[(st.k == r.k)][STAT[r.market]]
        season.append((int((v > r.rung).sum()), len(v)))
    P["season_games_over_rung"], P["season_games"] = zip(*season)
    P.to_csv(OUT / "wk09_12_2026_plus500_players_v1.csv", index=False)

    # ---- printouts
    agg = dict(rungs=("hit", "size"), hit=("hit", "mean"), breakeven=("be", "mean"), roi=("pnl", "mean"))
    print("== +500 rungs overall"); print(X.agg(n=("hit", "size"), hit=("hit", "mean"), be=("be", "mean"), roi=("pnl", "mean")).T.round(3).to_string())
    print("\n== +500 rungs by position and market"); print(X.groupby(["pos", "market"]).agg(**agg).round(3).to_string())
    pga = dict(player_games=("hit_any", "size"), hit_any=("hit_any", "mean"))
    print("\n== player-games offered a +500 rung: share that hit at least one, by position"); print(PG.groupby("pos").agg(**pga).round(3).to_string())
    print(PG.groupby(["pos", "market"]).agg(**pga).round(3).to_string())
    print("\n== model side on the main line, player-games with a +500 hit vs without")
    print(pd.crosstab(PG.model_side, PG.hit_any, margins=True).to_string())
    print(PG.groupby("model_side").hit_any.mean().round(3).to_string())
    print("\n== repeat hitters (2+ player-games with a +500 hit, weeks 9-12)")
    print(P[P.hits >= 2].sort_values(["hits", "chances"], ascending=[False, True]).to_string(index=False))
    print("\n== players with a +500 hit: once vs more", P[P.hits >= 1].hits.value_counts().sort_index().to_dict())
    print("\n== why the hits happened (a hit can have several reasons)")
    reasons = C.why.str.split("; ").explode().str.replace(r" \(.*|:.*", "", regex=True)
    print(reasons.value_counts().to_string())
    E = C.assign(r=C.why.str.split("; ")).explode("r").reset_index(drop=True)
    E["r"] = E.r.str.replace(r" \(.*|:.*", "", regex=True)
    print("\n== reasons by position (count of hits)"); print(pd.crosstab(E.r, E.pos).to_string())
    print("\n== BEFORE-KICKOFF SIGNALS: share of player-games with a +500 hit")
    T = PG.assign(total=pd.cut(PG.pregame_total, [0, 41.5, 45.5, 49.5, 99], labels=["<=41.5", "42-45.5", "46-49.5", "50+"]),
                  fav=pd.cut(PG.spread, [-99, -6.5, -0.5, 0.5, 6.5, 99], labels=["fav 7+", "fav 1-6.5", "pick", "dog 1-6.5", "dog 7+"]))
    T["trend"] = pd.cut(T.role_trend, [0, 0.8, 1.0, 1.3, 1.6, 99], labels=["falling <0.8", "0.8-1.0", "1.0-1.3", "rising 1.3-1.6", "rising 1.6+"])
    for col in ("teammate_out", "qb_change", "total", "fav", "trend"):
        print(T.groupby(col, observed=True).hit_any.agg(rate="mean", n="size").round(3).to_string())
    print(T.groupby(["pos", "teammate_out"]).hit_any.agg(rate="mean", n="size").round(3).unstack("teammate_out").to_string())
    print(T.groupby(["pos", "rising_role"]).hit_any.agg(rate="mean", n="size").round(3).unstack("rising_role").to_string())
    print(T.groupby(["week", "rising_role"]).hit_any.mean().round(3).unstack("rising_role").to_string())
    T["imp"] = 100 / (T.first_500_price + 100)
    print(T.groupby("rising_role").agg(rate=("hit_any", "mean"), implied=("imp", "mean"), n=("hit_any", "size")).round(3).to_string())
    print("\n== did the model ever project him past his first +500 rung?")
    print(PG.assign(m=PG.model_proj >= PG.first_500_rung).groupby("hit_any").m.agg(["sum", "size"]).to_string())
    print("\n== model side by position, share of player-games with a +500 hit")
    print(PG.groupby(["pos", "model_side"]).hit_any.agg(["mean", "size"]).round(3).unstack("model_side").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
