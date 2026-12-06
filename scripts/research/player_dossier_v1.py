#!/usr/bin/env python3
"""Player deep-dive dossiers (rule 28, operator 2026-12-04).

"From here on out you need to do massive deep dive research before making plays... You need to
look at everything for every player no matter how long it takes to do and evaluate."

For every skill player in a game, built strictly from data before the game's week:
  1. ROLE      position rank on his team (TE1, WR2, RB1...), snap share by game, target / carry
               share (season and last 3), red-zone share, Next Gen air-yard share and separation.
  2. STATE     this week's practice and game status; recent games labelled (partial / missed).
  3. TEAM      same-position teammates OUT or RETURNING, offensive linemen OUT, starting QB.
  4. DEFENSE   how this defense treated THIS ROLE: opposing players in the same role, measured
               against their own average (leave-one-out), ranked 1-32, with named examples.
               INFORMATION ONLY: tested walk-forward on 2026 weeks 5-12 it did not predict players'
               next results (r about 0), so it never raises a flag.
  5. SCHEME    the defense's blitz rate and men in the box (FTN charting).
  6. HISTORY   his games against this opponent, 2024-2026, against his own average.
  7. SCRIPT    his production when his team won by 7+, within 7, lost by 7+ (2025-2026).
  8. MARKET    main line and model projection from the archived board, when given.
Then flags. RED is reserved for role and availability facts, the things that are shown to carry
over (role repeats week to week, r 0.8-0.9): a fresh snap drop, a starter returning at his
position, his own first game back, an injury designation. NOTE = worth reading, untested.

usage:
  python -m scripts.research.player_dossier_v1 --away KC --home LA --week 13 [--board CSV]
      writes data/research/dossiers/wk13_2026_KC_at_LA_dossier_v1.md and ..._flags_v1.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

SEASON = 2026
OUT = Path("data/research/dossiers")
OL = {"T", "G", "C", "OL", "OT", "OG"}
STAT = {"WR": ["receiving_yards", "receptions"], "TE": ["receiving_yards", "receptions"],
        "RB": ["rushing_yards", "receiving_yards", "receptions"], "QB": ["passing_yards", "rushing_yards"]}
USE = {"WR": "targets", "TE": "targets", "RB": "carries", "QB": "attempts"}
LABEL = {"receiving_yards": "rec yds", "receptions": "catches", "rushing_yards": "rush yds", "passing_yards": "pass yds"}
CANON = {"LAR": "LA"}


def nk(name) -> str:
    """Name key across sources: snap counts write "Joe Milton", player stats "Joe Milton III"."""
    import re
    s = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _pd(x):
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def load(week: int) -> dict:
    st = _pd(nfl.load_player_stats(seasons=[2024, 2025, SEASON]))
    st = st[(st.season_type == "REG") & st.position.isin(STAT)].copy()
    for c in ["receiving_yards", "receptions", "rushing_yards", "passing_yards", "targets", "carries", "attempts"]:
        st[c] = st[c].fillna(0)
    cur = st[(st.season == SEASON) & (st.week < week)].copy()
    sn = _pd(nfl.load_snap_counts(seasons=[SEASON]))
    sn = sn[(sn.game_type == "REG") & (sn.week < week)].copy()
    sn["k"] = sn.player.map(nk)
    inj = _pd(nfl.load_injuries(seasons=[SEASON]))
    inj = inj[inj.week == week]
    sch = _pd(nfl.load_schedules(seasons=[2025, SEASON]))
    sch = sch[(sch.game_type == "REG") & sch.home_score.notna()]
    pbp = _pd(nfl.load_pbp(seasons=[SEASON]))
    pbp = pbp[(pbp.season_type == "REG") & (pbp.week < week)]
    try:
        ngs = _pd(nfl.load_nextgen_stats(seasons=[SEASON], stat_type="receiving"))
        ngs = ngs[(ngs.week > 0) & (ngs.week < week)]
    except Exception:
        ngs = pd.DataFrame()
    try:  # this week's official roster: a traded or released player is not on his old team
        rw = _pd(nfl.load_rosters_weekly(seasons=[SEASON]))
        rw = rw[rw.week <= week].sort_values("week").drop_duplicates("gsis_id", keep="last")
    except Exception:
        rw = pd.DataFrame()
    try:
        ftn = _pd(nfl.load_ftn_charting(seasons=[SEASON]))
        ftn = ftn[ftn.week < week]
    except Exception:
        ftn = pd.DataFrame()
    return dict(st=st, cur=cur, sn=sn, inj=inj, sch=sch, pbp=pbp, ngs=ngs, ftn=ftn, rw=rw)


def _use(df: pd.DataFrame) -> pd.Series:
    return np.where(df.position.isin(["WR", "TE"]), df.targets, np.where(df.position == "RB", df.carries, df.attempts))


def history_roles(cur: pd.DataFrame) -> pd.DataFrame:
    """Each player-game's role AT THE TIME: rank on his team that week by his usage over his previous
    (up to) 3 games. Recent, not season, so a promoted back is RB1; nothing from the game itself."""
    d = cur.sort_values("week").copy()
    d["use"] = _use(d)
    d["prior3"] = d.groupby("player_id").use.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    d = d[d.prior3.notna()]
    d["rank"] = d.groupby(["team", "week", "position"]).prior3.rank(ascending=False, method="first").astype(int)
    d["role"] = d.position + d["rank"].astype(str)
    return d


def roles(cur: pd.DataFrame, expected: set, returning: set = frozenset()) -> pd.DataFrame:
    """This week's role: rank among teammates EXPECTED to play by usage over the last 3 games played.

    Anomaly rule: when an expected player at a position missed the team's last game (a starter
    returning), his teammates' recent games without him do not describe this week. Then everyone at
    that position is ranked on the last 3 games the returning player played.

    Quarterbacks are different (Dec 6, Tanner McKee): one man plays, and a returning QB does not
    get his job back by being healthy. QBs are ranked on the TEAM's last 3 games, so the man who
    has been starting is QB1; a returning QB is flagged "starting QB unresolved" for the news check."""
    d = cur.sort_values("week").copy()
    d["use"] = _use(d)
    rows = []
    for (team, pos), g in d[d.player_id.isin(expected)].groupby(["team", "position"]):
        last = d[d.team == team].week.max()
        back = [pid for pid in g.player_id.unique() if pid in returning and not ((g.player_id == pid) & (g.week == last)).any()]
        if pos == "QB":
            wk = sorted(set(d[d.team == team].week))[-3:]
            u = g[g.week.isin(wk)].groupby("player_id").use.sum() / max(len(wk), 1)
        elif back:
            wk = sorted(set(g[g.player_id.isin(back)].week))[-3:]
            u = g[g.week.isin(wk)].groupby("player_id").use.sum() / max(len(wk), 1)
        else:
            u = g.groupby("player_id").use.apply(lambda s: s.tail(3).mean())
        for pid, x in g.groupby("player_id"):
            rows.append(dict(team=team, position=pos, player_id=pid, player_display_name=x.player_display_name.iloc[-1],
                             games=len(x), last3=float(u.get(pid, 0.0)), last_week=int(x.week.max())))
    g = pd.DataFrame(rows)
    g["last3"] = g.last3 + g.last_week / 1000.0  # ties go to the player who played more recently
    g["rank"] = g.groupby(["team", "position"]).last3.rank(ascending=False, method="first").astype(int)
    g["role"] = g.position + g["rank"].astype(str)
    return g


def expected_players(D: dict, teams: list, board_names: set = frozenset()) -> tuple[set, dict]:
    """Expected to play: not listed Out/Doubtful, and either played the team's last game, is on this
    week's practice report, or has a live sportsbook line (rule 7). Otherwise likely IR or released."""
    cur, sn, inj, rw = D["cur"], D["sn"], D["inj"], D.get("rw", pd.DataFrame())
    exp, why_not = set(), {}
    for t in teams:
        tw = sorted(set(cur[cur.team == t].week))
        last = tw[-1] if tw else None
        ti = inj[inj.team == t]
        for r in cur[(cur.team == t) & (cur.week >= (tw[-5] if len(tw) >= 5 else 0))].drop_duplicates("player_id").itertuples():
            xi = ti[ti.full_name == r.player_display_name]
            status = str(xi.iloc[0].report_status) if len(xi) else ""
            played_last = ((cur.player_id == r.player_id) & (cur.week == last)).any()
            ro = rw[rw.gsis_id == r.player_id] if len(rw) else rw
            if len(ro) and not ((ro.team == t) & (ro.status == "ACT")).any():
                x = ro.iloc[0]
                why_not[r.player_display_name] = f"this week's roster has him {x.team} {x.status} (traded, released or reserve)"
            elif status in ("Out", "Doubtful"):
                why_not[r.player_display_name] = f"listed {status}"
            elif played_last or len(xi) or r.player_display_name in board_names:
                exp.add(r.player_id)
            else:
                why_not[r.player_display_name] = "missed the last game, not on this week's report, no sportsbook line (likely IR or released)"
        # A starter back from a long IR stint has no game in the last five, so the loop above never
        # sees him (Romeo Doubs, NE week 13: last played week 6, practicing in full, Questionable).
        # Anyone on this week's report and practicing, who has played for this team this season, is
        # expected; the return logic below then flags his teammates.
        back = ti[ti.practice_status.astype(str).str.contains("Participation")
                  & ~ti.report_status.astype(str).isin(["Out", "Doubtful"])].full_name
        for r in cur[(cur.team == t) & cur.player_display_name.isin(set(back))].drop_duplicates("player_id").itertuples():
            ro = rw[rw.gsis_id == r.player_id] if len(rw) else rw
            # on reserve this week is expected for an IR return (activated the day before the game);
            # only a different team (traded, claimed) rules him out
            if not (len(ro) and not (ro.team == t).any()):
                exp.add(r.player_id)
                why_not.pop(r.player_display_name, None)
    return exp, why_not


def defense_vs_role(H: pd.DataFrame, role: str, stat: str) -> pd.DataFrame:
    """Opposing players who held `role` at the time, stat minus their own average in their OTHER
    games this season (leave-one-out), averaged by defense and ranked (1 = toughest)."""
    tot = H.groupby("player_id")[stat].agg(["sum", "size"])
    d = H[H.role == role].join(tot, on="player_id")
    d = d[d["size"] >= 3]
    d["own_avg"] = (d["sum"] - d[stat]) / (d["size"] - 1)
    d["diff"] = d[stat] - d["own_avg"]
    out = d.groupby("opponent_team").agg(n=("diff", "size"), diff=("diff", "mean")).sort_values("diff")
    out["rank_toughest"] = np.arange(1, len(out) + 1)
    out.attrs["rows"] = d
    return out


def fmt(v, nd=0):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{nd}f}" if nd else f"{v:.0f}")


def dossier(p, D, R, H, opp: str, week: int, board: pd.DataFrame | None) -> tuple[str, list]:
    cur, st, sn, inj, sch, pbp, ngs, ftn = (D[k] for k in ["cur", "st", "sn", "inj", "sch", "pbp", "ngs", "ftn"])
    name, team, pos, role, pid = p.player_display_name, p.team, p.position, p.role, p.player_id
    flags = []
    me = cur[cur.player_id == pid].sort_values("week")
    tm = cur[cur.team == team]
    lines = [f"### {name} ({team} {role})"]

    # 1. ROLE
    snaps = sn[(sn.team == team) & (sn.k == nk(name))].set_index("week").offense_pct.sort_index()
    use = USE[pos]
    team_use = tm.groupby("week")[use].sum()
    share = (me.set_index("week")[use] / team_use).dropna()
    lines.append(f"- **Role:** {role}; snaps last 5: {' · '.join(f'{v:.0%}' for v in snaps.tail(5)) or '-'}; "
                 f"{use} share season {share.mean():.0%}, last 3 {share.tail(3).mean():.0%}." if len(share) else f"- **Role:** {role}.")
    if len(snaps) >= 4 and snaps.iloc[-1] < 0.85 * snaps.iloc[-4:-1].mean():
        flags.append(("RED", f"snap share dropped: last game {snaps.iloc[-1]:.0%} vs {snaps.iloc[-4:-1].mean():.0%} before"))
    rz = pbp[(pbp.posteam == team) & (pbp.yardline_100 <= 20)]
    if pos in ("WR", "TE", "RB"):
        rt = rz[rz.pass_attempt == 1]
        rc = rz[rz.rush_attempt == 1]
        rz_t = (rt.receiver_player_id == pid).sum()
        rz_c = (rc.rusher_player_id == pid).sum()
        lines.append(f"- **Red zone:** {rz_t} of {len(rt)} team targets inside the 20" + (f"; {rz_c} of {len(rc)} carries" if pos == "RB" else "") + ".")
    if len(ngs) and pos in ("WR", "TE", "RB"):
        n = ngs[ngs.player_gsis_id == pid]
        if len(n):
            lines.append(f"- **Next Gen:** separation {n.avg_separation.mean():.1f} yds, share of team air yards "
                         f"{n.percent_share_of_intended_air_yards.mean():.0f}%, avg depth {n.avg_intended_air_yards.mean():.1f} yds.")

    # 2. STATE
    mi = inj[(inj.team == team) & (inj.full_name == name)]
    if len(mi):
        r = mi.iloc[0]
        status = r.report_status if isinstance(r.report_status, str) else "no game designation"
        lines.append(f"- **This week:** {status}; practice: {r.practice_status}.")
        if isinstance(r.report_status, str) and r.report_status in ("Out", "Doubtful", "Questionable"):
            flags.append(("RED", f"listed {r.report_status}"))
        elif "Limited" in str(r.practice_status) or "Did Not" in str(r.practice_status):
            flags.append(("NOTE", f"practice: {r.practice_status}"))
    else:
        lines.append("- **This week:** not on the injury report.")
    played = set(snaps[snaps > 0].index)
    team_weeks = sorted(set(cur[cur.team == team].week))
    missed = [w for w in team_weeks[-5:] if w not in played]
    if missed:
        lines.append(f"- **Missed recently:** weeks {', '.join(map(str, missed))} (those weeks are not his form).")
        if team_weeks and team_weeks[-1] in missed:
            if pos == "QB" and len(mi):
                starter = [x for x in R[(R.team == team) & (R.position == "QB") & (R["rank"] == 1)].player_display_name if x != name]
                if starter:
                    flags.append(("RED", f"starting QB unresolved: {', '.join(starter)} started the team's recent games and {name} "
                                         "is back on the practice report; confirm the starter from news"))
                else:
                    flags.append(("RED", "first game back at QB: he started before missing the last game; confirm he plays from news"))
            elif len(mi):
                flags.append(("RED", "first game back: his recent team's numbers were without him, workload unknown"))
            else:
                flags.append(("RED", "missed the last game and is not on the injury report (healthy scratch?): role unresolved"))

    # 3. TEAM
    same = [x for x in R[(R.team == team) & (R.position == pos) & (R.player_id != pid)].itertuples()]
    ti = inj[inj.team == team]
    for x in same:
        xs = sn[(sn.team == team) & (sn.k == nk(x.player_display_name))].set_index("week").offense_pct.sort_index()
        xi = ti[ti.full_name == x.player_display_name]
        out = len(xi) and str(xi.iloc[0].report_status) in ("Out", "Doubtful")
        if len(xs) and xs.tail(3).mean() >= 0.5 and out:
            flags.append(("GREEN", f"teammate {x.player_display_name} ({x.role}) is {xi.iloc[0].report_status}: more work available"))
        practicing = len(xi) and "Participation" in str(xi.iloc[0].practice_status) and not out
        if len(xs) and team_weeks and team_weeks[-1] not in set(xs[xs > 0].index) and xs[xs > 0].mean() >= 0.5 and practicing:
            if pos == "QB":
                flags.append(("RED", f"starting QB unresolved: {x.player_display_name} is back on the practice report; "
                                     "confirm the starter from news"))
            else:
                flags.append(("RED", f"teammate {x.player_display_name} ({x.role}) is back from missed games: less work"))
    ol_out = ti[ti.position.isin(OL) & (ti.report_status == "Out")].full_name.tolist()
    if len(ol_out) >= 2:
        msg = f"{len(ol_out)} offensive linemen out ({', '.join(ol_out)})"
        if pos == "TE":
            msg += ": tight ends may stay in to block (untested)"
        elif pos == "QB":
            msg += ": more pressure likely (untested)"
        flags.append(("NOTE", msg))

    # 4. DEFENSE vs this role, for each stat of his position
    for stat in STAT[pos]:
        dv = defense_vs_role(H, role, stat)
        if opp not in dv.index:
            continue
        r = dv.loc[opp]
        rows = dv.attrs["rows"]
        ex = rows[rows.opponent_team == opp].sort_values("own_avg", ascending=False).head(4)
        exs = "; ".join(f"{e.player_display_name} {e[stat]:.0f} vs {e.own_avg:.0f}" for _, e in ex.iterrows())
        lines.append(f"- **{opp} vs {role}s, {LABEL[stat]} (information only, NOT predictive):** {r['diff']:+.1f} vs "
                     f"their own average (#{int(r.rank_toughest)} toughest of {len(dv)}; {int(r.n)} games). {exs}.")
        # Not a flag: walk-forward 2026 weeks 5-12 (data/research/dossiers/def_vs_role_walkforward_wk05_12_2026_v1.csv)
        # found r = -0.10..+0.07 between this measure and players' next results; TE1s facing the
        # "toughest 5" did +5.8 yds vs their own average. It describes the past, it does not predict.

    # 5. SCHEME (opponent defense)
    if len(ftn):
        j = ftn.merge(pbp[["game_id", "play_id", "defteam", "pass_attempt", "rush_attempt"]],
                      left_on=["nflverse_game_id", "nflverse_play_id"], right_on=["game_id", "play_id"])
        pa = j[j.pass_attempt == 1].groupby("defteam").n_blitzers.apply(lambda s: (s > 0).mean()).sort_values(ascending=False)
        bx = j[j.rush_attempt == 1].groupby("defteam").n_defense_box.mean().sort_values(ascending=False)
        if opp in pa.index:
            lines.append(f"- **{opp} scheme:** blitzes {pa[opp]:.0%} of dropbacks (#{list(pa.index).index(opp) + 1} most of {len(pa)}); "
                         f"{bx.get(opp, np.nan):.1f} in the box on runs (#{list(bx.index).index(opp) + 1 if opp in bx.index else '-'} most).")

    # 6. HISTORY vs this opponent (2024-2026)
    hist = st[(st.player_id == pid) & (st.opponent_team == opp) & ~((st.season == SEASON) & (st.week >= week))]
    if len(hist):
        main = STAT[pos][0]
        avg = st[(st.player_id == pid) & (st.season >= 2025)][main].mean()
        lines.append(f"- **Vs {opp} before:** " + "; ".join(f"{h.season} wk{h.week} {h[main]:.0f} {LABEL[main]}" for _, h in hist.iterrows())
                     + f" (his 2025-26 average {avg:.0f}).")

    # 7. SCRIPT splits
    s2 = st[(st.player_id == pid) & (st.season >= 2025) & ~((st.season == SEASON) & (st.week >= week))]
    if len(s2):
        sc = sch.assign(home=sch.home_team.replace(CANON), away=sch.away_team.replace(CANON))
        mg = {}
        for r in sc.itertuples():
            mg[(r.season, r.week, r.home)] = r.home_score - r.away_score
            mg[(r.season, r.week, r.away)] = r.away_score - r.home_score
        s2 = s2.assign(m=[mg.get((r.season, r.week, CANON.get(r.team, r.team)), np.nan) for r in s2.itertuples()])
        b = pd.cut(s2.m, [-99, -7.5, 7.5, 99], labels=["lost by 8+", "within 7", "won by 8+"])
        main = STAT[pos][0]
        sp = s2.groupby(b, observed=True)[main].agg(["mean", "size"])
        lines.append("- **By game script (2025-26):** " + "; ".join(f"{k} {v['mean']:.0f} ({int(v['size'])}g)" for k, v in sp.iterrows()) + ".")

    # 8. MARKET
    if board is not None:
        bb = board[(board.player == name) & (board.side == "OVER")]
        if len(bb):
            lines.append("- **Market:** " + "; ".join(f"{LABEL.get(STAT_MAP.get(r.market, ''), r.market)} line {r.vegas_line:g}, model {r.model_proj:.1f}"
                                                         for r in bb.itertuples()) + ".")
    lines.append("- **Flags:** " + ("; ".join(f"**{k}** {m}" for k, m in flags) if flags else "none."))
    return "\n".join(lines), [dict(player=name, team=team, role=role, flag=k, detail=m) for k, m in flags]


STAT_MAP = {"rec_yards": "receiving_yards", "receptions": "receptions", "rush_yards": "rushing_yards", "pass_yards": "passing_yards"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--away")
    ap.add_argument("--home")
    ap.add_argument("--all", action="store_true", help="every game of the week (data loaded once)")
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--board")
    ap.add_argument("--min-snap", type=float, default=0.2)
    a = ap.parse_args()
    D = load(a.week)
    if a.all:
        sch = _pd(nfl.load_schedules(seasons=[SEASON]))
        games = [(g.away_team, g.home_team) for g in sch[(sch.week == a.week) & (sch.game_type == "REG")].itertuples()]
    else:
        games = [(a.away, a.home)]
    for away, home in games:
        a.away, a.home = away, home
        run_game(a, D)
    return 0


def run_game(a, D) -> None:
    board = None
    if a.board:
        board = pd.read_csv(a.board)
        board = board[board.book == "fanduel"]
    exp, why_not = expected_players(D, [a.away, a.home], set(board.player) if board is not None else set())
    # a real injury return: missed the team's last game, practicing this week, and a starter before
    inj, sn, cur = D["inj"], D["sn"], D["cur"]
    ret = set()
    for t in (a.away, a.home):
        last = cur[cur.team == t].week.max()
        for r in cur[(cur.team == t) & cur.player_id.isin(exp)].drop_duplicates("player_id").itertuples():
            on = inj[(inj.team == t) & (inj.full_name == r.player_display_name) & inj.practice_status.astype(str).str.contains("Participation")]
            snp = sn[(sn.team == t) & (sn.k == nk(r.player_display_name)) & (sn.offense_pct > 0)].offense_pct
            if len(on) and not ((cur.player_id == r.player_id) & (cur.week == last)).any() and len(snp) and snp.mean() >= 0.5:
                ret.add(r.player_id)
    R = roles(D["cur"], exp, ret)
    H = history_roles(D["cur"])
    md = [f"# Player dossiers: {a.away} @ {a.home}, {SEASON} week {a.week}",
          "", "Built only from games before this week. Information for the football read (rule 28); it decides nothing.", ""]
    allflags = []
    for team, opp in ((a.away, a.home), (a.home, a.away)):
        md.append(f"## {team} (vs {opp})")
        sn = D["sn"]
        recent = sn[(sn.team == team) & (sn.week >= D["cur"].week.max() - 4)].groupby("k").offense_pct.mean()
        keep = R[(R.team == team) & (R.player_display_name.map(nk).isin(recent[recent >= a.min_snap].index) | (R.position == "QB") & (R["rank"] == 1))]
        keep = keep.sort_values(["position", "rank"])
        for p in keep.itertuples():
            text, fl = dossier(p, D, R, H, opp, a.week, board)
            md += [text, ""]
            allflags += fl
        gone = [f"{n} ({w})" for n, w in why_not.items() if D["cur"][(D["cur"].player_display_name == n) & (D["cur"].team == team)].shape[0]]
        if gone:
            md += ["**Not expected to play:** " + "; ".join(gone) + ".", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"wk{a.week:02d}_{SEASON}_{a.away}_at_{a.home}"
    (OUT / f"{stem}_dossier_v1.md").write_text("\n".join(md))
    pd.DataFrame(allflags, columns=["player", "team", "role", "flag", "detail"]).to_csv(OUT / f"{stem}_flags_v1.csv", index=False)
    print(f"wrote {OUT / (stem + '_dossier_v1.md')} ({len(allflags)} flags)")


if __name__ == "__main__":
    raise SystemExit(main())
