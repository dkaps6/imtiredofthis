#!/usr/bin/env python3
"""ALT_WINDOW_FLOOR_FOOTBALL_PREREGISTRATION_V1.md, as frozen on 2026-12-02.

Scores the pre-declared layers (FLOOR = math; ROLE and SCRIPT = football; MODEL = rule 25) on
every graded FanDuel alt OVER, 2026 weeks 9-12. Floor and role use only weeks before the bet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

import scripts.research.grade_week11_2026_v1 as G

OUT = Path("data/market_track_record/graded")
STAT = {"rec_yards": "receiving_yards", "receptions": "receptions", "rush_yards": "rushing_yards",
        "pass_yards": "passing_yards", "rush_rec_yards": "rush_rec_yards"}
CANON = {"LA": "LAR", "LAR": "LAR"}
FLOOR_MIN_GAMES, FLOOR_RATE, FLOOR_LAST5 = 5, 0.80, 4
ROLE_SNAP, ROLE_DROP = 0.50, 0.85
OFF = {"QB", "RB", "FB", "WR", "TE"}


def _pd(x):
    return x.to_pandas() if hasattr(x, "to_pandas") else x


def history() -> tuple[pd.DataFrame, pd.DataFrame]:
    st = _pd(nfl.load_player_stats(seasons=[2026]))
    # Offensive positions only: defensive namesakes (Byron Murphy CB/DT) collide on the name key.
    st = st[(st.season_type == "REG") & st.position.isin(OFF)].copy()
    for c in ["receiving_yards", "receptions", "rushing_yards", "passing_yards"]:
        st[c] = st[c].fillna(0)
    st["rush_rec_yards"] = st.rushing_yards + st.receiving_yards
    st["k"] = st.player_display_name.map(G.key)
    sn = _pd(nfl.load_snap_counts(seasons=[2026]))
    sn = sn[(sn.game_type == "REG") & sn.position.isin(OFF)].copy()
    sn["k"] = sn.player.map(G.key)
    sn = sn.groupby(["k", "week"], as_index=False).offense_pct.max()
    return st, sn


def spreads() -> dict:
    teams = _pd(nfl.load_teams())
    full = {n: CANON.get(a, a) for n, a in zip(teams.team_name, teams.team_abbr)}
    out = {}
    for f in sorted(Path("data/market_track_record/game_odds").glob("2026_wk*.csv")):
        g = pd.read_csv(f)
        g = g[(g.market == "spreads") & (g.book == "fanduel")]
        for r in g.itertuples():
            ab = full.get(r.name)
            if ab is not None:
                out[(r.event_id, ab)] = float(r.point)  # latest file wins for an event
    return out


def layers(A: pd.DataFrame, st: pd.DataFrame, sn: pd.DataFrame, spr: dict) -> pd.DataFrame:
    rows = []
    for r in A.itertuples():
        k, w = G.key(r.player), int(r.week)
        snaps = sn[(sn.k == k) & (sn.week < w) & (sn.offense_pct > 0)].sort_values("week")
        logs = st[(st.k == k) & (st.week < w)].set_index("week")[STAT[r.market]]
        weeks = sorted(set(snaps.week) | set(logs.index))
        vals = np.array([float(logs.get(x, 0.0)) for x in weeks])
        n = len(vals)
        rate = float((vals > r.line).mean()) if n else np.nan
        last5 = int((vals[-5:] > r.line).sum()) if n else 0
        floor = (n >= FLOOR_MIN_GAMES) and rate >= FLOOR_RATE and last5 >= FLOOR_LAST5
        sp = snaps.offense_pct.to_numpy()
        if r.pos == "QB":
            role = len(sp) >= 1
        elif len(sp) >= 4:
            role = sp[-3:].mean() >= ROLE_SNAP and sp[-1] >= ROLE_DROP * sp[-4:-1].mean()
        elif len(sp) >= 1:
            role = sp[-3:].mean() >= ROLE_SNAP
        else:
            role = False
        team = CANON.get(r.team, r.team)
        s = spr.get((r.event_id, team), np.nan)
        if r.market == "rush_yards" and r.pos == "RB":
            script = (not np.isnan(s)) and s <= 1.5
        elif r.market in ("receptions", "rec_yards"):
            script = (not np.isnan(s)) and s >= -3.0
        elif r.market == "pass_yards":
            script = (not np.isnan(s)) and s >= -6.5
        else:
            script = True
        rows.append(dict(own_n=n, own_rate=rate, own_last5=last5, FLOOR=floor, ROLE=bool(role),
                         spread=s, SCRIPT=bool(script)))
    return pd.concat([A.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def main() -> int:
    pd.set_option("display.width", 230)
    A = pd.read_csv(OUT / "wk09_12_2026_alt_over_vs_model_side_v1.csv")
    M = pd.read_csv(OUT / "wk09_12_2026_mainline_model_side_v1.csv")[["week", "player", "market", "event_id", "team"]]
    A = A.merge(M, on=["week", "player", "market"], how="left")
    st, sn = history()
    L = layers(A, st, sn, spreads())
    L["MODEL"] = L.pick == "OVER"
    L.to_csv(OUT / "wk09_12_2026_alt_window_layers_v1.csv", index=False)
    combos = {
        "A every alt over": L.index == L.index,
        "B FLOOR": L.FLOOR,
        "C FLOOR+ROLE": L.FLOOR & L.ROLE,
        "D FLOOR+ROLE+SCRIPT": L.FLOOR & L.ROLE & L.SCRIPT,
        "E D, conflict (window)": L.FLOOR & L.ROLE & L.SCRIPT & ~L.MODEL,
        "F D, agreeing": L.FLOOR & L.ROLE & L.SCRIPT & L.MODEL,
        "G FLOOR alone, conflict": L.FLOOR & ~L.MODEL,
    }
    band = L.price_american.between(-400, -150)
    rows = []
    for name, m in combos.items():
        d = L[m]
        wk = d.groupby("week").pnl.mean()
        b = d[band[m]]
        rows.append(dict(combo=name, n=len(d), hit=d.hit.mean(), breakeven=d.be.mean(), roi=d.pnl.mean(),
                         weeks_positive=f"{int((wk > 0).sum())}/{len(wk)}", band_n=len(b), band_roi=b.pnl.mean(),
                         **{f"w{w}": wk.get(w, np.nan) for w in (9, 10, 11, 12)}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "wk09_12_2026_alt_window_scan_v1.csv", index=False)
    print(T.round(3).to_string(index=False))
    e = L[combos["E D, conflict (window)"]]
    wk = e.groupby("week").pnl.mean()
    passed = (len(e) >= 40) and (e.pnl.mean() > 0) and ((wk > 0).sum() >= 3)
    print(f"\nPREREGISTERED BAR for E (window): n>=40, ROI>0, positive in >=3 of 4 weeks -> {'PASS (forward test next)' if passed else 'FAIL (exception stays closed)'}")
    for col in ("pos", "market"):
        print(f"\nE by {col}:"); print(e.groupby(col).agg(n=("hit", "size"), hit=("hit", "mean"), roi=("pnl", "mean")).round(3).to_string())
    posthoc(L)
    return 0


def posthoc(L: pd.DataFrame) -> None:
    """Diagnostics added after the run. NOT part of the preregistered bar; nothing here re-tunes a layer."""
    agg = dict(n=("hit", "size"), hit=("hit", "mean"), be=("be", "mean"), roi=("pnl", "mean"))
    rows = []
    D = L.FLOOR & L.ROLE & L.SCRIPT
    for name, m in (("E window, one rung per player-game", D & ~L.MODEL), ("F agreeing, one rung per player-game", D & L.MODEL)):
        g = L[m].sort_values("line").groupby(["week", "player", "market"]).tail(1)  # highest rung that passed
        wk = g.groupby("week").pnl.mean()
        rows.append(dict(view=name, n=len(g), hit=g.hit.mean(), be=g.be.mean(), roi=g.pnl.mean(),
                         weeks_positive=f"{int((wk > 0).sum())}/{len(wk)}"))
    print("\n== POST-HOC (not the bar): one bet per player-game, rungs on one player-game are not independent")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    C = L[L.FLOOR & L.ROLE]
    print("\n== POST-HOC: what the SCRIPT layer kept (True) and removed (False), FLOOR+ROLE rows")
    print(C.groupby(["market", "SCRIPT"]).agg(**agg).round(3).to_string())
    B = L[L.FLOOR].assign(price=pd.cut(L.price_american, [-5000, -1000, -600, -400, -150, 1000]))
    print("\n== POST-HOC: FLOOR rows by price (does the book already price the floor?)")
    print(B.groupby("price", observed=True).agg(**agg).round(3).to_string())


if __name__ == "__main__":
    raise SystemExit(main())
