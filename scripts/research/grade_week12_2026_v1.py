#!/usr/bin/env python3
"""Week 12 2026 complete backtest: every card, the whole board, alt rungs, screens, line movement.

Same method as week 11 (scripts/research/grade_week11_2026_v1.py and _complete_v1.py) so the
weeks compare. Actuals: nflverse week-12 player stats; a leg is VOID if the player took no
offensive snap. The board is graded from each game's LATEST capture only (the archived board
is an upsert, so a few Wednesday rows survive for players absent from the later captures).

Writes data/market_track_record/graded/w12_2026_*.csv and prints the summaries used in
docs/research/WK12_2026_BACKTEST_V1.md.
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.research.grade_week11_2026_v1 as G

G.WEEK = 12
OUT = Path("data/market_track_record/graded")

_grade11 = G.grade


def grade(player, market, side, thr):
    """Week-11 grader, except a player who took offensive snaps but has no nflverse stat row
    (no touches at all) is graded at 0 instead of VOID. nflverse omits such players, so the
    week-11 rule turned zero-catch games into voids (e.g. Darnell Washington, 77% of snaps)."""
    v, res, s = _grade11(player, market, side, thr)
    if res == "VOID" and s > 0:
        v = 0.0
        win = v > thr if str(side).upper() == "OVER" else v < thr
        res = "WIN" if win else "LOSS"
    return v, res, s


G.grade = grade
POSG = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}
RUN_WED, RUN_THU, RUN_SUN = 45687281991, 45849141423, 46266674189
WED_BOARD_COMMIT = "8a179753"  # archive of the Wednesday re-gated board (all priced games)


def window(t) -> str:
    t = pd.Timestamp(t).tz_convert("America/New_York")
    d = t.dayofweek
    return {2: "WED", 3: "THU", 4: "FRI", 0: "MNF"}.get(d, "SNF" if (d == 6 and t.hour >= 20) else "SUN")


def latest_board() -> pd.DataFrame:
    b = pd.read_csv("data/market_track_record/boards/2026_wk12.csv", low_memory=False)
    b = b[b.market.isin(list(G.STAT)) & b.vegas_odds.notna()].copy()
    last = b.groupby("event_id").source_run_id.max()
    return b[b.source_run_id == b.event_id.map(last)].copy()


def kickoffs() -> dict:
    go = pd.concat([pd.read_csv(f) for f in sorted(Path("data/market_track_record/game_odds").glob("2026_wk12*.csv"))])
    return go.drop_duplicates("event_id").set_index("event_id").commence_time.to_dict()


def side_rows(b: pd.DataFrame, kick: dict) -> pd.DataFrame:
    g = b.apply(lambda r: G.grade(r.player, r.market, r.side, float(r.vegas_line)), axis=1, result_type="expand")
    b[["actual", "result", "snap"]] = g
    b = b[b.result.isin(["WIN", "LOSS"])].copy()
    b["win"] = (b.result == "WIN").astype(int)
    b["pnl"] = np.where(b.win == 1, G.dec(b.vegas_odds), -1.0)
    b["pos"] = b.player.map(lambda n: POSG.get(G.POS.get(G.key(n), ""), "?"))
    b["window"] = b.event_id.map(lambda e: window(kick[e]) if e in kick else "?")
    return b


def mainline(b: pd.DataFrame) -> pd.DataFrame:
    piv = b.pivot_table(index=["event_id", "window", "book", "player", "pos", "team", "market", "vegas_line", "model_proj", "actual"],
                        columns="side", values="vegas_odds", aggfunc="first").reset_index()
    piv = piv.rename(columns={"OVER": "over_odds", "UNDER": "under_odds", "vegas_line": "line"}).dropna(subset=["over_odds", "under_odds"])
    piv["o_win"] = (piv.actual > piv.line).astype(int); piv["u_win"] = 1 - piv.o_win
    piv["o_pnl"] = np.where(piv.o_win == 1, G.dec(piv.over_odds), -1.0); piv["u_pnl"] = np.where(piv.u_win == 1, G.dec(piv.under_odds), -1.0)
    piv["pick"] = np.where(piv.model_proj > piv.line, "OVER", "UNDER")
    piv["pick_win"] = np.where(piv.pick == "OVER", piv.o_win, piv.u_win); piv["pick_pnl"] = np.where(piv.pick == "OVER", piv.o_pnl, piv.u_pnl)
    return piv


def alt_rows(board: pd.DataFrame) -> pd.DataFrame:
    fs = [f for f in sorted(Path("data/market_track_record/alt_props").glob("2026_wk12*.csv")) if "edges" not in f.name]
    a = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    a = a[(a.book == "fanduel") & (a.side.str.upper() == "OVER")].copy()
    a["market"] = a.market.map(G.ALT_MK); a = a[a.market.notna()]
    last = a.groupby("event_id").fetched_at.max()
    a = a[a.fetched_at == a.event_id.map(last)]
    a = a.sort_values("price_american", ascending=False).drop_duplicates(["event_id", "player", "market", "line"])
    proj = board[board.book == "fanduel"].drop_duplicates(["event_id", "player", "market"]).set_index(["event_id", "player", "market"]).model_proj
    a["model_proj"] = [proj.get((e, p, m), np.nan) for e, p, m in zip(a.event_id, a.player, a.market)]
    g = a.apply(lambda r: G.grade(r.player, r.market, "OVER", float(r.line)), axis=1, result_type="expand")
    a[["actual", "result", "snap"]] = g
    a = a[a.result.isin(["WIN", "LOSS"])].copy()
    a["hit"] = (a.result == "WIN").astype(int); a["pnl"] = np.where(a.hit == 1, G.dec(a.price_american), -1.0)
    a["be"] = np.where(a.price_american < 0, -a.price_american / (-a.price_american + 100), 100 / (a.price_american + 100))
    a["cushion"] = a.model_proj / a.line
    a["pos"] = a.player.map(lambda n: POSG.get(G.POS.get(G.key(n), ""), "?"))
    return a


def cards() -> list[tuple[pd.DataFrame, str]]:
    fri = pd.DataFrame([  # Friday DEN @ PIT read, prices from the Wednesday FanDuel board; not played
        dict(ticket="FRI_READ", player="Pat Freiermuth", market="receptions", side="OVER", threshold=1.5, price_american=-280),
        dict(ticket="FRI_READ", player="Jaylen Warren", market="receptions", side="OVER", threshold=1.5, price_american=-350),
        dict(ticket="FRI_READ", player="Jonah Coleman", market="receptions", side="OVER", threshold=2.5, price_american=-245),
        dict(ticket="FRI_READ", player="Darnell Washington", market="receptions", side="OVER", threshold=1.5, price_american=-154)])
    return [(pd.read_csv("data/research/cards/wk12_2026_wed_gb_lar_card_v1.csv"), "WED_GB_LAR_V1 (skipped)"),
            (pd.read_csv("data/research/cards/wk12_2026_thu_card_v6.csv"), "THU_CARD_V6"),
            (fri, "FRI_DEN_PIT_READ (not played)"),
            (pd.read_csv("data/research/cards/wk12_2026_sun_card_v3.csv"), "SUN_CARD_V3")]


def rb_tracker() -> pd.DataFrame:
    p = Path("data/research/rb_under_tracker/ledger.csv")
    L = pd.read_csv(p)
    m = (L.week == 12) & (L.status == "OPEN")
    for i in L[m].index:
        v, res, s = G.grade(L.at[i, "player"], "rush_yards", "UNDER", float(L.at[i, "line"]))
        L.at[i, "status"] = "GRADED" if res in ("WIN", "LOSS", "PUSH") else res
        L.at[i, "actual"] = v; L.at[i, "result"] = res
        L.at[i, "units"] = float(G.dec(L.at[i, "under_price"])) if res == "WIN" else (-1.0 if res == "LOSS" else 0.0)
    L.to_csv(p, index=False)
    return L[L.week == 12]


def leg_type_record(a: pd.DataFrame) -> pd.DataFrame:
    """Extend the hand-built weeks 9-11 record exactly: n, hit, be and ROI combine as weighted means."""
    prev = pd.read_csv(OUT / "w9_w11_2026_leg_type_record_v1.csv")
    band = a[a.cushion.between(1.5, 3.0) & a.price_american.between(-400, -150)]
    w = band.groupby(["market", "pos"]).agg(n12=("hit", "size"), hit12=("hit", "mean"), be12=("be", "mean"), w12=("pnl", "mean")).reset_index()
    r = prev.merge(w, on=["market", "pos"], how="outer")
    for c in ["n", "n12"]:
        r[c] = r[c].fillna(0)
    tot = r.n + r.n12
    for c, c12 in [("hit", "hit12"), ("be", "be12"), ("roi", "w12")]:
        r[c] = (r[c].fillna(0) * r.n + r[c12].fillna(0) * r.n12) / tot.where(tot > 0)
    r["n"] = tot
    r["eligible_rule23"] = (r.n >= 10) & (r.roi > 0)
    return r[["market", "pos", "n", "hit", "be", "roi", "w9", "w10", "w11", "w12", "n12", "eligible_rule23"]].sort_values(["eligible_rule23", "roi"], ascending=[False, False])


def line_movement(sun_board: pd.DataFrame) -> pd.DataFrame:
    wed = pd.read_csv(io.StringIO(subprocess.check_output(["git", "show", f"{WED_BOARD_COMMIT}:data/market_track_record/boards/2026_wk12.csv"]).decode()), low_memory=False)
    wed = wed[wed.market.isin(list(G.STAT)) & (wed.source_run_id == RUN_WED)]
    wp = wed.pivot_table(index=["event_id", "book", "player", "market", "vegas_line", "model_proj"], columns="side", values="vegas_odds", aggfunc="first").reset_index()
    wp = wp.rename(columns={"vegas_line": "line_wed", "model_proj": "proj_wed", "OVER": "over_wed", "UNDER": "under_wed"}).dropna(subset=["over_wed", "under_wed"])
    later = sun_board[sun_board.source_run_id.isin([RUN_THU, RUN_SUN])].drop_duplicates(["event_id", "book", "player", "market"])
    m = wp.merge(later[["event_id", "book", "player", "market", "line", "actual"]], on=["event_id", "book", "player", "market"])
    m["pick_wed"] = np.where(m.proj_wed > m.line_wed, "OVER", "UNDER")
    m["move"] = m.line - m.line_wed
    m["toward"] = np.sign(m.move) == np.where(m.pick_wed == "OVER", 1, -1)
    m = m[m.actual != m.line_wed].copy()
    m["wed_win"] = np.where(m.pick_wed == "OVER", m.actual > m.line_wed, m.actual < m.line_wed).astype(int)
    m["wed_pnl"] = np.where(m.wed_win == 1, G.dec(np.where(m.pick_wed == "OVER", m.over_wed, m.under_wed)), -1.0)
    return m


def main() -> int:
    G.ACT, G.SNAP, G.POS = G.actuals()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 110)

    # ---- cards
    L, T = [], []
    for df, name in cards():
        l, t = G.grade_card(df, name); L.append(l); T.append(t)
    legs, tickets = pd.concat(L, ignore_index=True), pd.concat(T, ignore_index=True)
    legs.to_csv(OUT / "w12_2026_card_legs_graded_v1.csv", index=False); tickets.to_csv(OUT / "w12_2026_card_tickets_graded_v1.csv", index=False)
    print("== TICKETS"); print(tickets.to_string(index=False))
    u = legs.drop_duplicates(["card", "player", "market", "threshold"])
    print("\n== UNIQUE LEGS"); print(u[["card", "player", "market", "threshold", "price_american", "actual", "snap_pct", "result"]].to_string(index=False))

    # ---- RB-under tracker
    t = rb_tracker()
    print("\n== RB-UNDER TRACKER, week 12"); print(t[["player", "team", "opponent", "line", "actual", "result", "units"]].to_string(index=False))

    # ---- whole board (latest capture per game)
    kick = kickoffs()
    b = side_rows(latest_board(), kick)
    b.to_csv(OUT / "w12_2026_board_sides_graded_v1.csv", index=False)
    mlb = mainline(b); mlb.to_csv(OUT / "w12_2026_mainline_board_graded_v1.csv", index=False)
    print(f"\nCOVERAGE: {len(mlb)} main lines (over+under priced) | games {mlb.event_id.nunique()} | players {mlb.player.nunique()} | books {mlb.book.value_counts().to_dict()}")
    rows = []
    for mk, d in list(mlb.groupby("market")) + [("ALL", mlb)]:
        rows.append(dict(market=mk, n=len(d), over_hit=d.o_win.mean(), over_roi=d.o_pnl.mean(), under_hit=d.u_win.mean(), under_roi=d.u_pnl.mean(),
                         model_over_n=int((d.pick == "OVER").sum()), model_over_roi=d[d.pick == "OVER"].pick_pnl.mean(),
                         model_under_n=int((d.pick == "UNDER").sum()), model_under_roi=d[d.pick == "UNDER"].pick_pnl.mean()))
    print("\n== MAIN LINES, blind sides and model picks"); print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nmodel picks by window:"); print(mlb.groupby("window").agg(n=("pick_win", "size"), hit=("pick_win", "mean"), roi=("pick_pnl", "mean")).round(3).to_string())

    side = b[b.edge_pct > 0].copy(); side.to_csv(OUT / "w12_2026_prism_side_graded_v1.csv", index=False)
    print(f"\n== PRISM SIDE (edge_pct > 0): n={len(side)} hit={side.win.mean():.3f} roi={side.pnl.mean():+.3f} | every side: roi={b.pnl.mean():+.3f}")
    for by in ["book", "market", "pos", "side", "window"]:
        print(side.groupby(by).agg(bets=("win", "size"), hit=("win", "mean"), roi=("pnl", "mean")).round(3).to_string()); print()
    side["pb"] = pd.cut(side.fair_prob, [0, 0.5, 0.55, 0.6, 0.7, 0.8, 1.0])
    print("calibration:"); print(side.groupby("pb", observed=True).agg(bets=("win", "size"), stated=("fair_prob", "mean"), actual=("win", "mean"), roi=("pnl", "mean")).round(3).to_string())

    # ---- projection accuracy (one row per player-market, FanDuel)
    f = b[(b.book == "fanduel") & (b.side == "OVER")].drop_duplicates(["event_id", "player", "market"]).copy()
    for c in ["model_proj", "mc_proj", "ml_proj", "state_proj", "ensemble_proj"]:
        f[f"err_{c}"] = (f[c] - f.actual).abs()
    f["err_vegas"] = (f.vegas_line - f.actual).abs()
    f["closer"] = (f.err_model_proj < f.err_vegas).astype(int)
    f["right_side"] = (np.sign(f.model_proj - f.vegas_line) == np.sign(f.actual - f.vegas_line)).astype(int)
    A = []
    for (mk, p), d in list(f.groupby(["market", "pos"])) + [((mk, "ALL"), d) for mk, d in f.groupby("market")]:
        if len(d) >= 5:
            A.append(dict(market=mk, pos=p, n=len(d), prism_mae=d.err_model_proj.mean(), vegas_mae=d.err_vegas.mean(),
                          prism_bias=(d.model_proj - d.actual).mean(), vegas_bias=(d.vegas_line - d.actual).mean(),
                          closer_than_line=d.closer.mean(), right_side=d.right_side.mean()))
    A = pd.DataFrame(A).sort_values(["market", "pos"]); A.to_csv(OUT / "w12_2026_projection_accuracy_v1.csv", index=False)
    f.to_csv(OUT / "w12_2026_projection_rows_v1.csv", index=False)
    print("\n== PROJECTION ACCURACY vs FanDuel line"); print(A.round(2).to_string(index=False))
    f["miss"] = f.actual - f.model_proj
    cols = ["player", "pos", "team", "market", "model_proj", "vegas_line", "actual", "snap"]
    print("\nactual far ABOVE PRISM:"); print(f.sort_values("miss", ascending=False).head(10)[cols].round(1).to_string(index=False))
    print("\nactual far BELOW PRISM:"); print(f.sort_values("miss").head(10)[cols].round(1).to_string(index=False))

    # ---- alt rungs
    a = alt_rows(b); a.to_csv(OUT / "w12_2026_alt_board_graded_v1.csv", index=False)
    a["cb"] = pd.cut(a.cushion, [0, 1.0, 1.25, 1.5, 2.0, 3.0, 99], labels=["<1.0", "1.0-1.25", "1.25-1.5", "1.5-2.0", "2.0-3.0", ">3.0"])
    print(f"\n== ALT RUNGS (FanDuel overs, latest capture per game): n={len(a)}")
    print(a.groupby("cb", observed=True).agg(n=("hit", "size"), hit=("hit", "mean"), be=("be", "mean"), roi=("pnl", "mean")).round(3).to_string())
    band = a[a.cushion.between(1.5, 3.0) & a.price_american.between(-400, -150)]
    print(f"\nshortlist band (1.5-3.0x, -150..-400): n={len(band)} hit={band.hit.mean():.3f} be={band.be.mean():.3f} roi={band.pnl.mean():+.3f}")
    rec = leg_type_record(a); rec.to_csv(OUT / "w9_w12_2026_leg_type_record_v1.csv", index=False)
    print("\n== LEG-TYPE RECORD (rule 23), weeks 9-12"); print(rec.round(3).to_string(index=False))

    # ---- line movement Wednesday -> later capture
    m = line_movement(mlb.rename(columns={"line": "line"}).assign(source_run_id=mlb.event_id.map(b.drop_duplicates("event_id").set_index("event_id").source_run_id)))
    m.to_csv(OUT / "w12_2026_line_movement_graded_v1.csv", index=False)
    print("\n== LINE MOVEMENT: the model's Wednesday pick at Wednesday's line and price")
    for lab, d in [("moved toward the model", m[(m.move != 0) & m.toward]), ("moved away", m[(m.move != 0) & ~m.toward]),
                   ("did not move", m[m.move == 0]), ("all Wednesday picks", m)]:
        print(f"   {lab:24s} n={len(d):4d} hit={d.wed_win.mean():.3f} roi={d.wed_pnl.mean():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
