#!/usr/bin/env python3
"""The model's side on FanDuel main lines, weeks 9-12 2026, one method for every week.

For each week: the archived board (data/market_track_record/boards/2026_wkNN.csv), each game's
LATEST capture only, two-sided FanDuel main lines, one bet per player and stat. The model's
side is OVER if model_proj > line, UNDER if below. Graded against that week's nflverse stats
with the week-12 grader rule (a player who took snaps but has no stat row is graded at 0).

Also: the same check restricted to the players on that week's own cards (Claude-built cards;
the operator's own MNF entries excluded), with the main-line OVER alongside, because the cards
bet alt OVERS.

Writes data/market_track_record/graded/wk09_12_2026_mainline_model_side_v1.csv (rows) and
..._summary_v1.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import scripts.research.grade_week11_2026_v1 as G
import scripts.research.grade_week12_2026_v1 as W  # installs the zero-touch grader rule on G

OUT = Path("data/market_track_record/graded")
POSG = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}


def card_players(week: int) -> pd.DataFrame:
    if week == 9:
        c = pd.read_csv("data/research/alt_parlay_tickets_2026_wk09_v2.csv")[["player", "market"]]
    elif week == 10:
        c = pd.read_csv(OUT / "w10_2026_card_legs_graded_v1.csv")[["player", "market"]]
    elif week == 11:
        c = pd.read_csv(OUT / "w11_2026_card_legs_graded_v1.csv")
        c = c[c.ticket != "user"][["player", "market"]]
    else:
        c = pd.read_csv(OUT / "w12_2026_card_legs_graded_v1.csv")
        c = c[c.card.isin(["THU_CARD_V6", "SUN_CARD_V3", "WED_GB_LAR_V1 (skipped)"])][["player", "market"]]
    return c.drop_duplicates()


def week_rows(week: int) -> pd.DataFrame:
    G.WEEK = week
    G.ACT, G.SNAP, G.POS = G.actuals()
    b = pd.read_csv(f"data/market_track_record/boards/2026_wk{week:02d}.csv", low_memory=False)
    b = b[b.market.isin(list(G.STAT)) & b.vegas_odds.notna() & (b.book == "fanduel")].copy()
    if "source_run_id" in b:
        last = b.groupby("event_id").source_run_id.max()
        b = b[b.source_run_id == b.event_id.map(last)]
    p = b.pivot_table(index=["event_id", "player", "team", "market", "vegas_line", "model_proj"],
                      columns="side", values="vegas_odds", aggfunc="first").reset_index()
    p = p.rename(columns={"OVER": "over_odds", "UNDER": "under_odds", "vegas_line": "line"}).dropna(subset=["over_odds", "under_odds"])
    p = p.drop_duplicates(["player", "market"])
    g = p.apply(lambda r: G.grade(r.player, r.market, "OVER", float(r.line)), axis=1, result_type="expand")
    p[["actual", "o_res", "snap"]] = g
    p = p[p.o_res.isin(["WIN", "LOSS"])].copy()
    p["o_win"] = (p.o_res == "WIN").astype(int)
    p["pick"] = np.where(p.model_proj > p.line, "OVER", "UNDER")
    p["pick_win"] = np.where(p.pick == "OVER", p.o_win, 1 - p.o_win)
    price = np.where(p.pick == "OVER", p.over_odds, p.under_odds)
    p["pick_pnl"] = np.where(p.pick_win == 1, G.dec(price), -1.0)
    p["pick_be"] = np.where(price < 0, -price / (-price + 100), 100 / (price + 100))
    p["o_pnl"] = np.where(p.o_win == 1, G.dec(p.over_odds), -1.0)
    p["pos"] = p.player.map(lambda n: POSG.get(G.POS.get(G.key(n), ""), "?"))
    cp = card_players(week)
    p["on_card"] = p.set_index(["player", "market"]).index.isin(cp.set_index(["player", "market"]).index)
    p["week"] = week
    return p


def s(d: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(n=len(d), hit=d.pick_win.mean(), breakeven=d.pick_be.mean(), roi=d.pick_pnl.mean()))


def main() -> int:
    pd.set_option("display.width", 220)
    R = pd.concat([week_rows(w) for w in (9, 10, 11, 12)], ignore_index=True)
    R.to_csv(OUT / "wk09_12_2026_mainline_model_side_v1.csv", index=False)
    tabs = []
    for by in ["week", "market", "pos", "pick"]:
        t = R.groupby(by).apply(s).reset_index().rename(columns={by: "group"}); t.insert(0, "by", by); tabs.append(t)
    t = R.groupby(["week", "market"]).apply(s).reset_index(); t["by"] = "week x market"; t["group"] = t.week.astype(str) + " " + t.market
    tabs.append(t[["by", "group", "n", "hit", "breakeven", "roi"]])
    allrow = s(R).to_frame().T; allrow.insert(0, "group", "ALL 9-12"); allrow.insert(0, "by", "all"); tabs.append(allrow)
    S = pd.concat(tabs, ignore_index=True)
    S.to_csv(OUT / "wk09_12_2026_mainline_model_side_summary_v1.csv", index=False)
    for by in ["all", "week", "market", "pos", "pick", "week x market"]:
        print(f"\n== by {by}"); print(S[S.by == by].drop(columns="by").round(3).to_string(index=False))
    c = R[R.on_card]
    print("\n== players on our own cards, main lines only")
    for w, x in c.groupby("week"):
        print(f"   week {w}: {len(x):3d} player-stats | model side {int(x.pick_win.sum())}/{len(x)} = {x.pick_win.mean():.0%} roi {x.pick_pnl.mean():+.1%}"
              f" | model on the UNDER for {int((x.pick == 'UNDER').sum())} | main-line OVER {x.o_win.mean():.0%} roi {x.o_pnl.mean():+.1%}")
    print(f"   all  : {len(c):3d} player-stats | model side {c.pick_win.mean():.0%} roi {c.pick_pnl.mean():+.1%}"
          f" | model on the UNDER for {int((c.pick == 'UNDER').sum())} | main-line OVER {c.o_win.mean():.0%} roi {c.o_pnl.mean():+.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
