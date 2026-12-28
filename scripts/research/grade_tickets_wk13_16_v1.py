#!/usr/bin/env python3
"""Every ticket and ranked play on record for weeks 13-16 2026, graded on final stats.

Three different things, kept apart because they answer different questions:

  PLACED    the one slip the operator is on record as having placed (week 14 Sunday screenshot,
            2026-12-13: 5 legs, $25, FanDuel payout $521.34). Placed slips for other weeks are not in
            the repo or the session; add them to PLACED when the operator supplies them.
  PROPOSED  multi-leg ticket cards that were written down before kickoff (tickets by tier):
            week 13 Thursday and Sunday (built by Claude, before the 2026-12-13 change of lead),
            week 14 TNF V2 and Sunday interim card (built by ChatGPT). Payout is the naive product
            of leg prices; FanDuel prices same-game parlays lower than that.
  RANKED    ChatGPT's final ranked plays as single legs, flat 1 unit each: week 14 Sunday + MNF,
            week 15 TNF / Saturday / Sunday / MNF (ranking_audit recovered boards), week 16 TNF top
            five (V23) and the week 16 Sunday updated research board (17 players, 11:50 ET prices).
            Week 16 Christmas and Saturday had several revised lists and no single final one on record;
            they are not graded here.

Grading: nflverse final stats via grade_week11_2026_v1 with the week-12 zero-touch rule (snaps but no
stat row = 0; no snaps = VOID, removed from a ticket as FanDuel does). "40+" means over 39.5.
Each leg's result is compared with the result recorded in the source file where one exists.

Writes data/market_track_record/graded/wk13_16_2026_tickets_and_ranked_plays_{legs,tickets,summary}_v1.csv.
Run from the repo root: python3 -m scripts.research.grade_tickets_wk13_16_v1
"""
from __future__ import annotations

import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.research.grade_week11_2026_v1 as G
import scripts.research.grade_week12_2026_v1 as W  # noqa: F401  installs the zero-touch rule on G

OUT = Path("data/market_track_record/graded")
CARDS = Path("data/research/cards")
MK = {"passing yards": "pass_yards", "receiving yards": "rec_yards", "rushing yards": "rush_yards",
      "receptions": "receptions", "pass": "pass_yards", "rec": "rec_yards", "rush": "rush_yards"}

PLACED = [  # operator's FanDuel slip, week 14 Sunday (screenshot in chat 2026-12-13 3:46 PM ET)
    ("Mason Taylor", "rec_yards", 14.5, np.nan), ("Bo Nix", "pass_yards", 199.5, np.nan),
    ("Cade Otton", "rec_yards", 24.5, -132), ("Anthony Richardson", "pass_yards", 171.5, 103),
    ("Drake London", "rec_yards", 49.5, -132)]
PLACED_STAKE, PLACED_PAYOUT = 25.0, 521.34


def main_file(path: str) -> pd.DataFrame:
    """A file from origin/main (ChatGPT's ranking_audit files live there)."""
    txt = subprocess.run(["git", "show", f"origin/main:{path}"], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(txt))


def thr_from(line: float) -> float:
    """'40' on a ranked board is the 40+ alternate (over 39.5); '20.5' is the line itself."""
    line = float(line)
    return line - 0.5 if line == int(line) else line


def dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, a / 100.0, 100.0 / np.abs(a))


def proposed() -> pd.DataFrame:
    src = [(13, "wk13 THU", "Claude", "wk13_2026_thu_kc_lar_card_v1.csv"),
           (13, "wk13 SUN", "Claude", "wk13_2026_sun_card_v2.csv"),
           (14, "wk14 TNF", "ChatGPT", "wk14_2026_tnf_gpt_conditional_shadow_v2.csv"),
           (14, "wk14 SUN", "ChatGPT", "wk14_2026_sun_gpt_interim_card_for_validator_v1.csv")]
    out = []
    for wk, slate, who, f in src:
        d = pd.read_csv(CARDS / f)
        out.append(d[["ticket", "player", "market", "side", "threshold", "price_american"]]
                   .assign(week=wk, slate=slate, built_by=who, kind="PROPOSED", source=str(CARDS / f)))
    return pd.concat(out, ignore_index=True)


def ranked() -> pd.DataFrame:
    out = []
    w14 = main_file("data/research/ranking_audit/2026_wk14_recovered_ranked_board_backtest.csv")
    out.append(pd.DataFrame(dict(week=14, slate="wk14 " + w14.window, rank=w14["rank"], player=w14.player,
                                 market=w14.market, side=w14.direction.str.upper(), threshold=w14.display_line.map(thr_from),
                                 price_american=w14.odds, recorded=w14.result.map({"W": "WIN", "L": "LOSS"}),
                                 source="origin/main data/research/ranking_audit/2026_wk14_recovered_ranked_board_backtest.csv")))
    w15 = main_file("data/research/ranking_audit/2026_wk15_recovered_ranked_board_backtest.csv")
    out.append(pd.DataFrame(dict(week=15, slate="wk15 " + w15.sl, rank=w15["rank"], player=w15.player,
                                 market=w15.market, side=w15.direction.str.upper(), threshold=w15.line.map(thr_from),
                                 price_american=w15.odds, recorded=w15.result.map({"W": "WIN", "L": "LOSS"}),
                                 source="origin/main data/research/ranking_audit/2026_wk15_recovered_ranked_board_backtest.csv")))
    t16 = main_file("data/research/ranking_audit/2026_wk16_tnf_alt_grade_v23.csv")
    t16 = t16[t16["rank"].notna()].sort_values("rank")
    out.append(pd.DataFrame(dict(week=16, slate="wk16 TNF", rank=t16["rank"], player=t16.player,
                                 market=t16.market.str.lower().map(MK), side="OVER", threshold=t16.line.astype(float),
                                 price_american=t16.price, recorded=t16.outcome.map({"HIT": "WIN", "MISS": "LOSS"}),
                                 source="origin/main data/research/ranking_audit/2026_wk16_tnf_alt_grade_v23.csv")))
    src = Path("data/research/cards/print/build_sun_wk16_research_board_v1.py").read_text()
    i = src.index("P = ["); ns: dict = {}
    exec(src[i:src.index("\n]", i) + 2], ns)  # the 17-row board exactly as formatted for the operator
    rows = []
    for r, p in enumerate(ns["P"], 1):
        m = re.match(r"(O)?([\d.]+)(\+)? (pass|rec|rush) yds", p["ex"])
        thr = float(m.group(2)) - 0.5 if m.group(3) else float(m.group(2))
        rows.append(dict(week=16, slate="wk16 SUN", rank=r, player=p["n"], market=MK[m.group(4)], side="OVER",
                         threshold=thr, price_american=p["od"], recorded=np.nan, evidence_class=p["c"],
                         source="data/research/cards/print/build_sun_wk16_research_board_v1.py"))
    out.append(pd.DataFrame(rows))
    return pd.concat(out, ignore_index=True).assign(built_by="ChatGPT", kind="RANKED", ticket="single")


def grade(legs: pd.DataFrame) -> pd.DataFrame:
    res = []
    for wk, g in legs.groupby("week"):
        G.WEEK = int(wk)
        G.ACT, G.SNAP, G.POS = G.actuals()
        r = g.apply(lambda x: G.grade(x.player, x.market, x.side, float(x.threshold)), axis=1, result_type="expand")
        res.append(g.assign(actual=r[0], result=r[1], snap_pct=r[2]))
    L = pd.concat(res).sort_index()
    L["pnl_1u"] = np.select([L.result == "WIN", L.result == "LOSS"], [dec(L.price_american), -1.0], 0.0)
    return L


def main() -> int:
    pd.set_option("display.width", 220)
    placed = pd.DataFrame([dict(ticket="PLACED $25", player=p, market=m, side="OVER", threshold=t, price_american=o)
                           for p, m, t, o in PLACED]).assign(week=14, slate="wk14 SUN", built_by="operator",
                                                             kind="PLACED", source="operator screenshot 2026-12-13")
    L = grade(pd.concat([placed, proposed(), ranked()], ignore_index=True))
    L.to_csv(OUT / "wk13_16_2026_tickets_and_ranked_plays_legs_v1.csv", index=False)

    chk = L[L.recorded.notna() & L.result.isin(["WIN", "LOSS"])]
    bad = chk[chk.recorded != chk.result]
    print(f"leg results vs the source file's own grade: {len(chk) - len(bad)} of {len(chk)} agree")
    if len(bad):
        print(bad[["slate", "player", "market", "threshold", "actual", "result", "recorded"]].to_string(index=False))

    T = []
    for (kind, slate, who, tk), g in L[L.kind != "RANKED"].groupby(["kind", "slate", "built_by", "ticket"], sort=False):
        live = g[~g.result.isin(["VOID", "PUSH"])]
        won = bool(len(live)) and (live.result == "WIN").all()
        x = float(np.prod(1 + dec(live.price_american))) if live.price_american.notna().all() else np.nan
        if kind == "PLACED":
            x = PLACED_PAYOUT / PLACED_STAKE
        T.append(dict(kind=kind, slate=slate, built_by=who, ticket=tk, legs=len(g), legs_won=int((g.result == "WIN").sum()),
                      void=int(g.result.isin(["VOID", "PUSH"]).sum()), result="WON" if won else "LOST",
                      payout_x=round(x, 2), return_per_1=round((x if won else 0) - 1, 2),
                      missed="; ".join(f"{p} {'U' if s == 'UNDER' else ''}{t:g}{'+' if s == 'OVER' else ''} {m} ({a:g})"
                                       for p, m, t, s, a, r in zip(g.player, g.market, g.threshold, g.side, g.actual, g.result)
                                       if r == "LOSS")))
    T = pd.DataFrame(T)
    T.to_csv(OUT / "wk13_16_2026_tickets_and_ranked_plays_tickets_v1.csv", index=False)
    print("\n== tickets"); print(T.to_string(index=False))

    R = L[L.kind == "RANKED"]
    def s(d):
        v = d[d.result.isin(["WIN", "LOSS"])]
        return pd.Series(dict(plays=len(d), won=int((v.result == "WIN").sum()), lost=int((v.result == "LOSS").sum()),
                              void=int((~d.result.isin(["WIN", "LOSS"])).sum()), hit=(v.result == "WIN").mean(),
                              breakeven=np.mean(np.where(v.price_american < 0, -v.price_american / (-v.price_american + 100),
                                                         100 / (v.price_american + 100))),
                              units=v.pnl_1u.sum(), roi=v.pnl_1u.mean()))
    S = pd.concat([R.groupby("slate", sort=False).apply(s).reset_index().rename(columns={"slate": "group"}).assign(by="slate"),
                   R.groupby("week").apply(s).reset_index().rename(columns={"week": "group"}).assign(by="week"),
                   R.assign(top=np.where(R["rank"] <= 5, "ranks 1-5", "ranks 6+")).groupby("top").apply(s).reset_index()
                    .rename(columns={"top": "group"}).assign(by="rank"),
                   s(R).to_frame().T.assign(group="ALL wk14-16", by="all")], ignore_index=True)
    S.to_csv(OUT / "wk13_16_2026_tickets_and_ranked_plays_summary_v1.csv", index=False)
    print("\n== ChatGPT ranked plays, single legs, 1 unit each"); print(S.round(3).to_string(index=False))
    w16 = R[R.slate == "wk16 SUN"][["rank", "player", "market", "threshold", "price_american", "evidence_class", "actual", "result"]]
    print("\n== week 16 Sunday research board"); print(w16.to_string(index=False))
    print(R[R.slate == "wk16 SUN"].groupby("evidence_class", sort=False).apply(s).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
