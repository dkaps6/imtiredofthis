#!/usr/bin/env python3
"""Which of the model's main-line picks win, and can they be found before kickoff?

Filters were written down BEFORE any result was looked at (listed in FILTERS). Each is scored on
every week with an archived board (2026 weeks 1, 2, 6-12), FanDuel two-sided main lines, each
game's latest capture, one bet per player and stat, at the real price. A filter is only worth
anything if it is positive in most weeks AND in the held-out weeks 11-12, which no filter was
chosen on. Many filters on few weeks will produce some lucky ones; the week count and the holdout
are the guard.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import scripts.research.grade_week11_2026_v1 as G
import scripts.research.grade_week12_2026_v1 as W  # zero-touch grader rule

OUT = Path("data/market_track_record/graded")
POSG = {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}
WEEKS = [1, 2, 6, 7, 8, 9, 10, 11, 12]
HOLDOUT = [11, 12]


def week_rows(week: int) -> pd.DataFrame:
    G.WEEK = week
    G.ACT, G.SNAP, G.POS = G.actuals()
    b = pd.read_csv(f"data/market_track_record/boards/2026_wk{week:02d}.csv", low_memory=False)
    b = b[b.market.isin(list(G.STAT)) & b.vegas_odds.notna() & (b.book == "fanduel")].copy()
    last = b.groupby("event_id").source_run_id.max()
    b = b[b.source_run_id == b.event_id.map(last)]
    comps = ["mc_proj", "ml_proj", "state_proj", "ensemble_proj"]
    b[comps] = b[comps].fillna(-999.0)  # pivot_table drops NaN index rows; restore after
    idx = ["event_id", "player", "team", "market", "vegas_line", "model_proj"] + comps
    p = b.pivot_table(index=idx, columns="side", values="vegas_odds", aggfunc="first").reset_index()
    p[comps] = p[comps].replace(-999.0, np.nan)
    p = p.rename(columns={"OVER": "over_odds", "UNDER": "under_odds", "vegas_line": "line"}).dropna(subset=["over_odds", "under_odds", "model_proj"])
    p = p.drop_duplicates(["player", "market"])
    g = p.apply(lambda r: G.grade(r.player, r.market, "OVER", float(r.line)), axis=1, result_type="expand")
    p[["actual", "o_res", "snap"]] = g
    p = p[p.o_res.isin(["WIN", "LOSS"])].copy()
    p["o_win"] = (p.o_res == "WIN").astype(int)
    p["pick"] = np.where(p.model_proj > p.line, "OVER", "UNDER")
    p["win"] = np.where(p.pick == "OVER", p.o_win, 1 - p.o_win)
    price = np.where(p.pick == "OVER", p.over_odds, p.under_odds)
    p["pnl"] = np.where(p.win == 1, G.dec(price), -1.0)
    p["gap"] = (p.model_proj - p.line).abs() / p.line.where(p.line > 0)
    sgn = np.where(p.pick == "OVER", 1, -1)
    p["agree"] = sum((np.sign(p[c] - p.line) == sgn).astype(int) for c in ["mc_proj", "ml_proj", "state_proj", "ensemble_proj"])
    p["pos"] = p.player.map(lambda n: POSG.get(G.POS.get(G.key(n), ""), "?"))
    p["week"] = week
    return p


FILTERS = {
    "all model picks": lambda d: d.index == d.index,
    "model UNDER": lambda d: d.pick == "UNDER",
    "model OVER": lambda d: d.pick == "OVER",
    "all 4 components agree": lambda d: d.agree == 4,
    "all 4 agree + UNDER": lambda d: (d.agree == 4) & (d.pick == "UNDER"),
    "QB": lambda d: d.pos == "QB",
    "TE": lambda d: d.pos == "TE",
    "TE receptions": lambda d: (d.pos == "TE") & (d.market == "receptions"),
    "receptions": lambda d: d.market == "receptions",
    "gap >= 20%": lambda d: d.gap >= 0.20,
    "gap < 10%": lambda d: d.gap < 0.10,
    "UNDER + gap >= 20%": lambda d: (d.pick == "UNDER") & (d.gap >= 0.20),
    "RB rush_yards UNDER": lambda d: (d.pos == "RB") & (d.market == "rush_yards") & (d.pick == "UNDER"),
    "WR (control)": lambda d: d.pos == "WR",
}


def main() -> int:
    pd.set_option("display.width", 250)
    R = pd.concat([week_rows(w) for w in WEEKS], ignore_index=True)
    R.to_csv(OUT / "wk01_12_2026_mainline_filter_rows_v1.csv", index=False)
    rows = []
    for name, f in FILTERS.items():
        d = R[f(R)]
        wk = d.groupby("week").pnl.mean()
        sel, hold = d[~d.week.isin(HOLDOUT)], d[d.week.isin(HOLDOUT)]
        rows.append(dict(filter=name, n=len(d), hit=d.win.mean(), roi=d.pnl.mean(),
                         weeks_positive=f"{int((wk > 0).sum())}/{len(wk)}",
                         roi_weeks_1_10=sel.pnl.mean(), n_1_10=len(sel), roi_holdout_11_12=hold.pnl.mean(), n_holdout=len(hold),
                         **{f"w{w}": wk.get(w, np.nan) for w in WEEKS}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "wk01_12_2026_mainline_filter_scan_v1.csv", index=False)
    print(T[["filter", "n", "hit", "roi", "weeks_positive", "roi_weeks_1_10", "roi_holdout_11_12", "n_holdout"]].round(3).to_string(index=False))
    print("\nROI by week:")
    print(T[["filter"] + [f"w{w}" for w in WEEKS]].round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
