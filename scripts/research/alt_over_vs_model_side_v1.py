#!/usr/bin/env python3
"""The operator's conflict question (2026-12-02): when the model is on the UNDER of a player's
main line, does taking that player's alt OVER lose?

Every graded FanDuel alt OVER, weeks 9-12 2026, joined to the model's side on the same player's
FanDuel main line (from wk09_12_2026_mainline_model_side_v1.csv, the same capture). Reports ROI
by model side, overall, by cushion band, in the shortlist band, by week, and for QB rushing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/market_track_record/graded")
SRC = {9: ("w9_2026_alt_board_graded_complete_v1.csv", {"alt_threshold": "line", "offered_american": "price_american"}),
       10: ("w10_2026_alt_board_graded_complete_v1.csv", {}),
       11: ("w11_2026_alt_board_graded_v1.csv", {}),
       12: ("w12_2026_alt_board_graded_v1.csv", {})}


def s(d: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(n=len(d), hit=d.hit.mean(), breakeven=d.be.mean(), roi=d.pnl.mean()))


def main() -> int:
    pd.set_option("display.width", 220)
    M = pd.read_csv(OUT / "wk09_12_2026_mainline_model_side_v1.csv")
    M = M[["week", "player", "market", "pos", "line", "model_proj", "pick"]].rename(columns={"line": "main_line", "model_proj": "proj"})
    A = []
    for w, (f, ren) in SRC.items():
        a = pd.read_csv(OUT / f, low_memory=False).rename(columns=ren)
        a = a[(a.book.str.lower() == "fanduel") & (a.side.str.upper() == "OVER")]
        A.append(a[["player", "market", "line", "price_american", "hit", "pnl"]].assign(week=w))
    A = pd.concat(A, ignore_index=True).merge(M, on=["week", "player", "market"], how="inner")
    A["cushion"] = A.proj / A.line
    A["be"] = np.where(A.price_american < 0, -A.price_american / (-A.price_american + 100), 100 / (A.price_american + 100))
    A.to_csv(OUT / "wk09_12_2026_alt_over_vs_model_side_v1.csv", index=False)
    band = A.cushion.between(1.5, 3.0) & A.price_american.between(-400, -150)
    print("== all FanDuel alt overs, by the model's side on the main line"); print(A.groupby("pick").apply(s).round(3).to_string())
    print("\n== shortlist band"); print(A[band].groupby("pick").apply(s).round(3).to_string())
    print("\n== shortlist band ROI by week"); print(A[band].groupby(["week", "pick"]).pnl.mean().unstack().round(3).to_string())
    cb = pd.cut(A.cushion, [0, 1.0, 1.25, 1.5, 2.0, 3.0, 99])
    print("\n== by cushion band (ROI, n)"); print(A.groupby([cb, "pick"], observed=True).apply(s)[["n", "roi"]].round(3).unstack("pick").to_string())
    q = A[(A.pos == "QB") & (A.market == "rush_yards")]
    print("\n== QB rushing alt overs"); print(q.groupby("pick").apply(s).round(3).to_string())
    print(q[q.cushion.between(1.5, 3.0) & q.price_american.between(-400, -150)].groupby("pick").apply(s).round(3).to_string())
    print("\n== by position"); print(A.groupby(["pos", "pick"]).apply(s)[["n", "roi"]].round(3).unstack("pick").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
