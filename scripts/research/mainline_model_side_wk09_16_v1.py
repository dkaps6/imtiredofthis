#!/usr/bin/env python3
"""The model on FanDuel main lines, weeks 9-16 2026: one method, every week, graded on final stats.

Extends scripts/research/mainline_model_side_wk09_12_v1.py (its week_rows() is reused unchanged:
each game's LATEST archived capture, two-sided FanDuel main lines, one bet per player and stat,
model side = OVER if model_proj > line else UNDER, a player who took snaps but has no stat row
graded at 0, a player with no snaps VOID and dropped, an exact landing on the line a PUSH and
dropped). Week 16 is graded on the final stats of every game on the boards (NYG @ DET, Monday,
was never on a board).

Adds two questions the weeks 9-12 file did not ask:
  1. ACCURACY: is the model's number closer to the final result than FanDuel's line?
     (mean absolute error of each, and the share of rows where the model was closer)
  2. DISAGREEMENT SIZE: when the model disagrees with the line by more, does its side win more?

Writes data/market_track_record/graded/wk09_16_2026_mainline_model_side_v1.csv (rows) and
..._summary_v1.csv. Run from the repo root: python3 -m scripts.research.mainline_model_side_wk09_16_v1
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import scripts.research.mainline_model_side_wk09_12_v1 as V1

OUT = Path("data/market_track_record/graded")
WEEKS = tuple(range(9, 17))
_cards = V1.card_players
V1.card_players = lambda w: _cards(w) if w <= 12 else pd.DataFrame(columns=["player", "market"])


def gap_bucket(r) -> str:
    g = abs(r.model_proj - r.line) / max(abs(r.line), 0.5)
    return "a <10%" if g < 0.10 else "b 10-25%" if g < 0.25 else "c 25-50%" if g < 0.50 else "d 50%+"


def s(d: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(n=len(d), hit=d.pick_win.mean(), breakeven=d.pick_be.mean(), roi=d.pick_pnl.mean(),
                          units=d.pick_pnl.sum(), mae_model=d.err_model.abs().mean(),
                          mae_line=d.err_line.abs().mean(), model_closer=d.model_closer.mean(),
                          bias_model=d.err_model.mean(), bias_line=d.err_line.mean()))


def main() -> int:
    pd.set_option("display.width", 240)
    R = pd.concat([V1.week_rows(w) for w in WEEKS], ignore_index=True)
    R["err_model"] = R.model_proj - R.actual
    R["err_line"] = R.line - R.actual
    R["model_closer"] = (R.err_model.abs() < R.err_line.abs()).astype(float)
    R.loc[R.err_model.abs() == R.err_line.abs(), "model_closer"] = 0.5
    R["period"] = np.where(R.week <= 12, "wk 9-12", "wk 13-16")
    R["gap"] = R.apply(gap_bucket, axis=1)
    R.to_csv(OUT / "wk09_16_2026_mainline_model_side_v1.csv", index=False)
    tabs = []
    for by in ["period", "week", "market", "pos", "pick", "gap"]:
        t = R.groupby(by).apply(s).reset_index().rename(columns={by: "group"}); t.insert(0, "by", by); tabs.append(t)
    for by2 in ["market", "pick", "gap"]:
        t = R.groupby(["period", by2]).apply(s).reset_index()
        t["group"] = t.period + " " + t[by2]; t["by"] = f"period x {by2}"
        tabs.append(t[["by", "group", *s(R).index]])
    a = s(R).to_frame().T; a.insert(0, "group", "ALL 9-16"); a.insert(0, "by", "all"); tabs.append(a)
    S = pd.concat(tabs, ignore_index=True)
    S.to_csv(OUT / "wk09_16_2026_mainline_model_side_summary_v1.csv", index=False)
    for by in S.by.unique():
        print(f"\n== by {by}"); print(S[S.by == by].drop(columns="by").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
