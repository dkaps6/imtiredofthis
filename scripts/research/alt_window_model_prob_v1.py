#!/usr/bin/env python3
"""The operator's 'window' question (2026-12-02): the model is on the UNDER of a player's main line
(say 50), but an alt OVER well below (say 20) can still win when he lands in between (45). Can the
model find the window bets that pay?

1. For every graded FanDuel alt OVER, weeks 9-12, the model's own P(stat > rung): a gamma matched to
   the board's model_proj and model_sd (the same family scripts/research/build_slate_alt_legs_v1.py
   uses). Edge = that probability minus the price's breakeven.
2. The same after recalibration: isotonic fit of hit on model probability using ONLY earlier weeks,
   applied to the next week (weeks 10, 11, 12 out of sample).
Reports ROI by edge, split by the model's side on the main line.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma
from sklearn.isotonic import IsotonicRegression

OUT = Path("data/market_track_record/graded")


def main() -> int:
    pd.set_option("display.width", 220)
    A = pd.read_csv(OUT / "wk09_12_2026_alt_over_vs_model_side_v1.csv")
    sd = []
    for w in (9, 10, 11, 12):
        b = pd.read_csv(f"data/market_track_record/boards/2026_wk{w:02d}.csv", low_memory=False)
        b = b[b.book == "fanduel"]
        last = b.groupby("event_id").source_run_id.max()
        b = b[b.source_run_id == b.event_id.map(last)]
        sd.append(b.drop_duplicates(["player", "market"])[["player", "market", "model_sd"]].assign(week=w))
    A = A.merge(pd.concat(sd), on=["week", "player", "market"], how="left")
    ok = A.model_sd.gt(0) & A.proj.gt(0)
    A.loc[ok, "model_prob"] = gamma.sf(A.loc[ok, "line"], a=(A.loc[ok, "proj"] / A.loc[ok, "model_sd"]) ** 2,
                                       scale=A.loc[ok, "model_sd"] ** 2 / A.loc[ok, "proj"])
    A = A[A.model_prob.notna()].copy()
    A["edge"] = A.model_prob - A.be
    A.to_csv(OUT / "wk09_12_2026_alt_over_model_prob_v1.csv", index=False)

    def s(d):
        return pd.Series(dict(n=len(d), hit=d.hit.mean(), said=d.model_prob.mean(), breakeven=d.be.mean(), roi=d.pnl.mean()))
    eb = pd.cut(A.edge, [-1, -0.10, -0.05, 0, 0.05, 0.10, 0.20, 1])
    for side in ("UNDER", "OVER"):
        print(f"\n== raw model edge, model on the {side} of the main line"); print(A[A.pick == side].groupby(eb, observed=True).apply(s).round(3).to_string())
    w = A[(A.pick == "UNDER") & (A.edge > 0)]
    print("\n== model-UNDER players, positive raw edge, by week / position")
    print(w.groupby("week").apply(s).round(3).to_string()); print(w.groupby("pos").apply(s).round(3).to_string())

    out = []
    for test in (10, 11, 12):
        fit, tst = A[A.week < test], A[A.week == test].copy()
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(fit.model_prob, fit.hit)
        tst["cal"] = iso.predict(tst.model_prob)
        out.append(tst)
    T = pd.concat(out); T["cedge"] = T.cal - T.be
    T["pb"] = pd.cut(T.model_prob, [0, 0.3, 0.5, 0.7, 0.85, 0.95, 1])
    print("\n== calibration, out of sample"); print(T.groupby("pb", observed=True).agg(n=("hit", "size"), model_said=("model_prob", "mean"), calibrated=("cal", "mean"), actual=("hit", "mean")).round(3).to_string())
    for side in ("UNDER", "OVER"):
        x = T[(T.pick == side) & (T.cedge > 0)]
        print(f"   calibrated edge > 0, model on the {side}: n={len(x)} hit={x.hit.mean():.3f} roi={x.pnl.mean():+.3f} | by week {x.groupby('week').pnl.mean().round(3).to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
