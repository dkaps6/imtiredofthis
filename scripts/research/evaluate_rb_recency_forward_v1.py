#!/usr/bin/env python3
"""Forward check of RB_CARRY_SHARE_RECENCY_V2 on weeks the preregistered test never saw.

The preregistered test (evaluate_rb_recency_end_to_end_v2.py, frozen) used 2026 weeks 4-10.
This runs the SAME code (run_season, score) on 2026 weeks 11-12 only, so the shipped fix gets an
out-of-sample read. Nothing in the frozen script is changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nflreadpy as nfl

import scripts.research.evaluate_rb_recency_end_to_end_v2 as E


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", default="11,12")
    ap.add_argument("--out", default="data/research/rb_recency_forward_wk11_12_v1.csv")
    a = ap.parse_args()
    weeks = [int(w) for w in a.weeks.split(",")]
    players = E._pd(nfl.load_players())[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    D = E.run_season(2026, weeks, players).dropna(subset=["team_carries"])
    for arm in ("c0", "c1u", "c1g"):
        D[f"proj_{arm}"] = D[f"share_{arm}"] * D.team_carries
    D["gid"] = D.season.astype(str) + "_" + D.week.astype(str) + "_" + D.team
    rng = np.random.default_rng(20261202)
    R = pd.DataFrame([r for arm in ("c1u", "c1g") for r in E.score(D, arm, rng).values()])
    per_week = []
    for w, x in D.groupby("week"):
        e0 = (x.carries - x.proj_c0).abs().mean(); e1 = (x.carries - x.proj_c1g).abs().mean()
        per_week.append(dict(week=w, n=len(x), mae_c0=e0, mae_c1g=e1, gain=e0 - e1,
                             rows_changed=int((x.proj_c1g - x.proj_c0).abs().gt(1e-9).sum())))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(a.out.replace(".csv", "_rows.csv"), index=False)
    R.to_csv(a.out, index=False)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    print(pd.DataFrame(per_week).round(3).to_string(index=False))
    print(D.groupby(["week", "status_c1g"]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
