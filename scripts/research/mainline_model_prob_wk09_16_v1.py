#!/usr/bin/env python3
"""The model's PROBABILITIES on FanDuel main lines, weeks 9-16 2026: calibration, +EV bets, baselines.

Reads the graded rows written by mainline_model_side_wk09_16_v1 (same games, same results, same
void/push handling) and joins the model's fair_prob for the OVER from the same archived capture
(fanduel, latest source_run_id per event). The model's side by number (model_proj vs line) and
by probability (fair_prob vs 0.5) disagree on a sizable share of rows because the simulated
distributions are skewed, so both are reported.

  1. CALIBRATION: when the model gives its side X%, how often did that side win?
  2. +EV BY THE MODEL: only the bets where the model's probability beats the price's breakeven,
     by how much it says it beats it.
  3. BASELINES on the same rows: every OVER, every UNDER, and a random side (their average).

Writes data/market_track_record/graded/wk09_16_2026_mainline_model_prob_summary_v1.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

G = Path("data/market_track_record/graded")


def dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, a / 100.0, 100.0 / (-a))


def be(a):
    a = np.asarray(a, dtype=float)
    return np.where(a < 0, -a / (-a + 100), 100 / (a + 100))


def over_probs(week: int) -> pd.DataFrame:
    b = pd.read_csv(f"data/market_track_record/boards/2026_wk{week:02d}.csv", low_memory=False)
    b = b[(b.book == "fanduel") & b.vegas_odds.notna() & (b.side == "OVER")].copy()
    last = b.groupby("event_id").source_run_id.max()
    b = b[b.source_run_id == b.event_id.map(last)]
    return (b[["event_id", "player", "market", "vegas_line", "fair_prob"]]
            .rename(columns={"vegas_line": "line", "fair_prob": "p_over"})
            .drop_duplicates(["event_id", "player", "market", "line"]).assign(week=week))


def roi_row(name, n, win, pnl, p=None, bev=None):
    return dict(view=name, n=int(n), hit=float(win.mean()) if n else np.nan,
                breakeven=float(bev.mean()) if bev is not None and n else np.nan,
                model_p=float(p.mean()) if p is not None and n else np.nan,
                roi=float(pnl.mean()) if n else np.nan, units=float(pnl.sum()))


def main() -> int:
    R = pd.read_csv(G / "wk09_16_2026_mainline_model_side_v1.csv")
    P = pd.concat([over_probs(w) for w in sorted(R.week.unique())], ignore_index=True)
    R = R.merge(P, on=["week", "event_id", "player", "market", "line"], how="left")
    print(f"rows {len(R)}, with model probability {R.p_over.notna().sum()}")
    R = R[R.p_over.notna()].copy()
    R["u_win"] = 1 - R.o_win
    R["u_pnl"] = np.where(R.u_win == 1, dec(R.under_odds), -1.0)
    R["ppick"] = np.where(R.p_over >= 0.5, "OVER", "UNDER")
    R["p_side"] = np.where(R.ppick == "OVER", R.p_over, 1 - R.p_over)
    R["pwin"] = np.where(R.ppick == "OVER", R.o_win, R.u_win)
    R["ppnl"] = np.where(R.ppick == "OVER", R.o_pnl, R.u_pnl)
    R["pbe"] = np.where(R.ppick == "OVER", be(R.over_odds), be(R.under_odds))
    R["pedge"] = R.p_side - R.pbe
    rows = []
    for per, d in [("wk 9-16", R), ("wk 9-12", R[R.week <= 12]), ("wk 13-16", R[R.week >= 13])]:
        rows.append(dict(section="baseline", period=per, **roi_row("every OVER", len(d), d.o_win, d.o_pnl, bev=be(d.over_odds))))
        rows.append(dict(section="baseline", period=per, **roi_row("every UNDER", len(d), d.u_win, d.u_pnl, bev=be(d.under_odds))))
        rnd = (d.o_pnl + d.u_pnl) / 2
        rows.append(dict(section="baseline", period=per, **roi_row("random side (avg of both)", len(d), (d.o_win + d.u_win) / 2, rnd)))
        rows.append(dict(section="model", period=per, **roi_row("model side by NUMBER", len(d), d.pick_win, d.pick_pnl, bev=d.pick_be)))
        rows.append(dict(section="model", period=per, **roi_row("model side by PROBABILITY", len(d), d.pwin, d.ppnl, d.p_side, d.pbe)))
        ev = d[d.pedge > 0]
        rows.append(dict(section="model", period=per, **roi_row("model +EV only (prob beats price)", len(ev), ev.pwin, ev.ppnl, ev.p_side, ev.pbe)))
        for lo, hi in [(0, .05), (.05, .10), (.10, .20), (.20, 1.0)]:
            e = d[(d.pedge > lo) & (d.pedge <= hi)]
            rows.append(dict(section="+EV by model edge", period=per,
                             **roi_row(f"edge {int(lo*100)}-{int(hi*100)} pts", len(e), e.pwin, e.ppnl, e.p_side, e.pbe)))
        for lo, hi in [(.5, .55), (.55, .6), (.6, .65), (.65, .7), (.7, .8), (.8, 1.01)]:
            c = d[(d.p_side >= lo) & (d.p_side < hi)]
            rows.append(dict(section="calibration", period=per,
                             **roi_row(f"model says {int(lo*100)}-{min(int(hi*100), 100)}%", len(c), c.pwin, c.ppnl, c.p_side, c.pbe)))
    S = pd.DataFrame(rows)
    S.to_csv(G / "wk09_16_2026_mainline_model_prob_summary_v1.csv", index=False)
    pd.set_option("display.width", 200)
    for sec in S.section.unique():
        print(f"\n== {sec}"); print(S[S.section == sec].drop(columns="section").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
