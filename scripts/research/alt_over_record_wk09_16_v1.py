#!/usr/bin/env python3
"""Every FanDuel alternate OVER rung, weeks 9-16 2026, graded on final stats.

Universe: the archived alt ladders (data/market_track_record/alt_props/2026_wkNN*.csv, excluding
*_edges), FanDuel, OVER, the five yardage/catch markets. Unlabelled partN files are copies of the
labelled captures and are de-duplicated. For each game only its LATEST capture (max fetched_at)
is kept, matching the main-line record (mainline_model_side_wk09_16_v1).

Two probabilities are graded, and they are different things:
  * model_prob: the FOOTBALL MODEL's P(stat > rung), from the board's model_proj and model_sd
    (gamma for yards, negative binomial / Poisson for receptions) -- the same family
    scripts/research/build_slate_alt_legs_v1.py attaches for the card edge check. Computed
    analytically here (the builder samples 100k draws; same distribution).
  * p_side: the EMPIRICAL CLEARANCE table from scripts/price_alt_line_offers_v1.py (rung as a
    fraction of the sportsbook main line -> historical clearance). Market-assisted, not the
    football model. Present only where the capture's *_edges file exists (joined on game, player,
    stat, rung and price); captures without one are reported as such in the coverage table.

Grading reuses the main-line rule (grade_week11_2026_v1 + the week-12 zero-touch rule): a player
who took snaps but has no stat row is graded at 0; no snaps = VOID, dropped.

Writes data/market_track_record/graded/wk09_16_2026_alt_over_graded_v1.csv and
wk09_16_2026_alt_over_summary_v1.csv. Run from the repo root:
python3 -m scripts.research.alt_over_record_wk09_16_v1
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, nbinom, poisson

import scripts.research.grade_week11_2026_v1 as G
import scripts.research.grade_week12_2026_v1 as W  # noqa: F401  installs the zero-touch rule on G

OUT = Path("data/market_track_record/graded")
AP = Path("data/market_track_record/alt_props")
MK = {"player_pass_yds_alternate": "pass_yards", "player_rush_yds_alternate": "rush_yards",
      "player_reception_yds_alternate": "rec_yards", "player_receptions_alternate": "receptions",
      "player_rush_reception_yds_alternate": "rush_rec_yards"}
WEEKS = tuple(range(9, 17))
PRICE_BANDS = [-100000, -500, -250, -150, 100, 200, 400, 1000, 100000]
PRICE_LABELS = ["a -500 or shorter", "b -499 to -251", "c -250 to -151", "d -150 to +99",
                "e +100 to +199", "f +200 to +399", "g +400 to +999", "h +1000 or longer"]


def dec(a):
    a = np.asarray(a, dtype=float)
    return np.where(a > 0, a / 100.0, 100.0 / (-a))


def be(a):
    a = np.asarray(a, dtype=float)
    return np.where(a < 0, -a / (-a + 100), 100 / (a + 100))


def attach_edges(raw: pd.DataFrame, week: int) -> pd.DataFrame:
    """Join the *_edges file of the same capture on (game, player, book, side, stat, rung, price).

    The edges file is the same rows re-sorted, so the capture it belongs to is the one with the
    same row count whose keys all match."""
    raw = raw.copy()
    raw["mk"] = raw.market.map(MK).fillna(raw.market)
    key = ["event_id", "player", "book", "side", "mk", "line", "price_american"]
    cands = glob.glob(str(AP / f"2026_wk{week:02d}*_edges.csv")) + \
        glob.glob(f"data/market_track_record/alt_edges/2026_wk{week:02d}*.csv")
    for f in cands:
        e = pd.read_csv(f, low_memory=False)
        if len(e) != len(raw):
            continue
        e = e.rename(columns={"market": "mk", "alt_threshold": "line", "offered_american": "price_american"})
        m = raw.merge(e[key + ["p_side", "p_side_conservative"]], on=key, how="left", indicator=True)
        if (m._merge == "both").all() and len(m) == len(raw):
            return m.drop(columns=["_merge", "mk"]).rename(columns={"p_side_conservative": "p_side_cons"})
    raw["p_side"] = np.nan; raw["p_side_cons"] = np.nan
    return raw.drop(columns="mk")


def week_alts(week: int) -> pd.DataFrame:
    parts = []
    for f in sorted(glob.glob(str(AP / f"2026_wk{week:02d}*.csv"))):
        if f.endswith("_edges.csv"):
            continue
        parts.append(attach_edges(pd.read_csv(f, low_memory=False), week).assign(src=Path(f).name))
    a = pd.concat(parts, ignore_index=True)
    a = a[(a.book == "fanduel") & (a.side.str.upper() == "OVER") & a.market.isin(MK)].copy()
    a["market"] = a.market.map(MK)
    last = a.groupby("event_id").fetched_at.max()
    a = a[a.fetched_at == a.event_id.map(last)]
    a = a.sort_values("p_side", na_position="last").drop_duplicates(["event_id", "player", "market", "line"])
    a["week"] = week
    return a


def board(week: int) -> pd.DataFrame:
    b = pd.read_csv(f"data/market_track_record/boards/2026_wk{week:02d}.csv", low_memory=False)
    b = b[(b.book == "fanduel") & b.vegas_odds.notna()]
    last = b.groupby("event_id").source_run_id.max()
    b = b[b.source_run_id == b.event_id.map(last)]
    b = b.drop_duplicates(["event_id", "player", "market"])
    b = b.assign(k=b.player.map(G.key))
    return b[["event_id", "k", "market", "team", "vegas_line", "model_proj", "model_sd"]]


def model_prob(proj, sd, thr, market):
    if not (proj > 0 and sd > 0):
        return np.nan
    if market == "receptions":
        var = max(sd * sd, proj + 1e-6)
        if var > proj * 1.02:
            r = proj * proj / (var - proj)
            return float(nbinom.sf(np.floor(thr), r, r / (r + proj)))
        return float(poisson.sf(np.floor(thr), proj))
    return float(gamma.sf(thr, a=(proj / sd) ** 2, scale=sd * sd / proj))


def grade_week(week: int) -> pd.DataFrame:
    G.WEEK = week
    G.ACT, G.SNAP, G.POS = G.actuals()
    a = week_alts(week)
    a["k"] = a.player.map(G.key)
    a = a.merge(board(week), on=["event_id", "k", "market"], how="left")
    g = a.apply(lambda r: G.grade(r.player, r.market, "OVER", float(r.line)), axis=1, result_type="expand")
    a[["actual", "res", "snap"]] = g
    a = a[a.res.isin(["WIN", "LOSS"])].copy()
    a["hit"] = (a.res == "WIN").astype(int)
    a["pnl"] = np.where(a.hit == 1, dec(a.price_american), -1.0)
    a["be"] = be(a.price_american)
    a["model_prob"] = [model_prob(p, s, t, m) for p, s, t, m in zip(a.model_proj, a.model_sd, a.line, a.market)]
    a["frac"] = a.line / a.vegas_line
    a["pos"] = a.player.map(lambda n: {"FB": "RB"}.get(G.POS.get(G.key(n), ""), G.POS.get(G.key(n), "?")))
    return a


def s(d: pd.DataFrame, p: str | None = None) -> pd.Series:
    out = dict(n=len(d), hit=d.hit.mean(), breakeven=d.be.mean(), roi=d.pnl.mean(), units=d.pnl.sum())
    if p:
        out["said"] = d[p].mean()
    return pd.Series(out)


def main() -> int:
    pd.set_option("display.width", 240)
    A = pd.concat([grade_week(w) for w in WEEKS], ignore_index=True)
    A["period"] = np.where(A.week <= 12, "wk 9-12", "wk 13-16")
    A["price_band"] = pd.cut(A.price_american, PRICE_BANDS, labels=PRICE_LABELS, right=True).astype(str)
    A["m_edge"] = A.model_prob - A.be
    A["c_edge"] = A.p_side - A.be
    keep = ["week", "period", "event_id", "player", "team", "pos", "market", "line", "price_american", "price_band", "be",
            "vegas_line", "frac", "model_proj", "model_sd", "model_prob", "m_edge", "p_side", "p_side_cons", "c_edge",
            "actual", "hit", "pnl", "fetched_at"]
    A[keep].to_csv(OUT / "wk09_16_2026_alt_over_graded_v1.csv", index=False)

    tabs = []

    def add(name, df, by, p=None):
        t = df.groupby(by, observed=True).apply(lambda d: s(d, p)).reset_index()
        if t.empty:
            return
        t["group"] = t[by].astype(str).agg(" | ".join, axis=1) if isinstance(by, list) else t[by].astype(str)
        t["table"] = name
        tabs.append(t[["table", "group", *[c for c in ["n", "said", "hit", "breakeven", "roi", "units"] if c in t]]])

    add("all rungs by period", A, "period")
    add("all rungs by price band", A, ["period", "price_band"])
    add("all rungs by market", A, ["period", "market"])
    mb = pd.cut(A.model_prob, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0001])
    add("FOOTBALL MODEL calibration", A.assign(mb=mb.astype(str)), ["period", "mb"], "model_prob")
    ev = A[A.m_edge > 0]
    eb = pd.cut(ev.m_edge, [0, .05, .10, .20, .30, 1]).astype(str)
    add("FOOTBALL MODEL +EV rungs by edge", ev.assign(eb=eb), ["period", "eb"], "model_prob")
    add("FOOTBALL MODEL +EV rungs by price band", ev, ["period", "price_band"], "model_prob")
    add("FOOTBALL MODEL -EV rungs by price band", A[A.m_edge <= 0], ["period", "price_band"], "model_prob")
    C = A[A.p_side.notna()]
    cb = pd.cut(C.p_side, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0001]).astype(str)
    add("CLEARANCE TABLE calibration", C.assign(cb=cb), ["period", "cb"], "p_side")
    cev = C[C.c_edge > 0]
    add("CLEARANCE TABLE +EV rungs by price band", cev, ["period", "price_band"], "p_side")
    add("CLEARANCE TABLE coverage", A.assign(has=A.p_side.notna().map({True: "has clearance prob", False: "none (no edges file or outside table)"})), ["period", "has"])
    add("by week, all rungs", A, "week")
    add("by week, FOOTBALL MODEL +EV rungs", ev, "week", "model_prob")
    add("FOOTBALL MODEL +EV rungs by market", ev, ["period", "market"], "model_prob")
    add("FOOTBALL MODEL +EV rungs by position", ev, ["period", "pos"], "model_prob")
    add("FOOTBALL MODEL +EV vs not", A.assign(ev=np.where(A.m_edge > 0, "model +EV", "model not +EV")), ["period", "ev"], "model_prob")
    # the weeks 9-12 'shortlist band' (alt_over_vs_model_side_v1): cushion = model_proj / rung in 1.5-3.0,
    # price -400 to -150, split by the model's side on the same player's main line
    M = pd.read_csv(OUT / "wk09_16_2026_mainline_model_side_v1.csv")[["week", "player", "market", "pick"]]
    J = A.merge(M.drop_duplicates(["week", "player", "market"]), on=["week", "player", "market"], how="left")
    J["pick"] = J.pick.fillna("no main line")
    J["cushion"] = J.model_proj / J.line
    band = J.cushion.between(1.5, 3.0) & J.price_american.between(-400, -150)
    add("shortlist band (cushion 1.5-3.0, -400 to -150) by main-line side", J[band], ["period", "pick"], "model_prob")
    add("all rungs by main-line side", J, ["period", "pick"], "model_prob")
    cb = pd.cut(J.cushion, [0, 1.0, 1.25, 1.5, 2.0, 3.0, 99]).astype(str)
    add("by cushion (model_proj / rung)", J.assign(cb=cb), ["period", "cb"], "model_prob")
    S = pd.concat(tabs, ignore_index=True)
    S.to_csv(OUT / "wk09_16_2026_alt_over_summary_v1.csv", index=False)
    for t in S.table.unique():
        print(f"\n== {t}"); print(S[S.table == t].drop(columns="table").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
