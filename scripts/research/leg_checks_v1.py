#!/usr/bin/env python3
"""Leg checks V1: every OVER leg on every ticket passes the check for its price (rule 26).

Approved by the operator on 2026-12-02 ("I agree with all of this"); frozen in
docs/research/LEG_CHECKS_V1_PREREGISTRATION.md before week 13 kicked off.

  MINUS check, price -150 or shorter:
      own floor (5+ games this season, cleared the rung in 80%+ and in 4 of the last 5)
      + steady role + not a WR/TE catch count.
  PLUS check, price -149 to +500:
      the model agrees (model_proj >= main_line) + steady role
      + the rung is no more than 25% above the projection (model_proj / threshold >= 0.80)
      + not a WR/TE catch count.
  Over +500: no check has held (weeks 9-12: 14 legs passed, -54%); refused.

  ROLE CHANGE exception (operator, 2026-12-02): "if there is truly role just changed: the starter
  ahead of him is out, he got promoted, or there's a new QB or something like this, then yes we
  need to adjust. But this doesn't happen often and we should flag it when it does pop up."
  When `role_change` names the change, his season record and snap history describe his old job,
  so the floor and the snap-role parts are not used. Everything else still applies (model
  agreement and cushion on plus money, no WR/TE catch counts, nothing over +500). The result is
  ROLE_CHANGE, always flagged on the card and tracked separately; there is no data on it yet.

Floor and role are exactly the frozen definitions of ALT_WINDOW_FLOOR_FOOTBALL_PREREGISTRATION_V1.
The check only qualifies a leg. The written football read is still required on top of it
and can still overrule it (rule 24).

Usage:
  python -m scripts.research.leg_checks_v1 --backtest          # reproduce the weeks 9-12 numbers
  python -m scripts.research.leg_checks_v1 --legs IN.csv --week 13 --out OUT.csv
      IN needs: player, pos, market, side, threshold (or line), price_american,
      model_proj, main_line. OUT adds own_n, own_rate, own_last5, role_ok, leg_check, leg_check_reason.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MINUS_MAX = -150             # price at or below this -> MINUS check
PLUS_MAX = 500               # price above this -> no validated check
CUSHION_MIN = 0.80           # model_proj / threshold
FLOOR_MIN_GAMES, FLOOR_RATE, FLOOR_LAST5 = 5, 0.80, 4
ROLE_SNAP, ROLE_DROP = 0.50, 0.85
CATCH_EXCLUDED = {"WR", "TE"}
STAT = {"rec_yards": "receiving_yards", "receptions": "receptions", "rush_yards": "rushing_yards",
        "pass_yards": "passing_yards", "rush_rec_yards": "rush_rec_yards"}
LAYERS = Path("data/market_track_record/graded/wk09_12_2026_alt_window_layers_v1.csv")


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _bool(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    return True if s in {"true", "1", "1.0", "yes"} else False if s in {"false", "0", "0.0", "no"} else None


def floor_ok(own_n, own_rate, own_last5) -> bool:
    return own_n >= FLOOR_MIN_GAMES and own_rate >= FLOOR_RATE and own_last5 >= FLOOR_LAST5


def _text(v) -> str:
    s = "" if v is None else str(v).strip()
    return "" if s.lower() in {"", "nan", "none"} else s


def check(price, pos, market, side, threshold, model_proj, main_line,
          own_n=None, own_rate=None, own_last5=None, role_ok=None, role_change=None) -> tuple[str, str]:
    """Return (PASS | ROLE_CHANGE | FAIL | MISSING | NOT_COVERED, plain reason)."""
    rc = _text(role_change)
    if str(side).strip().upper() != "OVER":
        return "NOT_COVERED", "no measured check for UNDER legs yet"
    p = _num(price)
    if p is None:
        return "MISSING", "no price"
    if p > PLUS_MAX:
        return "FAIL", f"priced {p:+.0f}: nothing over +{PLUS_MAX} has held its price"
    if str(pos).strip().upper() in CATCH_EXCLUDED and str(market).strip().lower() == "receptions":
        return "FAIL", "WR/TE catch counts lost 4-31% at every price"
    role = _bool(role_ok)
    if rc and p <= MINUS_MAX:
        return "ROLE_CHANGE", f"ROLE CHANGE: {rc}; his season record and snap history were not used"
    if role is None and not rc:
        return "MISSING", "no snap-role result"
    if p <= MINUS_MAX:
        n, r, l5 = _num(own_n), _num(own_rate), _num(own_last5)
        if n is None or r is None or l5 is None:
            return "MISSING", "no own-record floor (own_n, own_rate, own_last5)"
        if not floor_ok(n, r, l5):
            return "FAIL", f"floor not met: cleared {r:.0%} of {n:.0f} games, {l5:.0f} of last 5 (needs 80%, 4 of 5, 5+ games)"
        if not role:
            return "FAIL", "snap role not steady (last 3 under 50% or a fresh drop)"
        return "PASS", f"minus check: cleared {r:.0%} of {n:.0f} games, {l5:.0f} of last 5, steady role"
    mp, ml, th = _num(model_proj), _num(main_line), _num(threshold)
    if mp is None or ml is None or th is None or th <= 0:
        return "MISSING", "no model_proj, main_line or threshold"
    if mp < ml:
        return "FAIL", f"model {mp:.1f} is under the main line {ml:g} (plus-money legs need the model to agree, rule 25)"
    if mp / th < CUSHION_MIN:
        return "FAIL", f"rung {th:g} is more than 25% above the projection {mp:.1f}"
    if rc:
        return "ROLE_CHANGE", f"ROLE CHANGE: {rc}; model {mp:.1f} over main line {ml:g}, snap history not used"
    if not role:
        return "FAIL", "snap role not steady (last 3 under 50% or a fresh drop)"
    return "PASS", f"plus check: model {mp:.1f} over main line {ml:g}, rung within 25% of it, steady role"


# ---- nflverse floor and role, strictly prior to the leg's week (frozen definitions)

def history():
    from scripts.research.alt_window_floor_football_v1 import history as h
    return h()


def floor_role(st, sn, key, pos, market, line, week) -> dict:
    snaps = sn[(sn.k == key) & (sn.week < week) & (sn.offense_pct > 0)].sort_values("week")
    logs = st[(st.k == key) & (st.week < week)].set_index("week")[STAT[market]]
    weeks = sorted(set(snaps.week) | set(logs.index))
    vals = np.array([float(logs.get(x, 0.0)) for x in weeks])
    n = len(vals)
    sp = snaps.offense_pct.to_numpy()
    if str(pos).upper() == "QB":
        role = len(sp) >= 1
    elif len(sp) >= 4:
        role = sp[-3:].mean() >= ROLE_SNAP and sp[-1] >= ROLE_DROP * sp[-4:-1].mean()
    elif len(sp) >= 1:
        role = sp[-3:].mean() >= ROLE_SNAP
    else:
        role = False
    return dict(own_n=n, own_rate=float((vals > line).mean()) if n else np.nan,
                own_last5=int((vals[-5:] > line).sum()) if n else 0, role_ok=bool(role))


def annotate(legs: pd.DataFrame, week: int) -> pd.DataFrame:
    import scripts.research.grade_week11_2026_v1 as G
    st, sn = history()
    d = legs.copy()
    if "threshold" not in d.columns:
        d["threshold"] = d["line"]
    extra = [floor_role(st, sn, G.key(r.player), r.pos, r.market, float(r.threshold), week)
             if r.market in STAT else dict(own_n=0, own_rate=np.nan, own_last5=0, role_ok=False)
             for r in d.itertuples()]
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    res = [check(r.price_american, r.pos, r.market, getattr(r, "side", "OVER"), r.threshold, r.model_proj,
                 r.main_line, r.own_n, r.own_rate, r.own_last5, r.role_ok, getattr(r, "role_change", None))
           for r in d.itertuples()]
    d["leg_check"], d["leg_check_reason"] = zip(*res) if res else ([], [])
    return d


def backtest() -> pd.DataFrame:
    L = pd.read_csv(LAYERS)
    res = [check(r.price_american, r.pos, r.market, "OVER", r.line, r.proj, r.main_line,
                 r.own_n, r.own_rate, r.own_last5, r.ROLE) for r in L.itertuples()]
    L["leg_check"] = [s for s, _ in res]
    L["which"] = np.where(L.price_american <= MINUS_MAX, "MINUS", np.where(L.price_american <= PLUS_MAX, "PLUS", "OVER_500"))
    rows = []
    for which, g in L[L.leg_check == "PASS"].groupby("which"):
        pg = g.sort_values("line").groupby(["week", "player", "market"]).tail(1)
        wk = g.groupby("week").pnl.mean()
        rows.append(dict(check=which, n=len(g), hit=g.hit.mean(), breakeven=g.be.mean(), roi=g.pnl.mean(),
                         player_games=len(pg), roi_per_player_game=pg.pnl.mean(),
                         weeks_positive=f"{int((wk > 0).sum())}/{len(wk)}", **{f"w{w}": wk.get(w) for w in (9, 10, 11, 12)}))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--legs")
    ap.add_argument("--week", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.backtest:
        print(backtest().round(3).to_string(index=False))
        return 0
    if not (a.legs and a.week and a.out):
        ap.error("--legs, --week and --out are required unless --backtest")
    d = annotate(pd.read_csv(a.legs), a.week)
    d.to_csv(a.out, index=False)
    print(d.leg_check.value_counts().to_string())
    if {"hit", "pnl"} <= set(d.columns):   # graded legs: score the passes (forward test)
        p = d[d.leg_check == "PASS"].copy()
        p["which"] = np.where(p.price_american.astype(float) <= MINUS_MAX, "MINUS", "PLUS")
        for which, g in p.groupby("which"):
            s = g.sort_values("threshold").groupby(["player", "market"])
            print(f"{which}: n={len(g)} hit={g.hit.mean():.3f} roi={g.pnl.mean():+.3f} | per player-game "
                  f"lowest rung {s.head(1).pnl.mean():+.3f}, highest rung {s.tail(1).pnl.mean():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
