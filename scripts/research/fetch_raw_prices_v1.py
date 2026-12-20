#!/usr/bin/env python3
"""Prices-only FanDuel capture: player main and alternate lines, no model, no gates.

Operator request (2026-12-20): "all i needed was new pricing for each players lines."
The Full Slate pipeline withholds every game inside 75 minutes of kickoff until official
inactives certify, and it drops those games' props before saving them. This script only
records what FanDuel is offering for the events in a UTC window, so a late refresh still
produces a price list. It does not price, project or certify anything, and its output never
feeds the football model.

Cost: one OddsAPI call per event for the markets below at bookmakers=fanduel
(OddsAPI bills markets x regions; a single bookmaker counts as one region).
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
MARKETS = [
    "player_pass_yds", "player_rush_yds", "player_reception_yds", "player_receptions",
    "player_rush_reception_yds",
    "player_pass_yds_alternate", "player_rush_yds_alternate", "player_reception_yds_alternate",
    "player_receptions_alternate", "player_rush_reception_yds_alternate",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="UTC ISO, events starting at/after")
    ap.add_argument("--end", required=True, help="UTC ISO, events starting at/before")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--book", default="fanduel")
    a = ap.parse_args()
    key = os.environ.get("ODDS_API_KEY", "")
    if not key:
        print("FATAL: ODDS_API_KEY not set"); return 1
    start = pd.Timestamp(a.start); end = pd.Timestamp(a.end)
    r = requests.get(f"{BASE}/events", params={"apiKey": key}, timeout=30)
    print("events", r.status_code, {k: v for k, v in r.headers.items() if k.lower().startswith("x-requests")})
    if r.status_code != 200:
        print("FATAL:", r.text[:300]); return 1
    events = [e for e in r.json() if start <= pd.Timestamp(e["commence_time"]) <= end]
    print(f"events in window: {len(events)}")
    rows = []
    fetched = datetime.now(timezone.utc).isoformat()
    for e in events:
        q = requests.get(f"{BASE}/events/{e['id']}/odds", timeout=30, params={
            "apiKey": key, "bookmakers": a.book, "markets": ",".join(MARKETS), "oddsFormat": "american"})
        print(e["away_team"], "@", e["home_team"], q.status_code,
              {k: v for k, v in q.headers.items() if k.lower().startswith("x-requests")})
        if q.status_code != 200:
            continue
        for bk in q.json().get("bookmakers", []):
            for mk in bk.get("markets", []):
                for o in mk.get("outcomes", []):
                    rows.append({
                        "event_id": e["id"], "commence_time": e["commence_time"],
                        "away_team": e["away_team"], "home_team": e["home_team"],
                        "book": bk.get("key"), "market": mk.get("key"),
                        "player": o.get("description"), "side": o.get("name"),
                        "line": o.get("point"), "price_american": o.get("price"),
                        "fetched_at": fetched,
                    })
    df = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out} rows={len(df)} events={df.event_id.nunique() if len(df) else 0}")
    return 0 if len(df) else 1


if __name__ == "__main__":
    sys.exit(main())
