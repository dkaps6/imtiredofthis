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
# Every NFL player prop and game market OddsAPI lists for event odds (operator 2026-12-21:
# "all game props lines"). Keys the provider rejects for an event are skipped one by one.
FULL = MARKETS + [
    "h2h", "spreads", "totals",
    "player_pass_tds", "player_pass_completions", "player_pass_attempts", "player_pass_interceptions",
    "player_pass_longest_completion", "player_pass_rush_yds", "player_rush_attempts", "player_rush_longest",
    "player_reception_longest", "player_rush_reception_tds", "player_rush_tds", "player_reception_tds",
    "player_anytime_td", "player_1st_td", "player_last_td", "player_tds_over",
    "player_field_goals", "player_kicking_points", "player_pats",
    "player_sacks", "player_solo_tackles", "player_tackles_assists", "player_defensive_interceptions",
    "player_pass_tds_alternate", "player_pass_completions_alternate", "player_pass_attempts_alternate",
    "player_rush_attempts_alternate", "player_rush_tds_alternate", "player_reception_tds_alternate",
    "player_pass_rush_yds_alternate", "player_assists_alternate", "player_sacks_alternate",
    "player_solo_tackles_alternate", "player_tackles_assists_alternate",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="UTC ISO, events starting at/after")
    ap.add_argument("--end", required=True, help="UTC ISO, events starting at/before")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--book", default="fanduel")
    ap.add_argument("--markets", default="core", help="core (player yards/catches, main and alt) or full (every market)")
    a = ap.parse_args()
    markets = FULL if a.markets == "full" else MARKETS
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
    def get(eid, mks):
        q = requests.get(f"{BASE}/events/{eid}/odds", timeout=30, params={
            "apiKey": key, "bookmakers": a.book, "markets": ",".join(mks), "oddsFormat": "american"})
        print("  ", len(mks), "markets", q.status_code,
              {k: v for k, v in q.headers.items() if k.lower().startswith("x-requests")})
        return q
    for e in events:
        print(e["away_team"], "@", e["home_team"])
        q = get(e["id"], markets)
        payloads = []
        if q.status_code == 200:
            payloads.append(q.json())
        elif q.status_code == 422 and len(markets) > 1:
            # one bad key rejects the whole request: retry market by market, keep what works
            for m in markets:
                qm = get(e["id"], [m])
                if qm.status_code == 200:
                    payloads.append(qm.json())
                else:
                    print("   skipped", m, qm.text[:120])
        for bk in (b for pl in payloads for b in pl.get("bookmakers", [])):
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
