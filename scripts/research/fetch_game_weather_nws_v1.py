#!/usr/bin/env python3
"""Fetch National Weather Service hourly forecasts for outdoor games at their REAL kickoff.

Research tool, not part of Full Slate. Written 2026-11-29 because the production weather
step looks up the forecast at `team_week_map.kickoff_utc`, which carries only the game DATE
(midnight UTC). On game day that hour is already in the past, so NWS returns nothing and
every outdoor game comes back blank. Until that is fixed in production, this reads the
true kickoff from the games file (taken from the sportsbook's commence_time).

Input CSV columns: game, stadium, lat, lon, kickoff_utc (ISO 8601, UTC).
Output CSV: one row per game per forecast hour from kickoff to kickoff + 3h, plus the
max wind gust over that window from the NWS gridpoint data and the forecast update time.
Standard library only, so it runs on a bare runner.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

UA = {"User-Agent": "prism-research-weather/1.0 (github-actions)", "Accept": "application/geo+json"}


def get(url: str, tries: int = 4) -> dict:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception as exc:  # NWS returns intermittent 500s; back off and retry
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} {url}: {exc}", file=sys.stderr)
            time.sleep(2 ** i)


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def gust_max(grid: dict, start: datetime, end: datetime) -> float | None:
    """Max wind gust (mph) whose validTime interval overlaps [start, end)."""
    vals = (grid.get("properties", {}).get("windGust") or {}).get("values") or []
    best = None
    for v in vals:
        t0s, dur = v["validTime"].split("/")
        t0 = parse_iso(t0s)
        m = re.match(r"P(?:(\d+)D)?T?(?:(\d+)H)?", dur)
        hours = (int(m.group(1) or 0) * 24 + int(m.group(2) or 0)) if m else 1
        t1 = t0 + timedelta(hours=hours)
        if t1 > start and t0 < end and v["value"] is not None:
            mph = float(v["value"]) * 0.621371  # km/h -> mph
            best = mph if best is None else max(best, mph)
    return round(best, 1) if best is not None else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=int, default=3)
    a = ap.parse_args()
    rows = []
    for g in csv.DictReader(open(a.games, encoding="utf-8")):
        ko = parse_iso(g["kickoff_utc"])
        end = ko + timedelta(hours=a.hours)
        try:
            pt = get(f"https://api.weather.gov/points/{float(g['lat']):.4f},{float(g['lon']):.4f}")["properties"]
            hourly = get(pt["forecastHourly"])
            grid = get(pt["forecastGridData"])
        except Exception as exc:
            print(f"{g['game']}: FAILED {exc}")
            rows.append(dict(game=g["game"], stadium=g["stadium"], kickoff_utc=g["kickoff_utc"], status=f"FAILED {exc}"))
            continue
        upd = hourly.get("properties", {}).get("updateTime", "")
        gust = gust_max(grid, ko, end)
        for p in hourly["properties"]["periods"]:
            st = parse_iso(p["startTime"])
            if ko - timedelta(minutes=59) <= st < end:
                pop = (p.get("probabilityOfPrecipitation") or {}).get("value")
                rows.append(dict(game=g["game"], stadium=g["stadium"], kickoff_utc=g["kickoff_utc"], status="OK",
                                 hour_local=p["startTime"], temp_f=p["temperature"], wind=p["windSpeed"],
                                 wind_dir=p["windDirection"], precip_pct=pop, conditions=p["shortForecast"],
                                 window_max_gust_mph=gust, nws_update_time=upd))
        print(f"{g['game']} ({g['stadium']}) kickoff {g['kickoff_utc']} | NWS updated {upd} | max gust {gust} mph")
        for r in [r for r in rows if r["game"] == g["game"] and r["status"] == "OK"]:
            print(f"   {r['hour_local']}  {r['temp_f']}F  wind {r['wind']} {r['wind_dir']}  precip {r['precip_pct']}%  {r['conditions']}")
    cols = ["game", "stadium", "kickoff_utc", "status", "hour_local", "temp_f", "wind", "wind_dir", "precip_pct",
            "conditions", "window_max_gust_mph", "nws_update_time"]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return 0 if all(r["status"] == "OK" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
