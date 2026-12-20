#!/usr/bin/env python3
"""Add NFL.com's official game-day inactive sections next to the ESPN injury proxy.

Why (operator, 2026-12-20): the T-75 timing gate in
`scripts/validate_current_player_availability_timing_v1.py` only certifies a game inside
75 minutes of kickoff when both teams have a COMPLETE official inactive section. The only
provider wired in was `espn_official_inactives_v1.py`, an injury-status proxy that by design
never marks a section complete. So every game inside T-75 was withheld even after the clubs
had posted their inactive lists; on 2026-12-20 a paid refresh at T-67 lost the eight
1:00 PM games that way.

This merge adds the real official source (`nfl_official_inactives_v1.py`, the hardened M78
parser of https://www.nfl.com/inactives/) without weakening the gate:
  * NFL.com rows are used only when the page title names the target week, so a stale page
    (last week's lists) can never certify this week's game;
  * only sections the hardened parser marks complete certify a team; incomplete or missing
    sections leave the game fail-closed exactly as before;
  * the ESPN proxy rows are kept unchanged (they still feed injury-OUT facts and never
    certify anything);
  * no sportsbook data is read.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

OFFICIAL_SEMANTICS = "OFFICIAL_GAMEDAY_INACTIVE"
COLUMNS = [
    "team", "player", "listed_position", "section_complete",
    "source_semantics", "provider_status", "source_fetch_complete",
    "source_url", "source_asof_utc",
]


def _read(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size <= 0:
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, low_memory=False)


def merge(espn: pd.DataFrame, nfl: pd.DataFrame, *, page_week: int | None, target_week: int) -> tuple[pd.DataFrame, dict]:
    """Return the combined official-inactives frame and a status dict.

    NFL.com rows are admitted only when `page_week == target_week`.
    """
    e = espn.copy()
    for c in COLUMNS:
        if c not in e.columns:
            e[c] = ""
    week_ok = page_week is not None and int(page_week) == int(target_week)
    n = nfl.copy() if (week_ok and nfl is not None and not nfl.empty) else pd.DataFrame(columns=COLUMNS)
    if not n.empty:
        n["source_semantics"] = OFFICIAL_SEMANTICS
        n["provider_status"] = n["player"].astype(str).str.strip().ne("").map({True: "INACTIVE", False: ""})
        n["source_fetch_complete"] = 1
        for c in COLUMNS:
            if c not in n.columns:
                n[c] = ""
    out = pd.concat([e[COLUMNS], n[COLUMNS]], ignore_index=True)
    complete = sorted(set(n.loc[pd.to_numeric(n.section_complete, errors="coerce").fillna(0).eq(1), "team"])) if not n.empty else []
    status = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_week": int(target_week),
        "nfl_page_week": page_week,
        "nfl_rows_admitted": bool(week_ok and not n.empty),
        "nfl_rejected_reason": "" if week_ok else f"page_week={page_week} != target_week={target_week}",
        "official_complete_team_sections": len(complete),
        "official_complete_teams": complete,
        "espn_proxy_rows": int(len(e)),
        "nfl_official_rows": int(len(n)),
        "sportsbook_inputs_used": 0,
    }
    return out, status


def nfl_page_week(url: str) -> int | None:
    """Week number from the NFL.com inactives page title; None when unreadable."""
    from scripts.backtest import audit_qb_official_inactive_availability as m78
    try:
        r = m78.request(url)
        soup = m78.BeautifulSoup(r.text, "html.parser")
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        head = " ".join(h.get_text(" ", strip=True) for h in soup.find_all(["h1", "h2"])[:3])
        return m78.extract_week(title) or m78.extract_week(head)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--espn", type=Path, default=Path("data/official_inactives_v1.csv"))
    ap.add_argument("--nfl", type=Path, default=Path("data/official_inactives_nfl_v1.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/official_inactives_v1.csv"))
    ap.add_argument("--status", type=Path, default=Path("data/official_inactives_merged_v1_status.json"))
    ap.add_argument("--page-week", type=int, default=None, help="testing only: skip the live title check")
    a = ap.parse_args()
    from scripts.backtest import audit_qb_official_inactive_availability as m78
    week = a.page_week if a.page_week is not None else nfl_page_week(m78.LIVE_INACTIVES_URL)
    out, status = merge(_read(a.espn), _read(a.nfl), page_week=week, target_week=a.week)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    a.status.write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")
    print("[official_inactives_merge]", json.dumps(status, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
