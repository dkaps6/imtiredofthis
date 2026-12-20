from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from scripts.providers import official_inactives_merge_v1 as merge_mod
from scripts.validate_current_player_availability_timing_v1 import certify


NOW = datetime(2026, 12, 20, 16, 52, tzinfo=timezone.utc)


def _espn() -> pd.DataFrame:
    return pd.DataFrame([
        {"team": "ATL", "player": "", "listed_position": "", "section_complete": 0,
         "source_semantics": "INJURY_STATUS_OUT", "provider_status": "", "source_fetch_complete": 1,
         "source_url": "espn", "source_asof_utc": NOW.isoformat()},
        {"team": "WAS", "player": "", "listed_position": "", "section_complete": 0,
         "source_semantics": "INJURY_STATUS_OUT", "provider_status": "", "source_fetch_complete": 1,
         "source_url": "espn", "source_asof_utc": NOW.isoformat()},
    ])


def _nfl(complete: dict[str, int]) -> pd.DataFrame:
    rows = []
    for team, c in complete.items():
        rows.append({"team": team, "player": "", "listed_position": "", "section_complete": c,
                     "source_url": "https://www.nfl.com/inactives/", "source_asof_utc": NOW.isoformat()})
        rows.append({"team": team, "player": f"{team} Backup", "listed_position": "QB", "section_complete": c,
                     "source_url": "https://www.nfl.com/inactives/", "source_asof_utc": NOW.isoformat()})
    return pd.DataFrame(rows)


def _schedule() -> pd.DataFrame:
    return pd.DataFrame([{"season": 2026, "week": 15, "home_team": "WAS", "away_team": "ATL",
                          "kickoff_utc": (NOW + timedelta(minutes=67)).isoformat()}])


def test_nfl_sections_certify_a_game_inside_t75_for_the_right_week():
    out, status = merge_mod.merge(_espn(), _nfl({"ATL": 1, "WAS": 1}), page_week=15, target_week=15)
    assert status["nfl_rows_admitted"] is True
    assert status["official_complete_teams"] == ["ATL", "WAS"]
    games, meta = certify(_schedule(), out, asof_utc=NOW.isoformat())
    assert games.certification_state.tolist() == ["REQUIRED_AND_CERTIFIED"]
    assert bool(games.production_eligible.iloc[0]) is True


def test_espn_proxy_alone_still_fails_closed_inside_t75():
    out, status = merge_mod.merge(_espn(), pd.DataFrame(), page_week=15, target_week=15)
    assert status["official_complete_team_sections"] == 0
    games, _ = certify(_schedule(), out, asof_utc=NOW.isoformat())
    assert games.certification_state.tolist() == ["REQUIRED_MISSING_FAIL_CLOSED"]


def test_stale_page_from_another_week_is_rejected():
    out, status = merge_mod.merge(_espn(), _nfl({"ATL": 1, "WAS": 1}), page_week=14, target_week=15)
    assert status["nfl_rows_admitted"] is False
    assert "page_week=14" in status["nfl_rejected_reason"]
    games, _ = certify(_schedule(), out, asof_utc=NOW.isoformat())
    assert games.certification_state.tolist() == ["REQUIRED_MISSING_FAIL_CLOSED"]


def test_unreadable_page_week_is_rejected():
    _, status = merge_mod.merge(_espn(), _nfl({"ATL": 1, "WAS": 1}), page_week=None, target_week=15)
    assert status["nfl_rows_admitted"] is False


def test_one_incomplete_team_keeps_the_game_withheld():
    out, _ = merge_mod.merge(_espn(), _nfl({"ATL": 1, "WAS": 0}), page_week=15, target_week=15)
    games, _ = certify(_schedule(), out, asof_utc=NOW.isoformat())
    assert games.certification_state.tolist() == ["REQUIRED_MISSING_FAIL_CLOSED"]
    assert "missing_complete_section:WAS" in games.failure_reason.iloc[0]


def test_espn_proxy_rows_are_kept_and_nfl_rows_are_labelled_official():
    out, _ = merge_mod.merge(_espn(), _nfl({"ATL": 1}), page_week=15, target_week=15)
    assert (out.source_semantics == "INJURY_STATUS_OUT").sum() == 2
    nfl = out[out.source_semantics == merge_mod.OFFICIAL_SEMANTICS]
    assert len(nfl) == 2
    assert nfl.loc[nfl.player.astype(str).str.strip().ne(""), "provider_status"].tolist() == ["INACTIVE"]
