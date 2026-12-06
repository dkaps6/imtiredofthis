"""Dossier role fixes found on week 13 2026 (Tanner McKee / Joe Milton III, Jacoby Brissett)."""
import pandas as pd

from scripts.research.player_dossier_v1 import nk, roles


def _row(pid, name, team, pos, week, att=0, tgt=0, car=0):
    return dict(player_id=pid, player_display_name=name, team=team, position=pos, week=week,
                attempts=att, targets=tgt, carries=car)


def test_qb_who_has_been_starting_is_qb1_when_the_old_starter_returns():
    # McKee started weeks 6-8, Milton weeks 9, 11, 12 (bye 10); McKee is back on the practice report.
    rows = [_row("mck", "Tanner McKee", "PHI", "QB", w, att=a) for w, a in [(6, 45), (7, 35), (8, 34)]]
    rows += [_row("mil", "Joe Milton III", "PHI", "QB", w, att=a) for w, a in [(9, 34), (11, 21), (12, 31)]]
    rows += [_row("wr", "A Receiver", "PHI", "WR", w, tgt=5) for w in (6, 7, 8, 9, 11, 12)]
    r = roles(pd.DataFrame(rows), {"mck", "mil", "wr"}, returning={"mck"}).set_index("player_id")
    assert r.loc["mil", "role"] == "QB1"
    assert r.loc["mck", "role"] == "QB2"


def test_returning_receiver_still_reranks_his_position():
    # WR "hig" missed the last 3 games; on his return he is ranked on the games he played.
    rows = [_row("hig", "Tee Higgins", "CIN", "WR", w, tgt=9) for w in (6, 7, 8)]
    rows += [_row("mey", "Dohnte Meyers", "CIN", "WR", w, tgt=t) for w, t in [(6, 2), (7, 3), (8, 2), (9, 7), (10, 8), (11, 7)]]
    rows += [_row("qb", "Joe Burrow", "CIN", "QB", w, att=35) for w in range(6, 12)]
    r = roles(pd.DataFrame(rows), {"hig", "mey", "qb"}, returning={"hig"}).set_index("player_id")
    assert r.loc["hig", "role"] == "WR1"


def test_name_key_matches_snap_count_spelling():
    assert nk("Joe Milton III") == nk("Joe Milton")
    assert nk("Michael Penix Jr.") == nk("Michael Penix")
    assert nk("Amon-Ra St. Brown") == "amon ra st brown"
