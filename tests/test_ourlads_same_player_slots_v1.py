import pandas as pd
from scripts.providers.ourlads_depth import collapse_same_player_slots


def rows(*r):
    return pd.DataFrame([dict(team=t, player=p, player_clean_key=k, position_group=g, role=role, depth_index=d)
                         for t, p, k, g, role, d in r])


def test_same_player_two_slots_keeps_the_higher_one():
    # Ourlads, 2026-12-03: Trevor Etienne listed at CAR RB2 and RB3
    df = rows(("CAR", "Trevor Etienne", "trevoretienne", "RB", "RB3", 3),
              ("CAR", "Trevor Etienne", "trevoretienne", "RB", "RB2", 2),
              ("CAR", "Chuba Hubbard", "chubahubbard", "RB", "RB1", 1))
    out, notes = collapse_same_player_slots(df)
    assert len(out) == 2 and out[out.player == "Trevor Etienne"].role.tolist() == ["RB2"]
    assert notes == ["CAR Trevor Etienne RB3"]


def test_other_duplicates_are_left_for_the_identity_gate():
    # Different position groups, or different spellings, are not collapsed here.
    df = rows(("NO", "Taysom Hill", "taysomhill", "QB", "QB2", 2),
              ("NO", "Taysom Hill", "taysomhill", "TE", "TE3", 3))
    out, notes = collapse_same_player_slots(df)
    assert len(out) == 2 and notes == []
    df2 = rows(("KC", "Kenneth Walker III", "kennethwalker", "RB", "RB1", 1),
               ("KC", "Kenneth Walker", "kennethwalker", "RB", "RB2", 2))
    assert len(collapse_same_player_slots(df2)[0]) == 2


def test_no_duplicates_is_a_no_op():
    df = rows(("KC", "Travis Kelce", "traviskelce", "TE", "TE1", 1))
    out, notes = collapse_same_player_slots(df)
    assert out.equals(df) and notes == []
