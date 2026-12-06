import pandas as pd
from scripts.research.validate_ticket_card_v1 import validate, amer, dec

def leg(ticket, tier, player, price, book="fanduel", market="rec_yards", side="OVER",
        reason="named role and usage", state="HEALTHY_FULL", basis="quote", main_line=14.5,
        model_proj=17.0, pos="RB", own_n=8, own_rate=0.9, own_last5=5, role_ok=True,
        threshold=10.5, dossier="tests/fixtures/dossier_test_dossier_v1.md", **x):
    # Defaults satisfy rule 25 (model over the main line) and rule 26 (floor, role, cushion).
    return dict(ticket=ticket, tier=tier, player=player, market=market, side=side, threshold=threshold,
                price_american=price, book=book, football_reason=reason, state_label=state,
                price_basis=basis, main_line=main_line, model_proj=model_proj, pos=pos, own_n=own_n,
                own_rate=own_rate, own_last5=own_last5, role_ok=role_ok, dossier=dossier, **x)

def errs(rows, **kw): return [m for s, _, m in validate(pd.DataFrame(rows), **kw) if s == "ERROR"]
def warns(rows): return [m for s, _, m in validate(pd.DataFrame(rows)) if s == "WARNING"]

def test_amer_roundtrip():
    assert amer(dec(150)) == 150 and amer(dec(-110)) == -110

def test_safe_must_be_strictly_over_150():
    at = [leg("A", "SAFE", "P1", 100), leg("A", "SAFE", "P2", 150)]      # 2.0*2.5 = +400
    assert not errs(at)
    exact = [leg("A", "SAFE", "P1", 150)]                                  # exactly +150
    assert any("not over +150" in e for e in errs(exact))
    just = [leg("A", "SAFE", "P1", 151)]
    assert not errs(just)

def test_safe_below_floor_fails():
    # -260 and -200 combine to about +108
    assert any("SAFE" in e for e in errs([leg("A", "SAFE", "P1", -260), leg("A", "SAFE", "P2", -200)]))

def test_last_nights_safe_clears_the_revised_floor():
    # Fields -260 with White -113 combined to +161, which is over +150
    assert not errs([leg("A", "SAFE", "FIELDS", -260), leg("A", "SAFE", "WHITE", -113)])

def test_floor_is_a_setting():
    rows = [leg("A", "SAFE", "P1", 200)]
    assert not errs(rows, safe_floor=150)
    assert errs(rows, safe_floor=250)

def test_player_on_three_regular_tickets_fails():
    rows = [leg(t, tier, "FIELDS", 200) for t, tier in (("A", "SAFE"), ("B", "MODERATE"), ("C", "MEDIUM"))]
    assert any("FIELDS appears on 3" in e for e in errs(rows))

def test_two_regular_tickets_ok_and_moonshot_is_separate():
    rows = [leg("A", "SAFE", "F", 200), leg("B", "MODERATE", "F", 200), leg("M", "MOONSHOT", "F", 200)]
    assert not [e for e in errs(rows) if "appears on" in e]

def test_mixed_books_fail():
    rows = [leg("A", "MODERATE", "P1", 200, book="fanduel"), leg("A", "MODERATE", "P2", 200, book="draftkings")]
    assert any("ONE book" in e for e in errs(rows))

def test_receptions_only_ticket_fails_but_mixed_ok():
    only = [leg("A", "MODERATE", "P1", 200, market="receptions"), leg("A", "MODERATE", "P2", 200, market="receptions")]
    mixed = [leg("A", "MODERATE", "P1", 200, market="receptions"), leg("A", "MODERATE", "P2", 200)]
    assert any("only of reception" in e for e in errs(only))
    assert not [e for e in errs(mixed) if "reception" in e]

def test_missing_football_reason_fails():
    assert any("no football reason" in e for e in errs([leg("A", "MODERATE", "P1", 200, reason="  ")]))

def test_lottery_under_250x_fails_unless_unsolved():
    rows = [leg("L", "LOTTERY", "P1", 700), leg("L", "LOTTERY", "P2", 310)]   # about +3,300
    assert any("250x" in e for e in errs(rows))
    flagged = [dict(r, status="UNSOLVED") for r in rows]
    assert not [e for e in errs(flagged) if "250x" in e]

def test_naive_product_warns_and_bad_state_warns():
    w = warns([leg("A", "MODERATE", "P1", 200, basis="naive_product", state="RETURN_FROM_INJURY")])
    assert any("not a verified book quote" in m for m in w) and any("anomaly gate" in m for m in w)

def test_rb_rush_under_warns():
    assert any("RB under family" in m for m in warns([leg("A", "MODERATE", "P1", 200, market="rush_yards", side="UNDER")]))

def test_tonights_card_would_have_been_rejected():
    rows = [leg(t, tier, "FIELDS", p, basis="naive_product") for t, tier, p in
            (("SAFE", "SAFE", -260), ("MOD", "MODERATE", -260), ("MED", "MEDIUM", 134), ("HIGH", "HIGH", 320), ("LOT", "LOTTERY", 700))]
    e = errs(rows)
    # The lottery stopped counting toward the two-ticket limit on 2026-11-26 (operator's waiver).
    assert any("appears on 4" in m for m in e) and any("250x" in m for m in e)


def test_a_leg_without_an_edge_is_refused_on_every_tier():
    # -300 has a breakeven of 0.75; a stated 0.70 is a bet against the price
    for tier in ("SAFE", "MODERATE", "HIGH", "LOTTERY"):
        rows = [leg("A", tier, "P1", -300, model_prob=0.70)]
        assert any("does not exceed breakeven" in e for e in errs(rows)), tier

def test_a_leg_with_an_edge_passes_the_edge_check():
    rows = [leg("A", "HIGH", "P1", 200, model_prob=0.40)]      # breakeven 0.333
    assert not [e for e in errs(rows) if "breakeven" in e]

def test_missing_model_prob_warns_only_on_high_and_lottery():
    base = dict(model_prob=None)
    hi = [leg("A", "HIGH", "P1", 200, **base)]
    mod = [leg("B", "MODERATE", "P1", 200, **base)]
    assert any("no model probability" in m for m in warns(hi))
    assert not any("no model probability" in m for m in warns(mod))

def test_unresolved_context_and_inactive_legs_are_refused():
    # Keenan Allen, wk10 2026: first game with SF after the trade from IND
    for state in ("UNRESOLVED_CONTEXT", "DNP_INACTIVE"):
        e = errs([leg("A", "MODERATE", "KEENAN", 300, state=state)])
        assert any("is refused" in m for m in e), state
    assert not errs([leg("A", "MODERATE", "P1", 300, state="RETURN_FROM_INJURY")])

def test_team_change_state_flags_a_traded_player():
    from scripts.research.build_slate_alt_legs_v1 import team_change_state
    assert team_change_state(["IND"] * 8, "SF") == (0, "UNRESOLVED_CONTEXT", "IND:8")
    assert team_change_state(["IND"] * 6 + ["SF"] * 2, "SF")[1] == "UNRESOLVED_CONTEXT"
    assert team_change_state(["IND"] * 5 + ["SF"] * 3, "SF")[1] == "HEALTHY_FULL"
    assert team_change_state(["LA"] * 9, "LAR") == (9, "HEALTHY_FULL", "LA:9")
    assert team_change_state([], "SF") == (0, "HEALTHY_FULL", "")


# ---- rule 25 (operator, 2026-12-02), narrowed the same day: plus-money legs only

def r25(rows): return [e for e in errs(rows) if "rule 25" in e]


def test_rule25_plus_money_conflict_is_refused_on_every_tier():
    # model 11.1 under a 15.5 main line, priced +150
    for tier in ("SAFE", "MODERATE", "MEDIUM", "HIGH", "LOTTERY"):
        rows = [leg("A", tier, "MCCARTHY", 150, market="rush_yards", main_line=15.5, model_proj=11.1, threshold=12.5)]
        assert r25(rows), tier


def test_rule25_minus_money_conflict_is_not_refused():
    # Operator, Dec 2: "It's causing issues". McCarthy 10+ at -250 with the model under his line is
    # judged by his own floor and role, not refused for the conflict.
    rows = [leg("A", "MODERATE", "MCCARTHY", -250, market="rush_yards", main_line=15.5, model_proj=11.1)]
    assert not r25(rows) and not errs(rows)
    no_floor = [leg("A", "MODERATE", "MCCARTHY", -250, market="rush_yards", main_line=15.5, model_proj=11.1, own_rate=0.6)]
    assert any("floor not met" in e for e in errs(no_floor))


def test_rule25_the_window_leg_is_allowed_when_his_record_backs_it():
    # His caveat: alt 20 when the main line is 50 and the model is under.
    rows = [leg("A", "MEDIUM", "P1", -450, threshold=19.5, main_line=50.5, model_proj=42.0)]
    assert not errs(rows)


def test_rule25_agreeing_leg_passes():
    rows = [leg("A", "MODERATE", "BROWN", 140, market="rush_yards", main_line=41.5, model_proj=47.6, threshold=44.5)]
    assert not r25(rows)


def test_rule25_needs_main_line_and_projection():
    rows = [leg("A", "MODERATE", "P1", 200, main_line=None)]
    assert any("rule 25 cannot be checked" in e for e in errs(rows))
    df = pd.DataFrame([leg("A", "MODERATE", "P1", 200)]).drop(columns=["main_line", "model_proj"])
    assert any("rule 25 cannot be checked" in m for s, _, m in validate(df) if s == "ERROR")


def test_rule25_operator_override_is_recorded_as_a_warning():
    rows = [leg("A", "MODERATE", "P1", 150, main_line=50.5, model_proj=42.0, threshold=44.5,
                operator_override="Rule 25 override: his call")]
    assert not r25(rows)
    assert any("override" in m for m in warns(rows))


def test_lottery_does_not_count_toward_the_two_ticket_limit():
    rows = [leg("A", "SAFE", "F", 200), leg("B", "MODERATE", "F", 200), leg("L", "LOTTERY", "F", 900)]
    assert not [e for e in errs(rows) if "appears on" in e]


# ---- rule 26 (operator, 2026-12-02): every leg passes the check for its price

def r26(rows): return [e for e in errs(rows) if "rule 26" in e]


def test_rule26_minus_leg_needs_the_players_own_floor():
    assert not r26([leg("A", "SAFE", "P1", -300)])
    assert r26([leg("A", "SAFE", "P1", -300, own_rate=0.70)])          # cleared only 70%
    assert r26([leg("A", "SAFE", "P1", -300, own_last5=3)])            # 3 of last 5
    assert r26([leg("A", "SAFE", "P1", -300, own_n=4)])                # too few games


def test_rule26_minus_leg_needs_a_steady_role():
    assert r26([leg("A", "MEDIUM", "P1", -250, role_ok=False)])
    assert r26([leg("A", "MEDIUM", "P1", -250, role_ok="False")])      # as read from a CSV


def test_rule26_plus_leg_needs_the_model_and_a_near_rung():
    assert not r26([leg("L", "LOTTERY", "P1", 180, threshold=15.5)])                 # 17.0 / 15.5
    assert r26([leg("L", "LOTTERY", "P1", 180, main_line=20.5)])                    # model under
    assert r26([leg("L", "LOTTERY", "P1", 180, threshold=24.5)])                    # 17.0 / 24.5 < 0.80
    assert r26([leg("H", "HIGH", "P1", 120, role_ok=False)])


def test_rule26_wr_te_catch_counts_and_long_shots_fail():
    for pos in ("WR", "TE"):
        assert r26([leg("A", "MODERATE", "P1", -300, market="receptions", pos=pos)]), pos
    assert not r26([leg("A", "MODERATE", "P1", -300, market="receptions", pos="RB")])
    assert any("over +500" in e for e in r26([leg("L", "LOTTERY", "P1", 650)]))


def test_rule26_missing_inputs_fail_and_override_is_recorded():
    df = pd.DataFrame([leg("A", "SAFE", "P1", -300)]).drop(columns=["own_rate"])
    assert any("rule 26 leg checks cannot run" in m for s, _, m in validate(df) if s == "ERROR")
    over = [leg("A", "HIGH", "P1", 650, operator_override="rule 26: his call")]
    assert not r26(over) and any("rule 26" in m and "override" in m for m in warns(over))


def test_rule26_under_legs_are_warned_not_refused():
    rows = [leg("A", "MODERATE", "P1", -200, side="UNDER", market="pass_yards", model_proj=12.0)]
    assert not r26(rows) and any("rule 26" in m and "UNDER" in m for m in warns(rows))


def test_one_game_may_feed_many_tickets_with_different_players():
    # Operator, 2026-12-02: the game is not capped, the player is (two tickets).
    rows = [leg(t, tier, p, 200, event_id="KC@LA") for t, tier, p in
            (("A", "SAFE", "P1"), ("B", "MODERATE", "P2"), ("C", "MEDIUM", "P3"), ("D", "HIGH", "P4"))]
    assert not errs(rows)


# ---- role-change exception (operator, 2026-12-02): flagged, not refused

def test_role_change_lets_a_minus_leg_skip_his_old_record_and_is_flagged():
    base = dict(own_rate=0.40, own_last5=1, role_ok=False)          # backup until this week
    assert r26([leg("A", "MODERATE", "BACKUP", -300, **base)])
    rows = [leg("A", "MODERATE", "BACKUP", -300, role_change="starter ahead of him ruled out", **base)]
    assert not r26(rows)
    assert any(m.startswith("FLAG BACKUP") and "ROLE CHANGE" in m for m in warns(rows))


def test_role_change_on_plus_money_still_needs_the_model():
    ok = [leg("H", "HIGH", "P1", 180, threshold=15.5, role_ok=False, role_change="new starting QB")]
    assert not r26(ok) and any("ROLE CHANGE" in m for m in warns(ok))
    under = [leg("H", "HIGH", "P1", 180, threshold=15.5, main_line=20.5, role_change="new starting QB")]
    assert r26(under)


def test_role_change_does_not_open_catch_counts_or_long_shots():
    assert r26([leg("A", "MODERATE", "P1", -300, market="receptions", pos="WR", role_change="WR1 out")])
    assert r26([leg("L", "LOTTERY", "P1", 650, role_change="WR1 out")])


def test_blank_role_change_changes_nothing():
    assert r26([leg("A", "MODERATE", "P1", -300, own_rate=0.5, role_change="  ")])


# ---- rule 27 (operator, 2026-12-03): no QB rushing yards, over or under

def r27(rows): return [e for e in errs(rows) if "rule 27" in e]


def test_rule27_refuses_qb_rushing_on_every_tier_and_side():
    for tier in ("SAFE", "MODERATE", "MEDIUM", "HIGH", "LOTTERY"):
        for side in ("OVER", "UNDER"):
            rows = [leg("A", tier, "MAHOMES", -113, market="rush_yards", side=side, pos="QB", main_line=11.5,
                        model_proj=3.5 if side == "UNDER" else 14.0, threshold=11.5)]
            assert r27(rows), (tier, side)


def test_rule27_leaves_qb_passing_and_rb_rushing_alone():
    assert not r27([leg("A", "SAFE", "STAFFORD", -300, market="pass_yards", pos="QB")])
    assert not r27([leg("A", "SAFE", "CORUM", -300, market="rush_yards", pos="RB")])


def test_rule27_operator_override_is_a_warning():
    rows = [leg("A", "HIGH", "MAHOMES", -113, market="rush_yards", side="UNDER", pos="QB", main_line=11.5,
                model_proj=3.5, threshold=11.5, operator_override="rule 27: his call")]
    assert not r27(rows) and any("rule 27" in m for m in warns(rows))


# ---- rule 28 (operator, 2026-12-04): a dossier for every player; RED flags must be answered

def r28(rows): return [e for e in errs(rows) if "rule 28" in e]


def test_rule28_needs_a_dossier():
    assert r28([leg("A", "SAFE", "P1", 200, dossier="")])
    assert r28([leg("A", "SAFE", "P1", 200, dossier="tests/fixtures/missing_dossier_v1.md")])
    assert not r28([leg("A", "SAFE", "P1", 200)])          # fixture has no flags for P1


def test_rule28_unanswered_red_flag_refuses_the_card():
    # Emmett Johnson, week 13: Walker back from injury, so Johnson's fill-in numbers are not his role
    e = r28([leg("A", "SAFE", "JOHNSON", -180, market="rush_yards")])
    assert e and "back from missed games" in e[0]
    assert not r28([leg("A", "SAFE", "JOHNSON", -180, market="rush_yards",
                        red_flag_answer="coach says Johnson keeps the early downs; Walker on a pitch count")])
    assert not r28([leg("A", "SAFE", "KELCE", -180)])     # no RED flags for this player


def test_rule28_matches_names_across_suffixes():
    # the dossier writes "Joe Milton III" where the sportsbook writes "Joe Milton" (week 13)
    e = r28([leg("A", "SAFE", "Johnson Jr.", -180, market="rush_yards")])
    assert e and "back from missed games" in e[0]


# ---- rule 29 (operator, 2026-12-04): the safer ticket holds the safer number

def r29(rows): return [e for e in errs(rows) if "rule 29" in e]


def test_rule29_kelce_week13_was_backwards():
    # SAFE had Kelce 40+ while MODERATE had Kelce 30+
    rows = [leg("S", "SAFE", "KELCE", -194, threshold=39.5), leg("M", "MODERATE", "KELCE", -380, threshold=29.5)]
    assert r29(rows)
    fixed = [leg("S", "SAFE", "KELCE", -380, threshold=29.5), leg("M", "MODERATE", "KELCE", -194, threshold=39.5)]
    assert not r29(fixed)


def test_rule29_unders_run_the_other_way_and_same_number_is_fine():
    u = [leg("S", "SAFE", "P1", -300, side="UNDER", threshold=24.5, main_line=29.5, model_proj=20.0),
         leg("H", "HIGH", "P1", -113, side="UNDER", threshold=29.5, main_line=29.5, model_proj=20.0)]
    assert r29(u)          # SAFE under 24.5 is riskier than HIGH under 29.5
    same = [leg("M", "MODERATE", "P1", -113, side="UNDER", threshold=29.5, main_line=29.5, model_proj=20.0),
            leg("H", "HIGH", "P1", -113, side="UNDER", threshold=29.5, main_line=29.5, model_proj=20.0)]
    assert not r29(same)
