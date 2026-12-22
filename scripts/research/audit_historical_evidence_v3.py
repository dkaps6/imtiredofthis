#!/usr/bin/env python3
"""Retrospective summary of preserved historical evidence. Does not generate ranks."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/research/ranking_audit"

def read(name):
    with (D / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

def record(rows, col, win, loss):
    c = Counter(r[col] for r in rows)
    assert len(rows) == c[win] + c[loss]
    return (len(rows), c[win], c[loss])

def weighted(rows, historical):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["event_id"],r["player"],r["market"])].append(r)
    if not groups:
        return None
    return dict(rows=len(rows), groups=len(groups),
        historical_row_avg=mean(historical(r) for r in rows),
        observed_row_avg=mean(float(r["hit"]) for r in rows),
        historical_group_avg=mean(mean(historical(r) for r in g) for g in groups.values()),
        observed_group_avg=mean(mean(float(r["hit"]) for r in g) for g in groups.values()))

def main():
    inventory = read("2026_archive_inventory_v3.csv")
    print("Inventory available canonical main paths", [r["week"] for r in inventory if r["kind"]=="main" and r["available"]=="true"])
    print("Manifest complete flag", [r["week"] for r in inventory if r["kind"]=="replay" and r["replay_manifest_complete"]=="true"])
    print("Note: main file rows contain market-side/book repeats; alternate rows can repeat across snapshots; manifest complete is not slate complete.")
    morning = read("2026_wk14_pregame_provisional_board_grade_v3.csv")
    final = read("2026_wk14_recovered_ranked_board_backtest.csv")
    assert len(morning)==28 and [int(r["rank"]) for r in morning]==list(range(1,29))
    assert len(final)==18
    for r in morning:
        assert int(r["quote_n_unique"])==1 and int(r["grade_n"])==1
        actual, line = float(r["grade_actual"]), float(r["line"])
        expected = actual>line if r["side"]=="OVER" else actual<line
        assert expected == (r["grade_state"]=="WIN")
        assert abs(float(r["model"])-float(r["grade_proj"]))<=0.051
    morning_sun = [r for r in morning if r["rank"] not in ("20","28")]
    for scope, group in (("all",morning),("Sunday",morning_sun)):
        print("W14 original provisional",scope,record(group,"grade_state","WIN","LOSS"))
        for s in ("PRIORITY","HOLD","REJECT"):
            print(s,record([r for r in group if r["status"]==s],"grade_state","WIN","LOSS"))
    morning_index={(r["player"],r["team"],r["market"],r["side"]):r for r in morning}
    assert len(morning_index)==28
    categories=defaultdict(list)
    for r in final:
        m=morning_index.get((r["player"],r["team"],r["market"],r["direction"]))
        cat="new to provisional review" if not m else "exact rung and quote" if float(m["line"])==float(r["archive_line"]) and float(m["odds"])==float(r["odds"]) else "same player-market direction, different rung or quote"
        categories[cat].append(r)
    for cat, group in categories.items():
        print("W14 final recovered transition",cat,record(group,"result","W","L"), "Sunday only",record([r for r in group if r["window"]=="SUN"],"result","W","L"))
    hist=read("2026_wk09_wk10_historical_clearance_observation_v3.csv")
    assert len(hist)==129
    keys=set()
    for r in hist:
        key=(r["week"],r["event_id"],r["player"],r["market"],r["book"],r["line"],r["odds"])
        assert key not in keys
        keys.add(key)
        assert 0 <= float(r["own_hits"]) <= float(r["own_games"]) and float(r["own_games"])>0
        assert (float(r["observed_stat"])>float(r["line"])) == (float(r["hit"])==1)
        if r["week"]=="10":
            assert r["join_status"].startswith("exact event/")
            assert float(r["ctx_games"])>0 and 0<=float(r["ctx_hits"])<=float(r["ctx_games"])
    for week in ("9","10"):
        g=[r for r in hist if r["week"]==week]
        assert len(g)==(76 if week=="9" else 53)
        for desc, subgroup in (("all archived cohort",g),("receiving yards only",[r for r in g if r["market"]=="rec_yards"])):
            print("W"+week,desc,weighted(subgroup,lambda r:float(r["own_hits"])/float(r["own_games"])))
            if week=="10":
                print("W10 context",desc,weighted(subgroup,lambda r:float(r["ctx_hits"])/float(r["ctx_games"])))
    print("Passed all retrospective summary integrity checks; no new order produced.")

if __name__=="__main__":
    main()
