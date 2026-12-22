#!/usr/bin/env python3
"""Retrospective diagnostic only: regrade recorded ranks, never generate ranks.
Run from repo root: python scripts/research/audit_recovered_rank_order_2026_w14_w15.py
No production imports. Does not fetch new odds, modify rules, or use outcomes as features.
"""
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/research/ranking_audit"

def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def q(odds):
    odds = float(odds)
    return -odds/(100-odds) if odds < 0 else 100/(100+odds)

def check(rows, expected):
    assert len(rows) == expected
    assert len({int(r["rank"]) for r in rows}) == expected
    for r in rows:
        assert r["result"] in ("W","L")
        assert abs(q(r["odds"]) - float(r["breakeven_probability"])) < 1e-9

def metrics(rows):
    w = sum(r["result"] == "W" for r in rows)
    n = len(rows)
    be = sum(q(r["odds"]) for r in rows)
    pnl = sum(float(r["pnl"]) for r in rows)
    return {"n":n,"w":w,"l":n-w,"hit":w/n,"quote_be":be,"quote_be_avg":be/n,
            "w_minus_quote_be":w-be,"delta_pp":100*(w-be)/n,"diagnostic_pnl":pnl}

def concordance(rows, key, low_better=False):
    wins=[r for r in rows if r["result"]=="W"]; losses=[r for r in rows if r["result"]=="L"]
    pairs=[(key(w), key(l)) for w in wins for l in losses]
    score=sum(.5 if a==b else int(a<b if low_better else a>b) for a,b in pairs)
    return (score,len(pairs),score/len(pairs)) if pairs else (0,0,None)

def distinct_earliest(rows):
    seen=set()
    out=[]
    for r in sorted(rows, key=lambda r:int(r["rank"])):
        key=(r["team"],r["player"],r["market"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out

def join_w15_evidence(rows):
    morning = read(ROOT/"docs/research/PRISM_WK15_SUNDAY_PRE_INACTIVES_RANKED_BOARD_REV2_2026_12_20.csv")
    bykey={(r["player"],r["team"],r["market"],r["side"]):r for r in morning}
    out=[]
    for r in rows:
        old=bykey.get((r["player"],r["team"],r["market"],r["direction"]))
        threshold=float(r["line"])
        if r["direction"]=="OVER" and threshold.is_integer():
            threshold-=.5  # reported N+ = more than N-.5
        same=old is not None and threshold==float(old["line"])
        d={k:r[k] for k in ("rank","player","team","market","direction","line","odds","model","actual","result")}
        d.update({"morning_rank":old["rank"] if old else "",
                  "morning_line":old["line"] if old else "",
                  "morning_odds":old["archived_odds"] if old else "",
                  "same_exact_threshold":str(same),
                  "evidence_state":"exact morning rung; not necessarily final refreshed context" if same else
                   "same player different rung; do not transfer rung stats" if old else "not on morning ranked board",
                  "morning_route":old["route"] if old else "",
                  "morning_hits":old["game_log_hits"] if same else "",
                  "morning_n":old["game_log_rows"] if same else "",
                  "morning_last5_hits":old["last5_hits"] if same else "",
                  "morning_raw_model_p":old["raw_model_p"] if same else "",
                  "morning_reason":old["reason"] if old else "",
                  "morning_updated_read":old["updated_read"] if old else "",
                  "morning_source":old["official_source"] if old else "",
                  "morning_status":old["status"] if old else ""})
        out.append(d)
    return out

def main():
    w14=read(BASE/"2026_wk14_recovered_ranked_board_backtest.csv")
    check(w14,18)
    assert all(r["quote_status"]=="exact FD archive match" for r in w14)
    w14=[r for r in w14 if r["window"]=="SUN"]  # 16 rows; original ranks, not re-numbered
    w15=[r for r in read(BASE/"2026_wk15_recovered_ranked_board_backtest.csv") if r["sl"]=="SUN"]
    check(w15,24)
    check(w14,16)
    for week,rows in [(14,w14),(15,w15)]:
        print(week, "Sunday source; postgame recovered rank provenance, not independently opened original")
        for label,subset in [("top7",[r for r in rows if int(r["rank"])<=7]),
                             ("remainder",[r for r in rows if int(r["rank"])>7]),("all",rows)]:
            print(label,metrics(subset))
        for label,subset in [("all rows",rows),("unique player-market earliest rank",distinct_earliest(rows))]:
            print(label,"rank",concordance(subset,lambda r:int(r["rank"]),True),
                  "quoted BE",concordance(subset,lambda r:q(r["odds"])))
    ev=join_w15_evidence(w15)
    assert sum(r["same_exact_threshold"]=="True" for r in ev)==22
    print("W15 morning evidence join",Counter(r["evidence_state"] for r in ev))
    print("Exact-rung archived probabilities available:",sum(bool(r["morning_raw_model_p"]) for r in ev))
    print("Top7 exact-rung archived probabilities available:",sum(bool(r["morning_raw_model_p"]) for r in ev if int(r["rank"])<=7))
    return ev

if __name__=="__main__":
    main()
