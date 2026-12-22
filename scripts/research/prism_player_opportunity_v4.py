"""Research only: source-scope player chronology and descriptive paired decomposition.
Run from repo root: python scripts/research/prism_player_opportunity_v4.py
--scratch uses the verified downloaded snapshots and selected source-grade columns.
No scoring, probabilities, reranking or production changes.
"""
import argparse, csv, gzip, hashlib, math
from collections import defaultdict, Counter
from pathlib import Path

META = {"10":["43891730307","3137c280e6c8d9f7ec5c4efee134040e5219baee4d4a2d1f039e87e564bc6e3e"],"11":["45024058278","b414244d30c6de62686b8edfd376c9ab778a9a577402f93c75f3a8b1930ac718"],"12":["46266674189","b6d4c33edc84f6dd1fb8fd31c0efcb03a1b25c47261fd9429c66492bdb58a2c9"],"13":["47587456987","d6fe727b9c6905f4dc5206bc3746af2a805724ad11282dce667dcde419b21bcc"],"14":["49117896197","1da78c02e98296900e5135a2ecd9cc040e0a1d7a92f0423e2c6cf1def21b82ab"],"15":["50859291915","b69075f227d391ce9c012538ea3dec3aee91980eb20b10e5d7632d154918cfc4"]}
META = {int(k): v for k,v in META.items()}
AUDIT = Path("data/research/ranking_audit")
GRADE_PATH = {
10: "data/market_track_record/graded/w10_2026_mainline_board_graded_v1.csv",
11: "data/market_track_record/graded/w11_2026_mainline_board_graded_complete_v1.csv"}
GIT_BLOB = {10:"f55584998e880d0447ba4d40b34b391e9f9d55c5",11:"b3b030a709d4cb07546476abbd3f3186a203e303"}
FORM_FIELDS = ("player_identity_key","identity_confidence","position","role","depth_role","current_games","tgt_share_current","rush_share_current","rush_share_last3","rb_carry_recency_applied","rb_carry_recency_state","ypt_current","ypc_current","ypa_current","receptions_per_target_current","prior_team_changed")
def read(p): 
    with p.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
def write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def key(r): return r["player"],r["team"],r["market"]
def formkey(r): return r["player"],r["team"]
def build(root,scratch,out):
    audit=root/AUDIT
    w14=read(root/"wk14_recovered_ranked_board.csv" if scratch else audit/"2026_wk14_recovered_ranked_board_backtest.csv")
    w14=[r for r in w14 if r["window"]=="SUN"]
    w15=read(root/"wk15_rank_evidence_integrity.csv" if scratch else audit/"2026_wk15_sunday_rank_evidence_integrity.csv")
    assert len(w14)==16 and len(w15)==24
    by14=defaultdict(list);by15=defaultdict(list)
    for r in w14: by14[key(r)].append(r)
    for r in w15: by15[key(r)].append(r)
    cohort=sorted(by14.keys()|by15.keys())
    assert len(cohort)==31
    assert len(by14.keys()&by15.keys())==5
    older={}
    for w in [10,11]:
        p=root/(f"wk{w}_grade_subset_v4.csv" if scratch else GRADE_PATH[w])
        if not scratch:
            raw=p.read_bytes(); assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==GIT_BLOB[w]
        groups=defaultdict(list)
        for r in read(p):
            if key(r) in cohort: groups[key(r)].append(r)
        for k,g in groups.items():
            unique=lambda f:{x.get(f,"") for x in g}
            a=unique("actual");events=unique("event_id");runs=unique("source_run_id");snaps=unique("snap")
            active={float(x["played"])==1 for x in g} if w==10 else {x["result"]!="VOID" for x in g}
            assert len(a)==len(events)==len(active)==1
            played=active.pop()
            older[w,k]={"historical_actual":next(iter(a)) if played else "",
                        "actual_state":"graded_played" if played else "not_played_void",
                        "actual_snap_share":next(iter(snaps)) if len(snaps)==1 else "",
                        "grade_runs":";".join(sorted(runs)),"actual_event_id":next(iter(events)),
                        "actual_source":GRADE_PATH[w],"actual_source_blob":GIT_BLOB[w],"duplicate_grade_rows":len(g)}
    forms={};scope={}
    for w,(run,expected) in META.items():
        p=root/f"wk{w}_form_v4.csv" if scratch else root/f"data/market_track_record/replay_inputs/2026_wk{w:02d}/player_form_consensus.csv.gz"
        data=p.read_bytes() if scratch else gzip.decompress(p.read_bytes())
        assert hashlib.sha256(data).hexdigest()==expected
        rows=list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
        teams={r["team"] for r in rows}; d={formkey(r):r for r in rows}
        assert len(d)==len(rows)
        forms[w]=d; scope[w]=(len(rows),teams)
        print("snapshot",w,len(rows),len(teams),run)
    result=[]
    for k in cohort:
        p,t,m=k
        for w in range(10,16):
            # The W15 Monday-only snapshot must not be mistaken for Sunday pregame evidence.
            d=forms[w].get((p,t)) if w!=15 else None
            n,teams=scope[w];run,sha=META[w]
            state=("matched_monday_only_capture" if w==10 else "matched_source_form") if d else ("sunday_not_covered_by_monday_snapshot" if w==15 else "team_not_in_snapshot" if t not in teams else "player_not_in_snapshot")
            actual={"historical_actual":"","actual_state":"not_joined","actual_snap_share":"","grade_runs":"","actual_event_id":"","actual_source":"","actual_source_blob":"","duplicate_grade_rows":""}
            actual.update(older.get((w,k),{}))
            rank=""
            if w==14 and k in by14:
                g=by14[k]; assert len({r["actual"] for r in g})==1
                actual.update(historical_actual=g[0]["actual"],actual_state="recovered_rank_actual",actual_source=g[0]["actual_source"],grade_runs=";".join(sorted({r["run"] for r in g})))
                rank=";".join(r["rank"] for r in g)
            if w==15 and k in by15:
                r=by15[k][0]
                actual.update(historical_actual=r["actual_stat"],actual_state="recovered_rank_actual",actual_source=r["actual_source"])
                rank=r["rank"]
            r15=by15[k][0] if w==15 and k in by15 else {}
            o=dict(week=w,player=p,team=t,market=m,form_state=state,form_snapshot_rows=n,form_snapshot_teams=len(teams),form_run=run,form_raw_sha256=sha,form_source=f"data/market_track_record/replay_inputs/2026_wk{w:02d}/player_form_consensus.csv.gz")
            o.update({f:(d.get(f,"") if d else "") for f in FORM_FIELDS})
            o.update(dossier_role=r15.get("dossier_role",""),dossier_share_kind=r15.get("share_kind",""),dossier_season_share_pct=r15.get("season_share_raw_pct",""),dossier_last3_share_pct=r15.get("last3_share_raw_pct",""),dossier_share_validity=r15.get("share_validity",""),dossier_source="2026_wk15_sunday_rank_evidence_integrity.csv" if r15 else "")
            o.update(actual);o.update(recovered_rank=rank,form_grade_run_alignment=("same_run" if d and actual["grade_runs"]==run else "different_or_unavailable" if d and actual["historical_actual"]!="" else "not_applicable"))
            result.append(o)
    write(out/"2026_wk10_wk15_named_player_state_chronology_v4.csv",result)
    print("chronology rows",len(result))
    for w in range(10,16):
        rows=[r for r in result if r["week"]==w]
        print(w,Counter(r["form_state"] for r in rows),Counter(r["actual_state"] for r in rows),Counter(r["form_grade_run_alignment"] for r in rows))
    # Official gamebook facts; receiver denominator is team recorded targets, not attempts.
    panel={
        ("Cade Otton","TB","rec_yards"):(9,9,43,"https://www.nflgsis.com/2026/REG/14/60372/Gamebook.pdf#page=3",30,""),
        ("Anthony Richardson","IND","pass_yards"):(31,19,None,"https://www.nfl.com/players/anthony-richardson/stats/logs/2026/",None,""),
        ("Drake London","ATL","rec_yards"):(12,8,39,"https://static.www.nfl.com/image/upload/v1797236664/gamecenter/ac208bad-4feb-11f1-abca-2c54536568a9.pdf#page=2",36,"In-game concussion; exposure truncated; do not decompose as normal role variance."),
        ("Pat Bryant","DEN","rec_yards"):(6,4,33,"https://static.www.nfl.com/image/upload/v1797247470/gamecenter/ac2094c8-4feb-11f1-abca-2c54536568a9.pdf#page=3",39,""),
        ("Isaiah Likely","NYG","rec_yards"):(12,7,30,"https://static.www.nfl.com/image/upload/v1797208498/gamecenter/ac413167-4feb-11f1-abca-2c54536568a9.pdf#page=2",18,"")}
    assert set(panel)==by14.keys()&by15.keys()
    paired=[]
    for k,(v14,c14,t14,src14,t15,note) in panel.items():
        a=by14[k];b=by15[k][0]
        y14=float(a[0]["actual"]);y15=float(b["actual_stat"])
        qb=k[2]=="pass_yards"
        v15=int(float(b["actual_pass_attempts" if qb else "actual_targets"]))
        c15=18 if qb else int(float(b["actual_receptions"]))
        e14=y14/v14;e15=y15/v15
        vol=(v15-v14)*(e14+e15)/2;eff=(e15-e14)*(v14+v15)/2
        assert math.isclose(vol+eff,y15-y14,abs_tol=1e-8)
        f=lambda x:round(x,6)
        paired.append(dict(player=k[0],team=k[1],market=k[2],wk14_ranks=";".join(r["rank"] for r in a),wk15_rank=b["rank"],opportunity_unit="pass_attempts" if qb else "targets",wk14_opportunity=v14,wk15_opportunity=v15,wk14_catches_or_completions=c14,wk15_catches_or_completions=c15,wk14_yards=y14,wk15_yards=y15,wk14_yards_per_opportunity=f(e14),wk15_yards_per_opportunity=f(e15),wk14_team_recorded_targets=t14 if t14 else "",wk15_team_recorded_targets=t15 if t15 else "",wk14_target_share=f(v14/t14) if t14 else "",wk15_target_share=f(v15/t15) if t15 else "",yard_change=y15-y14,opportunity_component="" if note else f(vol),efficiency_component="" if note else f(eff),interpretation_limit=note or "Descriptive identity, not causal or predictive.",wk14_source=src14,wk15_source=b["actual_source"],injury_source="https://www.atlantafalcons.com/news/kevin-stefanski-updates-drake-london-concussion-bijan-robinson-knee-injury" if note else ""))
    write(out/"2026_wk14_wk15_paired_opportunity_v4.csv",paired)
    for r in paired: print(r["player"],r["opportunity_component"],r["efficiency_component"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scratch",action="store_true");p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--output",type=Path,default=AUDIT);a=p.parse_args();build(a.root,a.scratch,a.output)
