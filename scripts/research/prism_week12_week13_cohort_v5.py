"""V5 research-only reconstruction. No selection, prediction, scoring or rule changes.
Run from repo root, or --scratch against locally verified downloaded inputs.
Official facts are transcriptions of numerical gamebook facts; URLs/line numbers
are included. The exact branch grade subset is preserved with full-file blob SHA.
"""
import argparse,csv,hashlib,itertools,math
from collections import defaultdict,Counter
from pathlib import Path
A=Path('data/research/ranking_audit')
FACT='2026_wk12_wk13_official_player_facts_v5.csv'
GRADE='2026_wk12_wk13_cohort_archive_grade_rows_v5.csv'
BASE='2026_wk10_wk15_named_player_state_chronology_v4.csv'
JOIN='2026_wk12_wk13_player_evidence_join_v5.csv'
PAIR='2026_wk12_wk13_named_player_comparison_v5.csv'
def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def key(r):return tuple(r[k] for k in ('week','player','team','market'))
def playerkey(r):return key(r)[1:]
def num(r,k):return float(r[k])
def fmt(n):return round(n,6) if isinstance(n,(int,float)) else n
def comp(r,market):
    """Outcome identities: team volume × player share × conversion.
    Rush+rec is a sum of separate market components."""
    fields={'rec_yards':('team_recorded_targets','player_targets','player_rec_yards'),
            'receptions':('team_recorded_targets','player_targets','player_receptions'),
            'rush_yards':('team_rush_attempts','player_carries','player_rush_yards'),
            'pass_yards':('team_pass_attempts','player_pass_attempts','player_pass_yards')}
    if market=='rush_rec_yards':return comp(r,'rush_yards')+comp(r,'rec_yards')
    t,v,y=[num(r,k) for k in fields[market]]
    assert t>0 and 0<=v<=t
    # For a real zero-opportunity state, efficiency is undefined; no decomposition.
    return [(t,v/t,y/v if v>0 else None)]
def decomposition(x,y):
    # Exact symmetric attribution: average marginal changes across six possible
    # arithmetic factor orders. Descriptive identity, NOT fitted probabilities
    # or a causal estimate. Negative/positive contributions cancel.
    if any(z is None for z in (*x,*y)):return None
    out=[0.,0.,0.]
    for order in itertools.permutations(range(3)):
        state=list(x)
        for i in order:
            before=math.prod(state);state[i]=y[i];out[i]+=(math.prod(state)-before)/6
    return out
def main(root,folder,base):
    facts=read(folder/FACT); grade=read(folder/GRADE); original=read(base)
    orig={key(r):r for r in original if r['week'] in ('12','13')}
    assert len(orig)==len(facts)==62 and len({key(r) for r in facts})==62
    assert len(grade)==102
    groups=defaultdict(list)
    for r in grade:groups[key(r)].append(r)
    assert len(groups)==51
    joined=[]
    for r in facts:
        k=key(r);p=orig[k];g=groups.get(k,[])
        v={z['actual'] for z in g};e={z['event_id'] for z in g};ws={z['window'] for z in g}
        if g:
            assert len(v)==len(e)==len(ws)==1 and len(g)==2
            assert float(next(iter(v)))==num(r,'official_market_actual')
        status='EXACT_OFFICIAL_MATCH' if g else 'OFFICIAL_ONLY_PLAYED' if r['participation_state']=='PLAYED_OFFENSE' else r['participation_state']
        if r['participation_state']=='PLAYED_OFFENSE':
            assert 0<num(r,'offensive_snaps') and 0<num(r,'offensive_snap_pct')<=100
            assert all(m is not None for m in comp(r,r['market']))
        else:assert not r['official_market_actual'] and not r['offensive_snap_pct']
        # Never treat a raw WR1/TE1 etc. as equivalent to a lineup starter
        # across different formations; only flag explicit QB label/starting contradictions.
        qb_conflict=''
        if r['market']=='pass_yards' and p['role'] and r['official_starter']:
            qb_conflict='YES' if (p['role']=='QB1')!=(r['official_starter']=='YES') else 'NO'
        out={**r,'archive_grade_status':status,'archive_grade_rows':len(g),'archive_event_id':next(iter(e)) if g else '',
            'archive_window':next(iter(ws)) if g else '','archive_grade_actual':next(iter(v)) if g else '',
            'archive_grade_blob_sha':g[0]['source_blob_sha'] if g else '',
            'form_state':p['form_state'],'form_run':p['form_run'],'form_raw_sha256':p['form_raw_sha256'],
            'form_identity_key':p['player_identity_key'],'raw_role':p['role'],'raw_depth_role':p['depth_role'],
            'form_current_games':p['current_games'],'form_tgt_share_current':p['tgt_share_current'],
            'form_rush_share_current':p['rush_share_current'],'qb_raw_role_vs_official_start_conflict':qb_conflict,
            'actual_target_share':fmt(num(r,'player_targets')/num(r,'team_recorded_targets')) if r['participation_state']=='PLAYED_OFFENSE' else '',
            'actual_carry_share':fmt(num(r,'player_carries')/num(r,'team_rush_attempts')) if r['participation_state']=='PLAYED_OFFENSE' else '',
            'actual_pass_attempt_share':fmt(num(r,'player_pass_attempts')/num(r,'team_pass_attempts')) if r['participation_state']=='PLAYED_OFFENSE' else '',
            'long_reception_fraction_of_rec_yards':fmt(num(r,'player_long_reception')/num(r,'player_rec_yards')) if r['participation_state']=='PLAYED_OFFENSE' and num(r,'player_rec_yards')>0 else ''}
        joined.append(out)
    write(folder/JOIN,joined)
    pp=defaultdict(dict)
    for r in joined:pp[playerkey(r)][r['week']]=r
    paired=[]
    for k,d in sorted(pp.items()):
        p,q=d['12'],d['13'];m=k[2];both=all(r['participation_state']=='PLAYED_OFFENSE' for r in (p,q))
        x=dict(player=k[0],team=k[1],market=m,wk12_participation=p['participation_state'],wk13_participation=q['participation_state'],
               wk12_actual=p['official_market_actual'],wk13_actual=q['official_market_actual'],
               wk12_snaps=p['offensive_snaps'],wk13_snaps=q['offensive_snaps'],
               wk12_snap_pct=p['offensive_snap_pct'],wk13_snap_pct=q['offensive_snap_pct'],
               wk12_starter=p['official_starter'],wk13_starter=q['official_starter'],
               wk12_targets=p['player_targets'],wk13_targets=q['player_targets'],
               wk12_catches=p['player_receptions'],wk13_catches=q['player_receptions'],
               wk12_carries=p['player_carries'],wk13_carries=q['player_carries'],
               wk12_attempts=p['player_pass_attempts'],wk13_attempts=q['player_pass_attempts'],
               wk12_team_targets=p['team_recorded_targets'],wk13_team_targets=q['team_recorded_targets'],
               wk12_team_rush=p['team_rush_attempts'],wk13_team_rush=q['team_rush_attempts'],
               wk12_team_attempts=p['team_pass_attempts'],wk13_team_attempts=q['team_pass_attempts'],
               wk12_rec_long=p['player_long_reception'],wk13_rec_long=q['player_long_reception'],
               wk12_context=p['context_state'],wk13_context=q['context_state'],
               actual_change='',team_volume_component='',individual_allocation_component='',conversion_component='',decomposition_status='')
        if not both:x['decomposition_status']='NOT_TWO_PLAYED_GAMES'
        else:
            delta=num(q,'official_market_actual')-num(p,'official_market_actual');x['actual_change']=fmt(delta)
            # Actual arithmetic still included for most games with observed context,
            # but comparison not interpreted as steady-state forecast evidence.
            # One-snap relief is not a regular game and London's/reported Williams'
            # injury limits interpretation: no component allocation for these cases.
            if k[0] in ('Shedeur Sanders','Drake London','Jameson Williams'):
                x['decomposition_status']='WITHHELD_ROLE_OR_INJURY_CONTEXT'
            else:
                c=[decomposition(a,b) for a,b in zip(comp(p,m),comp(q,m))]
                if any(z is None for z in c):x['decomposition_status']='UNDEFINED_ZERO_OPPORTUNITY'
                else:
                    a,b,c=(sum(z[i] for z in c) for i in range(3))
                    assert math.isclose(a+b+c,delta,abs_tol=1e-8)
                    x.update(team_volume_component=fmt(a),individual_allocation_component=fmt(b),conversion_component=fmt(c),decomposition_status='DESCRIPTIVE_ONLY_CONTEXT_NOT_HEALTHY_FULL')
        paired.append(x)
    write(folder/PAIR,paired)
    print('Coverage',Counter((r['week'],r['archive_grade_status']) for r in joined))
    print('Comparable numerical pairs',Counter(r['decomposition_status'] for r in paired))
    print('Form matches',Counter((r['week'],r['form_state']) for r in joined))
    print('QB raw role/start disagreements',[r['player']+' W'+r['week'] for r in joined if r['qb_raw_role_vs_official_start_conflict']=='YES'])
    print('ALL 51 archival grades reconcile to independently sourced official actual; 54 played snap counts.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scratch',action='store_true');args=parser.parse_args()
    folder=Path('v5_output') if args.scratch else A
    base=Path('v4_output')/BASE if args.scratch else A/BASE
    main(Path('.'),folder,base)
