#!/usr/bin/env python3
"""Retrospective W15 ranked-cohort opportunity audit; no ranking or model changes."""
import argparse,csv,math,itertools,hashlib,statistics as st
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser()
p.add_argument('--ranked',default='wk15_rank_evidence_integrity.csv')
p.add_argument('--historical',default='v5_output/2026_wk12_wk13_official_player_facts_v5.csv')
p.add_argument('--official',default='v12_output/2026_wk14_wk15_official_ranked_cohort_facts_v12.csv')
p.add_argument('--out',default='v12_output')
a=p.parse_args(); out=Path(a.out);out.mkdir(exist_ok=True)
for path,sha in [(a.ranked,'a192ec73942572a0c66c22b25712acb732579123d8a29e950f73a0cdba681915'),(a.historical,'20e27aecdb3eac5f7784aa6cfdb7140d9c5178aa02bd73d9bea2a609dfbbffec'),(a.official,'cb8d523cbc3bd3dd51cae0bf9e0da991eebde6301111efaf62cbe70e05dae7db')]:
 assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha,('input hash mismatch',path)
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (out/f'2026_wk15_{name}_v12.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def key(r):return (r['player'],r['team'],r['market'])
def num(r,k):return int(float(r[k])) if r.get(k) not in (None,'') else None
def fmt(x):return round(x,6) if x is not None else ''
def ratio(n,d):return n/d if n is not None and d else None
def seq(z):return '|'.join(str(x) for x in z)
def index(rs):
 d={(int(r['week']),*key(r)):r for r in rs};assert len(d)==len(rs);return d
old=index(read(a.historical));new=index(read(a.official)); ranked=read(a.ranked)
assert len(ranked)==24 and [int(r['rank']) for r in ranked]==list(range(1,25))
assert len(new)==48
def market_data(r,m):
 if m=='pass_yards':return tuple(num(r,v) for v in ('player_pass_attempts','player_pass_yards','team_pass_attempts'))
 if m in ('rec_yards','receptions'):
  return tuple(num(r,v) for v in ('player_targets','player_rec_yards' if m=='rec_yards' else 'player_receptions','team_recorded_targets'))
 if m=='rush_rec_yards':
  c,y,t,rec = (num(r,k) for k in ('player_carries','player_rush_yards','player_targets','player_rec_yards'))
  return None,y+rec if y is not None and rec is not None else None,None
 raise ValueError(m)
def volume_name(m):return {'rec_yards':'targets','receptions':'targets','pass_yards':'pass_attempts','rush_rec_yards':'separate_carries_and_targets'}[m]
def decomposition(A,B):
 v=[0.,0.,0.]
 for order in itertools.permutations(range(3)):
  z=A.copy()
  for j in order:
   orig=math.prod(z);z[j]=B[j];v[j]+=(math.prod(z)-orig)/6
 assert abs(sum(v)-(math.prod(B)-math.prod(A)))<1e-8
 return v
facts=[];pre=[];post=[]
for r in ranked:
 k=key(r); m=r['market'];rank=int(r['rank'])
 z=[]
 for w in (12,13,14,15):
  row=(old if w<14 else new)[w,*k]
  vol,y,team=market_data(row,m)
  if row['participation_state'] in ('BYE','DNP_ACTIVE'):assert y is None
  else:assert y is not None
  assert vol is None or (team is not None and 0<=vol<=team)
  if w<14 and y is not None:assert y==num(row,'official_market_actual')
  share=ratio(vol,team);conversion=ratio(y,vol)
  fact=dict(week=w,rank=rank,player=k[0],team=k[1],market=m,participation_state=row['participation_state'],opportunity_unit=volume_name(m),volume=vol,team_volume=team,market_actual=y,opportunity_share=fmt(share),conversion=fmt(conversion),carries=num(row,'player_carries'),rush_yards=num(row,'player_rush_yards'),targets=num(row,'player_targets'),receptions=num(row,'player_receptions'),rec_yards=num(row,'player_rec_yards'),pass_attempts=num(row,'player_pass_attempts'),offensive_snap_pct=row.get('offensive_snap_pct',''),context_state=row.get('context_state',''),context_note=row.get('context_note',row.get('source_note','')),official_source=row['official_source'],source_lineage='V5 historical gamebook extraction' if w<14 else 'V12 official gamebook transcription',time_scope='STRICTLY_PRIOR_GAME' if w<15 else 'OUTCOME_ONLY')
  facts.append(fact);z.append((w,vol,y,team,row))
 hist=[x for x in z[:3] if x[2] is not None]
 assert len(hist) in (2,3)
 latest=z[-1]
 assert latest[2]==num(r,'actual_stat'),(rank,latest,r['actual_stat'])
 for keyfield,statfield in [('actual_targets','player_targets'),('actual_receptions','player_receptions'),('actual_carries','player_carries'),('actual_pass_attempts','player_pass_attempts')]:
  orig=num(r,keyfield);newv=num(latest[-1],statfield)
  if orig is not None and newv is not None:assert orig==newv,(rank,keyfield,orig,newv)
 v=[x[1] for x in hist];y=[x[2] for x in hist];tv=[x[3] for x in hist]
 valid=all(i is not None for i in v+tv)
 bound=float(r['integer_equivalent_boundary']);sign=1 if r['direction']=='OVER' else -1
 assert ('W' if sign*(latest[2]-bound)>0 else 'L')==r['result']
 meanv=st.mean(v) if valid else None
 minv=min(v) if valid else None
 pooled=ratio(sum(y),sum(v)) if valid else None
 effs=[yy/vv for yy,vv in zip(y,v) if vv] if valid else []
 min_eff=min(effs) if effs else None
 mean_team=st.mean(tv) if valid else None
 pooled_share=ratio(sum(v),sum(tv)) if valid else None
 # Separate current starter scope; partial relief W12 Sanders observed but not a commensurate start.
 scope='W12 relief one attempt; W13/W14 starts separately' if rank==20 else 'W12 DNP, W13 95% relief/W14 start' if rank==21 else 'W13 bye; only two recent starts' if rank==3 else 'Full health/role across games not independently certified'
 # Report exact pregame evidence comparison with original archived morning output sequence.
 morning=[int(f) for f in r['morning_last5_at_morning_line'].split('|')] if r['morning_last5_at_morning_line'] else []
 expected=list(reversed(y))
 # strict adjacent records where all weeks accounted for; DNP excluded, relief may legitimately be present as zero.
 sequence_match=morning[:len(expected)]==expected if morning else None
 pre.append(dict(rank=rank,player=k[0],team=k[1],market=m,direction=r['direction'],threshold_boundary=bound,original_rank_group='TOP7' if rank<=7 else 'REMAINDER',prior_weeks=seq(x[0] for x in hist),prior_n=len(hist),prior_volume_unit=volume_name(m),prior_volume_sequence=seq(v) if valid else '',prior_team_volume_sequence=seq(tv) if valid else '',prior_output_sequence=seq(y),prior_hits_at_exact_boundary=sum(sign*(yy-bound)>0 for yy in y),prior_mean_volume=fmt(meanv),prior_min_volume=fmt(minv),prior_max_volume=fmt(max(v)) if valid else '',prior_volume_cv=fmt(st.pstdev(v)/meanv) if meanv else '',prior_min_output=min(y),prior_mean_output=fmt(st.mean(y)),prior_pooled_conversion=fmt(pooled),prior_min_nonzero_conversion=fmt(min_eff),prior_pooled_share=fmt(pooled_share),prior_mean_team_volume=fmt(mean_team),prior_latest_volume=v[-1] if valid else '',prior_target_or_attempt_share_sequence=seq(fmt(x/t) for x,t in zip(v,tv)) if valid else '',prior_conversion_sequence=seq(fmt(ratio(yy,vv)) for yy,vv in zip(y,v)) if valid else '',original_morning_route=r['morning_route'],exact_morning_threshold=r['morning_exact_threshold'],original_morning_latest_records=seq(morning),morning_adjacent_played_records_match=sequence_match,scope_caveat=scope))
 av,ay,at=latest[1:4];ae=ratio(ay,av);as_=ratio(av,at)
 terms=decomposition([mean_team,pooled_share,pooled],[at,as_,ae]) if valid and pooled is not None and ae is not None else None
 if terms: assert abs(sum(terms)-(ay-st.mean(y)))<1e-8
 # At zero targets, can't define observed conversion. Decompose volume separately (team and share), no imputed conversion.
 vparts=[(at-mean_team)*(pooled_share+as_)/2,(as_-pooled_share)*(mean_team+at)/2] if valid and as_ is not None else None
 if vparts:assert abs(sum(vparts)-(av-meanv))<1e-8
 post.append(dict(rank=rank,player=k[0],team=k[1],market=m,original_rank_group='TOP7' if rank<=7 else 'REMAINDER',direction=r['direction'],threshold_boundary=bound,actual_w15=ay,result=r['result'],w15_volume=av,w15_team_volume=at,w15_share=fmt(as_),w15_conversion=fmt(ae),w15_volume_below_prior_min=av<minv if valid else '',w15_share_below_prior_min=as_<min(x/t for x,t in zip(v,tv)) if valid else '',w15_team_volume_below_prior_min=at<min(tv) if valid else '',w15_conversion_below_prior_min=ae<min_eff if ae is not None and min_eff is not None else '',w15_output_below_prior_min=ay<min(y),w15_actual_vs_prior_mean=fmt(ay-st.mean(y)),volume_change_team_component=fmt(vparts[0]) if vparts else '',volume_change_share_component=fmt(vparts[1]) if vparts else '',output_change_team_component=fmt(terms[0]) if terms else '',output_change_share_component=fmt(terms[1]) if terms else '',output_change_conversion_component=fmt(terms[2]) if terms else '',decomposition_scope='ARITHMETIC_NOT_CAUSAL' if terms else 'WITHHELD_ZERO_VOLUME_OR_COMBINED_MARKET',w15_source=latest[-1]['official_source']))
write('ranked_cohort_chronology',facts)
write('ranked_cohort_prior_opportunity',pre)
write('ranked_cohort_observed_opportunity',post)
for rg in ('TOP7','REMAINDER'):
 for label,market in [('all',None),('receiving_yards','rec_yards'),('passing_yards','pass_yards')]:
  pairs=[(u,v) for u,v in zip(pre,post) if u['original_rank_group']==rg and (market is None or u['market']==market)]
  if not pairs:continue
  print(rg,label,len(pairs),'grades',Counter(v['result'] for u,v in pairs),'prior sample',Counter(u['prior_n'] for u,v in pairs),'prior volume CV mean',st.mean(u['prior_volume_cv'] for u,v in pairs if u['prior_volume_cv']!=''),'volume below floor',sum(v['w15_volume_below_prior_min'] is True for u,v in pairs),'conversion below floor',sum(v['w15_conversion_below_prior_min'] is True for u,v in pairs),'conversion unavailable',sum(v['w15_conversion_below_prior_min']=='' for u,v in pairs),'share below floor',sum(v['w15_share_below_prior_min'] is True for u,v in pairs))
print('morning record agreement',Counter(u['morning_adjacent_played_records_match'] for u in pre))
for u,v in zip(pre,post):
 print(u['rank'],u['player'],u['prior_weeks'],u['prior_volume_sequence'],u['prior_output_sequence'],u['prior_target_or_attempt_share_sequence'],u['prior_conversion_sequence'],'actual',v['w15_volume'],v['actual_w15'],v['w15_share'],v['w15_conversion'],v['result'],'components',v['output_change_team_component'],v['output_change_share_component'],v['output_change_conversion_component'])
