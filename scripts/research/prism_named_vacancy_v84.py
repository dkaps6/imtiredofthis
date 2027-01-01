"""V84 postgame vacancy and named recipient competition forensic audit.
No causal inference, retrospective actual inactive evidence not pregame feature.
"""
import csv,collections,math,sys,statistics
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '.'); o=root/'v84/out_extended'; i=root/'v84/inputs'
def rd(p):return list(csv.DictReader(open(p)))
def wr(p,a):
 with open(o/p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
def fl(x):return float(x) if x!='' else math.nan
def ok(x):return math.isfinite(x)
def f(x):return x if ok(x) else ''
def tr(x):return x.lower()=='true'
def div(a,b):return a/b if ok(a) and ok(b) and b>0 else math.nan
roster={(int(z['week']),z['team'],z['player_key']):z for z in rd(root/'v83/out/full_official_field.csv')}
G={(int(z['week']),z['team']):z for z in rd(root/'v81/out/source_gates.csv')};sched=collections.defaultdict(list)
for w,t in G:sched[t].append(w)
for t in sched:sched[t].sort()
C={};P={};by=collections.defaultdict(dict)
for w in range(11,17):
 for z in rd(root/f'v81/out/named_context_w{w}.csv'):
  t=z['team'];k=z['player_key'];c,b=fl(z['all']),fl(z['all_pool'])
  if z['market']=='target' and tr(G[w,t]['target_gate']) and z['identity_gate']=='JERSEY_SHORT_CORROBORATED' and ok(c) and ok(b) and b>0:C[w,t,k]=c;P[w,t]=b;by[w,t][k]=c
Q={(int(z['week']),z['team']):z['dominant_qb'] for z in rd(o/'qb_pair_mass.csv') if z['receiver_mass_exact']=='1'}
cases=rd(i/'official_peer_inactive_cases.csv');caseby=collections.defaultdict(list)
for c in cases:caseby[int(c['week']),c['team']].append(c)
grades=rd(o/'chronological_grade.csv')
source={(int(z['week']),z['team'],z['player_key'],z['source']):z for z in grades}
times={(int(z['week']),z['team']):z for z in rd(o/'timestamp_reconciliation.csv')}
# Exact actual event context only. Don't use realized game state to forecast.
E=collections.defaultdict(collections.Counter)
for z in rd(root/'v80/out/events.csv'):
 if z['kind']=='pass' and z['target'] and z['target_name']:
  w,t=int(z['week']),z['team'];E[w,t,z['target']][z['score_state']]+=1
rows=[];summ=[]
for (w,t),cc in sorted(caseby.items()):
 prev=[j for j in sched[t] if j<w][-2:]
 outkeys={c['player_key'] for c in cc if c['status']=='CONFIRMED_NOT_ACTIVE'}
 unresolved={c['player_key'] for c in cc if c['status']!='CONFIRMED_NOT_ACTIVE'}
 assert not any(C.get((w,t,k),0)>0 for k in outkeys)
 if len(prev)!=2 or any((j,t) not in P for j in prev+[w]):continue
 pb=sum(P[j,t] for j in prev);ab=P[w,t]
 keys=sorted(set().union(*(set(by[j,t]) for j in prev+[w]),outkeys,unresolved))
 prior_sum=actual_sum=0;common=0
 for k in keys:
  p=[C.get((j,t,k),math.nan) for j in prev]
  a=C.get((w,t,k),math.nan)
  if k in outkeys:a=0.
  pc=sum(p) if all(ok(x) for x in p) else math.nan
  ps,acs=div(pc,pb),div(a,ab)
  match=ok(ps) and ok(acs)
  if match:prior_sum+=ps;actual_sum+=acs;common+=1
  s=source.get((w,t,k,'ROTOWIRE_ROUTES'),{});pp=source.get((w,t,k,'PFF_RECEIVING'),{})
  r=roster.get((w,t,k),{});hist=[roster.get((j,t,k),{}) for j in prev]
  name=r.get('player') or next((x.get('player') for x in reversed(hist) if x.get('player')),k)
  ev=E[w,t,k.split(':')[-1]]; verified=ok(a) and sum(ev.values())==a
  rows.append(dict(week=w,team=t,game=G[w,t]['game'],player=name,player_key=k,previous_weeks='|'.join(map(str,prev)),prior_count_older=f(p[0]),prior_count_latest=f(p[1]),prior_team_pool=pb,prior_share=f(ps),actual_count=f(a),actual_team_pool=ab,actual_share=f(acs),share_delta=f(acs-ps),common_pool_match=int(match),actual_status='CONFIRMED_NOT_ACTIVE' if k in outkeys else 'PREGAME_ADVERSE_POSTGAME_INACTIVE_UNRESOLVED' if k in unresolved else 'OFFICIAL_TARGET_COUNT_KNOWN' if ok(a) else 'NO_EXACT_CURRENT_COUNT',inactive_peers='|'.join(sorted(outkeys)),unresolved_peers='|'.join(sorted(unresolved)),prior_qb_older=Q.get((prev[0],t),''),prior_qb_latest=Q.get((prev[1],t),''),actual_qb=Q.get((w,t),''),actual_offense_snaps=r.get('official_snaps',''),rw_prior_access_older=s.get('prior_access_older',''),rw_prior_access_latest=s.get('prior_access_latest',''),rw_current_access=s.get('actual_source_access',''),rw_prior_earning=s.get('base_earning',''),rw_actual_earning=s.get('actual_earning',''),rw_exposure_effect=s.get('exposure_effect',''),rw_earning_effect=s.get('earning_effect',''),pff_prior_earning=pp.get('base_earning',''),pff_actual_earning=pp.get('actual_earning',''),score_state_target_trace='|'.join(f'{k}:{v}' for k,v in sorted(ev.items())) if verified else '',score_state_gate='EXACT_CURRENT_COUNT' if verified else 'NO_EXACT_TRACE',v75_flags=r.get('prior_flag_dimensions','') or s.get('flags',''),current_archive_run=times[w,t]['source_run'],archive_created_utc=times[w,t]['artifact_created_utc'],actual_start_utc=times[w,t]['actual_start_utc'],source=G[w,t]['source']))
 residual_prior=1-prior_sum;residual_actual=1-actual_sum
 assert abs((actual_sum-prior_sum)+(residual_actual-residual_prior))<1e-9
 rr=[x for x in rows if x['week']==w and x['team']==t]
 vac=sum(fl(x['prior_share']) for x in rr if x['player_key'] in outkeys and x['common_pool_match']==1)
 gain=sorted([x for x in rr if x['common_pool_match']==1 and x['player_key'] not in outkeys],key=lambda x:-float(x['share_delta']))
 summ.append(dict(week=w,team=t,game=G[w,t]['game'],inactive_names='|'.join(c['player'] for c in cc if c['status']=='CONFIRMED_NOT_ACTIVE'),unresolved_names='|'.join(c['player'] for c in cc if c['status']!='CONFIRMED_NOT_ACTIVE'),prior_pool=pb,current_pool=ab,n_comparable=common,prior_inactive_share=vac if outkeys else '',common_prior_share=prior_sum,common_actual_share=actual_sum,prior_residual=residual_prior,current_residual=residual_actual,positive_named_share_shifts=sum(float(x['share_delta'])>1e-10 for x in gain),largest_positive_share_shifts='|'.join(x['player']+':'+str(round(float(x['share_delta'])*100,2))+'pp' for x in gain[:4] if float(x['share_delta'])>0),actual_qb=Q.get((w,t),''),source=G[w,t]['source']))
wr('named_vacancy_full_field.csv',rows);wr('named_vacancy_summary.csv',summ)
print('vacancy team-games with exact prior/current target totals',len(summ),'named rows',len(rows),'common names',sum(x['common_pool_match'] for x in rows))
for x in summ:print(x['week'],x['team'],x['inactive_names'],x['unresolved_names'],x['prior_inactive_share'],x['largest_positive_share_shifts'],x['prior_residual'],x['current_residual'])
# Full paired source agreement and named QB transition / fixed competition observations.
both=collections.defaultdict(dict)
for z in grades:both[z['week'],z['team'],z['player_key']][z['source']]=z
agree=[]; switches=[]; adj=collections.defaultdict(dict)
for z in rd(o/'full_named_earning_field.csv'):
 if z['source_gate']=='QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS':adj[int(z['week']),z['team'],z['player_key']][z['source']]=z
for (w,t,k),sd in sorted(adj.items()):
 prior=[j for j in sched[t] if j<w]
 if not prior:continue
 j=prior[-1]; old=adj.get((j,t,k),{})
 for src,new in sd.items():
  a=old.get(src)
  if not a:continue
  oq,nq=Q.get((j,t),''),Q.get((w,t),'')
  if not oq or not nq:continue
  c,b=fl(a['official_targets']),fl(new['official_targets']);rx,ry=fl(a['target_earning']),fl(new['target_earning'])
  switches.append(dict(week=w,previous_week=j,team=t,player=new['player'],player_key=k,source=src,prior_qb=oq,current_qb=nq,qb_change=int(oq!=nq),prior_access=a['access'],current_access=new['access'],prior_targets=c,current_targets=b,prior_target_earning=rx,current_target_earning=ry,earning_delta=ry-rx,prior_team_share=div(c,fl(a['team_targets'])),current_team_share=div(b,fl(new['team_targets'])),expected_qb=new['expected_qb'],current_pregame_role=new['pregame_role'],current_injury_report=new['pregame_report_state'],v75_flags=new['v75_flags'],source_url=new['source_url'],limit='POSTGAME_ADJACENT_QB_CHANGE_NOT_CAUSAL'))
for key,d in sorted(both.items()):
 if len(d)!=2:continue
 p=d['PFF_RECEIVING'];r=d['ROTOWIRE_ROUTES']
 if p['source_current_gate']!='QUALIFIED' or r['source_current_gate']!='QUALIFIED':continue
 pe=fl(p['earning_effect']);re=fl(r['earning_effect']);px=fl(p['exposure_effect']);rx=fl(r['exposure_effect']);sg=lambda x:(x>1e-9)-(x< -1e-9)
 agree.append(dict(week=key[0],team=key[1],player_key=key[2],player=p['player'],official_targets=p['actual_targets'],pff_access=p['actual_source_access'],rw_access=r['actual_source_access'],pff_earning_effect=pe,rw_earning_effect=re,pff_access_effect=px,rw_access_effect=rx,earning_direction_same=int(sg(pe)==sg(re)),dominant_component_same=int(sg(abs(pe)-abs(px))==sg(abs(re)-abs(rx))),pff_source=p['actual_source_url'],rw_source=r['actual_source_url']))
wr('two_provider_component_agreement.csv',agree);wr('adjacent_named_qb_earning.csv',switches)
print('exact overlapping providers',len(agree),'earning direction agrees',sum(x['earning_direction_same'] for x in agree),'dominant component agrees',sum(x['dominant_component_same'] for x in agree))
for src in ('PFF_RECEIVING','ROTOWIRE_ROUTES'):
 for ch in (0,1):
  a=[z for z in switches if z['source']==src and z['qb_change']==ch]
  print(src,'QB changed' if ch else 'QB same',len(a),'median abs earning change',statistics.median(abs(x['earning_delta']) for x in a))
