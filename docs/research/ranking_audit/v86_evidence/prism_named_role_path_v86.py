"""V86 integration/QA: from exact new conversion results to finite opportunity and named-role traces.
Descriptive decomposition only; no re-run of earlier opportunity models or betting.
"""
import csv, collections as C, math, statistics as S, json, sys
from pathlib import Path
r=Path(sys.argv[1] if len(sys.argv)>1 else '.');o=r/'v86/out'
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def wr(p,a):
 if not a:raise ValueError(p)
 with open(o/p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
def f(x):
 try:return float(x)
 except (TypeError,ValueError):return math.nan
def n(x):return int(float(x))
def valid(x):return math.isfinite(x)
G={(n(z['week']),z['team']):z for z in rd(r/'v81/out/source_gates.csv')}
F={(n(z['week']),z['team'],z['player_key']):z for z in rd(r/'v85/out/full_historical_identity_state.csv')}
R={(n(z['week']),z['team'],z['identity_key']):z for z in rd(r/'v81/out/identity_roster.csv') if z['identity_gate']=='JERSEY_SHORT_CORROBORATED'}
A={};pool={}
for w in range(11,17):
 for z in rd(r/f'v81/out/named_context_w{w}.csv'):
  if z['market'] not in ('target','rush') or z['identity_gate']!='JERSEY_SHORT_CORROBORATED' or G[w,z['team']][z['market']+'_gate']!='True' or not z['all']:continue
  k=w,z['team'],z['market'],z['player_key'];A[k]=n(z['all']);pool[k[:3]]=n(z['all_pool'])
V85={(n(z['week']),z['team'],z['market']):z for z in rd(r/'v85/out/frozen_vacancy_cases.csv')}
D={(n(z['week']),z['team'],z['market'],z['player_key']):z for z in rd(o/'named_conversion_mechanisms.csv')}
B=C.defaultdict(list)
for z in rd(o/'event_conversion.csv'):B[n(z['week']),z['team'],z['market'],z['player_key']].append(z)
NG={(n(z['week']),z['team'],z['market'],z['player_key']):z for z in rd(o/'named_conversion_gate.csv')}
RW={(n(z['week']),z['team'],z['player_key']):(f(z['access']),f(z['source_snaps']),f(z['official_targets']),'ORIGINAL_RW') for z in rd(r/'v84/out_extended/full_named_earning_field.csv') if z['source']=='ROTOWIRE_ROUTES' and z['source_gate']=='QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS'}
for z in rd(r/'v85/out/zero_route_recovery.csv'):
 if z['gate']=='RECOVERED_NATIVE_ROUTE_OFFICIAL_ZERO':RW[n(z['week']),z['team'],z['player_key']]=(f(z['routes']),f(z['provider_snaps']),0.,'RECOVERED_ZERO_RW')
PFF={(n(z['week']),z['team'],z['player_key']):z for z in rd(r/'v83/out/public_assignment_reconciled.csv') if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
rows=rd(o/'graded_named_conversion.csv');trace=[];repeated=C.defaultdict(list);guarded=[]
for z in rows:
 w,t,m,k=n(z['week']),z['team'],z['market'],z['player_key'];ww=[int(x) for x in z['recent_weeks'].split('|')];prev=[int(x) for x in z['prior_weeks'].split('|')];q0=f(z['count_forecast']);q1=f(z['actual_count']);rate0=f(z['baseline_ypt']);rate1=f(z['actual_ypt']);y=f(z['actual_yards']);d=D.get((w,t,m,k),{});known=all((j,t,m) in pool for j in ww+[w])
 def count(j):
  a=A.get((j,t,m,k))
  if a is None and F.get((j,t,k),{}).get('actual_state')=='CONFIRMED_NOT_ACTIVE' and (j,t,m) in pool:return 0
  return a
 p0=(sum(pool[j,t,m] for j in ww)/2) if known else math.nan;p1=pool.get((w,t,m),math.nan)
 counts=[count(j) for j in ww];c1=count(w);mass=known and all(x is not None for x in counts+[c1]) and abs(sum(counts)/2-q0)<1e-9 and c1==q1 and p0>0 and p1>0
 co=me=wi=non=math.nan;ce=math.nan;role_path='CONVERSION_OR_EXACT_COUNT_POOL_UNRESOLVED'
 if mass and valid(rate1) and d:
  s0=q0/p0;s1=q1/p1;volume=(p1-p0)*(s0+s1)/2;share=(s1-s0)*(p1+p0)/2
  co=volume*(rate0+rate1)/2;ce=share*(rate0+rate1)/2
  me=f(d['mix_effect'])*(q0+q1)/2;wi=f(d['within_type_effect'])*(q0+q1)/2;non=f(d['nonoverlap'])*(q0+q1)/2
  assert abs(y-q0*rate0-(co+ce+me+wi+non))<1e-8
  role_path='EXACT_5_COMPONENT_YARD_DECOMPOSITION'
 def show(x):return x if valid(x) else ''
 # Actual score state, conditional on actual named events, never a route or inferred formation.
 def es(j):
  a=B[j,t,m,k];g=NG.get((j,t,m,k),{})
  if g.get('gate')!='EXACT_COUNT_CATCH_YARD':return None
  a=[x for x in a if m=='target' or x['subtype'] not in ('kneel','aborted','scramble')]
  return a
 x0=[es(j) for j in ww];x1=es(w)
 def sc(a):
  if a is None:return ''
  return json.dumps(dict(C.Counter(x['score_state'] for x in a)),sort_keys=True,separators=(',',':'))
 # Access evidence separate; prior-two all exact source route + team/official count match, no cross-provider ratio.
 access='UNRESOLVED_OR_NOT_APPLICABLE';a0=a1=try0=try1=math.nan
 if m=='target':
  z0=[RW.get((j,t,k)) for j in ww];z1=RW.get((w,t,k))
  if z1 and all(z0) and mass and all(v[2]==c for v,c in zip(z0,counts)) and z1[2]==c1:
   a0=sum(v[0] for v in z0)/2;a1=z1[0];try0=q0/a0;try1=q1/a1;access='EXACT_NATIVE_ROUTE_AND_OFFICIAL_TARGETS'
 else:
  z0=[PFF.get((j,t,k)) for j in ww];z1=PFF.get((w,t,k))
  if z1 and all(z0) and mass and all(v['rush_gate']=='QUALIFIED_OFFICIAL_OPPORTUNITY' and f(v['rush_count'])==c for v,c in zip(z0,counts)) and z1['rush_gate']=='QUALIFIED_OFFICIAL_OPPORTUNITY' and f(z1['rush_count'])==c1:
   a0=sum(f(v['rush'])+f(v['run_block']) for v in z0)/2;a1=f(z1['rush'])+f(z1['run_block']);try0=q0/a0 if a0>0 else math.nan;try1=q1/a1 if a1>0 else math.nan;access='PFF_NATIVE_RUN_ASSIGNMENT_CONTEXT_OFFICIAL_CARRY_FRACTION_NOT_SAME_COUNT'
 state=F.get((w,t,k),{});peer=V85.get((w,t,m),{});prior_roles=[F.get((j,t,k),{}).get('pregame_role','') for j in prev]
 # State sensitivity, not "healthy full": strict role archive equality, explicit adverse/unclear excluded, no V75 flags.
 prior_reports=[F.get((j,t,k),{}).get('pregame_report','') for j in prev];ok={'FULL_PRACTICE_ONLY','NO_NAMED_REPORT_NOT_CLEARANCE'}
 gate=bool(z['pregame_role']) and all(x==z['pregame_role'] for x in prior_roles) and all(x in ok for x in prior_reports+[z['pregame_report']]) and not z['prior_flags'] and (m=='rush' or (z['expected_qb'] and z['expected_qb']==z['actual_qb'] and all(x==z['expected_qb'] for x in z['prior_qb'].split('|'))))
 if gate and q1>0:guarded.append(z)
 rv=dict(week=w,game=z['game'],team=t,opponent=z['opponent'],market=m,player=z['player'],player_key=k,position=z['position'],scope=role_path,prior_expected_yards=q0*rate0,actual_yards=y,actual_minus_prior=y-q0*rate0,prior_count=q0,actual_count=q1,prior_team_pool=show(p0),current_team_pool=show(p1),exact_named_count_and_pool=int(mass),prior_ypt=rate0,actual_ypt=show(rate1),team_pool_yard_effect=show(co),named_allocation_yard_effect=show(ce),opportunity_type_mix_yard_effect=show(me),within_type_conversion_yard_effect=show(wi),type_nonoverlap_yard_effect=show(non),dominant_yard_component=max([('TEAM_POOL',abs(co)),('NAMED_ALLOCATION',abs(ce)),('TYPE_MIX',abs(me)),('WITHIN_TYPE',abs(wi)),('NONOVERLAP',abs(non))],key=lambda x:x[1])[0] if valid(co) else '',source_access_scope=access,prior_access=show(a0),actual_access=show(a1),prior_count_per_access=show(try0),actual_count_per_access=show(try1),prior_score_context=sc([x for a in x0 for x in a]) if all(a is not None for a in x0) else '',actual_score_context=sc(x1),pregame_role=z['pregame_role'],pregame_report=z['pregame_report'],prior_roles='|'.join(prior_roles),prior_reports='|'.join(prior_reports),expected_qb=z['expected_qb'],actual_qb=z['actual_qb'],prior_flags=z['prior_flags'],strict_role_report_sensitivity=int(bool(gate)),peer_out=peer.get('anchor_names',''),peer_doubtful=peer.get('doubtful_names',''),actual_state=z['actual_state'],actual_health='NOT_CLEARED',source=z['source'])
 trace.append(rv);repeated[t,m,k].append(z)
wr('integrated_role_path.csv',trace)
rr=[]
for (t,m,k),a in sorted(repeated.items()):
 if len(a)<2:continue
 d=[f(z['mixture_yard_error'])-f(z['baseline_yard_error']) for z in a];p=[f(z['mixture_rate_error'])-f(z['baseline_rate_error']) for z in a if z['actual_scope']=='POSITIVE_CONVERSION']
 rr.append(dict(team=t,market=m,player_key=k,player=a[0]['player'],games=len(a),weeks='|'.join(z['week'] for z in a),yard_better=sum(x<-1e-10 for x in d),yard_worse=sum(x>1e-10 for x in d),yard_ties=sum(abs(x)<=1e-10 for x in d),yard_avg_error_delta=S.mean(d),positive_rate_games=len(p),rate_avg_error_delta=S.mean(p) if p else '',pattern='CONSISTENT_BETTER' if max(d)<=1e-10 and min(d)<-1e-10 else 'CONSISTENT_WORSE' if min(d)>=-1e-10 and max(d)>1e-10 else 'MIXED_OR_TIED',limit='RETROSPECTIVE_CORRELATED_SHORT_HISTORY'))
wr('repeated_named_quality.csv',rr)
summary=[]
for m in ('target','rush'):
 a=[z for z in guarded if z['market']==m]
 if not a:continue
 for c1,c2 in [('baseline_yard_error','mixture_yard_error'),('baseline_rate_error','mixture_rate_error')]:
  b=[f(z[c1]) for z in a];c=[f(z[c2]) for z in a];d=[y-x for x,y in zip(b,c)]
  summary.append(dict(market=m,n=len(a),metric=c2,baseline=S.mean(b),alternative=S.mean(c),better=sum(x<-1e-10 for x in d),worse=sum(x>1e-10 for x in d),ties=sum(abs(x)<=1e-10 for x in d),limit='NO_HEALTH_CLEARANCE'))
if summary:wr('strict_role_report_sensitivity.csv',summary)
# Preserve all 60 prior anomalies byte-for-byte in evidence, with source link rather than reclassify.
import shutil
shutil.copyfile(r/'v82/inputs/v75_anomaly_flags.csv',o/'retained_v75_anomaly_flags.csv')
print('traces',len(trace),C.Counter((z['market'],z['scope']) for z in trace),C.Counter(z['source_access_scope'] for z in trace),C.Counter((z['market'],z['dominant_yard_component']) for z in trace), 'repeat',C.Counter((z['market'],z['pattern']) for z in rr),'strict sensitivity',summary)
