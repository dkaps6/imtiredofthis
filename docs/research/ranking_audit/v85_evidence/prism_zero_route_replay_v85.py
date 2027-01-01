"""Separate source-native zero-target route recovery sensitivity, no production application."""
import csv,sys,statistics,hashlib
from pathlib import Path
r=Path(sys.argv[2] if len(sys.argv)>2 else '.');o=r/'v85/out';mode=sys.argv[1] if len(sys.argv)>1 else 'all'
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def write(name,rows):
 with open(o/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def key(z):return int(z['week']),z['team'],z['player_key']
base={key(z):(float(z['access']),float(z['official_targets']),z['player'],z['source_url']) for z in read(r/'v84/out_extended/full_named_earning_field.csv') if z['source']=='ROTOWIRE_ROUTES' and z['source_gate']=='QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS'}
recover={key(z):(float(z['routes']),0.,z['player'],z['source_url']) for z in read(o/'zero_route_recovery.csv') if z['gate']=='RECOVERED_NATIVE_ROUTE_OFFICIAL_ZERO'}
assert not base.keys()&recover.keys()
scope=base|recover
games={}
for z in read(r/'v81/out/source_gates.csv'):games.setdefault(z['team'],[]).append(int(z['week']))
for t in games:games[t]=sorted(set(games[t]))
if mode in ('freeze','all'):
 rows=[]
 for t,ww in games.items():
  # Candidate identities derive exclusively from previous weeks, not current access.
  for i,w in enumerate(ww):
   if w<13 or i<2:continue
   a,b=ww[i-2:i];prior=sorted({k for j,team,k in scope if team==t and j==a}&{k for j,team,k in scope if team==t and j==b})
   for k in prior:
    l,m=scope[a,t,k],scope[b,t,k]
    rows.append(dict(week=w,team=t,player=m[2],player_key=k,older_week=a,latest_week=b,older_routes=l[0],older_targets=l[1],latest_routes=m[0],latest_targets=m[1],prior_scope='ORIGINAL_BOTH' if (a,t,k) in base and (b,t,k) in base else 'RECOVERED_ZERO_IN_PRIOR',pooled_earning=(l[1]+m[1])/(l[0]+m[0]),latest_earning=m[1]/m[0],older_source=l[3],latest_source=m[3]))
 write('zero_route_earning_frozen.csv',rows)
 print('frozen',len(rows),hashlib.sha256((o/'zero_route_earning_frozen.csv').read_bytes()).hexdigest())
if mode in ('grade','all'):
 official={}
 for w in range(13,17):
  for z in read(r/f'v81/out/named_context_w{w}.csv'):
   if z['market']=='target' and z['identity_gate']=='JERSEY_SHORT_CORROBORATED' and z['all']!='':official[w,z['team'],z['player_key']]=float(z['all'])
 rows=[];g=[]
 for z in read(o/'zero_route_earning_frozen.csv'):
  k=key(z);act=scope.get(k);c=official.get(k);a=act[0] if act and c==act[1] else None
  # Actual routes only as a conditional-rate grade denominator, never a pregame forecast.
  if a is None:
   rows.append(dict(**z,actual_official_targets=c if c is not None else '',actual_routes='',actual_scope='UNRESOLVED_CURRENT_ROUTE',actual_earning='',pooled_error='',latest_error='',source=''));continue
  v=c/a
  row=dict(**z,actual_official_targets=c,actual_routes=a,actual_scope='ORIGINAL_POSITIVE' if k in base else 'RECOVERED_OFFICIAL_ZERO',actual_earning=v,pooled_error=abs(float(z['pooled_earning'])-v),latest_error=abs(float(z['latest_earning'])-v),source=act[3]);rows.append(row);g.append(row)
 write('zero_route_earning_graded.csv',rows)
 def summary(lab,h):
  return dict(cohort=lab,n=len(h),players=len({z['player_key'] for z in h}),team_games=len({(z['week'],z['team']) for z in h}),pooled_mean_absolute_rate_error=statistics.mean(z['pooled_error'] for z in h),latest_mean_absolute_rate_error=statistics.mean(z['latest_error'] for z in h),pooled_better=sum(z['pooled_error']<z['latest_error']-1e-10 for z in h),latest_better=sum(z['latest_error']<z['pooled_error']-1e-10 for z in h),ties=sum(abs(z['latest_error']-z['pooled_error'])<=1e-10 for z in h))
 s=[]
 for p in ('ALL','ORIGINAL_BOTH','RECOVERED_ZERO_IN_PRIOR'):
  for a in ('ALL','ORIGINAL_POSITIVE','RECOVERED_OFFICIAL_ZERO'):
   h=[z for z in g if (p=='ALL' or z['prior_scope']==p) and (a=='ALL' or z['actual_scope']==a)]
   if h:s.append(summary(p+'__'+a,h))
 write('zero_route_earning_summary.csv',s);print('graded',len(g),'blocked',len(rows)-len(g))
 for z in s:print(z)
